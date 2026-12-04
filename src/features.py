"""Turn raw segment keypoints into normalized feature sequences.

Steps for one repetition (kp: (T, 75, 3) in normalized image coords, NaN = missing):
  1. Pixel aspect: x *= width, y *= height, so a portrait frame isn't squashed.
  2. Fill missing hands. A hand's *position* comes from the pose wrist (pose is
     tracked in every frame); its *shape* (points relative to the hand wrist) is
     linearly interpolated over frames where the hand model lost it. A hand never
     seen in the whole repetition collapses onto the pose wrist.
  3. Fill any remaining missing pose points by interpolation over time.
  4. Center on the shoulder midpoint and divide by shoulder width (median over the
     repetition), so position in frame, distance to camera and body size drop out.
  5. Keep upper-body pose points + both hands, x/y only -> (T, D).
  6. Resample to TARGET_FPS so 50 fps dictionary clips and 30 fps phone videos
     have comparable lengths.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C
from .utils import load_npz


def _interp_nan(a: np.ndarray) -> np.ndarray:
    """Linearly interpolate NaNs along axis 0 (edges held constant). a: (T, ...)."""
    a = a.copy()
    T = a.shape[0]
    flat = a.reshape(T, -1)
    t = np.arange(T)
    for j in range(flat.shape[1]):
        col = flat[:, j]
        ok = ~np.isnan(col)
        if ok.all() or not ok.any():
            continue
        col[~ok] = np.interp(t[~ok], t[ok], col[ok])
    return flat.reshape(a.shape)


def _fill_hand(hand: np.ndarray, present: np.ndarray, pose_wrist: np.ndarray) -> np.ndarray:
    """hand: (T, 21, 2), pose_wrist: (T, 2) -> filled (T, 21, 2)."""
    present = present & ~np.isnan(hand[:, 0, 0])
    shape = hand - hand[:, :1]            # points relative to the hand's own wrist
    shape[~present] = np.nan
    if present.any():
        shape = _interp_nan(shape)
    else:
        shape = np.zeros_like(shape)
    out = hand.copy()
    out[~present] = pose_wrist[~present, None, :] + shape[~present]
    return out


def normalize(kp: np.ndarray, left_present: np.ndarray, right_present: np.ndarray,
              width: float, height: float) -> np.ndarray:
    """Return filled, centered, scaled points (T, 75, 2)."""
    xy = kp[..., :2].astype(np.float64) * np.array([width, height])
    pose = _interp_nan(xy[:, C.POSE_SLICE])
    lh = _fill_hand(xy[:, C.LHAND_SLICE], np.asarray(left_present, bool), pose[:, C.POSE_L_WRIST])
    rh = _fill_hand(xy[:, C.RHAND_SLICE], np.asarray(right_present, bool), pose[:, C.POSE_R_WRIST])
    pts = np.concatenate([pose, lh, rh], axis=1)

    ls, rs = pose[:, C.POSE_L_SHOULDER], pose[:, C.POSE_R_SHOULDER]
    center = (ls + rs) / 2
    scale = np.nanmedian(np.linalg.norm(ls - rs, axis=1))
    if not np.isfinite(scale) or scale <= 0:
        scale = 1.0
    return (pts - center[:, None, :]) / scale


def select(pts: np.ndarray) -> np.ndarray:
    """(T, 75, 2) -> (T, D) with the configured points."""
    idx = list(C.FEATURE_POSE_POINTS)
    if C.FEATURE_USE_HANDS:
        idx += list(range(C.LHAND_SLICE.start, C.RHAND_SLICE.stop))
    return pts[:, idx].reshape(len(pts), -1)


def resample(x: np.ndarray, fps: float, target_fps: float = C.TARGET_FPS) -> np.ndarray:
    T = len(x)
    n = max(2, int(round(T * target_fps / fps)))
    if n == T:
        return x
    src = np.linspace(0, T - 1, n)
    i0 = np.floor(src).astype(int)
    i1 = np.minimum(i0 + 1, T - 1)
    w = (src - i0)[:, None]
    return x[i0] * (1 - w) + x[i1] * w


def hand_shape(pts: np.ndarray) -> np.ndarray:
    """(T, 75, 2) -> (T, 84): both hands relative to their own wrist, scaled by hand size."""
    out = []
    for sl in (C.LHAND_SLICE, C.RHAND_SLICE):
        rel = pts[:, sl] - pts[:, sl][:, :1]
        size = np.nanmedian(np.linalg.norm(rel[:, 9], axis=1))  # wrist -> middle-finger knuckle
        if np.isfinite(size) and size > 1e-6:
            rel = rel / size
        out.append(rel.reshape(len(pts), -1))
    return np.hstack(out)


def sequence_features(d: dict, shape_weight: float = C.HAND_SHAPE_WEIGHT) -> np.ndarray:
    """Segment npz dict -> (T', D) float64 feature sequence.

    Body block: selected points in shoulder-normalized coordinates.
    Handshape block (if shape_weight > 0): hand_shape(...) * shape_weight.
    """
    pts = normalize(d["kp"], d["left_present"], d["right_present"],
                    float(d.get("width", 1)), float(d.get("height", 1)))
    if C.FEATURE_USE_Z:
        raise NotImplementedError("z features not implemented")
    x = select(pts)
    if shape_weight > 0:
        x = np.hstack([x, shape_weight * hand_shape(pts)])
    x = resample(x, float(d["fps"]))
    if np.isnan(x).any():
        raise ValueError("NaN left after normalization")
    return x


def load_segments(index_csv: str | Path = C.SEGMENTS_DIR / "index.csv") -> tuple[pd.DataFrame, list[dict]]:
    """Read index.csv and every segment npz (in table order)."""
    index_csv = Path(index_csv)
    df = pd.read_csv(index_csv)
    return df, [load_npz(index_csv.parent / f) for f in df.file]


def load_dataset(index_csv: str | Path = C.SEGMENTS_DIR / "index.csv",
                 shape_weight: float = C.HAND_SHAPE_WEIGHT) -> tuple[pd.DataFrame, list[np.ndarray]]:
    """Read index.csv and return (table, feature sequences in table order)."""
    df, data = load_segments(index_csv)
    seqs = [sequence_features(d, shape_weight) for d in data]
    df["length"] = [len(s) for s in seqs]
    return df, seqs
