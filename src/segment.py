"""Split keypoint sequences into individual sign repetitions.

Usage:
    python -m src.segment --input keypoints/raw/ --output keypoints/segments/

Rule (thresholds in src/config.py):
  1. A frame is *active* if a wrist is above (smaller y than) the same-side pose
     elbow. The hand model's wrist is used when the hand is detected, otherwise
     the pose model's wrist (POSE_WRIST_FALLBACK), so hand-detection dropouts
     mid-sign don't split a repetition.
  2. Median-filter the mask (MEDIAN_FRAMES_AT_30FPS, scaled by fps).
  3. Find active runs, merge runs separated by < MERGE_GAP_S, drop runs < MIN_SEGMENT_S.
  4. Pad each run by PAD_S on both sides (clamped to the clip).
  Dictionary clips keep only the longest segment; recordings keep all of them.

Output: keypoints/segments/<label>_<signer>_<rep:02d>.npz (raw keys + start_frame,
end_frame; end is exclusive) and keypoints/segments/index.csv.
"""
from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

import numpy as np
from scipy.ndimage import median_filter

from . import config as C
from .utils import load_npz, odd, parse_source

PER_FRAME_KEYS = ("kp", "left_present", "right_present", "pose_present", "pose_vis")


# ---------------------------------------------------------------- core logic (pure numpy)
def active_mask(kp: np.ndarray, left_present: np.ndarray, right_present: np.ndarray,
                margin: float = C.ACTIVE_MARGIN,
                pose_fallback: bool = C.POSE_WRIST_FALLBACK) -> np.ndarray:
    """Per-frame bool: a wrist is above the same-side elbow.

    The hand model's wrist is used when that hand is detected. When it isn't and
    ``pose_fallback`` is on, the pose model's wrist is used instead: the hand
    model often drops out mid-sign (fast motion, hand in front of the face) while
    the pose model keeps tracking, and treating a lost hand as "resting" would
    cut one repetition in two.
    """
    lp, rp = np.asarray(left_present, bool), np.asarray(right_present, bool)
    lw = kp[:, C.LHAND_WRIST, 1].copy()
    rw = kp[:, C.RHAND_WRIST, 1].copy()
    if pose_fallback:
        lw[~lp] = kp[~lp, C.POSE_L_WRIST, 1]
        rw[~rp] = kp[~rp, C.POSE_R_WRIST, 1]
    else:
        lw[~lp] = np.nan
        rw[~rp] = np.nan
    with np.errstate(invalid="ignore"):
        # comparisons with NaN are False, so missing points never count as active
        l_up = lw < kp[:, C.POSE_L_ELBOW, 1] - margin
        r_up = rw < kp[:, C.POSE_R_ELBOW, 1] - margin
    return l_up | r_up


def smooth_mask(mask: np.ndarray, fps: float) -> np.ndarray:
    k = odd(C.MEDIAN_FRAMES_AT_30FPS * fps / 30.0)
    if k <= 1:
        return mask.astype(bool)
    return median_filter(mask.astype(np.uint8), size=k, mode="nearest").astype(bool)


def runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """[start, end) index pairs of True runs."""
    m = np.concatenate([[False], np.asarray(mask, bool), [False]])
    d = np.diff(m.astype(np.int8))
    starts, ends = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
    return list(zip(starts.tolist(), ends.tolist()))


def merge_runs(rs: list[tuple[int, int]], max_gap: int) -> list[tuple[int, int]]:
    out: list[list[int]] = []
    for s, e in rs:
        if out and s - out[-1][1] < max_gap:
            out[-1][1] = e
        else:
            out.append([s, e])
    return [tuple(r) for r in out]


def find_segments(kp: np.ndarray, left_present: np.ndarray, right_present: np.ndarray, fps: float,
                  keep: str = "all") -> tuple[list[tuple[int, int]], np.ndarray, np.ndarray]:
    """Return (segments, raw_mask, smoothed_mask). Segments are padded [start, end).

    keep: "all" (recordings) or "longest" (dictionary clips).
    """
    T = len(kp)
    raw = active_mask(kp, left_present, right_present)
    sm = smooth_mask(raw, fps)
    rs = merge_runs(runs(sm), max_gap=int(round(C.MERGE_GAP_S * fps)))
    min_len = int(round(C.MIN_SEGMENT_S * fps))
    rs = [(s, e) for s, e in rs if e - s >= min_len]
    if keep == "all" and C.DROP_EDGE_TRUNCATED:
        # still signing on the first/last frame -> the recording cut the repetition off
        rs = [(s, e) for s, e in rs if s > 0 and e < T]
    if keep == "longest" and rs:
        rs = [max(rs, key=lambda r: r[1] - r[0])]
    pad = int(round(C.PAD_S * fps))
    segs = [(max(0, s - pad), min(T, e + pad)) for s, e in rs]
    return segs, raw, sm


def segments_for_npz(d: dict, kind: str) -> tuple[list[tuple[int, int]], np.ndarray, np.ndarray]:
    return find_segments(d["kp"], d["left_present"], d["right_present"], float(d["fps"]),
                         keep="longest" if kind == "dictionary" else "all")


# ---------------------------------------------------------------- CLI
def main(argv: list[str] | None = None) -> int:
    import pandas as pd

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", default=str(C.RAW_DIR), help="folder of raw .npz files (recursive)")
    ap.add_argument("--output", default=str(C.SEGMENTS_DIR), help="output folder for segment .npz + index.csv")
    args = ap.parse_args(argv)

    in_root, out_root = Path(args.input), Path(args.output)
    files = sorted(p for p in in_root.rglob("*.npz") if not p.name.endswith(".tmp.npz"))
    if not files:
        print(f"no .npz files under {in_root}", file=sys.stderr)
        return 1

    out_root.mkdir(parents=True, exist_ok=True)
    for old in out_root.glob("*.npz"):  # output folder is fully regenerated
        old.unlink()

    rows = []
    rep_counter: dict[tuple[str, str], int] = {}  # recordings: number reps across variant files
    for f in files:
        d = load_npz(f)
        src_path = d.get("source") or f.relative_to(in_root).as_posix()
        try:
            info = parse_source(src_path)
        except ValueError:
            info = parse_source(f.relative_to(in_root))  # fall back to mirrored path
        fps = float(d["fps"])
        segs, _, _ = segments_for_npz(d, info.kind)

        if info.kind == "dictionary" and not segs:
            warnings.warn(f"{f.name}: no active segment found; keeping the whole clip")
            segs = [(0, len(d["kp"]))]
        if info.kind == "recorded":
            lo, hi = C.EXPECTED_REPS
            if not lo <= len(segs) <= hi:
                warnings.warn(f"{src_path}: found {len(segs)} segments (expected {lo}-{hi}); "
                              f"check the preview and tune thresholds in src/config.py")

        for s, e in segs:
            if info.kind == "dictionary":
                rep = info.variant
            else:  # hello_1 gives reps 1..n, hello_2 continues from n+1
                key = (info.label, info.signer)
                rep = rep_counter[key] = rep_counter.get(key, 0) + 1
            name = f"{info.label}_{info.signer}_{rep:02d}.npz"
            out = {k: d[k][s:e] for k in PER_FRAME_KEYS if k in d}
            out.update(
                fps=np.float32(fps), source=np.str_(src_path),
                start_frame=np.int32(s), end_frame=np.int32(e),
            )
            for k in ("width", "height"):
                if k in d:
                    out[k] = np.int32(d[k])
            np.savez_compressed(out_root / name, **out)
            rows.append(dict(file=name, label=info.label, signer=info.signer, rep=rep, variant=info.variant,
                             source=src_path, start=s, end=e, n_frames=e - s, duration_s=round((e - s) / fps, 3)))
        print(f"{src_path}: {len(segs)} segment(s)")

    df = pd.DataFrame(rows, columns=["file", "label", "signer", "rep", "variant", "source", "start", "end",
                                     "n_frames", "duration_s"])
    df = df.sort_values(["label", "signer", "rep"]).reset_index(drop=True)
    df.to_csv(out_root / "index.csv", index=False)
    print(f"\n{len(df)} segments -> {out_root / 'index.csv'}")
    if len(df):
        print(df.groupby(["label", "signer"]).size().unstack(fill_value=0).to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
