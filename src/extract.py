"""Extract MediaPipe Holistic keypoints from videos.

Usage:
    python -m src.extract --input data/ --output keypoints/raw/ [--force] [--complexity 0|1|2]

One .npz per video, mirroring the input folder layout, e.g.
    data/recorded/earth/yes.mp4 -> keypoints/raw/recorded/earth/yes.npz
Keys:
    kp            (T, 75, 3) float32  33 pose + 21 left hand + 21 right hand, normalized
                                     image coords (x/W, y/H, z). Missing -> NaN.
    left_present  (T,) bool
    right_present (T,) bool
    pose_present  (T,) bool
    pose_vis      (T, 33) float32    pose landmark visibility (NaN if no pose)
    fps           float
    width, height int                upright frame size (needed for aspect-correct normalization)
    source        str                video path relative to the repo root
    model_complexity, extract_seconds   which pose model ran, and how long it took
"""
from __future__ import annotations

import argparse
import sys
import time
import warnings
from pathlib import Path

import numpy as np
from tqdm import tqdm

from . import config as C
from .utils import find_videos, iter_frames, open_video, raw_npz_path, rel_to_root


def _landmarks_to_array(lms, n: int) -> np.ndarray:
    out = np.full((n, 3), np.nan, dtype=np.float32)
    if lms is not None:
        for i, lm in enumerate(lms.landmark[:n]):
            out[i] = (lm.x, lm.y, lm.z)
    return out


def extract_video(path: str | Path, rotate: int | None = None, show_progress: bool = True,
                  complexity: int = C.HOLISTIC_MODEL_COMPLEXITY) -> dict:
    """Run Holistic on every frame of ``path`` and return the arrays (not saved)."""
    import cv2
    import mediapipe as mp

    path = Path(path)
    cap, info = open_video(path, rotate)
    cap.release()

    kps, lp, rp, pp, vis = [], [], [], [], []
    width = height = 0
    t_start = time.perf_counter()
    with mp.solutions.holistic.Holistic(
        static_image_mode=False,
        model_complexity=complexity,
        smooth_landmarks=True,
        enable_segmentation=False,
        refine_face_landmarks=False,
        min_detection_confidence=C.HOLISTIC_MIN_DET_CONF,
        min_tracking_confidence=C.HOLISTIC_MIN_TRACK_CONF,
    ) as holistic:
        frames = iter_frames(path, rotate)
        bar = tqdm(frames, total=info.n_frames or None, desc=path.name, unit="f",
                   leave=False, disable=not show_progress)
        for frame in bar:
            height, width = frame.shape[:2]
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            rgb.flags.writeable = False
            res = holistic.process(rgb)

            pose = _landmarks_to_array(res.pose_landmarks, C.N_POSE)
            lh = _landmarks_to_array(res.left_hand_landmarks, C.N_HAND)
            rh = _landmarks_to_array(res.right_hand_landmarks, C.N_HAND)
            kps.append(np.concatenate([pose, lh, rh], axis=0))
            lp.append(res.left_hand_landmarks is not None)
            rp.append(res.right_hand_landmarks is not None)
            pp.append(res.pose_landmarks is not None)
            v = np.full(C.N_POSE, np.nan, dtype=np.float32)
            if res.pose_landmarks is not None:
                v[:] = [lm.visibility for lm in res.pose_landmarks.landmark[: C.N_POSE]]
            vis.append(v)

    if not kps:
        raise RuntimeError(f"no frames decoded from {path}")
    return {
        "kp": np.stack(kps).astype(np.float32),
        "left_present": np.asarray(lp, dtype=bool),
        "right_present": np.asarray(rp, dtype=bool),
        "pose_present": np.asarray(pp, dtype=bool),
        "pose_vis": np.stack(vis).astype(np.float32),
        "fps": np.float32(info.fps),
        "width": np.int32(width),
        "height": np.int32(height),
        "source": np.str_(rel_to_root(path)),
        "rotation": np.int32(info.rotation),
        "model_complexity": np.int32(complexity),
        "extract_seconds": np.float32(time.perf_counter() - t_start),
    }


def save_npz(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez_compressed(tmp, **data)
    tmp.replace(path)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", default=str(C.DATA_DIR), help="video file or folder (searched recursively)")
    ap.add_argument("--output", default=str(C.RAW_DIR), help="output folder for .npz files")
    ap.add_argument("--force", action="store_true", help="re-process videos that already have an .npz")
    ap.add_argument("--complexity", type=int, choices=[0, 1, 2], default=C.HOLISTIC_MODEL_COMPLEXITY,
                    help="MediaPipe pose model: 0 = lite, 1 = full (default), 2 = heavy")
    ap.add_argument("--rotate", type=int, choices=[0, 90, 180, 270], default=None,
                    help="force a clockwise rotation instead of using the video's metadata")
    args = ap.parse_args(argv)

    in_root, out_root = Path(args.input), Path(args.output)
    videos = find_videos(in_root)
    if not videos:
        print(f"no videos found under {in_root}", file=sys.stderr)
        return 1

    todo = []
    for v in videos:
        out = raw_npz_path(v, in_root if in_root.is_dir() else v.parent, out_root)
        if out.exists() and not args.force:
            continue
        todo.append((v, out))
    print(f"{len(videos)} videos found, {len(videos) - len(todo)} already done, {len(todo)} to process")

    failures = 0
    for v, out in tqdm(todo, desc="videos", unit="vid"):
        try:
            data = extract_video(v, rotate=args.rotate, complexity=args.complexity)
        except Exception as e:  # keep going on a bad file
            failures += 1
            tqdm.write(f"FAILED {v}: {e}")
            continue
        save_npz(out, data)
        T = len(data["kp"])
        tqdm.write(
            f"{rel_to_root(v)} -> {rel_to_root(out)}  T={T} fps={float(data['fps']):.2f} "
            f"{int(data['width'])}x{int(data['height'])} rot={int(data['rotation'])} "
            f"pose={data['pose_present'].mean():.0%} L={data['left_present'].mean():.0%} "
            f"R={data['right_present'].mean():.0%}"
        )
        if data["width"] > data["height"] and "recorded" in Path(v).parts:
            warnings.warn(f"{v.name}: decoded frames are landscape; if the phone video is portrait, "
                          f"re-run with --force --rotate 90 (or 270)")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
