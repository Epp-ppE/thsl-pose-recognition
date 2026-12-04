"""Compare MediaPipe Holistic model versions: lite (0), full (1), heavy (2).

Usage (after extracting each version into its own folder):
    python -m src.extract --input data/ --output keypoints/raw_lite/  --complexity 0
    python -m src.extract --input data/ --output keypoints/raw_heavy/ --complexity 2
    python -m src.compare_pose [--output results/pose_versions/] [--no-bench]

Measures, per version:
  detection     % of frames with pose / left hand / right hand, over whole videos and
                inside the repetitions only (hands at rest are less important)
  segmentation  repetitions found per recording by that version's own keypoints, vs the
                counts verified by eye on the full model (keypoints/segments/index.csv)
  recognition   DTW 1-NN accuracy (same setups and fair handshape-weight rule as
                src.evaluate). All versions use the SAME repetition frame ranges (the
                verified ones), so only the keypoints differ.
  speed         frames per second on this machine (short benchmark on one recording)
"""
from __future__ import annotations

import argparse
import itertools
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C
from .evaluate import pooled_accuracy, run_evaluation
from .segment import PER_FRAME_KEYS, segments_for_npz
from .utils import iter_frames, load_npz, parse_source

VERSIONS = {  # name -> (model_complexity, raw keypoint folder)
    "lite": (0, C.KEYPOINTS_DIR / "raw_lite"),
    "full": (1, C.RAW_DIR),
    "heavy": (2, C.KEYPOINTS_DIR / "raw_heavy"),
}


def raw_path(raw_dir: Path, source: str) -> Path:
    return raw_dir / Path(source).relative_to("data").with_suffix(".npz")


def slice_segments(index: pd.DataFrame, raw_dir: Path) -> list[dict]:
    """Cut the version's raw keypoints at the verified frame ranges in index.csv."""
    cache: dict[str, dict] = {}
    out = []
    for r in index.itertuples():
        if r.source not in cache:
            cache[r.source] = load_npz(raw_path(raw_dir, r.source))
        d = cache[r.source]
        seg = {k: d[k][r.start:r.end] for k in PER_FRAME_KEYS if k in d}
        seg.update(fps=d["fps"], width=d["width"], height=d["height"])
        out.append(seg)
    return out


def detection_stats(index: pd.DataFrame, raw_dir: Path) -> pd.DataFrame:
    rows = []
    for source, g in index.groupby("source"):
        d = load_npz(raw_path(raw_dir, source))
        info = parse_source(source)
        inside = np.zeros(len(d["kp"]), bool)
        for s, e in zip(g.start, g.end):
            inside[s:e] = True
        for where, m in (("whole video", np.ones_like(inside)), ("inside repetitions", inside)):
            rows.append(dict(person=info.signer, source=source, where=where, frames=int(m.sum()),
                             pose=d["pose_present"][m].mean(), left_hand=d["left_present"][m].mean(),
                             right_hand=d["right_present"][m].mean(),
                             sec_per_frame=(float(d["extract_seconds"]) / len(d["kp"])
                                            if "extract_seconds" in d else np.nan)))
    return pd.DataFrame(rows)


def segmentation_check(index: pd.DataFrame, raw_dir: Path) -> pd.DataFrame:
    rows = []
    expected = index[index.signer != C.DICT_SIGNER].groupby("source").size()
    for source, n_ok in expected.items():
        d = load_npz(raw_path(raw_dir, source))
        segs, _, _ = segments_for_npz(d, "recorded")
        rows.append(dict(source=source, expected=int(n_ok), found=len(segs)))
    return pd.DataFrame(rows)


def benchmark(video: Path, complexity: int, n_frames: int = 150, warmup: int = 10) -> float:
    """Frames per second for Holistic alone (decoding excluded)."""
    import cv2
    import mediapipe as mp

    frames = [cv2.cvtColor(f, cv2.COLOR_BGR2RGB)
              for f in itertools.islice(iter_frames(video), warmup + n_frames)]
    with mp.solutions.holistic.Holistic(model_complexity=complexity) as h:
        for f in frames[:warmup]:
            h.process(f)
        t = time.perf_counter()
        for f in frames[warmup:]:
            h.process(f)
    return n_frames / (time.perf_counter() - t)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--index", default=str(C.SEGMENTS_DIR / "index.csv"))
    ap.add_argument("--output", default=str(C.ROOT / "results" / "pose_versions"))
    ap.add_argument("--no-bench", action="store_true", help="skip the speed benchmark")
    ap.add_argument("--bench-video", default=str(C.RECORDED_DIR / "earth" / "yes.MOV"))
    args = ap.parse_args(argv)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)

    index = pd.read_csv(args.index)
    versions = {k: v for k, v in VERSIONS.items() if v[1].exists()}
    missing = set(VERSIONS) - set(versions)
    if missing:
        print(f"skipping versions without keypoints: {sorted(missing)}")

    det, seg, acc, per_dir, speed = [], [], [], [], []
    for name, (cx, raw_dir) in versions.items():
        print(f"--- {name} (model_complexity={cx}) from {raw_dir.name}/")
        det.append(detection_stats(index, raw_dir).assign(version=name))
        seg.append(segmentation_check(index, raw_dir).assign(version=name))
        summary, preds, _ = run_evaluation(index, slice_segments(index, raw_dir))
        acc.append(pooled_accuracy(preds).reset_index().assign(version=name))
        per_dir.append(summary.assign(version=name))
        if not args.no_bench:
            fps = benchmark(Path(args.bench_video), cx)
            speed.append(dict(version=name, model_complexity=cx, frames_per_second=round(fps, 1)))
            print(f"    speed: {fps:.1f} frames/s")

    det = pd.concat(det)
    seg = pd.concat(seg)
    acc = pd.concat(acc)
    per_dir = pd.concat(per_dir)
    order = [v for v in VERSIONS if v in versions]

    det_tab = (det[det.person != C.DICT_SIGNER].groupby(["version", "where"])
               [["pose", "left_hand", "right_hand"]].mean().round(3)
               .reindex(order, level="version"))
    seg_tab = (seg.assign(correct=seg.expected == seg.found)
               .groupby("version").agg(videos=("source", "size"), correct_count=("correct", "sum"),
                                       reps_found=("found", "sum"), reps_expected=("expected", "sum"))
               .reindex(order))
    acc_tab = acc.set_index(["version", "setup"])[["body", "body+handshape"]].round(3).reindex(order, level="version")

    det.to_csv(out / "detection.csv", index=False)
    seg.to_csv(out / "segmentation.csv", index=False)
    per_dir.to_csv(out / "recognition_per_direction.csv", index=False)
    acc_tab.to_csv(out / "recognition.csv")
    if speed:
        pd.DataFrame(speed).to_csv(out / "speed.csv", index=False)
    plot(acc_tab, det_tab, out / "pose_versions.png", order)

    print("\nhand/pose detection (recordings, mean over videos):\n" + det_tab.to_string())
    print("\nsegmentation with each version's own keypoints:\n" + seg_tab.to_string())
    print("\nrecognition accuracy (same repetitions for all versions):\n" + acc_tab.to_string())
    if speed:
        print("\nspeed:\n" + pd.DataFrame(speed).to_string(index=False))
    print(f"\nwrote {out}")
    return 0


def plot(acc_tab: pd.DataFrame, det_tab: pd.DataFrame, path: Path, order: list[str]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    setups = ["cross_person", "dict_only", "person+dict", "same_person"]
    x = np.arange(len(setups))
    wbar = 0.8 / len(order)
    for i, v in enumerate(order):
        vals = [acc_tab.loc[(v, s), "body+handshape"] for s in setups]
        axes[0].bar(x + i * wbar - 0.4 + wbar / 2, vals, wbar, label=v)
    axes[0].set_xticks(x, setups)
    axes[0].set_ylim(0.5, 1.0)
    axes[0].set_ylabel("accuracy (body+handshape)")
    axes[0].set_title("DTW 1-NN accuracy by pose model")
    axes[0].legend(loc="lower left")

    inside = det_tab.xs("inside repetitions", level="where")
    x2 = np.arange(3)
    for i, v in enumerate(order):
        axes[1].bar(x2 + i * wbar - 0.4 + wbar / 2, inside.loc[v, ["pose", "left_hand", "right_hand"]], wbar, label=v)
    axes[1].set_xticks(x2, ["pose", "left hand", "right hand"])
    axes[1].set_ylim(0, 1.05)
    axes[1].set_ylabel("fraction of frames detected")
    axes[1].set_title("Detection inside repetitions (recordings)")
    axes[1].legend(loc="lower left")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    raise SystemExit(main())
