"""Cut the original videos into one short clip per repetition (for viewing only).

Usage:
    python -m src.clips [--index keypoints/segments/index.csv] [--output clips/]

Reads the start/end frames from index.csv (written by src.segment) and writes
clips/<person>/<label>_<rep:02d>.mp4, e.g. clips/earth/yes_01.mp4 and
clips/dict/hello_02.mp4. Frames are rotated upright exactly as in extraction,
so frame numbers line up with the keypoints. Clips are gitignored.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import pandas as pd
from tqdm import tqdm

from . import config as C
from .utils import iter_frames, load_npz, rel_to_root


def raw_npz_for(source: str) -> Path:
    rel = Path(source).relative_to("data") if source.startswith("data/") else Path(source)
    return C.RAW_DIR / rel.with_suffix(".npz")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--index", default=str(C.SEGMENTS_DIR / "index.csv"))
    ap.add_argument("--output", default=str(C.ROOT / "clips"))
    ap.add_argument("--max-height", type=int, default=C.PREVIEW_MAX_HEIGHT,
                    help="downscale taller videos to this height (0 = keep original size)")
    args = ap.parse_args(argv)

    df = pd.read_csv(args.index)
    out_root = Path(args.output)
    n_written = 0
    for source, g in tqdm(df.groupby("source", sort=True), desc="videos", unit="vid"):
        video = C.ROOT / source
        if not video.exists():
            tqdm.write(f"missing video, skipped: {source}")
            continue
        npz = raw_npz_for(source)
        rot = None
        fps = None
        if npz.exists():  # use the same rotation/fps as extraction
            d = load_npz(npz)
            rot = int(d["rotation"]) if "rotation" in d else None
            fps = float(d["fps"])
        g = g.sort_values("start")
        segs = list(zip(g.start, g.end, g.label, g.signer, g.rep))
        writers: dict[int, cv2.VideoWriter] = {}
        last_end = max(e for _, e, *_ in segs)
        for t, frame in enumerate(iter_frames(video, rot)):
            if t >= last_end:
                break
            h, w = frame.shape[:2]
            if args.max_height and h > args.max_height:
                s = args.max_height / h
                frame = cv2.resize(frame, (int(w * s) // 2 * 2, int(h * s) // 2 * 2), interpolation=cv2.INTER_AREA)
            for i, (s0, e0, label, signer, rep) in enumerate(segs):
                if t == s0:
                    path = out_root / signer / f"{label}_{rep:02d}.mp4"
                    path.parent.mkdir(parents=True, exist_ok=True)
                    fh, fw = frame.shape[:2]
                    writers[i] = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps or 30.0, (fw, fh))
                if i in writers and s0 <= t < e0:
                    writers[i].write(frame)
                if i in writers and t == e0 - 1:
                    writers.pop(i).release()
                    n_written += 1
        for wr in writers.values():
            wr.release()
            n_written += 1
    print(f"wrote {n_written} clips to {rel_to_root(out_root)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
