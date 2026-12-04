"""Render a QA overlay video: skeleton + active/idle timeline + numbered segments.

Usage:
    python -m src.preview --video data/recorded/earth/yes.mp4
    python -m src.preview --video data/dictionary/hello_1.mp4 --out previews/hello_1.mp4

Uses keypoints/raw/<same path>.npz if it exists, otherwise extracts keypoints first
(and saves them). Text is drawn with PIL so Thai labels render.
"""
from __future__ import annotations

import argparse
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from tqdm import tqdm

from . import config as C
from .segment import segments_for_npz
from .utils import iter_frames, load_npz, parse_source, rel_to_root

# BGR colours
COL_POSE = (255, 200, 0)
COL_LHAND = (0, 200, 255)   # signer's left hand
COL_RHAND = (80, 255, 80)   # signer's right hand
COL_ACTIVE = (60, 60, 230)
COL_IDLE = (90, 90, 90)
COL_SEG = (0, 220, 255)


@lru_cache(maxsize=8)
def get_font(size: int) -> ImageFont.ImageFont:
    for f in C.FONT_CANDIDATES:
        try:
            return ImageFont.truetype(f, size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)


def draw_text(img: np.ndarray, items: list[tuple[tuple[int, int], str, tuple[int, int, int], int]]) -> np.ndarray:
    """items: ((x, y), text, BGR colour, font size). Draws with a dark outline."""
    pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    dr = ImageDraw.Draw(pil)
    for (x, y), text, bgr, size in items:
        dr.text((x, y), text, font=get_font(size), fill=bgr[::-1], stroke_width=max(1, size // 12),
                stroke_fill=(0, 0, 0))
    return cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR)


def draw_skeleton(img: np.ndarray, kp: np.ndarray) -> None:
    h, w = img.shape[:2]
    t = max(1, round(h / 400))

    def pts(block: np.ndarray):
        return [None if np.isnan(p[0]) else (int(p[0] * w), int(p[1] * h)) for p in block]

    blocks = [
        (pts(kp[C.POSE_SLICE]), C.POSE_UPPER_EDGES, COL_POSE, set(range(0, 25))),
        (pts(kp[C.LHAND_SLICE]), C.HAND_EDGES, COL_LHAND, set(range(21))),
        (pts(kp[C.RHAND_SLICE]), C.HAND_EDGES, COL_RHAND, set(range(21))),
    ]
    for P, edges, col, keep in blocks:
        for a, b in edges:
            if P[a] is not None and P[b] is not None:
                cv2.line(img, P[a], P[b], col, t, cv2.LINE_AA)
        for i, p in enumerate(P):
            if p is not None and i in keep:
                cv2.circle(img, p, t + 1, col, -1, cv2.LINE_AA)


def build_timeline(T: int, width: int, raw: np.ndarray, sm: np.ndarray,
                   segs: list[tuple[int, int]], height: int) -> tuple[np.ndarray, list]:
    """Static timeline strip: raw mask (thin top row), smoothed mask, segment boxes."""
    bar = np.full((height, width, 3), 25, np.uint8)
    xs = (np.arange(width) * T / width).astype(int).clip(0, T - 1)
    r1 = height // 5
    bar[:r1][:, raw[xs]] = COL_ACTIVE
    bar[:r1][:, ~raw[xs]] = COL_IDLE
    bar[r1 + 2: r1 * 3][:, sm[xs]] = COL_ACTIVE
    bar[r1 + 2: r1 * 3][:, ~sm[xs]] = COL_IDLE
    labels = []
    for i, (s, e) in enumerate(segs):
        x0, x1 = int(s * width / T), max(int(s * width / T) + 1, int(e * width / T) - 1)
        cv2.rectangle(bar, (x0, r1 * 3 + 2), (x1, height - 2), COL_SEG, 2)
        labels.append(((x0 + 3, r1 * 3 + 2), str(i + 1)))
    return bar, labels


def render(video: Path, out: Path, data: dict, kind: str, label: str, signer: str,
           max_height: int = C.PREVIEW_MAX_HEIGHT, rotate: int | None = None) -> None:
    kp = data["kp"]
    T, fps = len(kp), float(data["fps"])
    segs, raw, sm = segments_for_npz(data, kind)
    seg_of = np.full(T, -1, int)
    for i, (s, e) in enumerate(segs):
        seg_of[s:e] = i

    writer = None
    bar = bar_labels = None
    title = f"{label}  {C.LABEL_TH.get(label, '')}  [{signer}]"
    for t, frame in enumerate(tqdm(iter_frames(video, rotate), total=T, desc="render", unit="f")):
        if t >= T:
            break
        h, w = frame.shape[:2]
        scale = min(1.0, max_height / h)
        if scale < 1.0:
            frame = cv2.resize(frame, (int(w * scale) // 2 * 2, int(h * scale) // 2 * 2),
                               interpolation=cv2.INTER_AREA)
        h, w = frame.shape[:2]
        bar_h = max(40, h // 14)
        if writer is None:
            out.parent.mkdir(parents=True, exist_ok=True)
            writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h + bar_h))
            bar, bar_labels = build_timeline(T, w, raw, sm, segs, bar_h)

        draw_skeleton(frame, kp[t])
        active = bool(sm[t])
        cv2.rectangle(frame, (0, 0), (w - 1, h - 1), COL_ACTIVE if active else COL_IDLE, max(4, h // 120))

        b = bar.copy()
        x = int(t * w / T)
        cv2.line(b, (x, 0), (x, bar_h - 1), (255, 255, 255), 2)
        canvas = np.vstack([frame, b])

        fs = max(14, h // 32)
        seg_txt = f"segment {seg_of[t] + 1}/{len(segs)}" if seg_of[t] >= 0 else f"idle   ({len(segs)} segments)"
        items = [
            ((10, 8), title, (255, 255, 255), fs),
            ((10, 8 + int(fs * 1.3)), f"{t / fps:6.2f}s  f{t}  {'ACTIVE' if active else 'idle'}",
             COL_ACTIVE if active else (200, 200, 200), int(fs * 0.8)),
            ((10, 8 + int(fs * 2.4)), seg_txt, COL_SEG if seg_of[t] >= 0 else (200, 200, 200), int(fs * 0.8)),
        ]
        if seg_of[t] >= 0:
            items.append(((w // 2 - fs, h // 2 - fs * 2), str(seg_of[t] + 1), COL_SEG, fs * 3))
        items += [((lx, h + ly), txt, (255, 255, 255), max(10, bar_h // 3)) for (lx, ly), txt in bar_labels]
        writer.write(draw_text(canvas, items))

    if writer is not None:
        writer.release()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video", required=True, help="video under data/dictionary or data/recorded/<signer>")
    ap.add_argument("--npz", default=None, help="raw keypoint file (default: mirrored path in keypoints/raw)")
    ap.add_argument("--out", default=None, help="output mp4 (default: previews/<signer>_<stem>.mp4)")
    ap.add_argument("--rotate", type=int, choices=[0, 90, 180, 270], default=None)
    ap.add_argument("--max-height", type=int, default=C.PREVIEW_MAX_HEIGHT)
    args = ap.parse_args(argv)

    video = Path(args.video)
    info = parse_source(video)
    if args.npz:
        npz = Path(args.npz)
    else:
        try:
            rel = video.resolve().relative_to(C.DATA_DIR)
        except ValueError:
            rel = Path(info.kind) / video.name
        npz = C.RAW_DIR / rel.with_suffix(".npz")

    if npz.exists():
        data = load_npz(npz)
    else:
        from .extract import extract_video, save_npz
        print(f"{rel_to_root(npz)} not found; extracting keypoints first")
        data = extract_video(video, rotate=args.rotate)
        save_npz(npz, data)
        data = load_npz(npz)

    rot = args.rotate if args.rotate is not None else (int(data["rotation"]) if "rotation" in data else None)
    out = Path(args.out) if args.out else C.PREVIEWS_DIR / f"{info.signer}_{video.stem}.mp4"
    render(video, out, data, info.kind, info.label, info.signer, args.max_height, rot)
    print(f"wrote {rel_to_root(out)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
