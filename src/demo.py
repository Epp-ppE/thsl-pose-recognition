"""Render a result video: the method recognizing signs from a person it has never seen.

Usage:
    python -m src.demo                       # P2's signs, recognized from Earth's templates
    python -m src.demo --person earth        # the other way round
    python -m src.demo --per-word 3 --seed 1

For each word, ``--per-word`` repetitions of the test person are picked at random
(fixed seed, not hand-picked). Each one is classified exactly as in the cross-person
evaluation: DTW 1-nearest-neighbour against the OTHER person's repetitions, with the
handshape weight chosen by leave-one-out on the template person only.

Left: the original video with the MediaPipe skeleton (red border while signing).
Right: after each sign ends, the predicted word (Thai + English), whether it matches
the true word, and the DTW distance to the closest example of each word.
Output: previews/demo_<person>.mp4 (gitignored). Re-encoded to H.264 if ffmpeg is on PATH.
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from . import config as C
from .dtw import distance_matrix, dtw_distance
from .evaluate import loo_accuracy
from .features import load_segments, sequence_features
from .preview import draw_skeleton, get_font
from .utils import iter_frames, load_npz

PANEL_W = 460
VIDEO_H = 960
# Real video shown: up to PRE_S before each sign and AFTER_S after it, but never into the
# previous/next repetition. The result is then held on a frozen, dimmed last frame for
# HOLD_S, so the person never starts the next repetition while a result is on screen.
PRE_S, AFTER_S, HOLD_S = 0.4, 0.3, 2.5
CARD_S = 3.0                       # title and summary cards

GREEN, RED, GREY, WHITE, ACCENT = (60, 200, 90), (230, 70, 60), (150, 150, 150), (240, 240, 240), (80, 170, 255)
BG = (28, 30, 34)


def pick_weight(template_data: list[dict], template_labels: np.ndarray) -> float:
    idx = np.arange(len(template_data))
    best_w, best = None, -1.0
    for w in C.HAND_SHAPE_WEIGHT_GRID:
        if w <= 0:
            continue
        D = distance_matrix([sequence_features(d, w) for d in template_data])
        acc = loo_accuracy(D, idx, template_labels)
        if acc > best:
            best_w, best = w, acc
    return best_w


def text(draw: ImageDraw.ImageDraw, xy, s: str, size: int, fill=WHITE, anchor="la") -> None:
    draw.text(xy, s, font=get_font(size), fill=fill, anchor=anchor)


def panel_image(h: int, state: dict) -> np.ndarray:
    """Right-hand info panel as an RGB array."""
    img = Image.new("RGB", (PANEL_W, h), BG)
    d = ImageDraw.Draw(img)
    x = 28
    text(d, (x, 26), "ThSL sign recognition", 30)
    text(d, (x, 66), "MediaPipe Holistic + DTW nearest neighbour", 17, GREY)
    text(d, (x, 100), f"Test person: {state['person']}  (never seen)", 18)
    text(d, (x, 126), f"Templates: {state['templates']}", 18)
    d.line((x, 162, PANEL_W - x, 162), fill=(70, 70, 76), width=2)

    text(d, (x, 180), f"Sign {state['i']} / {state['n']}", 22, GREY)
    if state["phase"] == "signing":
        text(d, (x, 230), "Watching...", 40, ACCENT)
    elif state["phase"] == "result":
        pred, true = state["pred"], state["true"]
        ok = pred == true
        text(d, (x, 222), "Prediction", 20, GREY)
        text(d, (x, 248), C.LABEL_TH[pred], 54, GREEN if ok else RED)
        text(d, (x, 318), pred.replace("_", " "), 28, GREEN if ok else RED)
        text(d, (x, 368), f"True word: {C.LABEL_TH[true]}  ({true.replace('_', ' ')})", 19)
        text(d, (x, 396), "correct" if ok else "wrong", 24, GREEN if ok else RED)

        # distance to the closest example of each word (smaller = more similar)
        text(d, (x, 450), "DTW distance to closest example", 18, GREY)
        dist = state["dist"]
        order = sorted(dist, key=dist.get)
        dmin, dmax = dist[order[0]], max(dist.values())
        for k, lab in enumerate(order):
            y = 482 + k * 40
            frac = 1.0 if dmax == dmin else 1 - 0.75 * (dist[lab] - dmin) / (dmax - dmin)
            col = (GREEN if ok else RED) if k == 0 else (90, 96, 110)
            d.rectangle((x + 150, y + 6, x + 150 + int(200 * frac), y + 28), fill=col)
            text(d, (x, y + 4), f"{C.LABEL_TH[lab]}", 20)
            text(d, (x + 150 + int(200 * frac) + 8, y + 6), f"{dist[lab]:.3f}", 16, GREY)

    text(d, (x, h - 70), f"Correct so far: {state['correct']} / {state['done']}", 22)
    text(d, (x, h - 38), "Thai Sign Language dictionary: th-sl.com", 14, GREY)
    return np.asarray(img)


def card(w: int, h: int, lines: list[tuple[str, int, tuple]]) -> np.ndarray:
    img = Image.new("RGB", (w, h), BG)
    d = ImageDraw.Draw(img)
    y = h // 2 - sum(s + 18 for _, s, _ in lines) // 2
    for s, size, col in lines:
        text(d, (w // 2, y), s, size, col, anchor="ma")
        y += size + 18
    return cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--person", default="p2", help="test person (folder name under data/recorded)")
    ap.add_argument("--per-word", type=int, default=2, help="repetitions shown per word")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)

    df, data = load_segments()
    people = sorted(p for p in df.signer.unique() if p != C.DICT_SIGNER)
    if args.person not in people:
        raise SystemExit(f"unknown person {args.person!r}; have {people}")
    others = [p for p in people if p != args.person]
    t_idx = np.flatnonzero(df.signer.isin(others).values)
    t_labels = df.label.values[t_idx]
    t_data = [data[i] for i in t_idx]

    w = pick_weight(t_data, t_labels)
    t_feats = [sequence_features(d, w) for d in t_data]
    print(f"templates: {len(t_idx)} reps of {others}; handshape weight {w} (chosen on templates only)")

    # pick repetitions: per word, random sample (fixed seed); hello spread over both versions
    rng = np.random.default_rng(args.seed)
    chosen = []
    for lab in C.LABELS:
        g = df[(df.signer == args.person) & (df.label == lab)]
        if len(g) == 0:
            continue
        picks = []
        variants = sorted(g.variant.unique())
        for k in range(min(args.per_word, len(g))):
            pool = g[(g.variant == variants[k % len(variants)]) & ~g.index.isin(picks)]
            if len(pool) == 0:
                pool = g[~g.index.isin(picks)]
            picks.append(int(rng.choice(pool.index)))
        chosen += sorted(picks, key=lambda i: (df.source[i], df.start[i]))

    # classify
    results = []
    for i in chosen:
        q = sequence_features(data[i], w)
        dists = np.array([dtw_distance(q, t) for t in t_feats])
        per_word = {lab: float(dists[t_labels == lab].min()) for lab in C.LABELS if (t_labels == lab).any()}
        pred = min(per_word, key=per_word.get)
        results.append(dict(idx=i, true=df.label[i], pred=pred, dist=per_word))
        print(f"  {df.file[i]:22s} true={df.label[i]:9s} pred={pred:9s} {'ok' if pred == df.label[i] else 'WRONG'}")
    n_ok = sum(r["pred"] == r["true"] for r in results)
    print(f"{n_ok}/{len(results)} correct")

    out = Path(args.out) if args.out else C.PREVIEWS_DIR / f"demo_{args.person}.mp4"
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.stem + ".tmp.mp4")
    fps = 30.0
    writer = None
    state = dict(person=args.person, templates=f"{', '.join(others)} ({len(t_idx)} repetitions)",
                 n=len(results), correct=0, done=0, i=0, phase="", pred=None, true=None, dist={})

    def write(frame_bgr: np.ndarray, panel_state: dict) -> None:
        nonlocal writer
        panel = cv2.cvtColor(panel_image(frame_bgr.shape[0], panel_state), cv2.COLOR_RGB2BGR)
        canvas = np.hstack([frame_bgr, panel])
        if writer is None:
            writer = cv2.VideoWriter(str(tmp), cv2.VideoWriter_fourcc(*"mp4v"), fps,
                                     (canvas.shape[1], canvas.shape[0]))
        writer.write(canvas)

    video_w = None
    for n, r in enumerate(results, 1):
        i = r["idx"]
        source = df.source[i]
        raw = load_npz(C.RAW_DIR / Path(source).relative_to("data").with_suffix(".npz"))
        src_fps = float(raw["fps"])
        s, e = int(df.start[i]), int(df.end[i])
        # neighbouring repetitions in the same video bound the context we may show
        same = df[df.source == source]
        prev_end = max([int(x) for x in same.end if x <= s], default=0)
        next_start = min([int(x) for x in same.start if x >= e], default=len(raw["kp"]))
        a = max(prev_end, s - int(PRE_S * src_fps))
        b = min(next_start, e + int(AFTER_S * src_fps))
        rot = int(raw["rotation"]) if "rotation" in raw else None
        state.update(i=n)
        last = None
        for t, frame in enumerate(iter_frames(C.ROOT / source, rot)):
            if t < a:
                continue
            if t >= b:
                break
            hh, ww = frame.shape[:2]
            scale = VIDEO_H / hh
            frame = cv2.resize(frame, (int(ww * scale) // 2 * 2, VIDEO_H), interpolation=cv2.INTER_AREA)
            video_w = frame.shape[1]
            draw_skeleton(frame, raw["kp"][t])
            last = frame.copy()
            if s <= t < e:
                cv2.rectangle(frame, (0, 0), (frame.shape[1] - 1, VIDEO_H - 1), (60, 60, 230), 8)
                write(frame, {**state, "phase": "signing"})
            else:
                write(frame, {**state, "phase": "waiting"})
        # hold the result on the frozen (dimmed) last frame
        state.update(done=state["done"] + 1, correct=state["correct"] + (r["pred"] == r["true"]),
                     phase="result", pred=r["pred"], true=r["true"], dist=r["dist"])
        frozen = (last * 0.55).astype(np.uint8)
        for _ in range(int(HOLD_S * fps)):
            write(frozen, state)
        state["phase"] = ""

    # title + summary cards (prepend title by writing a second file and concatenating frames)
    writer.release()
    W = video_w + PANEL_W
    title = card(W, VIDEO_H, [
        ("Thai Sign Language word recognition", 40, WHITE),
        ("MediaPipe Holistic keypoints + DTW nearest neighbour", 24, GREY),
        (f"Test person: {args.person}   |   examples from: {', '.join(others)} only", 24, WHITE),
        (f"{len(results)} signs, picked at random ({args.per_word} per word, seed {args.seed})", 22, GREY),
    ])
    summary = card(W, VIDEO_H, [
        (f"{n_ok} / {len(results)} signs recognized correctly", 44, GREEN if n_ok == len(results) else WHITE),
        ("Full cross-person evaluation (141 repetitions): 94.3% accuracy", 24, GREY),
        ("see results/dtw/ in the repository", 20, GREY),
    ])
    final = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, VIDEO_H))
    for _ in range(int(CARD_S * fps)):
        final.write(title)
    cap = cv2.VideoCapture(str(tmp))
    while True:
        ok, f = cap.read()
        if not ok:
            break
        final.write(f)
    cap.release()
    for _ in range(int(CARD_S * fps)):
        final.write(summary)
    final.release()
    tmp.unlink()

    if shutil.which("ffmpeg"):
        h264 = out.with_name(out.stem + ".h264.mp4")
        r = subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", str(out), "-c:v", "libx264",
                            "-pix_fmt", "yuv420p", "-crf", "23", "-movflags", "+faststart", str(h264)])
        if r.returncode == 0:
            h264.replace(out)
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
