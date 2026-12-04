"""Shared helpers: video I/O with rotation handling, source-path parsing, npz I/O."""
from __future__ import annotations

import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np

from . import config as C

_ROTATE_CODES = {
    90: cv2.ROTATE_90_CLOCKWISE,
    180: cv2.ROTATE_180,
    270: cv2.ROTATE_90_COUNTERCLOCKWISE,
}


# ---------------------------------------------------------------- video
@dataclass
class VideoInfo:
    path: Path
    fps: float
    n_frames: int          # as reported by the container (may be approximate)
    rotation: int          # degrees we rotate each frame by ourselves (0/90/180/270)
    auto_rotated: bool     # True if OpenCV already applied the rotation metadata


def open_video(path: str | Path, rotate: int | None = None) -> tuple[cv2.VideoCapture, VideoInfo]:
    """Open a video so that frames come out upright.

    Phone videos are usually stored landscape with a rotation tag. Recent OpenCV
    (FFmpeg backend) can apply that tag itself (CAP_PROP_ORIENTATION_AUTO). We
    turn auto-rotation off and rotate manually from CAP_PROP_ORIENTATION_META so
    the behaviour is the same across OpenCV builds. If auto-rotation can't be
    disabled we trust OpenCV to have applied it. ``rotate`` overrides everything.
    """
    path = Path(path)
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise IOError(f"cannot open video: {path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
    if not np.isfinite(fps) or fps <= 1e-3 or fps > 1000:
        warnings.warn(f"{path.name}: container reports fps={fps}; using {C.DEFAULT_FPS}")
        fps = C.DEFAULT_FPS
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

    meta = 0
    if hasattr(cv2, "CAP_PROP_ORIENTATION_META"):
        meta = int(round(cap.get(cv2.CAP_PROP_ORIENTATION_META) or 0)) % 360

    auto_rotated = False
    if rotate is not None:
        if hasattr(cv2, "CAP_PROP_ORIENTATION_AUTO"):
            cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 0)
        rotation = int(rotate) % 360
    elif meta and hasattr(cv2, "CAP_PROP_ORIENTATION_AUTO"):
        cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 0)
        if cap.get(cv2.CAP_PROP_ORIENTATION_AUTO) == 0:
            rotation = meta
        else:  # backend refuses: it rotates for us
            rotation, auto_rotated = 0, True
    else:
        rotation = meta

    if rotation not in (0, 90, 180, 270):
        warnings.warn(f"{path.name}: unexpected rotation {rotation}; ignoring")
        rotation = 0
    return cap, VideoInfo(path, float(fps), n_frames, rotation, auto_rotated)


def iter_frames(path: str | Path, rotate: int | None = None) -> Iterator[np.ndarray]:
    """Yield upright BGR frames."""
    cap, info = open_video(path, rotate)
    code = _ROTATE_CODES.get(info.rotation)
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            yield cv2.rotate(frame, code) if code is not None else frame
    finally:
        cap.release()


def find_videos(root: str | Path) -> list[Path]:
    root = Path(root)
    if root.is_file():
        return [root]
    return sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in C.VIDEO_EXTS)


# ---------------------------------------------------------------- source parsing
@dataclass
class SourceInfo:
    kind: str     # "dictionary" | "recorded"
    signer: str   # "dict" for dictionary clips
    label: str
    variant: int  # dictionary variant number (hello_1 -> 1, hello_2 -> 2); 1 otherwise


def parse_source(path: str | Path) -> SourceInfo:
    """Infer kind/signer/label from a path like
    ``data/dictionary/hello_2.mp4`` or ``data/recorded/earth/thank.mp4``
    (also works for the mirrored ``keypoints/raw/...npz`` paths)."""
    p = Path(str(path).replace("\\", "/"))
    parts = [s.lower() for s in p.parts]
    stem = p.stem.lower().replace("-", "_").replace(" ", "_")

    if "dictionary" in parts:
        if stem not in C.DICT_FILE_TO_LABEL:
            raise ValueError(f"unknown dictionary clip name '{p.name}' (expected one of {sorted(C.DICT_FILE_TO_LABEL)})")
        variant = int(stem.rsplit("_", 1)[1]) if stem.rsplit("_", 1)[-1].isdigit() else 1
        return SourceInfo("dictionary", C.DICT_SIGNER, C.DICT_FILE_TO_LABEL[stem], variant)

    if "recorded" in parts:
        i = len(parts) - 1 - parts[::-1].index("recorded")
        if len(parts) < i + 3:  # need recorded/<signer>/<file>
            raise ValueError(f"recorded video must be at recorded/<signer>/<word>.<ext>: {p}")
        signer = p.parts[i + 1].lower()
        word, variant = stem, 1
        head, _, tail = stem.rpartition("_")
        if stem not in C.RECORDED_FILE_TO_LABEL and tail.isdigit() and head in C.RECORDED_FILE_TO_LABEL:
            word, variant = head, int(tail)  # e.g. hello_2 -> hello, variant 2
        if word not in C.RECORDED_FILE_TO_LABEL:
            raise ValueError(f"unknown recorded word '{p.name}' (expected one of {sorted(C.RECORDED_FILE_TO_LABEL)}, "
                             f"optionally with a _1/_2 variant suffix)")
        return SourceInfo("recorded", signer, C.RECORDED_FILE_TO_LABEL[word], variant)

    raise ValueError(f"path must be under a 'dictionary' or 'recorded' folder: {p}")


def raw_npz_path(video: Path, input_root: Path, output_root: Path) -> Path:
    """Mirror the video's path below ``input_root`` into ``output_root`` with .npz."""
    video, input_root = Path(video).resolve(), Path(input_root).resolve()
    rel = video.relative_to(input_root) if input_root.is_dir() else Path(video.name)
    return Path(output_root) / rel.with_suffix(".npz")


def rel_to_root(path: Path) -> str:
    try:
        return Path(path).resolve().relative_to(C.ROOT).as_posix()
    except ValueError:
        return Path(path).as_posix()


# ---------------------------------------------------------------- npz
def load_npz(path: str | Path) -> dict:
    with np.load(path, allow_pickle=False) as z:
        d = {k: z[k] for k in z.files}
    for k in ("fps", "source", "start_frame", "end_frame", "width", "height"):
        if k in d and d[k].ndim == 0:
            d[k] = d[k].item()
    return d


def odd(n: float) -> int:
    n = max(1, int(round(n)))
    return n if n % 2 == 1 else n + 1
