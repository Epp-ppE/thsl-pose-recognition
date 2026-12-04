"""Project-wide constants: labels, filename mapping, keypoint layout, segmentation thresholds."""
from __future__ import annotations

from pathlib import Path

# ---------------------------------------------------------------- paths
ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
DICT_DIR = DATA_DIR / "dictionary"
RECORDED_DIR = DATA_DIR / "recorded"
KEYPOINTS_DIR = ROOT / "keypoints"
RAW_DIR = KEYPOINTS_DIR / "raw"
SEGMENTS_DIR = KEYPOINTS_DIR / "segments"
PREVIEWS_DIR = ROOT / "previews"

VIDEO_EXTS = {".mp4", ".mov", ".avi", ".m4v"}

# ---------------------------------------------------------------- labels
LABELS = ["im_fine", "hello", "yes", "no", "unwell", "thank_you"]
LABEL_TO_ID = {lab: i for i, lab in enumerate(LABELS)}

# Thai display names (for previews / plots)
LABEL_TH = {
    "im_fine": "สบายดี",
    "hello": "สวัสดี",
    "yes": "ใช่",
    "no": "ไม่ใช่",
    "unwell": "ไม่สบาย",
    "thank_you": "ขอบคุณ",
}

# th-sl.com dictionary clip stem -> label
DICT_FILE_TO_LABEL = {
    "fine": "im_fine",
    "hello_1": "hello",
    "hello_2": "hello",
    "no": "no",
    "thank": "thank_you",
    "unwell": "unwell",
    "yes": "yes",
}

# recorded/<signer>/<word>.mp4 stem -> label (accepts short and long forms)
RECORDED_FILE_TO_LABEL = {
    "fine": "im_fine",
    "im_fine": "im_fine",
    "imfine": "im_fine",
    "hello": "hello",
    "yes": "yes",
    "no": "no",
    "unwell": "unwell",
    "thank": "thank_you",
    "thank_you": "thank_you",
    "thankyou": "thank_you",
}

DICT_SIGNER = "dict"

# ---------------------------------------------------------------- keypoint layout
# kp array: (T, 75, 3) = 33 pose + 21 left hand + 21 right hand, (x, y, z) in
# normalized image coords (x/width, y/height). Missing parts are NaN.
# "left"/"right" are the SIGNER's left/right (MediaPipe Holistic convention).
N_POSE = 33
N_HAND = 21
POSE_SLICE = slice(0, 33)
LHAND_SLICE = slice(33, 54)
RHAND_SLICE = slice(54, 75)
N_KP = 75

# pose landmark indices
POSE_NOSE = 0
POSE_L_SHOULDER, POSE_R_SHOULDER = 11, 12
POSE_L_ELBOW, POSE_R_ELBOW = 13, 14
POSE_L_WRIST, POSE_R_WRIST = 15, 16
POSE_L_HIP, POSE_R_HIP = 23, 24

# hand landmark indices (relative to the hand block)
HAND_WRIST = 0

# absolute indices into the 75-point array
LHAND_WRIST = LHAND_SLICE.start + HAND_WRIST  # 33
RHAND_WRIST = RHAND_SLICE.start + HAND_WRIST  # 54

# Skeleton edges for drawing (pose indices; upper body only)
POSE_UPPER_EDGES = [
    (11, 12), (11, 13), (13, 15), (12, 14), (14, 16),
    (11, 23), (12, 24), (23, 24),
    (0, 2), (0, 5), (2, 7), (5, 8), (9, 10),
]
HAND_EDGES = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (0, 17), (17, 18), (18, 19), (19, 20),
]

# ---------------------------------------------------------------- extraction
HOLISTIC_MODEL_COMPLEXITY = 1
HOLISTIC_MIN_DET_CONF = 0.5
HOLISTIC_MIN_TRACK_CONF = 0.5
DEFAULT_FPS = 30.0  # used if the container reports no fps

# ---------------------------------------------------------------- segmentation
# A frame is "active" if a hand is present AND its wrist is above the same-side
# pose elbow (smaller y) by at least ACTIVE_MARGIN (normalized image units).
ACTIVE_MARGIN = 0.0
# When a hand isn't detected, judge it by the pose model's wrist instead of calling it idle.
# (Hand detection drops out mid-sign, esp. near the face; pose tracking doesn't.)
POSE_WRIST_FALLBACK = True
MEDIAN_FRAMES_AT_30FPS = 5   # median filter width at 30 fps; scaled by fps, forced odd
MERGE_GAP_S = 0.30           # merge active runs separated by less than this
MIN_SEGMENT_S = 0.40         # drop runs shorter than this (after merging)
PAD_S = 0.15                 # pad each kept segment on both sides (clamped)
DROP_EDGE_TRUNCATED = True   # recordings: drop a run still active on the first/last frame (cut off)
EXPECTED_REPS = (8, 12)      # warn if a recording yields a count outside this range

# ---------------------------------------------------------------- features / normalization
TARGET_FPS = 30.0            # resample every sequence to this rate (dictionary clips are 50 fps)
# pose points kept: nose, shoulders, elbows, wrists (legs/face dropped)
FEATURE_POSE_POINTS = [0, 11, 12, 13, 14, 15, 16]
FEATURE_USE_HANDS = True     # add all 21 points of each hand
FEATURE_USE_Z = False        # MediaPipe z is noisy; x, y only by default
# Handshape block: each hand's points relative to its own wrist, divided by hand size
# (wrist -> middle-finger knuckle), times a weight. In body coordinates finger
# movements are tiny next to arm movements, so without this block DTW mostly
# ignores handshape (e.g. "yes" vs "no"). The weight is picked per test from
# HAND_SHAPE_WEIGHT_GRID using only people not in the test set (see src/evaluate.py).
HAND_SHAPE_WEIGHT = 1.0
HAND_SHAPE_WEIGHT_GRID = [0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0]

# ---------------------------------------------------------------- DTW
DTW_WINDOW_RATIO = 0.5       # Sakoe-Chiba band as a fraction of the longer sequence (None = no band)

# ---------------------------------------------------------------- preview
# Fonts tried in order for PIL text (first one that loads wins). Thai-capable first.
FONT_CANDIDATES = [
    "C:/Windows/Fonts/LeelawUI.ttf",
    "C:/Windows/Fonts/tahoma.ttf",
    "/System/Library/Fonts/Supplemental/Thonburi.ttc",
    "/System/Library/Fonts/Thonburi.ttc",
    "/usr/share/fonts/truetype/noto/NotoSansThai-Regular.ttf",
    "/usr/share/fonts/truetype/tlwg/Garuda.ttf",
    "DejaVuSans.ttf",
]
PREVIEW_MAX_HEIGHT = 960
