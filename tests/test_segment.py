"""Synthetic tests for src.segment (no videos needed)."""
import numpy as np
import pytest

from src import config as C
from src.segment import active_mask, find_segments, merge_runs, runs

FPS = 30.0


def make_seq(active_windows, T, fps=FPS, side="right"):
    """Fake keypoints: elbow at y=0.6, wrist at y=0.8 (idle) or 0.4 (inside an active window)."""
    kp = np.full((T, C.N_KP, 3), np.nan, np.float32)
    kp[:, C.POSE_L_ELBOW] = (0.6, 0.6, 0.0)
    kp[:, C.POSE_R_ELBOW] = (0.4, 0.6, 0.0)
    wrist = C.RHAND_WRIST if side == "right" else C.LHAND_WRIST
    kp[:, wrist] = (0.5, 0.8, 0.0)
    present = np.ones(T, bool)
    for s, e in active_windows:
        kp[int(s * fps):int(e * fps), wrist, 1] = 0.4
    absent = np.zeros(T, bool)
    lp, rp = (absent, present) if side == "right" else (present, absent)
    return kp, lp, rp


def test_three_reps_give_three_segments():
    T = int(10 * FPS)
    kp, lp, rp = make_seq([(1.0, 2.5), (4.0, 5.5), (7.0, 8.5)], T)
    segs, raw, sm = find_segments(kp, lp, rp, FPS)
    assert len(segs) == 3
    pad = round(C.PAD_S * FPS)
    assert segs[0] == (int(1.0 * FPS) - pad, int(2.5 * FPS) + pad)


def test_left_hand_works_too():
    T = int(10 * FPS)
    kp, lp, rp = make_seq([(1.0, 2.5), (4.0, 5.5), (7.0, 8.5)], T, side="left")
    assert len(find_segments(kp, lp, rp, FPS)[0]) == 3


def test_hand_missing_is_not_active():
    T = int(10 * FPS)
    kp, lp, rp = make_seq([(1.0, 2.5)], T)
    rp[:] = False
    assert find_segments(kp, lp, rp, FPS)[0] == []


def test_nan_elbow_is_not_active():
    T = int(4 * FPS)
    kp, lp, rp = make_seq([(1.0, 2.5)], T)
    kp[:, C.POSE_R_ELBOW] = np.nan
    assert not active_mask(kp, lp, rp).any()


def test_short_gap_is_merged_and_short_blip_dropped():
    T = int(10 * FPS)
    # 0.2 s gap (< MERGE_GAP_S) inside one rep, plus a 0.2 s blip (< MIN_SEGMENT_S)
    kp, lp, rp = make_seq([(1.0, 2.0), (2.2, 3.0), (6.0, 6.2)], T)
    segs = find_segments(kp, lp, rp, FPS)[0]
    assert len(segs) == 1


def test_dictionary_keeps_longest():
    T = int(10 * FPS)
    kp, lp, rp = make_seq([(1.0, 1.8), (3.0, 6.0), (8.0, 8.8)], T)
    segs = find_segments(kp, lp, rp, FPS, keep="longest")[0]
    assert len(segs) == 1
    s, e = segs[0]
    assert s <= 3.0 * FPS <= e and s <= 6.0 * FPS - 1 < e


@pytest.mark.parametrize("fps", [25.0, 50.0, 60.0])
def test_fps_scaling(fps):
    T = int(10 * fps)
    kp, lp, rp = make_seq([(1.0, 2.5), (4.0, 5.5), (7.0, 8.5)], T, fps=fps)
    assert len(find_segments(kp, lp, rp, fps)[0]) == 3


def test_runs_and_merge_helpers():
    m = np.array([0, 1, 1, 0, 0, 1, 0, 1, 1, 1], bool)
    assert runs(m) == [(1, 3), (5, 6), (7, 10)]
    assert merge_runs(runs(m), max_gap=2) == [(1, 3), (5, 10)]


def test_parse_source_variants():
    from src.utils import parse_source
    r = parse_source("data/dictionary/hello_2.mp4")
    assert (r.kind, r.signer, r.label, r.variant) == ("dictionary", "dict", "hello", 2)
    r = parse_source("data/recorded/p2/hello_2.MOV")
    assert (r.kind, r.signer, r.label, r.variant) == ("recorded", "p2", "hello", 2)
    assert parse_source("keypoints/raw/recorded/earth/thank.npz").label == "thank_you"
    assert parse_source("data/recorded/earth/fine.mov").label == "im_fine"
    with pytest.raises(ValueError):
        parse_source("data/recorded/earth/goodbye.mp4")


def test_hand_dropout_mid_sign_does_not_split():
    """Hand model loses the hand for 0.5 s mid-sign; pose wrist is still up -> one segment."""
    T = int(6 * FPS)
    kp, lp, rp = make_seq([(1.0, 4.0)], T)
    kp[:, C.POSE_R_WRIST] = kp[:, C.RHAND_WRIST]          # pose wrist tracks the hand wrist
    drop = slice(int(2.2 * FPS), int(2.7 * FPS))
    rp[drop] = False
    kp[drop, C.RHAND_SLICE] = np.nan
    assert len(find_segments(kp, lp, rp, FPS)[0]) == 1
    # without the fallback the dropout splits the repetition
    from src import segment as S
    raw = S.active_mask(kp, lp, rp, pose_fallback=False)
    assert len(S.merge_runs(S.runs(S.smooth_mask(raw, FPS)), int(C.MERGE_GAP_S * FPS))) == 2


def test_repetition_cut_off_by_end_of_video_is_dropped():
    T = int(10 * FPS)
    kp, lp, rp = make_seq([(1.0, 2.5), (4.0, 5.5), (9.4, 10.0)], T)  # last one still going at the end
    assert len(find_segments(kp, lp, rp, FPS)[0]) == 2
    assert len(find_segments(kp, lp, rp, FPS, keep="longest")[0]) == 1
