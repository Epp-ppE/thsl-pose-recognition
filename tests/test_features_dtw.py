"""Tests for normalization (src.features) and DTW (src.dtw) on synthetic data."""
import numpy as np

from src import config as C
from src.dtw import distance_matrix, dtw_distance, nearest_neighbour
from src.features import normalize, resample, select


def body(T=40, shift=(0.0, 0.0), scale=1.0, wave=0.0):
    """Fake skeleton: shoulders 0.2 apart, right hand moving up by `wave`."""
    kp = np.full((T, C.N_KP, 3), np.nan, np.float32)
    t = np.linspace(0, 1, T)
    pose = {0: (0.5, 0.3), 11: (0.6, 0.4), 12: (0.4, 0.4), 13: (0.65, 0.55), 14: (0.35, 0.55),
            15: (0.65, 0.7), 16: (0.35, 0.7)}
    for i, (x, y) in pose.items():
        kp[:, i, 0] = x
        kp[:, i, 1] = y
    kp[:, C.RHAND_SLICE, 0] = 0.35 + np.linspace(0, 0.05, 21)
    kp[:, C.RHAND_SLICE, 1] = (0.7 - wave * np.sin(np.pi * t))[:, None]
    kp[:, C.POSE_R_WRIST, 1] = 0.7 - wave * np.sin(np.pi * t)
    kp[..., 0] = (kp[..., 0] - 0.5) * scale + 0.5 + shift[0]
    kp[..., 1] = (kp[..., 1] - 0.5) * scale + 0.5 + shift[1]
    lp = np.zeros(T, bool)
    rp = np.ones(T, bool)
    kp[:, C.LHAND_SLICE] = np.nan
    return kp, lp, rp


def test_normalize_removes_position_and_size():
    a = normalize(*body(), 1000, 1000)
    b = normalize(*body(shift=(0.1, -0.05), scale=1.5), 1000, 1000)
    assert np.allclose(select(a), select(b), atol=1e-5)
    assert not np.isnan(select(a)).any()


def test_missing_hand_follows_pose_wrist_and_gap_is_interpolated():
    kp, lp, rp = body(wave=0.2)
    rp[10:20] = False
    kp[10:20, C.RHAND_SLICE] = np.nan
    pts = normalize(kp, lp, rp, 1000, 1000)
    full = normalize(*body(wave=0.2), 1000, 1000)
    assert not np.isnan(select(pts)).any()
    assert np.allclose(pts[:, C.RHAND_SLICE], full[:, C.RHAND_SLICE], atol=1e-3)
    # never-seen left hand collapses onto the left pose wrist
    assert np.allclose(pts[:, C.LHAND_SLICE], pts[:, [C.POSE_L_WRIST]], atol=1e-6)


def test_select_and_resample_shapes():
    x = select(normalize(*body(T=50), 600, 600))
    n_pts = len(C.FEATURE_POSE_POINTS) + (42 if C.FEATURE_USE_HANDS else 0)
    assert x.shape == (50, n_pts * 2)
    assert resample(x, fps=50, target_fps=30).shape == (30, x.shape[1])


def test_dtw_is_speed_invariant_and_separates_motions():
    slow = select(normalize(*body(T=60, wave=0.3), 1000, 1000))
    fast = select(normalize(*body(T=35, wave=0.3), 1000, 1000))
    still = select(normalize(*body(T=45, wave=0.0), 1000, 1000))
    assert dtw_distance(slow, fast) < 0.2 * dtw_distance(slow, still)


def test_nearest_neighbour_excludes_self():
    seqs = [select(normalize(*body(T=T, wave=w), 1000, 1000)) for T, w in
            [(40, 0.3), (50, 0.3), (40, 0.0), (55, 0.0)]]
    labels = np.array(["wave", "wave", "still", "still"])
    D = distance_matrix(seqs)
    idx = np.arange(4)
    pred, nn, _ = nearest_neighbour(D, idx, idx, labels)
    assert (pred == labels).all()
    assert (nn != idx).all()


def test_hand_shape_is_scale_free_and_weighted():
    from src.features import hand_shape
    kp, lp, rp = body(wave=0.2)
    # give the right hand a real shape: fingers spread along x
    kp[:, C.RHAND_SLICE, 0] = 0.35 + np.linspace(0, 0.05, 21)
    a = hand_shape(normalize(kp, lp, rp, 1000, 1000))
    b = hand_shape(normalize(kp, lp, rp, 2000, 2000))  # same person filmed at 2x resolution
    assert a.shape == (len(kp), 84)
    assert np.allclose(a, b, atol=1e-6)
