"""Multi-dimensional DTW distance and 1-nearest-neighbour classification."""
from __future__ import annotations

import numpy as np
from dtaidistance import dtw_ndim

from . import config as C


def dtw_distance(a: np.ndarray, b: np.ndarray, window_ratio: float | None = C.DTW_WINDOW_RATIO) -> float:
    """DTW between two (T, D) sequences, divided by (len(a) + len(b)).

    The division keeps long sequences from being penalised just for having more
    frames to sum over. ``window_ratio`` limits how far the alignment may drift
    from the diagonal (Sakoe-Chiba band), as a fraction of the longer sequence;
    it is always widened enough to cover the length difference.
    """
    window = None
    if window_ratio is not None:
        window = max(abs(len(a) - len(b)) + 1, int(np.ceil(window_ratio * max(len(a), len(b)))))
    d = dtw_ndim.distance(np.ascontiguousarray(a, dtype=np.double),
                          np.ascontiguousarray(b, dtype=np.double),
                          window=window, use_c=True)
    return float(d) / (len(a) + len(b))


def distance_matrix(seqs: list[np.ndarray], window_ratio: float | None = C.DTW_WINDOW_RATIO) -> np.ndarray:
    """Symmetric (N, N) matrix of dtw_distance between all pairs."""
    n = len(seqs)
    D = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            D[i, j] = D[j, i] = dtw_distance(seqs[i], seqs[j], window_ratio)
    return D


def nearest_neighbour(D: np.ndarray, query_idx: np.ndarray, template_idx: np.ndarray,
                      labels: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """1-NN using a precomputed distance matrix.

    Returns (predicted labels, index of nearest template, its distance) per query.
    A query is never matched to itself.
    """
    sub = D[np.ix_(query_idx, template_idx)].copy()
    sub[query_idx[:, None] == template_idx[None, :]] = np.inf
    j = sub.argmin(axis=1)
    nn = template_idx[j]
    return labels[nn], nn, sub[np.arange(len(query_idx)), j]
