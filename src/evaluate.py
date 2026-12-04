"""Evaluate DTW 1-nearest-neighbour recognition.

Usage:
    python -m src.evaluate [--index keypoints/segments/index.csv] [--output results/dtw/]

Test setups (templates = labelled examples the query is compared against):
  cross_person   templates from one person, test on the other (both directions).
                 The main, fair result: the test person was never seen.
  dict_only      templates = the 7 th-sl.com dictionary clips, test on each person.
                 "Is one reference video per word enough?"
  person+dict    templates = other person + dictionary clips, test on each person.
  same_person    leave-one-out within one person (optimistic upper bound: the
                 neighbouring repetitions come from the same video and session).

Feature variants:
  body             upper-body + hand points in shoulder-normalized coordinates
  body+handshape   plus a handshape block (fingers relative to the wrist, scaled by hand
                   size). Its weight is chosen from HAND_SHAPE_WEIGHT_GRID by
                   leave-one-out accuracy on the people NOT in the test set, so the
                   test person never influences the choice (ties -> smaller weight).

Writes to the output folder:
  summary.csv        accuracy / macro-F1 per variant, setup and direction
  predictions.csv    every test prediction with its nearest template and distance
  confusion_<variant>_<setup>.png
  weight_sweep.csv   accuracy for EVERY weight on every test (sensitivity analysis only;
                     picking the best row from it would be tuning on the test set)
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C
from .dtw import distance_matrix, nearest_neighbour
from .features import load_segments, sequence_features


def build_setups(df: pd.DataFrame) -> list[tuple[str, str, str, np.ndarray, np.ndarray]]:
    """(setup, direction, test_person, query_idx, template_idx) for every test."""
    people = sorted(p for p in df.signer.unique() if p != C.DICT_SIGNER)
    idx = {p: np.flatnonzero(df.signer.values == p) for p in df.signer.unique()}
    out = []
    for test in people:
        for train in people:
            if train != test:
                out.append(("cross_person", f"{train}->{test}", test, idx[test], idx[train]))
    if C.DICT_SIGNER in idx:
        for test in people:
            out.append(("dict_only", f"dict->{test}", test, idx[test], idx[C.DICT_SIGNER]))
        for test in people:
            others = np.concatenate([idx[p] for p in people if p != test] + [idx[C.DICT_SIGNER]])
            out.append(("person+dict", f"others+dict->{test}", test, idx[test], others))
    for p in people:
        out.append(("same_person", f"{p} leave-one-out", p, idx[p], idx[p]))
    return out


def loo_accuracy(D: np.ndarray, idx: np.ndarray, labels: np.ndarray) -> float:
    pred, _, _ = nearest_neighbour(D, idx, idx, labels)
    return float((pred == labels[idx]).mean())


def choose_weight(Ds: dict[float, np.ndarray], df: pd.DataFrame, test_person: str) -> tuple[float, float]:
    """Pick the handshape weight by leave-one-out on everyone except the test person
    (and the dictionary, which has one clip per word and can't do leave-one-out)."""
    sel = np.flatnonzero((df.signer.values != test_person) & (df.signer.values != C.DICT_SIGNER))
    labels = df.label.values
    scores = {w: loo_accuracy(D, sel, labels) for w, D in Ds.items() if w > 0}
    best = max(scores.values())
    w = min(w for w, s in scores.items() if s == best)
    return w, best


def run_evaluation(df: pd.DataFrame, data: list[dict], window: float | None = C.DTW_WINDOW_RATIO
                   ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Run every setup for both feature variants. Returns (summary, predictions, weight sweep)."""
    from sklearn.metrics import f1_score

    labels = df.label.values
    grid = sorted(set([0.0] + list(C.HAND_SHAPE_WEIGHT_GRID)))
    Ds = {w: distance_matrix([sequence_features(d, w) for d in data], window) for w in grid}

    rows, preds, sweep = [], [], []
    for setup, direction, test_person, q, tmpl in build_setups(df):
        w_sel, _ = choose_weight(Ds, df, test_person)
        for variant, w in (("body", 0.0), ("body+handshape", w_sel)):
            pred, nn, dist = nearest_neighbour(Ds[w], q, tmpl, labels)
            true = labels[q]
            rows.append(dict(variant=variant, setup=setup, direction=direction, handshape_weight=w,
                             n_test=len(q), n_templates=len(tmpl),
                             accuracy=round(float((pred == true).mean()), 4),
                             macro_f1=round(float(f1_score(true, pred, labels=C.LABELS, average="macro",
                                                           zero_division=0)), 4)))
            preds += [dict(variant=variant, setup=setup, direction=direction, file=df.file.values[i],
                           true=t, pred=p, nearest=df.file.values[n], distance=round(float(d), 5))
                      for i, t, p, n, d in zip(q, labels[q], pred, nn, dist)]
        for w in grid:
            pred, _, _ = nearest_neighbour(Ds[w], q, tmpl, labels)
            sweep.append(dict(setup=setup, direction=direction, handshape_weight=w,
                              accuracy=round(float((pred == labels[q]).mean()), 4)))
    return pd.DataFrame(rows), pd.DataFrame(preds), pd.DataFrame(sweep)


def pooled_accuracy(pred_df: pd.DataFrame) -> pd.DataFrame:
    """Accuracy per setup x variant, both directions pooled."""
    return (pred_df.assign(correct=pred_df.true == pred_df.pred)
            .groupby(["setup", "variant"], sort=False).correct.mean().unstack())


def plot_confusion(cm: np.ndarray, labels: list[str], title: str, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6, 5.2))
    rowsum = cm.sum(axis=1, keepdims=True)
    frac = np.divide(cm, rowsum, out=np.zeros_like(cm, dtype=float), where=rowsum > 0)
    ax.imshow(frac, cmap="Blues", vmin=0, vmax=1)
    for i in range(len(labels)):
        for j in range(len(labels)):
            if cm[i, j]:
                ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                        color="white" if frac[i, j] > 0.6 else "black", fontsize=10)
    ax.set_xticks(range(len(labels)), labels, rotation=35, ha="right")
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title(title, fontsize=10)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    from sklearn.metrics import confusion_matrix

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--index", default=str(C.SEGMENTS_DIR / "index.csv"))
    ap.add_argument("--output", default=str(C.ROOT / "results" / "dtw"))
    ap.add_argument("--window", type=float, default=C.DTW_WINDOW_RATIO,
                    help="Sakoe-Chiba band as a fraction of the longer sequence (<=0 for none)")
    args = ap.parse_args(argv)
    window = args.window if args.window and args.window > 0 else None
    out = Path(args.output)

    df, data = load_segments(args.index)
    t0 = time.time()
    summary, pred_df, sweep = run_evaluation(df, data, window)
    print(f"{len(data)} sequences evaluated in {time.time() - t0:.1f}s (window={window})")
    out.mkdir(parents=True, exist_ok=True)
    for old in out.glob("confusion_*.png"):
        old.unlink()
    summary.to_csv(out / "summary.csv", index=False)
    pred_df.to_csv(out / "predictions.csv", index=False)
    sweep.to_csv(out / "weight_sweep.csv", index=False)

    for (variant, setup), g in pred_df.groupby(["variant", "setup"], sort=False):
        cm = confusion_matrix(g.true, g.pred, labels=C.LABELS)
        acc = (g.true == g.pred).mean()
        plot_confusion(cm, C.LABELS, f"DTW 1-NN, {variant}: {setup}  (acc {acc:.0%}, n={len(g)})",
                       out / f"confusion_{variant.replace('+', '_')}_{setup.replace('+', '_')}.png")

    pooled = pooled_accuracy(pred_df).round(3)
    print("\nper direction:\n" + summary.to_string(index=False))
    print("\npooled accuracy per setup:\n" + pooled.to_string())
    print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
