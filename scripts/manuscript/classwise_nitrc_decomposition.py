"""Class-wise decomposition of the NITRC stroke results from the released per-event probabilities.

Input : Supplementary Data archive, folder results/reported_results/patient_ahef_loso_runs/nitrc_stroke_nirs/
        (one probabilities.npz per held-out patient; classes 1 = rest, 2 = left MI, 3 = right MI).
Output: classwise_nitrc_decomposition.csv (participant-equal means and paired contrasts).

Definitions
  rest-vs-MI   : binary problem rest (class 1) against MI (classes 2 and 3); score = p(rest);
                 predicted label = argmax over the three classes equals rest.
  left-vs-right: MI events only; score = p(right) / (p(left) + p(right)); predicted label = p(right) > p(left).
  AUC is the rank-based (Mann-Whitney) area under the ROC curve with tie correction; BAcc is balanced accuracy.
  Three-class BAcc is recomputed as a check against the main-text values.
  Paired contrasts are participant-level differences; 95% CIs are percentile intervals from 20,000
  participant bootstrap resamples (seed 2024). No model was refitted.

Usage: python classwise_nitrc_decomposition.py <path to AHEF-fNIRS folder> [output.csv]
Requires numpy only.
"""
import csv
import glob
import os
import sys
from pathlib import Path

import numpy as np

MODELS = {
    "event_lr": "event_lr__probabilities",
    "hemodynamic_branch": "hemodynamic_branch__probabilities",
    "AHEF": "fixed_hemodynamic_fusion__probabilities",
    "timing_permuted_branch": "temporal_permutation_branch__probabilities",
    "timing_permuted_fusion": "temporal_permutation_fusion__probabilities",
    "statistic_matched_fusion": "statistic_sgd_fusion__probabilities",
}
METRICS = ["auc_rest_vs_mi", "bacc_rest_vs_mi", "auc_left_vs_right", "bacc_left_vs_right", "bacc_three_class"]
CONTRASTS = [
    ("AHEF", "timing_permuted_fusion"),
    ("AHEF", "event_lr"),
    ("AHEF", "statistic_matched_fusion"),
    ("hemodynamic_branch", "event_lr"),
    ("hemodynamic_branch", "timing_permuted_branch"),
]


def auc(y, s):
    pos, neg = s[y == 1], s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return np.nan
    allv = np.concatenate([pos, neg])
    order = np.argsort(allv)
    ranks = np.empty(len(order))
    ranks[order] = np.arange(1, len(order) + 1)
    _, inv, cnt = np.unique(allv, return_inverse=True, return_counts=True)
    sums = np.zeros(len(cnt))
    np.add.at(sums, inv, ranks)
    ranks = sums[inv] / cnt[inv]
    return (ranks[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def bacc(y, yhat):
    return float(np.mean([(yhat[y == c] == c).mean() for c in np.unique(y)]))


def per_patient(npz):
    y = npz["y_true"]
    classes = list(npz["classes"])
    out = {}
    for name, key in MODELS.items():
        p = npz[key].astype(float)
        i_rest, i_left, i_right = classes.index(1), classes.index(2), classes.index(3)
        y_rest = (y == 1).astype(int)
        mi = y != 1
        y_lr = (y[mi] == 3).astype(int)
        pl, pr = p[mi, i_left], p[mi, i_right]
        out[name] = [
            auc(y_rest, p[:, i_rest]),
            bacc(y_rest, (p.argmax(1) == i_rest).astype(int)),
            auc(y_lr, pr / (pl + pr + 1e-12)),
            bacc(y_lr, (pr > pl).astype(int)),
            bacc(y, np.array(classes)[p.argmax(1)]),
        ]
    return out


def main():
    root = sys.argv[1]
    out_csv = sys.argv[2] if len(sys.argv) > 2 else "classwise_nitrc_decomposition.csv"
    files = sorted(glob.glob(os.path.join(root, "results", "reported_results", "patient_ahef_loso_runs", "nitrc_stroke_nirs", "*", "probabilities.npz")))
    if len(files) != 15:
        sys.exit(f"expected 15 NITRC patient predictions, found {len(files)} under {root}")
    table = {m: [] for m in MODELS}
    patients = set()
    for f in files:
        with np.load(f, allow_pickle=False) as data:
            patient_ids = set(data["patient_ids"].astype(str))
            if len(patient_ids) != 1 or patients & patient_ids:
                raise ValueError(f"duplicate or mixed held-out patients: {f}")
            patients.update(patient_ids)
            if set(data["classes"].tolist()) != {1, 2, 3}:
                raise ValueError(f"unexpected NITRC classes: {f}")
            res = per_patient(data)
        for m in MODELS:
            table[m].append(res[m])
    R = {m: np.array(v) for m, v in table.items()}
    rng = np.random.default_rng(2024)

    def boot(x, B=20000):
        bs = rng.choice(x, (B, len(x))).mean(1)
        return float(x.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))

    rows = []
    for m in MODELS:
        for j, met in enumerate(METRICS):
            rows.append({"kind": "mean", "model": m, "reference": "", "metric": met, "n": len(files),
                         "value": round(float(R[m][:, j].mean()), 4), "ci_low": "", "ci_high": "", "wins": ""})
    for a, b in CONTRASTS:
        for j, met in enumerate(METRICS):
            d = R[a][:, j] - R[b][:, j]
            mu, lo, hi = boot(d)
            rows.append({"kind": "paired_difference", "model": a, "reference": b, "metric": met, "n": len(d),
                         "value": round(mu, 4), "ci_low": round(lo, 4), "ci_high": round(hi, 4), "wins": int((d > 0).sum())})
    Path(out_csv).parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(r)
    print("written", out_csv)


if __name__ == "__main__":
    main()
