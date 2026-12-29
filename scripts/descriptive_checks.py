"""Regenerate seven descriptive tables from released predictions and scores.

Portable adaptation of the authors' prediction audit and table selection.
Only the two AHEF-vs-TCN rank tables use a new calculation of the full Holm
family in place of copying precomputed adjusted probabilities.
"""
import argparse
import hashlib
import csv
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[1]
REPORTED = ROOT / "data/reference/reported_results"
FILTER = ROOT / "data/reference/antialias_sensitivity_20261129"
AHEF = "fixed_hemodynamic_fusion"
TCN = "multiscale_tcn"


@lru_cache(maxsize=1)
def inventory():
    with (ROOT / "MANIFEST.csv").open(encoding="utf8", newline="") as f:
        rows = list(csv.DictReader(f))
    files = {r["path"]: r["sha256"] for r in rows}
    if not files or len(files) != len(rows):
        raise ValueError("Invalid input inventory")
    return files


def verified(path):
    """Check only the data files used here, without requiring other analyses."""
    key = path.relative_to(ROOT).as_posix()
    if not path.resolve().is_relative_to(ROOT) or path.is_symlink():
        raise ValueError(f"Unexpected link: {key}")
    if hashlib.sha256(path.read_bytes()).hexdigest() != inventory().get(key):
        raise ValueError(f"Input does not match this checkout: {key}")
    return path


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_table(path):
    return pd.read_csv(verified(path))


def matches(a, b):
    np.testing.assert_allclose(a, b, atol=1e-9, rtol=0, equal_nan=False)


def rank(x):
    s = np.argsort(x, kind="stable")
    r = np.empty(len(x), float)
    i = 0
    while i < len(x):
        j = i + 1
        while j < len(x) and x[s[j]] == x[s[i]]:
            j += 1
        r[s[i:j]] = (i + 1 + j) / 2
        i = j
    return r


def auc(y, p):
    y = np.asarray(y, bool)
    n = y.sum()
    return float((rank(p)[y].sum() - n * (n + 1) / 2) / (n * (len(y) - n)))


def describe(x):
    x = np.asarray(x)
    return {
        "mean": float(x.mean()),
        "median": float(np.median(x)),
        "min": float(x.min()),
        "max": float(x.max()),
        "positive": int((x > 1e-12).sum()),
        "negative": int((x < -1e-12).sum()),
        "zero": int((abs(x) <= 1e-12).sum()),
    }


def check_scores(p, n, k):
    require(
        p.shape == (n, k) and np.isfinite(p).all() and p.min() >= 0 and p.max() <= 1,
        "Invalid probabilities",
    )
    np.testing.assert_allclose(p.sum(axis=1), 1.0, atol=1e-6, rtol=0)


def nitrc():
    nr = []
    models = [
        "event_lr",
        "hemodynamic_branch",
        "fixed_hemodynamic_fusion",
        "temporal_permutation_branch",
        "temporal_permutation_fusion",
        "statistic_sgd_fusion",
    ]
    for folder in sorted(
        (REPORTED / "patient_ahef_loso_runs/nitrc_stroke_nirs").glob("test_*"),
        key=lambda p: int(p.name.removeprefix("test_Subject")),
    ):
        with np.load(verified(folder / "probabilities.npz"), allow_pickle=False) as z:
            y = z["y_true"]
            labels = z["classes"].tolist()
            mi = y != 1
            require(
                len(z["event_ids"]) == len(np.unique(z["event_ids"])) == len(y),
                "Duplicate or missing event IDs",
            )
            require(
                np.unique(z["patient_ids"]).tolist()
                == [folder.name.removeprefix("test_")],
                "NITRC fold mismatch",
            )
            require(
                sorted(labels) == [1, 2, 3] and set(y) == set(labels),
                "Unexpected class labels",
            )
            a = {}
            for m in models:
                p = z[m + "__probabilities"].astype(float)
                check_scores(p, len(y), len(labels))
                den = p[mi, labels.index(2)] + p[mi, labels.index(3)]
                right = np.divide(
                    p[mi, labels.index(3)],
                    den,
                    out=np.full_like(den, 0.5),
                    where=den > 1e-12,
                )
                a[m] = (auc(y == 1, p[:, labels.index(1)]), auc(y[mi] == 3, right))
            for name, left, right in [
                (
                    "ahef_minus_timing",
                    "fixed_hemodynamic_fusion",
                    "temporal_permutation_fusion",
                ),
                ("ahef_minus_event", "fixed_hemodynamic_fusion", "event_lr"),
                (
                    "ahef_minus_statmatched",
                    "fixed_hemodynamic_fusion",
                    "statistic_sgd_fusion",
                ),
                (
                    "hemo_minus_permuted_hemo",
                    "hemodynamic_branch",
                    "temporal_permutation_branch",
                ),
            ]:
                d = np.array(a[left]) - a[right]
                nr.append(
                    {
                        "participant": folder.name.removeprefix("test_"),
                        "events": len(y),
                        "mi_events": int(mi.sum()),
                        "contrast": name,
                        "detection_auc_left": a[left][0],
                        "detection_auc_right": a[right][0],
                        "detection_auc_difference": d[0],
                        "hand_auc_left": a[left][1],
                        "hand_auc_right": a[right][1],
                        "hand_auc_difference": d[1],
                        "detection_minus_hand_auc_difference": d[0] - d[1],
                    }
                )

    df = pd.DataFrame(nr)
    require(
        df.participant.nunique() == 15
        and not df.duplicated(["participant", "contrast"]).any(),
        "NITRC pairing mismatch",
    )
    return df


def tcn():
    tc = read_table(FILTER / "tcn_comparison/TCN_patient_level_comparison.csv")
    require(
        len(tc) == tc.target_patient.nunique() == 15
        and (tc.seeds_per_patient == 3).all(),
        "Expected 15 TCN participants with three seeds",
    )
    scores = read_table(ROOT / "data/aggregates/all_model_metrics.csv")
    original = scores[scores.dataset == "nitrc"].rename(
        columns={"subject_id": "patient"}
    )
    filtered = read_table(FILTER / "benchmark_comparison/participant_metrics.csv")
    expected = read_table(
        FILTER / "benchmark_comparison/paired_benchmark_comparisons.csv"
    )
    rankrows = []
    ranksummary = []
    for variant, frame in [("original", original), ("antialias", filtered)]:
        family = expected[
            (expected.variant == variant) & (expected.metric == "balanced_accuracy")
        ]
        paired = frame.pivot(
            index="patient", columns="model", values="balanced_accuracy"
        ).loc[tc.target_patient]
        require(
            len(family) == 8 and family.comparison.nunique() == 8,
            "Expected eight comparisons per variant",
        )
        seeds = read_table(FILTER / "tcn_comparison" / f"{variant}_fold_metrics.csv")
        folds = seeds.pivot(
            index="target_patient", columns="seed", values="balanced_accuracy"
        )
        require(
            folds.shape == (15, 3)
            and set(folds.columns) == {2024, 2025, 2026}
            and not folds.isna().any().any(),
            "Incomplete TCN seed scores",
        )
        matches(folds.mean(axis=1).loc[tc.target_patient], paired[TCN])
        # Keep the full family, including the other six contrasts.
        probs = []
        for row in family.itertuples():
            d = np.round((paired[row.model] - paired[row.reference]).to_numpy(), 12)
            d[abs(d) <= 1e-12] = 0
            test = wilcoxon(
                d, zero_method="pratt", alternative="two-sided", method="auto"
            )
            probs.append(float(test.pvalue))
            if (row.model, row.reference) == (AHEF, TCN):
                contrast = variant + "_ahef_minus_tcn_bacc"
                matches(d, tc[contrast])
                r = rank(abs(d))
                rp = float(r[d > 0].sum())
                rm = float(r[d < 0].sum())
                matches(test.statistic, min(rp, rm))
                ranksummary.append(
                    {
                        "contrast": contrast,
                        **describe(d),
                        "positive_rank_sum": rp,
                        "negative_rank_sum": rm,
                        "zero_rank_sum_excluded": float(r[d == 0].sum()),
                        "wilcoxon_W": min(rp, rm),
                        "absolute_tied_groups": sum(
                            n > 1
                            for n in np.unique(abs(d[d != 0]), return_counts=True)[1]
                        ),
                        "zero_method": "pratt",
                        "round_decimals": 12,
                        "p_raw": probs[-1],
                    }
                )
                for patient, dd, rr in zip(tc.target_patient, d, r, strict=True):
                    rankrows.append(
                        {
                            "participant": patient,
                            "contrast": contrast,
                            "paired_difference": dd,
                            "absolute_rank": rr,
                            "sign": "positive"
                            if dd > 0
                            else "negative"
                            if dd < 0
                            else "zero",
                            "signed_rank": rr * np.sign(dd),
                        }
                    )
        order = np.argsort(probs)
        adjusted = np.empty(8)
        adjusted[order] = np.minimum(
            1, np.maximum.accumulate(np.sort(probs) * np.arange(8, 0, -1))
        )
        matches(probs, family.p_value)
        matches(adjusted, family.holm_p)
        pos = np.flatnonzero((family.model == AHEF) & (family.reference == TCN))
        require(len(pos) == 1, "Expected one AHEF vs TCN contrast")
        ranksummary[-1]["formal_eight_family_holm_p"] = adjusted[pos[0]]
    return pd.DataFrame(rankrows), pd.DataFrame(ranksummary)


def finemi():
    allmetrics = read_table(REPORTED / "all_cohort_participant_metrics.csv")
    fr = []
    bins = []
    rows = []
    for folder in sorted(
        (REPORTED / "all_cohort_loso_runs/fine_mi").glob("[0-9]*"),
        key=lambda p: int(p.name),
    ):
        with np.load(verified(folder / "probabilities.npz"), allow_pickle=False) as z:
            y = z["y_true"]
            labels = z["labels"]
            enc = np.searchsorted(labels, y)
            require(
                len(y) == 320
                and len(labels) == 8
                and np.array_equal(labels, np.unique(y))
                and np.all(np.bincount(enc, minlength=8) == 40),
                "Expected 40 events for each of eight FineMI classes",
            )
            errors = {}
            for m in ["event_lr", AHEF]:
                p = z[m + "__probabilities"].astype(float)
                check_scores(p, len(y), len(labels))
                pred = p.argmax(1)
                correct = pred == enc
                confidence = p.max(1)
                entropy = -np.sum(
                    np.where(p > 0, p * np.log(np.maximum(p, np.finfo(float).tiny)), 0),
                    axis=1,
                )
                nll = -np.log(
                    np.clip(
                        p[np.arange(len(y)), enc],
                        np.finfo(float).eps,
                        1 - np.finfo(float).eps,
                    )
                )
                brier = ((p - np.eye(8)[enc]) ** 2).sum(1)
                errors["event" if m == "event_lr" else "ahef"] = (
                    correct,
                    confidence,
                    nll,
                    brier,
                )
                bi = np.minimum(
                    np.searchsorted(np.linspace(0, 1, 11), confidence, side="right")
                    - 1,
                    9,
                )
                ece = 0.0
                for b in range(10):
                    sel = bi == b
                    n = int(sel.sum())
                    con = float(confidence[sel].mean()) if n else np.nan
                    acc = float(correct[sel].mean()) if n else np.nan
                    contrib = n / len(y) * abs(con - acc) if n else 0.0
                    ece += contrib
                    bins.append(
                        {
                            "participant": folder.name,
                            "model": m,
                            "bin": b,
                            "lower": b / 10,
                            "upper": (b + 1) / 10,
                            "events": n,
                            "correct_events": int(correct[sel].sum()),
                            "mean_confidence": con,
                            "accuracy": acc,
                            "ece_contribution": contrib,
                            "signed_overconfidence_contribution": n
                            / len(y)
                            * (con - acc)
                            if n
                            else 0.0,
                        }
                    )
                row = {
                    "participant": folder.name,
                    "model": m,
                    "events": len(y),
                    "correct_events": int(correct.sum()),
                    "wrong_events": int((~correct).sum()),
                    "balanced_accuracy": float(correct.mean()),
                    "nll": float(nll.mean()),
                    "brier": float(brier.mean()),
                    "ece": ece,
                    "entropy_nats": float(entropy.mean()),
                    "max_probability": float(confidence.mean()),
                    "true_class_probability": float(p[np.arange(len(y)), enc].mean()),
                }
                for name, mask in [("correct", correct), ("wrong", ~correct)]:
                    for metric, val in [
                        ("confidence", confidence),
                        ("entropy", entropy),
                        ("nll", nll),
                        ("brier", brier),
                    ]:
                        row[name + "_" + metric] = (
                            float(val[mask].mean()) if mask.any() else np.nan
                        )
                        if metric in ["nll", "brier"]:
                            row[name + "_" + metric + "_contribution"] = float(
                                val[mask].sum() / len(y)
                            )
                target = allmetrics[
                    (allmetrics.dataset == "fine_mi")
                    & (allmetrics.test_subject.astype(str) == folder.name)
                    & (allmetrics.model == m)
                ]
                require(len(target) == 1, "FineMI participant-model pairing mismatch")
                for k in ("balanced_accuracy", "nll", "brier", "ece"):
                    matches(row[k], target.iloc[0][k])
                fr.append(row)
            ac = errors["ahef"][0]
            ec = errors["event"][0]
            for name, mask in [
                ("both_correct", ac & ec),
                ("both_wrong", ~ac & ~ec),
                ("event_only_correct", ~ac & ec),
                ("ahef_only_correct", ac & ~ec),
            ]:
                row = {
                    "participant": folder.name,
                    "group": name,
                    "events": int(mask.sum()),
                    "fraction": float(mask.mean()),
                }
                for mn, (_, confidence, loss, br) in errors.items():
                    row[mn + "_max_probability"] = (
                        float(confidence[mask].mean()) if mask.any() else np.nan
                    )
                    row[mn + "_nll_contribution"] = float(loss[mask].sum() / len(y))
                    row[mn + "_brier_contribution"] = float(br[mask].sum() / len(y))
                row["nll_contribution_difference"] = (
                    row["ahef_nll_contribution"] - row["event_nll_contribution"]
                )
                row["brier_contribution_difference"] = (
                    row["ahef_brier_contribution"] - row["event_brier_contribution"]
                )
                rows.append(row)
    ff = pd.DataFrame(fr)
    numeric = [c for c in ff.select_dtypes("number").columns if c != "events"]
    ev = ff[ff.model == "event_lr"].set_index("participant")
    ah = ff[ff.model == "fixed_hemodynamic_fusion"].set_index("participant")
    diff = ah[numeric] - ev[numeric]
    for m in ["nll", "brier", "ece"]:
        diff[m + "_contribution_to_cohort_mean_difference"] = diff[m] / 18
    diff.index.name = "participant"

    checks = pd.DataFrame(rows)
    require(
        checks.groupby("participant").events.sum().eq(320).all(),
        "Incomplete event partition",
    )
    for metric in ("nll", "brier"):
        matches(
            checks.groupby("participant")[metric + "_contribution_difference"]
            .sum()
            .loc[diff.index],
            diff[metric],
        )
    return ff, checks, diff.reset_index(), pd.DataFrame(bins)


def build():
    ranks, summary = tcn()
    participant, groups, paired, bins = finemi()
    tables = {
        "NITRC_dual_decision_patient_differences.csv": (nitrc(), 60),
        "TCN_patient_signed_ranks.csv": (ranks, 30),
        "TCN_signed_rank_summary.csv": (summary, 2),
        "FineMI_participant_probability_audit.csv": (participant, 36),
        "FineMI_matched_event_correctness_groups.csv": (groups, 72),
        "FineMI_paired_probability_contributions.csv": (paired, 18),
        "FineMI_calibration_bins.csv": (bins, 360),
    }
    for name, (table, n) in tables.items():
        require(len(table) == n, f"Unexpected row count in {name}")
    return {name: t for name, (t, _) in tables.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--out",
        type=Path,
        required=True,
        help="New local folder for participant-level outputs",
    )
    args = ap.parse_args()
    out = args.out.resolve()
    if out.exists() or (
        out.is_relative_to(ROOT) and not out.is_relative_to(ROOT / "outputs")
    ):
        ap.error("Choose a fresh folder under outputs/ or outside the checkout")
    tables = build()
    out.mkdir(parents=True, exist_ok=False)
    for name, frame in tables.items():
        with (out / name).open("x", encoding="utf8", newline="") as f:
            frame.to_csv(f, index=False, float_format="%.15g", lineterminator="\n")
    print(
        f"Local descriptive checks: {len(tables)} tables, {sum(len(t) for t in tables.values())} rows"
    )


if __name__ == "__main__":
    main()
