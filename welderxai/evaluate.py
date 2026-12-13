"""Cross-validation, held-out test evaluation with bootstrap CIs, and descriptive statistics."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score, brier_score_loss,
                             f1_score, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import RepeatedStratifiedKFold, cross_validate

SCORING = {"accuracy": "accuracy", "balanced_accuracy": "balanced_accuracy", "precision": "precision",
           "recall": "recall", "f1": "f1", "roc_auc": "roc_auc", "pr_auc": "average_precision",
           "brier": "neg_brier_score"}


def cross_validate_models(pipes: dict, X, y, folds=5, repeats=5, seed=42) -> pd.DataFrame:
    cv = RepeatedStratifiedKFold(n_splits=folds, n_repeats=repeats, random_state=seed)
    rows = []
    for name, p in pipes.items():
        r = cross_validate(p, X, y, cv=cv, scoring=SCORING, n_jobs=1, error_score="raise")
        row = {"model": name}
        for k in SCORING:
            v = r[f"test_{k}"] * (-1 if k == "brier" else 1)
            row[f"{k}_mean"], row[f"{k}_sd"] = float(np.mean(v)), float(np.std(v))
        rows.append(row)
        print(f"  CV {name:22s} ROC-AUC {row['roc_auc_mean']:.3f} ± {row['roc_auc_sd']:.3f}   "
              f"F1 {row['f1_mean']:.3f}")
    return pd.DataFrame(rows).sort_values("roc_auc_mean", ascending=False)


def _metrics(y, p, thr=0.5):
    yhat = (p >= thr).astype(int)
    return {"accuracy": accuracy_score(y, yhat), "balanced_accuracy": balanced_accuracy_score(y, yhat),
            "precision": precision_score(y, yhat, zero_division=0), "recall": recall_score(y, yhat),
            "specificity": recall_score(1 - y, 1 - yhat), "f1": f1_score(y, yhat),
            "roc_auc": roc_auc_score(y, p), "pr_auc": average_precision_score(y, p),
            "brier": brier_score_loss(y, p)}


def test_metrics(y, p, n_boot=1000, seed=0) -> dict:
    """Point estimates and 95 % percentile bootstrap CIs."""
    y, p = np.asarray(y), np.asarray(p)
    point = _metrics(y, p)
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() == y[i].max():
            continue
        boots.append(_metrics(y[i], p[i]))
    out = {}
    for k, v in point.items():
        b = [x[k] for x in boots]
        out[k] = float(v)
        out[f"{k}_ci_low"], out[f"{k}_ci_high"] = float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))
    return out


def table_one(X: pd.DataFrame, y, num_cols, cat_cols) -> pd.DataFrame:
    """Characteristics by outcome group with p-values (Mann-Whitney U / chi-square or Fisher)."""
    rows = []
    g1, g0 = X[y == 1], X[y == 0]
    for c in num_cols:
        a, b = g1[c].dropna(), g0[c].dropna()
        p = stats.mannwhitneyu(a, b).pvalue if len(a) and len(b) else np.nan
        rows.append({"variable": c, "level": "median [IQR]",
                     "outcome=1": f"{a.median():.1f} [{a.quantile(.25):.1f}-{a.quantile(.75):.1f}]",
                     "outcome=0": f"{b.median():.1f} [{b.quantile(.25):.1f}-{b.quantile(.75):.1f}]",
                     "p_value": p, "test": "Mann-Whitney U"})
    for c in cat_cols:
        tab = pd.crosstab(X[c].fillna("Missing"), y)
        if tab.shape[0] < 2 or tab.shape[1] < 2:
            continue
        if tab.shape == (2, 2) and (stats.contingency.expected_freq(tab.values) < 5).any():
            p, test = stats.fisher_exact(tab.values)[1], "Fisher exact"
        else:
            p, test = stats.chi2_contingency(tab.values)[1], "chi-square"
        for i, lvl in enumerate(tab.index):
            n1, n0 = tab.loc[lvl].get(1, 0), tab.loc[lvl].get(0, 0)
            rows.append({"variable": c if i == 0 else "", "level": lvl,
                         "outcome=1": f"{n1} ({100 * n1 / max(1, (y == 1).sum()):.1f}%)",
                         "outcome=0": f"{n0} ({100 * n0 / max(1, (y == 0).sum()):.1f}%)",
                         "p_value": p if i == 0 else np.nan, "test": test if i == 0 else ""})
    return pd.DataFrame(rows)
