"""Model explanations: SHAP (global + local) and permutation importance.

SHAP values are computed on the one-hot encoded features and then also summed
back to the original survey questions, so that a question such as "Type of
welding" gets one importance value instead of one per answer option.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance


def permutation_table(pipe, X, y, seed=42, repeats=30) -> pd.DataFrame:
    r = permutation_importance(pipe, X, y, scoring="roc_auc", n_repeats=repeats, random_state=seed, n_jobs=1)
    return (pd.DataFrame({"feature": X.columns, "importance_mean": r.importances_mean,
                          "importance_sd": r.importances_std})
            .sort_values("importance_mean", ascending=False).reset_index(drop=True))


def shap_values(pipe, X_background, X_explain, max_samples=500, seed=42):
    """Return (shap matrix for the positive class, transformed X_explain, feature names) or None."""
    try:
        import shap
    except ImportError:
        print("shap not installed - SHAP skipped (pip install shap)")
        return None
    pre, model = pipe.named_steps["pre"], pipe.named_steps["model"]
    names = list(pre.get_feature_names_out())
    Xb = pre.transform(X_background)
    Xe = pre.transform(X_explain)
    rng = np.random.default_rng(seed)
    if len(Xe) > max_samples:
        Xe = Xe[rng.choice(len(Xe), max_samples, replace=False)]
    bg = shap.sample(Xb, min(100, len(Xb)), random_state=seed)
    kind = type(model).__name__
    if kind in ("RandomForestClassifier", "GradientBoostingClassifier", "XGBClassifier"):
        ex = shap.TreeExplainer(model, data=bg, model_output="probability" if kind != "XGBClassifier" else "raw")
        sv = ex(Xe)
    elif kind == "LogisticRegression":
        sv = shap.LinearExplainer(model, bg)(Xe)
    else:
        f = lambda a: model.predict_proba(a)[:, 1]   # noqa: E731
        sv = shap.PermutationExplainer(f, bg)(Xe)
    vals = sv.values
    if vals.ndim == 3:                       # (n, features, classes)
        vals = vals[:, :, 1]
    return vals, Xe, names


def aggregate_to_questions(vals, names, original_cols) -> pd.DataFrame:
    """Mean |SHAP| per original column (one-hot columns summed back)."""
    imp = np.abs(vals).mean(axis=0)
    owner = []
    for n in names:
        match = [c for c in original_cols if n == c or n.startswith(f"{c}_")]
        owner.append(max(match, key=len) if match else n)
    df = pd.DataFrame({"question": owner, "mean_abs_shap": imp}).groupby("question", sort=False).sum()
    return df.sort_values("mean_abs_shap", ascending=False).reset_index()
