"""Complete analysis: data report, Table 1, repeated stratified CV of all models,
held-out test metrics with 95 % bootstrap CIs, ROC/PR/calibration plots,
confusion matrix, SHAP and permutation importance.

    python scripts/run_all.py --config configs/default.yaml
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from welderxai.data import build_dataset, load_config, split_types  # noqa: E402
from welderxai.evaluate import cross_validate_models, table_one, test_metrics  # noqa: E402
from welderxai.explain import aggregate_to_questions, permutation_table, shap_values  # noqa: E402
from welderxai.models import make_models, pipeline, preprocessor  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "configs" / "default.yaml"))
    a = ap.parse_args()
    cfg = load_config(a.config)
    out = Path(cfg.get("output_dir", "results"))
    out.mkdir(parents=True, exist_ok=True)
    seed = cfg["cv"]["seed"]

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.calibration import calibration_curve
    from sklearn.metrics import ConfusionMatrixDisplay, precision_recall_curve, roc_curve
    from sklearn.model_selection import train_test_split

    # ---------------------------------------------------------------- data
    X, y, report = build_dataset(cfg)
    num, cat = split_types(X, cfg["data"].get("categorical_max_levels", 10))
    for c in cat:                                   # uniform string categories (mixed codes / text)
        X[c] = X[c].map(lambda v: v if pd.isna(v) else str(v)).astype(object)
    report.update(numeric=num, categorical=cat)
    print(f"{report['rows']} participants, {report['predictors']} predictors, "
          f"prevalence {report['prevalence']:.1%} ({report['positives']} positive)")
    (out / "data_report.json").write_text(json.dumps(report, indent=2, default=str))
    table_one(X, y, num, cat).to_csv(out / "table1_characteristics.csv", index=False)

    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=cfg["cv"]["test_size"], stratify=y,
                                              random_state=seed)
    pre = preprocessor(num, cat)
    pos_w = float((y_tr == 0).sum() / max(1, (y_tr == 1).sum()))
    pipes = {n: pipeline(pre, m) for n, m in make_models(cfg["models"], seed, pos_w).items()}

    # ---------------------------------------------------------------- CV on the training set
    print("Repeated stratified cross-validation (training set):")
    cv = cross_validate_models(pipes, X_tr, y_tr, cfg["cv"]["folds"], cfg["cv"]["repeats"], seed)
    cv.round(4).to_csv(out / "cv_results.csv", index=False)

    # ---------------------------------------------------------------- test set
    test_rows, probs = [], {}
    for n, p in pipes.items():
        p.fit(X_tr, y_tr)
        probs[n] = p.predict_proba(X_te)[:, 1]
        test_rows.append({"model": n, **test_metrics(y_te, probs[n], seed=seed)})
    test = pd.DataFrame(test_rows).sort_values("roc_auc", ascending=False)
    test.round(4).to_csv(out / "test_results.csv", index=False)
    print("\nHeld-out test set:")
    print(test[["model", "roc_auc", "roc_auc_ci_low", "roc_auc_ci_high", "f1", "recall", "specificity"]]
          .round(3).to_string(index=False))

    # ---------------------------------------------------------------- plots
    fig, ax = plt.subplots(1, 3, figsize=(16, 5))
    for n, pr in probs.items():
        fpr, tpr, _ = roc_curve(y_te, pr)
        auc = test.set_index("model").loc[n, "roc_auc"]
        ax[0].plot(fpr, tpr, label=f"{n} (AUC={auc:.3f})")
        prec, rec, _ = precision_recall_curve(y_te, pr)
        ax[1].plot(rec, prec, label=n)
        fp, mp = calibration_curve(y_te, pr, n_bins=8, strategy="quantile")
        ax[2].plot(mp, fp, "o-", label=n)
    ax[0].plot([0, 1], [0, 1], "k--", lw=0.8); ax[0].set(xlabel="False positive rate", ylabel="True positive rate",
                                                          title="ROC curves (test set)")
    ax[1].set(xlabel="Recall", ylabel="Precision", title="Precision-recall (test set)")
    ax[2].plot([0, 1], [0, 1], "k--", lw=0.8); ax[2].set(xlabel="Predicted probability",
                                                         ylabel="Observed frequency", title="Calibration")
    for x in ax:
        x.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(out / "fig_roc_pr_calibration.png", dpi=200); plt.close(fig)

    best = cv.iloc[0]["model"] if cfg["explain"]["model"] == "best" else cfg["explain"]["model"]
    print(f"\nExplaining: {best}")
    fig, ax = plt.subplots(figsize=(4.5, 4))
    ConfusionMatrixDisplay.from_predictions(y_te, (probs[best] >= 0.5).astype(int), ax=ax, colorbar=False,
                                            display_labels=["No problem", "Respiratory problem"])
    ax.set_title(f"Confusion matrix - {best}")
    fig.tight_layout(); fig.savefig(out / "fig_confusion_matrix.png", dpi=200); plt.close(fig)

    # ---------------------------------------------------------------- explanations
    bp = pipes[best]
    perm = permutation_table(bp, X_te, y_te, seed=seed)
    perm.round(5).to_csv(out / "permutation_importance.csv", index=False)
    k = cfg["explain"]["top_features"]
    fig, ax = plt.subplots(figsize=(7, 0.35 * k + 1.5))
    t = perm.head(k)[::-1]
    ax.barh(t.feature, t.importance_mean, xerr=t.importance_sd, color="#4C72B0")
    ax.set(xlabel="Decrease in ROC-AUC when shuffled", title=f"Permutation importance - {best}")
    fig.tight_layout(); fig.savefig(out / "fig_permutation_importance.png", dpi=200); plt.close(fig)

    sv = shap_values(bp, X_tr, X_te, cfg["explain"]["shap_max_samples"], seed)
    if sv is not None:
        import shap
        vals, Xe, names = sv
        agg = aggregate_to_questions(vals, names, list(X.columns))
        agg.round(5).to_csv(out / "shap_importance_by_question.csv", index=False)
        pd.DataFrame(vals, columns=names).to_csv(out / "shap_values_test.csv", index=False)
        plt.figure()
        shap.summary_plot(vals, Xe, feature_names=names, max_display=k, show=False)
        plt.title(f"SHAP summary - {best}"); plt.tight_layout()
        plt.savefig(out / "fig_shap_beeswarm.png", dpi=200, bbox_inches="tight"); plt.close("all")
        fig, ax = plt.subplots(figsize=(7, 0.35 * k + 1.5))
        t = agg.head(k)[::-1]
        ax.barh(t.question, t.mean_abs_shap, color="#DD8452")
        ax.set(xlabel="mean |SHAP value|", title="Importance by survey question")
        fig.tight_layout(); fig.savefig(out / "fig_shap_by_question.png", dpi=200); plt.close(fig)
        # local explanation for the highest-risk test participant
        i = int(np.argmax(bp.predict_proba(X_te)[:, 1])) if len(Xe) == len(X_te) else 0
        order = np.argsort(-np.abs(vals[i]))[:10]
        pd.DataFrame({"feature": np.array(names)[order], "shap": vals[i][order]}).to_csv(
            out / "local_explanation_highest_risk.csv", index=False)

    import sklearn
    (out / "environment.json").write_text(json.dumps({"python": sys.version, "sklearn": sklearn.__version__,
                                                      "numpy": np.__version__, "pandas": pd.__version__,
                                                      "seed": seed, "best_model": best}, indent=2))
    print(f"\nAll outputs in {out.resolve()}")


if __name__ == "__main__":
    main()
