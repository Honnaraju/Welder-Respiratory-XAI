import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from welderxai.data import build_dataset, to_binary  # noqa: E402
import make_synthetic_data  # noqa: E402


def _cfg(tmp, **data):
    path = tmp / "w.xlsx"
    make_synthetic_data.make(300).to_excel(path, index=False)
    d = {"path": str(path), "sheet": 0, "target": "Respiratory problem", "positive_label": "Yes",
         "target_any_of": [], "drop": ["Serial No"], "leakage": ["Persistent cough"], "max_missing": 0.4,
         "categorical_max_levels": 10}
    d.update(data)
    return {"data": d, "cv": {"test_size": 0.25, "folds": 3, "repeats": 1, "seed": 1},
            "models": ["logistic_regression", "random_forest"],
            "explain": {"model": "best", "shap_max_samples": 50, "top_features": 8},
            "output_dir": str(tmp / "out")}


def test_to_binary():
    assert to_binary(pd.Series(["Yes", "no", " YES ", None])).tolist()[:3] == [1, 0, 1]
    assert to_binary(pd.Series([0, 2, 1])).tolist() == [0, 1, 1]
    assert to_binary(pd.Series(["Present", "Absent"]), positive="present").tolist() == [1, 0]


def test_build_dataset_excludes_target_and_leakage(tmp_path):
    X, y, rep = build_dataset(_cfg(tmp_path))
    assert "Respiratory problem" not in X and "Persistent cough" not in X and "Serial No" not in X
    assert set(np.unique(y)) == {0, 1} and len(X) == len(y) == 300


def test_target_any_of(tmp_path):
    cfg = _cfg(tmp_path, target=None, target_any_of=["Respiratory problem", "Persistent cough"], leakage=[])
    X, y, rep = build_dataset(cfg)
    assert "Persistent cough" not in X and y.mean() > 0


def test_full_run(tmp_path):
    cfg = _cfg(tmp_path)
    p = tmp_path / "c.yaml"
    p.write_text(yaml.safe_dump(cfg))
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "run_all.py"), "--config", str(p)],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-2000:]
    out = Path(cfg["output_dir"])
    for f in ("cv_results.csv", "test_results.csv", "table1_characteristics.csv",
              "permutation_importance.csv", "fig_roc_pr_calibration.png"):
        assert (out / f).exists(), f
    test = pd.read_csv(out / "test_results.csv")
    assert test.roc_auc.max() > 0.6
