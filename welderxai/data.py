"""Loading, cleaning and outcome construction for the welder health survey."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import yaml

POSITIVE_WORDS = {"yes", "y", "true", "1", "present", "positive", "have", "has"}


def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def read_table(path: str, sheet=0) -> pd.DataFrame:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"{p} not found. Put the dataset there (see data/README.md).")
    # keep answers such as "None" (e.g. no education / no PPE) instead of pandas' default NA parsing
    na = dict(keep_default_na=False, na_values=["", "NA", "N/A", "n/a", "NaN", "nan", "#N/A", "-", "?"])
    df = pd.read_excel(p, sheet_name=sheet, **na) if p.suffix.lower() in (".xlsx", ".xls") else pd.read_csv(p, **na)
    df.columns = [" ".join(str(c).split()) for c in df.columns]          # tidy whitespace in names
    for c in df.select_dtypes(include="object"):
        df[c] = df[c].astype(str).str.strip().replace({"nan": np.nan, "": np.nan, "NaN": np.nan})
    return df


def to_binary(s: pd.Series, positive=None) -> pd.Series:
    if positive is not None:
        return (s.astype(str).str.strip().str.lower() == str(positive).strip().lower()).astype(int).where(s.notna())
    if pd.api.types.is_numeric_dtype(s):
        return (s > 0).astype(int).where(s.notna())
    return s.astype(str).str.strip().str.lower().isin(POSITIVE_WORDS).astype(int).where(s.notna())


def build_dataset(cfg: dict):
    """Return X (DataFrame of predictors), y (0/1 Series) and a report dict."""
    d = cfg["data"]
    df = read_table(d["path"], d.get("sheet", 0))
    report = {"rows_raw": len(df), "cols_raw": df.shape[1]}

    if d.get("target_any_of"):
        cols = d["target_any_of"]
        missing = [c for c in cols if c not in df]
        if missing:
            raise KeyError(f"target_any_of columns not found: {missing}")
        parts = pd.concat([to_binary(df[c], d.get("positive_label")) for c in cols], axis=1)
        y = parts.max(axis=1, skipna=True)
        y[parts.isna().all(axis=1)] = np.nan
        used_for_target = list(cols)
        report["target"] = "any of: " + ", ".join(cols)
    else:
        t = d.get("target")
        if not t:
            raise ValueError("Set data.target (or data.target_any_of) in the config. "
                             "Run scripts/inspect_data.py to list the columns.")
        if t not in df:
            raise KeyError(f"target column '{t}' not found. Columns: {list(df.columns)}")
        y = to_binary(df[t], d.get("positive_label"))
        used_for_target = [t]
        report["target"] = t

    keep = y.notna()
    df, y = df[keep].reset_index(drop=True), y[keep].astype(int).reset_index(drop=True)
    drop = set(used_for_target) | set(d.get("drop", [])) | set(d.get("leakage", []))
    X = df.drop(columns=[c for c in df.columns if c in drop])

    miss = X.isna().mean()
    too_missing = list(miss[miss > d.get("max_missing", 0.4)].index)
    constant = [c for c in X if X[c].nunique(dropna=True) <= 1]
    X = X.drop(columns=too_missing + constant)

    report.update(rows=len(X), predictors=X.shape[1], positives=int(y.sum()),
                  prevalence=float(y.mean()), dropped_missing=too_missing, dropped_constant=constant,
                  dropped_config=sorted(drop))
    return X, y, report


def split_types(X: pd.DataFrame, max_levels: int = 10):
    num, cat = [], []
    for c in X.columns:
        if pd.api.types.is_numeric_dtype(X[c]) and X[c].nunique(dropna=True) > max_levels:
            num.append(c)
        else:
            cat.append(c)
    return num, cat
