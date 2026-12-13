"""List the columns of the dataset with type, missing values and example values,
to help fill in data.target / drop / leakage in the config.

    python scripts/inspect_data.py --config configs/default.yaml
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from welderxai.data import load_config, read_table  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--config", default=str(ROOT / "configs" / "default.yaml"))
a = ap.parse_args()
cfg = load_config(a.config)
df = read_table(cfg["data"]["path"], cfg["data"].get("sheet", 0))
print(f"{len(df)} rows x {df.shape[1]} columns\n")
rows = []
for c in df.columns:
    vc = df[c].value_counts(dropna=True)
    rows.append({"column": c, "dtype": str(df[c].dtype), "missing_%": round(100 * df[c].isna().mean(), 1),
                 "levels": df[c].nunique(), "examples": ", ".join(map(str, vc.index[:4]))})
pd.set_option("display.max_colwidth", 60, "display.width", 200)
print(pd.DataFrame(rows).to_string(index=False))
