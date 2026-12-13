"""Generate a SYNTHETIC welder-survey file for testing the pipeline end to end.

The column names and effects are invented for testing only; they are not the
real survey and must not be used for any result in the paper.

    python scripts/make_synthetic_data.py --n 600 --out data/synthetic_welders.xlsx
    python scripts/run_all.py --config configs/synthetic.yaml
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def make(n=600, seed=7):
    rng = np.random.default_rng(seed)
    age = rng.integers(16, 60, n)
    years = np.clip(rng.gamma(2.5, 3.5, n), 0.5, age - 14).round(1)
    hours = rng.choice([6, 8, 10, 12], n, p=[0.15, 0.4, 0.3, 0.15])
    ppe = rng.choice(["Never", "Sometimes", "Always"], n, p=[0.45, 0.4, 0.15])
    mask = rng.choice(["No", "Cloth", "Respirator"], n, p=[0.55, 0.35, 0.10])
    vent = rng.choice(["Poor", "Moderate", "Good"], n, p=[0.4, 0.4, 0.2])
    smoke = rng.choice(["No", "Yes"], n, p=[0.45, 0.55])
    wtype = rng.choice(["Arc", "Gas", "MIG", "TIG"], n, p=[0.55, 0.2, 0.15, 0.10])
    edu = rng.choice(["None", "Primary", "Secondary", "Higher"], n, p=[0.2, 0.45, 0.3, 0.05])
    training = rng.choice(["No", "Yes"], n, p=[0.7, 0.3])
    logit = (-3.2 + 0.09 * years + 0.18 * (hours - 8) + 0.9 * (smoke == "Yes")
             + 0.8 * (vent == "Poor") + 0.3 * (vent == "Moderate") + 0.7 * (mask == "No")
             - 0.6 * (mask == "Respirator") + 0.5 * (ppe == "Never") + 0.4 * (wtype == "Arc")
             - 0.3 * (training == "Yes") + 0.01 * (age - 30))
    resp = rng.random(n) < 1 / (1 + np.exp(-logit))
    cough = np.where(resp, rng.random(n) < 0.7, rng.random(n) < 0.1)
    df = pd.DataFrame({"Serial No": np.arange(1, n + 1), "Age": age, "Years of welding": years,
                       "Working hours per day": hours, "Education": edu, "Type of welding": wtype,
                       "Use of PPE": ppe, "Mask type": mask, "Workplace ventilation": vent,
                       "Smoking": smoke, "Safety training": training,
                       "Persistent cough": np.where(cough, "Yes", "No"),
                       "Respiratory problem": np.where(resp, "Yes", "No")})
    for c in ["Education", "Mask type", "Years of welding"]:
        df.loc[rng.random(n) < 0.04, c] = np.nan
    return df


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=600)
    ap.add_argument("--out", default="data/synthetic_welders.xlsx")
    a = ap.parse_args()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    make(a.n).to_excel(a.out, index=False)
    print("Synthetic data written to", a.out)
