"""Preprocessing and model zoo."""
from __future__ import annotations

from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC


def preprocessor(num_cols, cat_cols) -> ColumnTransformer:
    num = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
    cat = Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                    ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))])
    return ColumnTransformer([("num", num, num_cols), ("cat", cat, [c for c in cat_cols])],
                             verbose_feature_names_out=False)


def make_models(names, seed: int, pos_weight: float = 1.0) -> dict:
    zoo = {
        "logistic_regression": lambda: LogisticRegression(max_iter=5000, class_weight="balanced", C=1.0),
        "random_forest": lambda: RandomForestClassifier(n_estimators=500, min_samples_leaf=2,
                                                        class_weight="balanced_subsample", random_state=seed,
                                                        n_jobs=-1),
        "gradient_boosting": lambda: GradientBoostingClassifier(n_estimators=300, learning_rate=0.05,
                                                                max_depth=3, subsample=0.8, random_state=seed),
        "svm": lambda: CalibratedClassifierCV(SVC(kernel="rbf", C=1.0, class_weight="balanced", random_state=seed),
                                             method="sigmoid", cv=5, ensemble=False),
        "knn": lambda: KNeighborsClassifier(n_neighbors=15, weights="distance"),
    }
    try:
        from xgboost import XGBClassifier
        zoo["xgboost"] = lambda: XGBClassifier(n_estimators=400, learning_rate=0.05, max_depth=4, subsample=0.8,
                                               colsample_bytree=0.8, scale_pos_weight=pos_weight,
                                               eval_metric="logloss", random_state=seed, n_jobs=-1)
    except ImportError:
        pass
    out = {}
    for n in names:
        if n in zoo:
            out[n] = zoo[n]()
        elif n == "xgboost":
            print("xgboost not installed - skipped")
        else:
            raise ValueError(f"unknown model {n}")
    return out


def pipeline(pre, model) -> Pipeline:
    from sklearn.base import clone
    return Pipeline([("pre", clone(pre)), ("model", model)])
