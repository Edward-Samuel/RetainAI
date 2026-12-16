"""Optional isolated research environment. IBM CSV must match the reference hash."""

import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import optuna
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from src.ml.ibm import COLUMNS, SHA, dataset


def train():
    rows, y, (tr, val, te) = dataset()
    x = pd.DataFrame(rows)[COLUMNS]
    x[COLUMNS[:2]] = x[COLUMNS[:2]].apply(pd.to_numeric, errors="coerce")

    def build(params):
        features = ColumnTransformer(
            [
                (
                    "numeric",
                    make_pipeline(SimpleImputer(strategy="median"), StandardScaler()),
                    COLUMNS[:2],
                ),
                (
                    "categories",
                    make_pipeline(
                        SimpleImputer(strategy="most_frequent"),
                        OneHotEncoder(handle_unknown="ignore"),
                    ),
                    COLUMNS[2:],
                ),
            ]
        )
        return make_pipeline(
            features, XGBClassifier(random_state=42, n_jobs=2, **params)
        )

    def objective(trial):
        params = dict(
            max_depth=trial.suggest_int("max_depth", 2, 6),
            learning_rate=trial.suggest_float("learning_rate", 0.02, 0.2, log=True),
            n_estimators=trial.suggest_int("n_estimators", 40, 180),
            reg_lambda=trial.suggest_float("reg_lambda", 0.1, 10, log=True),
        )
        return cross_val_score(
            build(params),
            x.iloc[tr],
            y[tr],
            cv=StratifiedKFold(4, shuffle=True, random_state=42),
            scoring="average_precision",
        ).mean()

    study = optuna.create_study(
        direction="maximize", sampler=optuna.samplers.TPESampler(seed=42)
    )
    study.optimize(objective, n_trials=15)
    model = build(study.best_params).fit(x.iloc[tr], y[tr])

    def score(i):
        return model.predict_proba(x.iloc[i])[:, 1, None]

    cal = LogisticRegression().fit(score(val), y[val])
    v = cal.predict_proba(score(val))[:, 1]
    threshold = min(
        np.arange(0.05, 0.96, 0.01),
        key=lambda t: (
            3 * np.sum((v < t) & (y[val] == 1)) + np.sum((v >= t) & (y[val] == 0))
        ),
    )
    p = cal.predict_proba(score(te))[:, 1]
    report = dict(
        sha256=SHA,
        cv=study.best_value,
        params=study.best_params,
        threshold=threshold,
        average_precision=average_precision_score(y[te], p),
        roc_auc=roc_auc_score(y[te], p),
        brier=brier_score_loss(y[te], p),
        recall=recall_score(y[te], p >= threshold),
        f1=f1_score(y[te], p >= threshold),
    )
    joblib.dump((model, cal, threshold), "data/xgb.joblib")
    report["version"] = hashlib.sha256(
        Path("data/xgb.joblib").read_bytes()
    ).hexdigest()[:12]
    Path("evals/xgb.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    train()
