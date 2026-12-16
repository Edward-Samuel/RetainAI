import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

from src.ml.models import INTENTS, SENTIMENT, expanded, fit, sigmoid, text_fit
from src.rl.bandit import simulate


def metrics(y, p, threshold=0.5):
    ranks = np.argsort(-p)
    t = y[ranks].cumsum()
    f = np.arange(1, len(y) + 1) - t
    ends = np.r_[p[ranks][1:] != p[ranks][:-1], True]
    t, f = t[ends], f[ends]
    precision = t / (t + f)
    recall = t / t[-1]
    pred = p >= threshold
    tp = y[pred].sum()
    return dict(
        average_precision=float((precision * np.diff(np.r_[0, recall])).sum()),
        roc_auc=float(np.trapezoid(np.r_[0, recall], np.r_[0, f / f[-1]])),
        brier=float(np.mean((p - y) ** 2)),
        recall=float(tp / y.sum()),
        f1=float(2 * tp / (pred.sum() + y.sum())),
    )


def train():
    rng = np.random.default_rng(42)
    x = np.column_stack(
        [
            rng.integers(1, 73, 6000) / 36,
            rng.integers(30, 161, 6000) / 80,
            rng.integers(2, size=6000),
            rng.integers(6, size=6000) / 2,
        ]
    )
    y = (
        rng.random(len(x))
        < sigmoid(
            -2
            - x[:, 0]
            - 0.6 * x[:, 1]
            - 0.5 * x[:, 2]
            + x[:, 3]
            + 2.6 * x[:, 1] * x[:, 2]
        )
    ).astype(float)
    report = dict(
        seed=42,
        sha256=hashlib.sha256(x.tobytes() + y.tobytes()).hexdigest(),
        majority_ap=y[4800:].mean(),
    )
    for name, z in [("logistic", x), ("interaction", expanded(x))]:
        w = fit(z[:4800], y[:4800, None], 1800).ravel()
        report[name] = metrics(y[4800:], sigmoid(w[0] + z[4800:] @ w[1:]))
    model = dict(
        weights=w.tolist(),
        mean=x[:4800].mean(0).tolist(),
        pair=float(z[:4800, -1].mean()),
        intent=text_fit(INTENTS),
        sentiment=text_fit(SENTIMENT),
    )
    bandit = np.zeros((4, 10))
    logs = simulate(12, 25000, bandit, True)
    with gzip.GzipFile("evals/interactions.jsonl.gz", "wb", mtime=0) as file:
        for row in logs:
            file.write((json.dumps(row) + "\n").encode())
    model["bandit"] = bandit.tolist()
    for label, effect in [("base", 1.0), ("weak_offer", 0.3)]:
        runs = np.array(
            [simulate(seed, 2000, bandit, effect=effect) for seed in range(100, 110)]
        )
        report[label] = {
            k: dict(
                mean=v.mean(0).tolist(),
                ci95=(2.262 * v.std(0, ddof=1) / np.sqrt(10)).tolist(),
            )
            for k, v in zip(
                ["bandit", "rules", "random", "lift_vs_rules"],
                [*runs.transpose(1, 0, 2), runs[:, 0] - runs[:, 1]],
            )
        }
    model["version"] = hashlib.sha256(json.dumps(model).encode()).hexdigest()[:12]
    report["version"] = model["version"]
    Path("data/model.json").write_text(json.dumps(model))
    Path("evals/report.json").write_text(json.dumps(report, indent=2))
    print(report["interaction"], report["base"]["lift_vs_rules"])


if __name__ == "__main__":
    train()
