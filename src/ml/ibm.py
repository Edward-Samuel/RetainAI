"""Reproducible offline comparison on IBM Telco. No customer IDs in artifacts."""

import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from src.ml.models import fit, sigmoid
from train import metrics

DATA = Path("data/ibm.csv")
SHA = "16320c9c1ec72448db59aa0a26a0b95401046bef5d02fd3aeb906448e3055e91"
COLUMNS = [
    "tenure",
    "MonthlyCharges",
    "Contract",
    "InternetService",
    "OnlineSecurity",
    "TechSupport",
    "PhoneService",
    "PaperlessBilling",
    "PaymentMethod",
    "StreamingTV",
    "OnlineBackup",
    "DeviceProtection",
    "MultipleLines",
    "StreamingMovies",
]


def dataset():
    if hashlib.sha256(DATA.read_bytes()).hexdigest() != SHA:
        raise ValueError("Unexpected IBM CSV hash")
    with DATA.open() as f:
        rows = list(csv.DictReader(f))
    y = np.array([float(r["Churn"] == "Yes") for r in rows])
    rng = np.random.default_rng(42)
    parts = [[] for _ in range(3)]
    for label in [0, 1]:
        idx = rng.permutation(np.where(y == label)[0])
        for group, split in zip(
            parts, np.split(idx, [int(0.6 * len(idx)), int(0.8 * len(idx))])
        ):
            group.extend(split)
    return rows, y, [rng.permutation(i) for i in parts]


def preprocess(rows, train):
    schema = {}
    for k in COLUMNS[:2]:
        x = np.array([float(rows[i][k] or "nan") for i in train])
        schema[k] = [float(np.nanmedian(x)), float(np.nanstd(x))]
    for k in COLUMNS[2:]:
        schema[k] = sorted(set(rows[i][k] for i in train))
    return schema


def transform(rows, schema):
    cols = []
    for k in COLUMNS[:2]:
        median, scale = schema[k]
        cols.append([(float(r.get(k) or median) - median) / scale for r in rows])
    for k in COLUMNS[2:]:
        cols.extend([[float(r.get(k) == v) for r in rows] for v in schema[k]])
    return np.array(cols).T


def tree(x, y, depth, rng, forest):
    # CART regression splits over train-only quantile cut points.
    leaf = float(y.mean())
    if depth == 0 or len(x) < 40 or y.std() < 1e-6:
        return leaf
    cols = (
        rng.choice(x.shape[1], int(np.sqrt(x.shape[1])), replace=False)
        if forest
        else range(x.shape[1])
    )
    best = None
    gain = 0
    for j in cols:
        for cut in (
            np.unique(np.quantile(x[:, j], [0.15, 0.3, 0.5, 0.7, 0.85]))
            if j < 2
            else [0.5]
        ):
            left = x[:, j] <= cut
            n = left.sum()
            if min(n, len(x) - n) < 15:
                continue
            score = ((y[left].sum() - n * leaf) ** 2) * len(x) / (n * (len(x) - n))
            if score > gain:
                gain, best = score, (int(j), float(cut), left)
    if not best:
        return leaf
    j, cut, left = best
    return [j, cut, *[tree(x[m], y[m], depth - 1, rng, forest) for m in (left, ~left)]]


def predict(t, x):
    if isinstance(t, float):
        return np.full(len(x), t)
    j, cut, l, r = t
    m = x[:, j] <= cut
    p = np.empty(len(x))
    p[m] = predict(l, x[m])
    p[~m] = predict(r, x[~m])
    return p


def train_ensemble(x, y, forest):
    rng = np.random.default_rng(17)
    trees = []
    logits = np.zeros(len(y))
    for _ in range(60):
        if forest:
            idx = rng.integers(0, len(y), len(y))
            t = tree(x[idx], y[idx], 7, rng, True)
        else:
            t = tree(x, y - sigmoid(logits), 3, rng, False)
            logits += 0.6 * predict(t, x)
        trees.append(t)
    return trees


def evaluate():
    rows, y, (tr, val, te) = dataset()
    schema = preprocess(rows, tr)
    x = transform(rows, schema)
    report = dict(
        seed=42,
        sha256=SHA,
        sizes=list(map(len, (tr, val, te))),
        features=COLUMNS,
        prevalence=y[te].mean(),
        models={},
    )
    artifacts = {"schema": schema}
    for name in ["logistic", "forest", "boosted"]:
        if name == "logistic":
            w = fit(x[tr], y[tr, None], 1200).ravel()
            raw = x @ w[1:] + w[0]
            artifacts[name] = w.tolist()
        else:
            forest = name == "forest"
            trees = train_ensemble(x[tr], y[tr], forest)
            artifacts[name] = trees
            raw = sum(predict(t, x) for t in trees)
            if forest:
                p = np.clip(raw / len(trees), 0.001, 0.999)
                raw = np.log(p / (1 - p))
            else:
                raw *= 0.6
        a, b = fit(raw[val, None], y[val, None], 700).ravel()
        p = sigmoid(a + b * raw)

        def cost(c):
            return np.sum(
                3 * ((p[val] < c) & (y[val] == 1)) + ((p[val] >= c) & (y[val] == 0))
            )

        threshold = min(np.arange(0.05, 0.96, 0.01), key=cost)
        artifacts[name + "_calibration"] = [a, b, threshold]
        res = metrics(y[te], p[te], threshold)
        res.update(threshold=threshold, calibration=[], by_contract={})
        for i in range(10):
            idx = te[(p[te] * 10).astype(int) == i]
            if len(idx):
                res["calibration"].append([p[idx].mean(), y[idx].mean(), len(idx)])
        for contract in schema["Contract"]:
            idx = [i for i in te if rows[i]["Contract"] == contract]
            res["by_contract"][contract] = dict(
                n=len(idx),
                brier=np.mean((y[idx] - p[idx]) ** 2),
                observed=y[idx].mean(),
                predicted=p[idx].mean(),
            )
        report["models"][name] = res
        print(name, res["average_precision"])
    Path("data/ibm_models.json").write_text(json.dumps(artifacts))
    report["version"] = hashlib.sha256(
        Path("data/ibm_models.json").read_bytes()
    ).hexdigest()[:12]
    Path("evals/ibm.json").write_text(json.dumps(report, indent=2))
    svg = '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 520 390"><rect width="520" height="390" fill="white"/><text x="32" y="25">Observed churn vs predicted probability</text><path d="M40 44V350H340 M40 350L340 50" fill="none" stroke="#aaa"/>'
    for i, (name, model) in enumerate(report["models"].items()):
        color = ["#087568", "#b33b47", "#6950bd"][i]
        pts = " ".join(
            f"{40 + 300 * p},{350 - 300 * y}" for p, y, n in model["calibration"]
        )
        svg += f'<polyline points="{pts}" fill="none" stroke="{color}" stroke-width="2"/><text x="370" y="{80 + i * 23}" fill="{color}">{name}</text>'
    Path("evals/calibration.svg").write_text(
        svg
        + '<text x="28" y="368">0</text><text x="335" y="368">1</text><text x="20" y="55">1</text></svg>'
    )


if __name__ == "__main__":
    evaluate()
