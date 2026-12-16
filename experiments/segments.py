"""Exploratory segmentation on standardized training features only."""

import json
from pathlib import Path

import numpy as np

from src.ml.ibm import dataset, preprocess, transform


def kmeans(x, k, seed):
    rng = np.random.default_rng(seed)
    centers = x[rng.choice(len(x), k, replace=False)]
    for _ in range(60):
        labels = np.argmin(((x[:, None] - centers) ** 2).sum(2), axis=1)
        new = np.stack(
            [
                x[labels == i].mean(0) if np.any(labels == i) else centers[i]
                for i in range(k)
            ]
        )
        if np.allclose(new, centers):
            break
        centers = new
    return labels


def experiment():
    rows, y, (tr, _, _) = dataset()
    x = transform(rows, preprocess(rows, tr))[tr]
    x = (x - x.mean(0)) / np.maximum(x.std(0), 1e-6)
    sample = np.random.default_rng(32).choice(len(x), 500, replace=False)
    dist = np.sqrt(
        np.maximum(
            (x[sample] ** 2).sum(1)[:, None] + (x**2).sum(1) - 2 * x[sample] @ x.T, 0
        )
    )
    report = {}
    for k in [2, 3, 4, 5, 6]:
        labels = kmeans(x, k, 42)
        other = kmeans(x, k, 43)
        groups = labels[sample]
        a = np.array(
            [
                row[labels == g].sum() / max(1, (labels == g).sum() - 1)
                for row, g in zip(dist, groups)
            ]
        )
        b = np.array(
            [
                min(row[labels == j].mean() for j in range(k) if j != g)
                for row, g in zip(dist, groups)
            ]
        )

        def pairs(z):
            return z[sample, None] == z[None, sample]

        agree = (pairs(labels) == pairs(other))[np.triu_indices(len(sample), 1)].mean()
        report[k] = dict(
            silhouette=float(((b - a) / np.maximum(a, b)).mean()),
            pair_agreement=agree,
            sizes=np.bincount(labels).tolist(),
        )
    Path("evals/segments.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    experiment()
