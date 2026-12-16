"""Frozen compact transformer centroid classifier against the same text holdouts."""

import json
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

from src.ml.models import INTENTS, SENTIMENT


def evaluate(encoder, classes, file):
    labels = list(classes)
    data = json.loads(Path(file).read_text())
    examples = [(label, t) for label, texts in data.items() for t in texts]
    centers = np.stack(
        [
            encoder.encode(terms.split(), normalize_embeddings=True).mean(0)
            for terms in classes.values()
        ]
    )
    centers /= np.linalg.norm(centers, axis=1, keepdims=True)
    scores = (
        encoder.encode([t for _, t in examples], normalize_embeddings=True) @ centers.T
    )
    predicted = [
        labels[s.argmax()] if "Unknown" not in data or s.max() >= 0.25 else "Unknown"
        for s in scores
    ]
    truth = [k for k, _ in examples]
    return float(
        np.mean(
            [
                2
                * sum(a == b == k for a, b in zip(predicted, truth))
                / (truth.count(k) + predicted.count(k))
                for k in data
            ]
        )
    )


if __name__ == "__main__":
    name = "sentence-transformers/all-MiniLM-L6-v2"
    encoder = SentenceTransformer(name, device="cpu", trust_remote_code=False)
    report = {
        "model": name,
        "intent_macro_f1": evaluate(encoder, INTENTS, "evals/holdout.json"),
        "sentiment_macro_f1": evaluate(encoder, SENTIMENT, "evals/sentiment.json"),
    }
    Path("evals/transformer.json").write_text(json.dumps(report, indent=2))
