"""Compare recommendation allocation within eligible synthetic subgroups."""

import gzip
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np


def report():
    w = np.array(json.loads(Path("data/model.json").read_text())["bandit"])
    counts = defaultdict(Counter)
    with gzip.open("evals/interactions.jsonl.gz", "rt") as f:
        for line in f:
            row = json.loads(line)
            allowed = row["allowed"]
            best = max(allowed, key=lambda i: w[i] @ row["context"])
            for name in (
                "tenure_under_12" if row["context"][2] * 72 < 12 else "tenure_12_plus",
                "bill_under_90" if row["context"][3] * 160 < 90 else "bill_90_plus",
            ):
                counts[name].update(
                    total=1, eligible=int(2 in allowed), offered=int(best == 2)
                )
    return {
        k: dict(**v, rate_among_eligible=v["offered"] / max(1, v["eligible"]))
        for k, v in counts.items()
    }


if __name__ == "__main__":
    Path("evals/allocation.json").write_text(json.dumps(report(), indent=2))
