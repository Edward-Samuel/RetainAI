"""Score an independently annotated copy of evals/review.jsonl."""

import json
import sys
from pathlib import Path


def score(path):
    rows = [json.loads(s) for s in Path(path).read_text().splitlines()]
    reference = [
        json.loads(s) for s in Path("evals/review.jsonl").read_text().splitlines()
    ]
    if len(rows) != 100 or len(rows) != len(reference):
        raise ValueError("Expected all 100 reviews")
    for row, expected in zip(rows, reference):
        if type(row.get("supported")) != bool or row | dict(supported=None) != expected:
            raise ValueError(
                "Use boolean supported labels and preserve all other fields"
            )
    return sum(row["supported"] for row in rows) / len(rows)


if __name__ == "__main__":
    print(score(sys.argv[1]))
