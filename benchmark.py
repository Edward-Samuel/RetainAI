"""Small deterministic regression suite. Run from the repository root."""

import csv
import json
import platform
from pathlib import Path
from time import perf_counter

import numpy as np

from apps.api.schemas import Customer
from src.agents.workflow import MODEL, analyze
from src.ml.models import classify, risk

requests = json.loads(Path("evals/requests.json").read_text())
with open("data/customers.csv") as f:
    customers = [Customer.model_validate(c).model_dump() for c in csv.DictReader(f)]
hits = abstain = count = expected = 0
latency = []
inference = []
review = []


def macro(pairs):
    scores = []
    for k in sorted(set(a for a, _ in pairs)):
        tp = sum(a == b == k for a, b in pairs)
        scores.append(
            2 * tp / (sum(a == k for a, b in pairs) + sum(b == k for a, b in pairs))
        )
    return float(np.mean(scores))


sentiments = [
    (label, classify(msg, MODEL)["sentiment"])
    for label, group in json.loads(Path("evals/sentiment.json").read_text()).items()
    for msg in group
]
intents = []
for part in ["requests", "holdout"]:
    requests = json.loads(Path("evals/" + part + ".json").read_text())
    for topic, messages in requests.items():
        for msg in messages:
            c = customers[count % len(customers)]
            start = perf_counter()
            risk(c, MODEL)
            inference.append((perf_counter() - start) * 1000)
            d, t = analyze(c, msg, True)
            if part == "holdout":
                intents.append((topic, d["intent"]))
            review.append(
                dict(
                    message=msg,
                    expected=topic,
                    draft=d["draft"],
                    action=d["recommendation"],
                    citations=d.get("citations", []),
                    evidence=d["evidence"],
                    supported=None,
                )
            )
            latency.append(t["latency_ms"])
            count += 1
            if topic != "Unknown":
                expected += 1
                hits += topic in [e["topic"] for e in d["evidence"]]
            else:
                abstain += d["recommendation"] == "Escalate" and not d["evidence"]
cpu = platform.machine()
if Path("/proc/cpuinfo").exists():
    cpu = next(
        (
            line.split(":")[-1].strip()
            for line in Path("/proc/cpuinfo").read_text().splitlines()
            if line.startswith("model name")
        ),
        cpu,
    )
report = dict(
    cpu=cpu,
    batch_size=1,
    model=MODEL["version"],
    requests=count,
    holdout_intent_macro_f1=macro(intents),
    sentiment_macro_f1=macro(sentiments),
    first_50_graph_p95_ms=np.percentile(latency[:50], 95),
    first_50_risk_p95_ms=np.percentile(inference[:50], 95),
    source_recall=hits / expected,
    unknown_abstention=abstain / (count - expected),
)
Path("evals/benchmark.json").write_text(json.dumps(report, indent=2))
Path("evals/review.jsonl").write_text("".join(json.dumps(row) + "\n" for row in review))
print(report)
