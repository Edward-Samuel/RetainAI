import os
from functools import lru_cache
from threading import Lock

from qdrant_client import QdrantClient, models

from src.ml.models import INTENTS, words

POLICIES = {
    "Billing": (
        "Billing §3",
        "Compare the current invoice with the previous bill and explain any changes before suggesting a plan.",
    ),
    "Cancellation": (
        "Cancellation §2",
        "Confirm the request and explain alternatives. Only the account team can complete a cancellation.",
    ),
    "Retention": (
        "Retention §4",
        "Monthly subscribers may compare lower-cost plans. For cancellation or retention requests, high-risk customers with 6+ months and a bill up to $150 may qualify for 10% off one month with supervisor approval.",
    ),
    "Refund": (
        "Refunds §1",
        "Refer refund requests to a supervisor for review. Do not promise a credit.",
    ),
    "Service": (
        "Connectivity §2",
        "Check local service status and explain any confirmed outages before troubleshooting.",
    ),
}


COLLECTION = "retain_policy_v1"
VOCAB = sorted(set(words(" ".join(INTENTS.values()))))
LOCK = Lock()


def vector(terms):
    return [float(t in terms) for t in VOCAB]


@lru_cache
def index(url):
    client = (
        QdrantClient(url=url, timeout=2, check_compatibility=False)
        if url
        else QdrantClient(":memory:")
    )
    if not client.collection_exists(COLLECTION):
        client.create_collection(
            COLLECTION,
            vectors_config=models.VectorParams(
                size=len(VOCAB), distance=models.Distance.COSINE
            ),
        )
    client.upsert(
        COLLECTION,
        points=[
            models.PointStruct(
                id=i,
                vector=vector(set(words(INTENTS[k]))),
                payload={"topic": k, "source": source, "version": "v1", "text": text},
            )
            for i, (k, (source, text)) in enumerate(POLICIES.items())
        ],
        wait=True,
    )
    return client


def retrieve(message, intent, *, local_only=False):
    terms = set(words(message))
    if not terms.intersection(VOCAB):
        return []
    if intent in ("Billing", "Cancellation"):
        terms.add("discount")
    with LOCK:
        hits = (
            index(None if local_only else os.getenv("QDRANT_URL"))
            .query_points(
                COLLECTION,
                query=vector(terms),
                limit=len(POLICIES),
                score_threshold=0.001,
                with_payload=True,
            )
            .points
        )
    evidence = []
    for hit in hits:
        payload = hit.payload
        topic = payload.get("topic")
        if (
            topic not in POLICIES
            or POLICIES[topic] != (payload.get("source"), payload.get("text"))
            or payload.get("version") != "v1"
        ):
            raise ValueError("Unexpected policy revision")
        evidence.append(
            dict(
                topic=topic,
                source=payload["source"],
                version="v1",
                text=payload["text"],
                score=round(float(hit.score), 4),
            )
        )
    return evidence
