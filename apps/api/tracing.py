import os
import uuid
from datetime import datetime, timedelta, timezone

import httpx


def export(trace, rating=None):
    url = os.getenv("LANGFUSE_BASE_URL", "").rstrip("/")
    if not url:
        return "Local only"
    now = datetime.now(timezone.utc).isoformat()
    tid = trace["trace_id"]

    def event(kind, body):
        return dict(id=uuid.uuid4().hex, type=kind, timestamp=now, body=body)

    def score(name, value):
        return event(
            "score-create",
            dict(id=uuid.uuid4().hex, traceId=tid, name=name, value=value),
        )

    batch = (
        [score(rating.lower(), 1)]
        if rating
        else [
            event(
                "trace-create",
                dict(id=tid, name="retention-analysis", metadata=trace, timestamp=now),
            ),
            score("evidence-present", trace["evidence_present"]),
            score("policy-adherence", trace["policy_adherence"]),
            score("citations-valid", trace["citations_valid"]),
        ]
    )
    if not rating:
        for name in ("risk_ms", "text_ms", "retrieval_ms", "generation_ms"):
            if trace[name] is not None:
                start = (
                    datetime.fromisoformat(now) - timedelta(milliseconds=trace[name])
                ).isoformat()
                generation = (
                    name == "generation_ms"
                    and trace["generation"].get("attempts", 0) > 0
                )
                extras = (
                    dict(
                        model=trace["generation"]["requested_model"],
                        usageDetails={"total": trace["tokens"]},
                        costDetails={"total": trace["cost"]},
                    )
                    if generation
                    else {}
                )
                batch.append(
                    event(
                        "generation-create" if generation else "span-create",
                        dict(
                            id=uuid.uuid4().hex[:16],
                            traceId=tid,
                            name=name[:-3],
                            startTime=start,
                            endTime=now,
                            metadata=trace["versions"],
                            **extras,
                        ),
                    )
                )
    try:
        response = httpx.post(
            url + "/api/public/ingestion",
            json=dict(batch=batch),
            auth=(os.environ["LANGFUSE_PUBLIC_KEY"], os.environ["LANGFUSE_SECRET_KEY"]),
            timeout=2,
        )
        response.raise_for_status()
        if response.json().get("errors"):
            return "Export failed"
        return "Exported"
    except Exception:
        return "Export failed"
