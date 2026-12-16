"""Export reviewed feedback for offline analysis only. Never include message text."""

import json
from pathlib import Path

from apps.api.main import database


def rows(db):
    for r in db.execute(
        "SELECT decision,feedback FROM cases WHERE status='Closed' AND feedback IS NOT NULL"
    ):
        d = json.loads(r["decision"])
        f = json.loads(r["feedback"])
        if d["approval_status"] != "Approved" or f["decision_id"] != d["decision_id"]:
            continue
        yield dict(
            versions=d["versions"],
            intent=d["intent"],
            sentiment=d["sentiment"],
            risk_band=d["risk"]["band"],
            eligible=[a["name"] for a in d["eligible_actions"]],
            proposal=d["recommendation"],
            rating=f["rating"],
            outcome=f["outcome"],
            propensity=1.0,
        )


if __name__ == "__main__":
    with database() as db:
        Path("evals/feedback.jsonl").write_text(
            "".join(json.dumps(row) + "\n" for row in rows(db))
        )
