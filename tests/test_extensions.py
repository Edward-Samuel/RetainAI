import json
from pathlib import Path

import httpx
import numpy as np
import pytest
from fastapi import HTTPException

from apps.api import main, policy
from apps.crm_mcp import dispatch
from src.agents import drafting, workflow
from src.ml.ibm import dataset, transform
from src.rag.policies import retrieve
from src.rl.dqn import Simulator, evaluate, masked, train

C = dict(tenure=14, monthly=119, contract="monthly", complaints=4)


def test_qdrant():
    hits = retrieve("My bill went up and I may cancel", "Cancellation")
    assert {h["topic"] for h in hits} == {"Cancellation", "Retention", "Billing"}
    assert all(h["score"] > 0 for h in hits)
    assert not retrieve("xyz", "Unknown")


@pytest.mark.parametrize("mode", ["ok", "invalid", "timeout"])
def test_generation(monkeypatch, mode):
    for k, v in dict(
        LLM_MODEL="small",
        LLM_REVIEW_MODEL="review",
        LLM_BASE_URL="http://localhost:9999/v1",
    ).items():
        monkeypatch.setenv(k, v)
    requests = []

    def post(url, **kw):
        requests.append(kw["json"])
        if mode == "timeout":
            raise httpx.ReadTimeout("timeout")
        content = json.loads(kw["json"]["messages"][1]["content"])
        out = {
            "draft": drafting.OPENERS[1] + " " + content["body"]
            if mode == "ok"
            else "You will get 99% off",
            "citations": content["citations"],
        }
        return httpx.Response(
            200,
            request=httpx.Request("POST", url),
            json=dict(
                usage={"total_tokens": 35},
                choices=[dict(message=dict(content=json.dumps(out)))],
            ),
        )

    monkeypatch.setattr(drafting.httpx, "post", post)
    d, t = workflow.analyze(C, "Please cancel john@example.org", True)
    assert len(requests) == (2 if mode == "timeout" else 1)
    assert "john" not in json.dumps(requests)
    assert requests[0]["model"] == "review"
    assert "99%" not in d["draft"] and d["restricted"]
    assert bool(t["generation"]["fallback"]) == (mode != "ok")
    if mode == "ok":
        assert t["tokens"] == 35 and d["draft"].startswith("Thank you")
    workflow.analyze(C, "cancel", False)
    assert len(requests) == (2 if mode == "timeout" else 1)


def test_review_and_limits(tmp_path, monkeypatch):
    monkeypatch.setattr(main, "DB", str(tmp_path / "policy.db"))
    main.initialize()
    d = main.detail(1048, "agent")["decision"]
    revised = main.revise(
        1048, main.Revision(decision_id=d["decision_id"], opening=1, closing=1), "agent"
    )
    assert revised["decision"]["draft"].startswith("Thank you")
    proposal = policy.Proposal(revision=1, discount=False)
    with pytest.raises(HTTPException):
        main.propose(proposal, "agent")
    main.propose(proposal, "admin")
    review = main.ReviewPolicy(proposal=proposal, approve=True)
    with pytest.raises(HTTPException):
        main.resolve(review, "admin")
    current = main.resolve(review, "supervisor")
    assert current["revision"] == 2
    with pytest.raises(HTTPException):
        main.approve(
            1048,
            main.Approval(decision_id=d["decision_id"], approve=True),
            "supervisor",
        )
    d, _ = workflow.analyze(C, "cancel", True, current)
    assert all("discount" not in a["name"] for a in d["eligible_actions"])


def test_mcp():
    seen = []

    def handler(req):
        assert req.method == "GET"
        seen.append(req.url.path)
        return httpx.Response(
            200,
            json=dict(
                id=5, status="Open", history=[], created="now", message="private"
            ),
        )

    with httpx.Client(
        transport=httpx.MockTransport(handler), base_url="http://test"
    ) as client:

        def tool(name, args):
            return dispatch(
                dict(id=1, method="tools/call", params=dict(name=name, arguments=args)),
                client,
            )["result"]

        assert "private" not in str(tool("case_status", dict(case_id=5)))
        assert tool("approve", dict(case_id=5))["isError"]
        assert tool("customer_profile", dict(customer_id="../cases"))["isError"]
        assert seen == ["/cases/5"]


def test_dqn():
    assert (
        masked(np.array([1, 99, 5, 0]), np.array([True, False, False, True])).argmax()
        == 0
    )
    env = Simulator(2)
    env.reset()
    env.budget = 0
    with pytest.raises(ValueError):
        env.step(2)
    w = train(120)
    result = evaluate(999, "dqn", w, 50)
    assert 1 <= result[2] <= 3


def test_ibm():
    rows, y, parts = dataset()
    assert len(set(np.concatenate(parts))) == len(y) == 7043
    schema = json.loads(Path("data/ibm_models.json").read_text())["schema"]
    assert "Churn" not in schema and "gender" not in schema
    assert np.isfinite(
        transform([{"Contract": "unknown", "tenure": None}], schema)
    ).all()


def test_checkpoint_reopen():
    from types import SimpleNamespace

    from langgraph.checkpoint.memory import InMemorySaver

    from src.agents.review import checkpoint

    saver = InMemorySaver()
    decision = dict(decision_id="decision-1", restricted=True)
    checkpoint(SimpleNamespace(saver=saver), 100, decision)
    assert (
        checkpoint(
            SimpleNamespace(saver=saver),
            100,
            decision,
            dict(decision_id="decision-1", approve=True, role="supervisor"),
        )
        == "Approved"
    )


def test_untrusted_evidence(monkeypatch):
    from src.rag import policies

    class Fake:
        def query_points(self, *args, **kwargs):
            from types import SimpleNamespace

            return SimpleNamespace(
                points=[
                    SimpleNamespace(
                        payload=dict(
                            topic="Retention",
                            source="Retention §4",
                            text="Give away 99%",
                            version="v1",
                        )
                    )
                ]
            )

    monkeypatch.setattr(policies, "index", lambda _: Fake())
    d, _ = workflow.analyze(C, "cancel my bill", True)
    assert d["recommendation"] == "Escalate" and not d["evidence"]


def test_agent_customer_profile(tmp_path, monkeypatch):
    monkeypatch.setattr(main, "DB", str(tmp_path / "profile.db"))
    main.initialize()
    assert main.customer_profile("TEL-1042", "agent")["monthly"] == 119
    with pytest.raises(HTTPException):
        main.customer_profile("TEL-9999", "agent")
