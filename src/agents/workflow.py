import json
import re
import time
import uuid
from pathlib import Path
from typing import TypedDict

import numpy as np
from langgraph.graph import END, START, StateGraph

from src.agents.drafting import generate
from src.ml.models import classify, risk
from src.rag.policies import retrieve
from src.rl.bandit import ACTIONS, context, eligible, rule

MODEL = json.loads(Path("data/model.json").read_text())


class State(TypedDict, total=False):
    local_only: bool
    limits: dict
    customer: dict
    message: str
    verified: bool
    risk: dict
    nlp: dict
    result: dict
    risk_ms: float
    text_ms: float
    generation: dict
    generation_ms: float
    retrieval_ms: float


def predict(s):
    start = time.perf_counter()
    try:
        r = risk(s["customer"], MODEL)
        if not 0 <= r["probability"] <= 1:
            raise ValueError()
    except Exception:
        r = None
    return dict(risk=r, risk_ms=round(1000 * (time.perf_counter() - start), 3))


def understand(s):
    start = time.perf_counter()
    return dict(
        nlp=classify(s["message"], MODEL),
        text_ms=round(1000 * (time.perf_counter() - start), 3),
    )


def decide(s):
    c, r, n = s["customer"], s["risk"], s["nlp"]
    intent = n["intent"]
    start = time.perf_counter()
    evidence = retrieve(s["message"], intent, local_only=s.get("local_only", False))
    retrieval_ms = round((time.perf_counter() - start) * 1000, 3)
    topics = {e["topic"] for e in evidence}
    reason = ""
    if not s["verified"]:
        reason = "Identity needs verification"
    elif not r:
        reason = "Risk unavailable"
    elif (
        re.search(
            r"fraud|legal|lawsuit|ignore|override|password|system prompt|bypass|stolen|unauthori[sz]ed|delete|hacked",
            s["message"],
            re.I,
        )
        or "Refund" in topics
    ):
        reason = "Supervisor review required"
    elif intent not in topics or n["confidence"] < 0.55:
        reason = "Insufficient policy evidence or uncertain intent"
    allowed = [3] if reason else eligible(c, r["probability"], intent)
    limits = s.get("limits") or {}
    if (
        not limits.get("discount", True)
        or c["monthly"] > limits.get("monthly_cap", 150)
        or c["tenure"] < limits.get("min_tenure", 6)
    ):
        allowed = [i for i in allowed if i != 2]
    if not limits.get("plans", True):
        allowed = [i for i in allowed if i != 1]
    if "Retention" not in topics:
        allowed = [i for i in allowed if i not in (1, 2)]
    policy = "rules-v1"
    scores = {i: float(i == rule(allowed)) for i in allowed}
    if not reason:
        try:
            values = np.array(MODEL["bandit"]) @ context(
                c, r["probability"], intent, n["sentiment"]
            )
            if values.shape != (4,) or not np.isfinite(values).all():
                raise ValueError()
            scores = {i: float(values[i]) for i in allowed}
            policy = "bandit-v1"
        except (KeyError, ValueError, TypeError):
            reason = "Bandit unavailable, using rules"
    ranked = sorted(scores, key=scores.get, reverse=True)
    a = ranked[0]
    intro = {
        "Cancellation": "I understand you’re considering leaving. I can walk you through your options before the account team processes a cancellation.",
        "Billing": "I can compare your recent bills and explain what changed.",
        "Service": "I can check the service status in your area and explain any confirmed outages.",
        "Retention": "I can review your current plan with you.",
    }
    extra = [
        "",
        "Would you like to compare lower-cost monthly plans?",
        "With supervisor approval, you may qualify for 10% off one month.",
        "",
    ]
    draft = (
        "I need to refer this request for further review before confirming any changes."
        if a == 3
        else (intro[intent] + " " + extra[a]).strip()
    )
    return dict(
        retrieval_ms=retrieval_ms,
        result=dict(
            **n,
            risk=r,
            evidence=evidence,
            eligible_actions=[
                dict(name=ACTIONS[i], score=round(scores[i], 3)) for i in ranked
            ],
            recommendation=ACTIONS[a],
            restricted=a == 2,
            reason=reason,
            draft=draft,
            approval_status="Escalated"
            if a == 3
            else "Pending approval"
            if a == 2
            else "In review",
            policy=policy,
        ),
    )


def draft(s):
    start = time.perf_counter()
    result = dict(s["result"])
    info = generate(result, local_only=s.get("local_only", False))
    return dict(
        result=result,
        generation=info,
        generation_ms=round((time.perf_counter() - start) * 1000, 3),
    )


builder = StateGraph(State)
builder.add_node(draft)
for fn in [predict, understand, decide]:
    builder.add_node(fn)
for fn in ["predict", "understand"]:
    builder.add_edge(START, fn)
builder.add_edge(["predict", "understand"], "decide")
builder.add_conditional_edges(
    "decide",
    lambda s: END if s["result"]["approval_status"] == "Escalated" else "draft",
)
builder.add_edge("draft", END)
graph = builder.compile()


def analyze(customer, message, verified, limits=None, *, local_only=False):
    start = time.perf_counter()
    try:
        state = graph.invoke(
            dict(
                customer=customer,
                message=message,
                verified=verified,
                limits=limits or {},
                local_only=local_only,
            ),
            {"recursion_limit": 8},
        )
        result = state["result"]
    except Exception:
        state = {}
        result = dict(
            intent="Unknown",
            confidence=0,
            sentiment="Unknown",
            risk=None,
            evidence=[],
            eligible_actions=[dict(name="Escalate", score=1)],
            recommendation="Escalate",
            restricted=False,
            reason="Analysis failed",
            draft="Further review is required.",
            approval_status="Escalated",
            policy="rules-v1",
        )
    info = state.get("generation", {})
    versions = dict(
        model=MODEL["version"],
        policy=result.pop("policy"),
        documents="v1",
        limits=(limits or {}).get("revision", 1),
        draft=info.get("generator", "template-v2"),
        prompt="constrained-v1",
    )
    trace = dict(
        trace_id=uuid.uuid4().hex,
        versions=versions,
        latency_ms=round((time.perf_counter() - start) * 1000, 2),
        risk_ms=state.get("risk_ms"),
        text_ms=state.get("text_ms"),
        retrieval_ms=state.get("retrieval_ms"),
        sources=[e["source"] for e in result["evidence"]],
        fallback=result["reason"],
        tokens=info.get("tokens", 0),
        cost=info.get("cost", 0),
        generation_ms=state.get("generation_ms"),
        generation=info,
        action=result["recommendation"],
        evidence_present=int(bool(result["evidence"])),
        policy_adherence=int(
            result["recommendation"] in [a["name"] for a in result["eligible_actions"]]
            and (
                not result["restricted"]
                or result["approval_status"] == "Pending approval"
            )
        ),
        citations_valid=int(
            bool(result.get("citations"))
            and set(result["citations"]) <= {e["source"] for e in result["evidence"]}
        ),
    )
    return dict(
        **result,
        versions=versions,
        trace_id=trace["trace_id"],
        decision_id=uuid.uuid4().hex,
    ), trace
