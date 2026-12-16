import csv
import io
import json
import os
import secrets
import sqlite3
from collections import Counter
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path
from typing import Literal

import psycopg
from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, ValidationError

from apps.api import policy, postgres
from apps.api.schemas import Customer
from apps.api.tracing import export
from src.agents.drafting import CLOSERS, OPENERS
from src.agents.review import checkpoint
from src.agents.workflow import analyze

app = FastAPI(title="RetainAI")
DB = os.getenv("RETAIN_DATABASE_URL") or os.getenv("RETAIN_DB", "retain.db")
roles = ["agent", "supervisor", "admin"]
keys = {r: os.getenv(r.upper() + "_KEY") for r in roles}
demo = not any(keys.values())
if demo:
    keys = {r: "demo-" + r for r in roles}
elif not all(keys.values()) or len(set(keys.values())) != 3:
    raise RuntimeError("Set three distinct role keys")


def auth(authorization: str = Header("")):
    for role, key in keys.items():
        if secrets.compare_digest(authorization.encode(), ("Bearer " + key).encode()):
            return role
    raise HTTPException(401, "Invalid access key")


@contextmanager
def database(write=False):
    if DB.startswith(("postgresql://", "postgres://")):
        with postgres.connect(DB, write) as session:
            yield session
        return
    db = sqlite3.connect(DB, timeout=10)
    db.row_factory = sqlite3.Row
    try:
        with db:
            if write:
                db.execute("BEGIN IMMEDIATE")
            yield db
    finally:
        db.close()


def ingest(db, data, owner):
    reader = csv.DictReader(io.StringIO(data.lstrip("\ufeff")), strict=True)
    try:
        fields = reader.fieldnames
    except csv.Error:
        raise HTTPException(422, "Invalid CSV header")
    if sorted(fields or []) != sorted(Customer.model_fields):
        raise HTTPException(422, "Check CSV headers against the template")
    count = 0
    try:
        for row in reader:
            c = Customer.model_validate(row)
            db.execute(
                "INSERT INTO customers VALUES(?,?,?)",
                (c.customer_id, c.model_dump_json(), owner),
            )
            count += 1
    except (sqlite3.IntegrityError, psycopg.errors.UniqueViolation):
        raise HTTPException(
            409, f"Duplicate ID on line {reader.line_num}. No rows imported."
        )
    except (ValidationError, csv.Error):
        raise HTTPException(422, f"Invalid line {reader.line_num}. No rows imported.")
    if not count:
        raise HTTPException(422, "Empty CSV")
    return count


def audit(db, cid, role, event, data):
    db.execute(
        "INSERT INTO audit(cid,actor,event,data) VALUES(?,?,?,?)",
        (cid, role, event, json.dumps(data)),
    )


SAMPLE_MESSAGES = [
    "My bill went up again this month. I’m frustrated and thinking about switching providers. Can I cancel my plan?",
    "Can you explain the new fees on my invoice?",
    "My internet keeps dropping and the connection is slow.",
    "Is there a cheaper monthly plan available?",
    "I need a refund for my last payment.",
]


def initialize():
    if DB.startswith(("postgresql://", "postgres://")):
        postgres.setup(DB)
    with database(True) as db:
        if isinstance(db, postgres.Session):
            # PostgreSQL only permits one command per prepared statement.
            db.conn.execute(postgres.DDL, prepare=False)
        else:
            db.executescript("""
        CREATE TABLE IF NOT EXISTS customers(id TEXT PRIMARY KEY, data TEXT,owner TEXT);
        CREATE TABLE IF NOT EXISTS cases(id INTEGER PRIMARY KEY,customer TEXT,message TEXT,verified INTEGER,request TEXT UNIQUE,status TEXT DEFAULT 'Open',decision TEXT,trace TEXT,feedback TEXT,created TEXT DEFAULT CURRENT_TIMESTAMP);
        CREATE TABLE IF NOT EXISTS audit(cid INTEGER,actor TEXT,event TEXT,data TEXT,at TEXT DEFAULT CURRENT_TIMESTAMP);
        CREATE TRIGGER IF NOT EXISTS immutable BEFORE UPDATE ON audit BEGIN SELECT RAISE(ABORT,'Immutable'); END;
        CREATE TRIGGER IF NOT EXISTS permanent BEFORE DELETE ON audit BEGIN SELECT RAISE(ABORT,'Immutable'); END;
        """)
            db.execute("BEGIN IMMEDIATE")
        db.execute(
            "CREATE TABLE IF NOT EXISTS policies(revision INTEGER PRIMARY KEY,config TEXT)"
        )
        db.execute(
            "CREATE TABLE IF NOT EXISTS policy_queue(id INTEGER PRIMARY KEY,config TEXT)"
        )
        if not db.execute("SELECT 1 FROM customers").fetchone():
            ingest(db, Path("data/customers.csv").read_text(), "agent")
            for i, (row, msg) in enumerate(
                zip(db.execute("SELECT * FROM customers ORDER BY id"), SAMPLE_MESSAGES)
            ):
                cid = 1048 - i
                db.execute(
                    "INSERT INTO cases(id,customer,message,verified) VALUES(?,?,?,1)",
                    (cid, row["id"], msg),
                )
                if i == 0:
                    run(db, cid, json.loads(row["data"]), msg, True, "agent")


def run(db, cid, c, msg, verified, role):
    d, t = analyze(c, msg, verified, policy.load(db))
    if d["approval_status"] in ("Pending approval", "In review"):
        checkpoint(db, cid, d)
    t["export"] = export(t)
    db.execute(
        "UPDATE cases SET decision=?,trace=?,status=? WHERE id=?",
        (json.dumps(d), json.dumps(t), d["approval_status"], cid),
    )
    audit(db, cid, role, "Analysis", d)
    return dict(case_id=cid, **d)


initialize()


def profile(db, cid, role):
    row = db.execute("SELECT * FROM customers WHERE id=?", (cid,)).fetchone()
    if not row or (role == "agent" and row["owner"] != role):
        raise HTTPException(404, "Customer unavailable")
    return json.loads(row["data"])


def case(db, cid, role):
    row = db.execute("SELECT * FROM cases WHERE id=?", (cid,)).fetchone()
    if not row:
        raise HTTPException(404, "Case unavailable")
    c = profile(db, row["customer"], role)
    return dict(
        id=cid,
        customer=c,
        message=row["message"],
        verified=bool(row["verified"]),
        status=row["status"],
        created=row["created"],
        decision=json.loads(row["decision"] or "null"),
        feedback=json.loads(row["feedback"] or "null"),
    )


@app.get("/config")
def config():
    return dict(demo=demo)


@app.get("/policy")
def get_policy(role=Depends(auth)):
    with database() as db:
        return dict(
            current=policy.load(db),
            pending=policy.pending(db) if role != "agent" else None,
        )


@app.post("/policy")
def propose(body: policy.Proposal, role=Depends(auth)):
    if role != "admin":
        raise HTTPException(403, "Admin only")
    with database(True) as db:
        policy.propose(db, body)
        audit(db, None, role, "Proposed policy", body.model_dump())
        return policy.pending(db)


class ReviewPolicy(BaseModel):
    proposal: policy.Proposal
    approve: bool


@app.post("/policy/review")
def resolve(body: ReviewPolicy, role=Depends(auth)):
    if role != "supervisor":
        raise HTTPException(403, "Supervisor only")
    with database(True) as db:
        policy.resolve(db, body.proposal, body.approve)
        audit(db, None, role, "Reviewed policy", body.model_dump())
        return policy.load(db)


@app.get("/customers/{customer_id}")
def customer_profile(customer_id: str, role=Depends(auth)):
    with database() as db:
        return profile(db, customer_id, role)


@app.get("/customers")
def customers(role=Depends(auth)):
    with database() as db:
        return [
            json.loads(r["data"])
            for r in db.execute("SELECT * FROM customers")
            if role != "agent" or r["owner"] == role
        ]


class Import(BaseModel):
    csv: str = Field(max_length=1000000)
    owner: Literal["agent", "supervisor"] = "agent"


@app.post("/customers/import")
def upload(body: Import, role=Depends(auth)):
    if role != "admin":
        raise HTTPException(403, "Admin only")
    with database(True) as db:
        count = ingest(db, body.csv, body.owner)
        audit(db, None, role, "Import", count)
        return dict(imported=count)


@app.get("/cases")
def cases(role=Depends(auth)):
    with database() as db:
        return [
            case(db, r["id"], role)
            for r in db.execute(
                "SELECT cases.id FROM cases JOIN customers ON customers.id=cases.customer WHERE ? != ? OR owner=? ORDER BY cases.id DESC",
                (role, "agent", role),
            )
        ]


class Ticket(BaseModel):
    customer_id: str
    message: str = Field(min_length=1, max_length=2500)
    verified: bool = False


@app.post("/cases")
def create(
    body: Ticket,
    role=Depends(auth),
    idempotency_key: str = Header(min_length=8, max_length=100),
):
    if not body.message.strip():
        raise HTTPException(422, "Message required")
    with database(True) as db:
        profile(db, body.customer_id, role)
        key = role + ":" + idempotency_key
        prev = db.execute("SELECT * FROM cases WHERE request=?", (key,)).fetchone()
        if prev:
            if (prev["customer"], prev["message"], prev["verified"]) != (
                body.customer_id,
                body.message,
                body.verified,
            ):
                raise HTTPException(409, "Key reused")
            return case(db, prev["id"], role)
        cid = db.execute(
            "INSERT INTO cases(customer,message,verified,request) VALUES(?,?,?,?) RETURNING id",
            (body.customer_id, body.message, int(body.verified), key),
        ).fetchone()["id"]
        audit(db, cid, role, "Opened", {})
        return case(db, cid, role)


@app.get("/cases/{cid}")
def detail(cid: int, role=Depends(auth)):
    with database() as db:
        item = case(db, cid, role)
        item["history"] = [
            dict(r)
            for r in db.execute(
                "SELECT id,status,created FROM cases WHERE customer=? AND id<? ORDER BY id DESC",
                (item["customer"]["customer_id"], cid),
            )
        ]
        item["audit"] = [
            dict(r)
            for r in db.execute("SELECT actor,event,at FROM audit WHERE cid=?", (cid,))
        ]
        return item


@app.post("/cases/{cid}/analyze")
def review(cid: int, role=Depends(auth)):
    with database(True) as db:
        item = case(db, cid, role)
        if item["decision"]:
            return dict(case_id=cid, **item["decision"])
        return run(db, cid, item["customer"], item["message"], item["verified"], role)


class Revision(BaseModel):
    decision_id: str
    opening: int = Field(ge=0, le=len(OPENERS) - 1)
    closing: int = Field(ge=0, le=len(CLOSERS) - 1)


@app.get("/phrasing")
def phrasing(role=Depends(auth)):
    return dict(openings=OPENERS, closings=CLOSERS)


@app.post("/cases/{cid}/revise")
def revise(cid: int, body: Revision, role=Depends(auth)):
    with database(True) as db:
        item = case(db, cid, role)
        d = item["decision"]
        if (
            item["status"] not in ["Pending approval", "In review"]
            or d["decision_id"] != body.decision_id
        ):
            raise HTTPException(409, "Decision is no longer pending")
        original = d.setdefault("original", d["draft"])
        d["draft"] = (
            f"{OPENERS[body.opening]} {original} {CLOSERS[body.closing]}".strip()
        )
        db.execute("UPDATE cases SET decision=? WHERE id=?", (json.dumps(d), cid))
        audit(db, cid, role, "Revised", body.model_dump())
        return case(db, cid, role)


class Approval(BaseModel):
    decision_id: str
    approve: bool


@app.post("/cases/{cid}/approve")
def approve(cid: int, body: Approval, role=Depends(auth)):
    with database(True) as db:
        item = case(db, cid, role)
        d = item["decision"]
        if (
            not d
            or d["decision_id"] != body.decision_id
            or item["status"] not in ["Pending approval", "In review"]
        ):
            raise HTTPException(409, "Decision is no longer pending")
        if d["restricted"] and role != "supervisor":
            raise HTTPException(403, "Supervisor approval required")
        if (
            body.approve
            and d["versions"].get("limits", 1) != policy.load(db)["revision"]
        ):
            raise HTTPException(
                409, "Policy changed. Reject and open a new case for reassessment."
            )
        status = checkpoint(db, cid, d, dict(role=role, **body.model_dump()))
        d["approval_status"] = status
        if not body.approve:
            d["draft"] = "Referred to a supervisor for further review."
        db.execute(
            "UPDATE cases SET status=?,decision=? WHERE id=?",
            (status, json.dumps(d), cid),
        )
        audit(
            db, cid, role, "Approved" if body.approve else "Rejected", body.model_dump()
        )
        return case(db, cid, role)


class Feedback(BaseModel):
    decision_id: str
    rating: Literal["Accepted", "Rejected", "Resolved"]
    outcome: Literal["Unknown", "Retained", "Churned"] = "Unknown"


@app.post("/cases/{cid}/feedback")
def feedback(cid: int, body: Feedback, role=Depends(auth)):
    with database(True) as db:
        item = case(db, cid, role)
        if (
            item["status"] not in ["Approved", "Escalated", "Closed"]
            or item["decision"]["decision_id"] != body.decision_id
        ):
            raise HTTPException(409, "Review the decision first")
        old = item["feedback"]
        if old:
            if old == body.model_dump():
                return item
            if old["rating"] != body.rating or old["outcome"] != "Unknown":
                raise HTTPException(409, "Feedback already recorded")
        else:
            t = json.loads(
                db.execute("SELECT trace FROM cases WHERE id=?", (cid,)).fetchone()[
                    "trace"
                ]
            )
            t["rating_export"] = export(t, body.rating)
            db.execute("UPDATE cases SET trace=? WHERE id=?", (json.dumps(t), cid))
        db.execute(
            "UPDATE cases SET feedback=?,status='Closed' WHERE id=?",
            (body.model_dump_json(), cid),
        )
        audit(db, cid, role, "Feedback", body.model_dump())
        return case(db, cid, role)


@app.get("/traces/{tid}")
def trace(tid: str, role=Depends(auth)):
    with database() as db:
        row = db.execute(
            "SELECT id,trace FROM cases WHERE trace::jsonb->>'trace_id'=?"
            if isinstance(db, postgres.Session)
            else "SELECT id,trace FROM cases WHERE json_extract(trace,'$.trace_id')=?",
            (tid,),
        ).fetchone()
        if not row:
            raise HTTPException(404)
        case(db, row["id"], role)
        data = json.loads(row["trace"])
        base = os.getenv("LANGFUSE_PROJECT_URL")
        if base and data["export"] == "Exported":
            data["url"] = base.rstrip("/") + "/traces/" + tid
        return data


@app.get("/models")
def models(role=Depends(auth)):
    return model_reports()


def model_reports():
    result = json.loads(Path("evals/report.json").read_text())
    for name in ["ibm", "dqn", "benchmark", "xgb"]:
        path = Path("evals") / (name + ".json")
        if path.exists():
            result[name] = json.loads(path.read_text())
    return result


@app.get("/metrics")
def metrics(role=Depends(auth)):
    items = cases(role)
    with database() as db:
        traces = [
            json.loads(row["trace"])
            for row in db.execute(
                "SELECT trace FROM cases JOIN customers ON cases.customer=customers.id WHERE trace IS NOT NULL AND (? != ? OR owner=?)",
                (role, "agent", role),
            )
        ]
    latency = sorted(t["latency_ms"] for t in traces)
    return dict(
        operations=dict(
            analyses=len(traces),
            p95_ms=latency[(95 * len(latency) + 99) // 100 - 1] if latency else None,
            trace_failures=sum(t["export"] == "Export failed" for t in traces),
            tokens=sum(t["tokens"] for t in traces),
            usd=sum(t["cost"] for t in traces),
        ),
        status=Counter(i["status"] for i in items),
        risk=Counter(
            i["decision"]["risk"]["band"]
            for i in items
            if i["decision"] and i["decision"]["risk"]
        ),
        outcomes=Counter(i["feedback"]["outcome"] for i in items if i["feedback"]),
    )


# Guest routes never open the workspace store or use its integrations.
SAMPLES = {
    c.customer_id: c.model_dump()
    for c in map(
        Customer.model_validate,
        csv.DictReader(Path("data/customers.csv").read_text().splitlines()),
    )
}


@app.post("/guest/analyze")
def simulate(body: Ticket):
    customer = SAMPLES.get(body.customer_id)
    if not customer or not body.message.strip():
        raise HTTPException(422, "Choose a sample customer and enter a message")
    decision, trace = analyze(customer, body.message, body.verified, local_only=True)
    return dict(decision=decision, trace=trace)


@app.get("/guest")
@lru_cache(maxsize=1)
def guest_samples():
    cases = []
    for i, (customer, message) in enumerate(zip(SAMPLES.values(), SAMPLE_MESSAGES)):
        item = dict(id=1048 - i, customer=customer, message=message, verified=True)
        if i == 0:
            item.update(
                simulate(
                    Ticket(
                        customer_id=customer["customer_id"],
                        message=message,
                        verified=True,
                    )
                )
            )
        cases.append(item)
    return dict(customers=list(SAMPLES.values()), cases=cases, models=model_reports())


@app.get("/session")
def session(role=Depends(auth)):
    return {"role": role}


app.mount("/", StaticFiles(directory="apps/ui", html=True))
