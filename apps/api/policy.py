from fastapi import HTTPException
from pydantic import BaseModel, ConfigDict, Field


class Limits(BaseModel):
    model_config = ConfigDict(extra="forbid")
    monthly_cap: int = Field(default=150, ge=0, le=150)
    min_tenure: int = Field(default=6, ge=6, le=240)
    discount: bool = True
    plans: bool = True


class Proposal(Limits):
    revision: int = Field(ge=1)


def load(db):
    row = db.execute(
        "SELECT revision,config FROM policies ORDER BY revision DESC LIMIT 1"
    ).fetchone()
    return (
        dict(
            revision=row["revision"],
            **Limits.model_validate_json(row["config"]).model_dump(),
        )
        if row
        else dict(revision=1, **Limits().model_dump())
    )


def pending(db):
    row = db.execute("SELECT config FROM policy_queue WHERE id=1").fetchone()
    return Proposal.model_validate_json(row["config"]).model_dump() if row else None


def propose(db, body):
    if body.revision != load(db)["revision"] or pending(db):
        raise HTTPException(409, "Refresh policy status")
    db.execute("INSERT INTO policy_queue VALUES(1,?)", (body.model_dump_json(),))


def resolve(db, body, approve):
    if pending(db) != body.model_dump():
        raise HTTPException(409, "Proposal changed")
    if approve:
        db.execute(
            "INSERT INTO policies VALUES(?,?)",
            (body.revision + 1, body.model_dump_json(exclude={"revision"})),
        )
    db.execute("DELETE FROM policy_queue WHERE id=1")
