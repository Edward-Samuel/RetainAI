from typing import TypedDict

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt


class Review(TypedDict, total=False):
    decision_id: str
    restricted: bool
    outcome: str


def human(s):
    answer = interrupt(dict(decision_id=s["decision_id"], restricted=s["restricted"]))
    if answer["decision_id"] != s["decision_id"] or (
        s["restricted"] and answer["role"] != "supervisor"
    ):
        raise ValueError("Invalid approval")
    return dict(outcome="Approved" if answer["approve"] else "Escalated")


builder = StateGraph(Review)
builder.add_node(human)
builder.add_edge(START, "human")
builder.add_edge("human", END)


def checkpoint(db, cid, decision, answer=None):
    # SQLite stores the two immutable interrupt inputs in the decision row.
    # Recreate only the pause on resume, never replay prediction or generation.
    saver = getattr(db, "saver", None)
    graph = builder.compile(checkpointer=saver or InMemorySaver())
    cfg = {"configurable": {"thread_id": str(cid)}}
    if answer is None or saver is None or not graph.get_state(cfg).values:
        paused = graph.invoke(
            dict(
                decision_id=decision["decision_id"], restricted=decision["restricted"]
            ),
            cfg,
        )
        if not paused.get("__interrupt__"):
            raise RuntimeError("Missing review interrupt")
    if answer is not None:
        return graph.invoke(Command(resume=answer), cfg)["outcome"]
