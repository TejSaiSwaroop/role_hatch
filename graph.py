# graph.py
from typing import TypedDict
from langgraph.graph import StateGraph, START, END
from langchain_anthropic import ChatAnthropic
from pydantic import BaseModel

class QuickVerdict(BaseModel):
    keep: bool
    reason: str

class DeepScore(BaseModel):
    score: int            # 1-10
    matched_skills: list[str]
    gaps: list[str]
    work_mode: str        # remote / hybrid / onsite / unknown
    office_days: int | None

class State(TypedDict):
    jobs: list[dict]
    shortlisted: list[dict]
    results: list[dict]

def build_graph(cfg, resume):
    cheap = ChatAnthropic(model=cfg["models"]["cheap"])
    strong = ChatAnthropic(model=cfg["models"]["strong"])
    quick = cheap.with_structured_output(QuickVerdict)
    deep = strong.with_structured_output(DeepScore)

    def quick_filter(state: State):
        kept = []
        for job in state["jobs"]:
            v = quick.invoke(
                f"Preferences: {cfg}\n\nJob:\n{job['description'][:3000]}\n\n"
                "Keep only if role, location and work mode plausibly fit."
            )
            if v.keep:
                kept.append(job)
        return {"shortlisted": kept}

    def deep_score(state: State):
        out = []
        for job in state["shortlisted"]:
            s = deep.invoke(
                f"Resume:\n{resume}\n\nJob:\n{job['description']}\n\n"
                f"Preferences: {cfg}\nScore the fit honestly."
            )
            out.append({**job, **s.model_dump()})
        out.sort(key=lambda j: j["score"], reverse=True)
        return {"results": out[: cfg["daily_target"]]}

    g = StateGraph(State)
    g.add_node("quick_filter", quick_filter)
    g.add_node("deep_score", deep_score)
    g.add_edge(START, "quick_filter")
    g.add_edge("quick_filter", "deep_score")
    g.add_edge("deep_score", END)
    return g.compile()