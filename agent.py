"""Newsletter Agent built with LangGraph.

Graph:
  plan -> research -> select -> summarize -> write -> critique --(needs work & budget left)--> write
                                                       |
                                   autonomous ---------+--------- human mode
                                       |                              |
                                    publish <--- approve --- human_review --revise--> write
                                                                      |--reject--> END

Public API:
  run_newsletter_agent(goal, mode="autonomous")   # one call does the full job
  NewsletterAgent().start(...) / .resume(...)      # step-wise API used by the Streamlit UI
"""
import operator
import os
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from typing import Annotated, Callable, Optional, TypedDict

from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt
from pydantic import BaseModel, Field

import tools as T

load_dotenv()

DEFAULT_GOAL = "Create a weekly newsletter on latest AI agent news and send it to our subscribers."
MAX_REVISIONS = int(os.getenv("MAX_REVISIONS", "2"))
PASS_SCORE = 8
MODES = {"autonomous": "Fully Autonomous", "human": "Human-in-the-Loop"}


# --------------------------------------------------------------------------- #
# LLM + structured-output schemas
# --------------------------------------------------------------------------- #
_llm = None


def get_llm():
    """Provider-agnostic chat model. Set LLM_PROVIDER / LLM_MODEL in .env."""
    global _llm
    if _llm is None:
        _llm = init_chat_model(
            os.getenv("LLM_MODEL", "claude-sonnet-5-5"),
            model_provider=os.getenv("LLM_PROVIDER", "anthropic"),
            temperature=0.3,
        )
    return _llm


class Plan(BaseModel):
    audience: str = Field(description="Who the readers are")
    angle: str = Field(description="Editorial angle for this week's issue")
    queries: list[str] = Field(description="3-5 diverse news search queries")


class Selection(BaseModel):
    chosen_ids: list[int] = Field(description="IDs of the 5-7 best candidate articles")
    rationale: str


class ArticleSummary(BaseModel):
    summary: str = Field(description="2-3 factual sentences, only using the provided text")
    why_it_matters: str = Field(description="One sentence on the significance for AI builders")


class NewsItem(BaseModel):
    headline: str
    blurb: str = Field(description="2-3 sentence summary")
    why_it_matters: str
    source: str
    url: str = Field(description="Must be copied exactly from the provided articles")


class Newsletter(BaseModel):
    subject: str = Field(description="Email subject line, under 60 characters")
    preheader: str = Field(description="Short inbox preview text, under 100 characters")
    intro: str = Field(description="2-3 sentence welcome that frames the week")
    items: list[NewsItem]
    takeaway: str = Field(description="One-two sentence closing takeaway")


class Critique(BaseModel):
    score: int = Field(ge=1, le=10)
    issues: list[str] = Field(description="Concrete problems to fix; empty if none")
    suggestions: list[str] = Field(description="Specific improvements")


def ask(schema, system: str, user: str):
    """Single structured LLM call."""
    return get_llm().with_structured_output(schema).invoke([("system", system), ("user", user)])


# --------------------------------------------------------------------------- #
# State
# --------------------------------------------------------------------------- #
class State(TypedDict, total=False):
    goal: str
    mode: str  # "autonomous" | "human"
    plan: dict
    candidates: list[dict]
    articles: list[dict]
    draft: dict
    critique: dict
    revisions: int
    human_feedback: str
    status: str
    output: dict
    log: Annotated[list[str], operator.add]


# --------------------------------------------------------------------------- #
# Nodes
# --------------------------------------------------------------------------- #
def plan_node(state: State):
    plan = ask(
        Plan,
        "You are the planning module of an autonomous newsletter agent.",
        f"Today is {date.today():%A, %B %d, %Y}.\nGoal: {state['goal']}\n"
        "Plan the research: define the audience, an editorial angle, and 3-5 distinct "
        "news search queries covering different facets (frameworks/tooling, enterprise "
        "adoption, research, funding/launches, safety/policy).",
    )
    return {"plan": plan.model_dump(), "log": [f"Planned {len(plan.queries)} queries: {plan.queries}"]}


def research_node(state: State):
    seen, candidates = set(), []
    for q in state["plan"]["queries"]:
        for r in T.web_search.invoke({"query": q, "max_results": 8}):
            if r["url"] not in seen:
                seen.add(r["url"])
                candidates.append(r)
    if not candidates:
        raise RuntimeError("Search returned no results - check your network or search keys.")
    candidates = candidates[:25]
    for i, c in enumerate(candidates):
        c["id"] = i
    return {"candidates": candidates, "log": [f"Found {len(candidates)} unique candidate articles"]}


def select_node(state: State):
    listing = "\n".join(
        f"[{c['id']}] {c['title']} - {c['source']} ({c['date']}): {c['snippet']}"
        for c in state["candidates"]
    )
    sel = ask(
        Selection,
        "You are a sharp AI-news editor.",
        f"Angle: {state['plan']['angle']}\nAudience: {state['plan']['audience']}\n\n"
        f"Candidates:\n{listing}\n\nPick the 5-7 most relevant, recent, and diverse stories about "
        "AI agents. Avoid duplicates covering the same event.",
    )
    valid = {c["id"]: c for c in state["candidates"]}
    ids = [i for i in dict.fromkeys(sel.chosen_ids) if i in valid][:7]
    for c in state["candidates"]:  # top up to a minimum of 5
        if len(ids) >= 5:
            break
        if c["id"] not in ids:
            ids.append(c["id"])
    return {
        "articles": [valid[i] for i in ids],
        "log": [f"Selected {len(ids)} articles: {sel.rationale}"],
    }


def summarize_node(state: State):
    def work(a: dict) -> dict:
        text = T.fetch_article.invoke({"url": a["url"]}) or a["snippet"]
        s = ask(
            ArticleSummary,
            "You summarize news for an AI-engineering audience. Use ONLY the text provided; never invent facts.",
            f"Title: {a['title']}\nSource: {a['source']}\n\nText:\n{text}",
        )
        return {**a, "summary": s.summary, "why_it_matters": s.why_it_matters}

    with ThreadPoolExecutor(max_workers=4) as pool:
        summarized = list(pool.map(work, state["articles"]))
    return {"articles": summarized, "log": [f"Summarized {len(summarized)} articles"]}


def write_node(state: State):
    feedback = []
    if state.get("human_feedback"):
        feedback.append(f"Editor (human) feedback - highest priority: {state['human_feedback']}")
    crit = state.get("critique")
    if crit and state.get("draft"):
        feedback += crit["issues"] + crit["suggestions"]

    src = "\n\n".join(
        f"Title: {a['title']}\nSource: {a['source']}\nURL: {a['url']}\n"
        f"Summary: {a['summary']}\nWhy it matters: {a['why_it_matters']}"
        for a in state["articles"]
    )
    prompt = (
        f"Angle: {state['plan']['angle']}\nAudience: {state['plan']['audience']}\n\n"
        f"Source articles:\n{src}\n\n"
        "Write the newsletter. One item per source article, keep URLs exactly as given, "
        "no facts beyond the summaries, friendly-professional tone."
    )
    if feedback and state.get("draft"):
        prompt += f"\n\nPrevious draft:\n{state['draft']}\n\nRevise it to address:\n- " + "\n- ".join(feedback)

    nl = ask(Newsletter, "You are the writer of a polished weekly AI-agents newsletter.", prompt)
    allowed = {a["url"] for a in state["articles"]}
    nl.items = [i for i in nl.items if i.url in allowed]  # guard against hallucinated links

    revised = bool(state.get("draft"))
    return {
        "draft": nl.model_dump(),
        "revisions": state.get("revisions", 0) + (1 if revised else 0),
        "human_feedback": "",
        "log": [f"{'Revised' if revised else 'Wrote'} draft: \"{nl.subject}\" ({len(nl.items)} items)"],
    }


def critique_node(state: State):
    c = ask(
        Critique,
        "You are a strict newsletter editor reviewing a draft. Be specific and honest.",
        f"Source summaries:\n{state['articles']}\n\nDraft:\n{state['draft']}\n\n"
        "Score 1-10 on: factual fidelity to sources (no unsupported claims), 5-7 distinct items, "
        "clarity and flow, compelling subject line (<60 chars), consistent tone, no repetition. "
        "List concrete issues and suggestions.",
    )
    approved = c.score >= PASS_SCORE
    out = {**c.model_dump(), "approved": approved}
    verdict = "approved" if approved else "needs revision"
    return {"critique": out, "log": [f"Self-critique: {c.score}/10 - {verdict}. Issues: {c.issues or 'none'}"]}


def after_critique(state: State) -> str:
    if not state["critique"]["approved"] and state.get("revisions", 0) < MAX_REVISIONS:
        return "write"
    return "human_review" if state.get("mode") == "human" else "publish"


def human_review_node(state: State):
    decision = interrupt(
        {
            "draft": state["draft"],
            "markdown": T.to_markdown(state["draft"]),
            "critique": state.get("critique"),
        }
    )
    action = decision.get("action")
    if action == "approve":
        return Command(goto="publish", update={"log": ["Human approved the draft"]})
    if action == "revise":
        fb = decision.get("feedback", "").strip() or "Improve overall quality."
        return Command(
            goto="write",
            update={"human_feedback": fb, "revisions": 0, "log": [f"Human requested changes: {fb}"]},
        )
    return Command(goto=END, update={"status": "rejected", "log": ["Human rejected the draft - nothing sent"]})


def publish_node(state: State):
    nl = state["draft"]
    html = T.render_newsletter_html.invoke({"newsletter": nl})
    md = T.to_markdown(nl)
    out = T.send_email_simulated.invoke(
        {"subject": nl["subject"], "preheader": nl["preheader"], "html": html, "markdown": md}
    )
    return {"status": "sent", "output": {**out, "subject": nl["subject"], "html": html, "markdown": md},
            "log": [f"Rendered HTML and simulated send -> {out['html_path']}"]}


# --------------------------------------------------------------------------- #
# Graph + runner
# --------------------------------------------------------------------------- #
def build_graph():
    g = StateGraph(State)
    for name, fn in [
        ("plan", plan_node), ("research", research_node), ("select", select_node),
        ("summarize", summarize_node), ("write", write_node), ("critique", critique_node),
        ("human_review", human_review_node), ("publish", publish_node),
    ]:
        g.add_node(name, fn)
    g.add_edge(START, "plan")
    g.add_edge("plan", "research")
    g.add_edge("research", "select")
    g.add_edge("select", "summarize")
    g.add_edge("summarize", "write")
    g.add_edge("write", "critique")
    g.add_conditional_edges("critique", after_critique, ["write", "human_review", "publish"])
    g.add_edge("publish", END)
    return g.compile(checkpointer=MemorySaver())


EventFn = Callable[[str, str], None]


class NewsletterAgent:
    """Step-wise wrapper: start() runs until done or until a human review is needed."""

    def __init__(self):
        self.graph = build_graph()

    def start(self, goal: str = DEFAULT_GOAL, mode: str = "autonomous", on_event: Optional[EventFn] = None) -> dict:
        if mode not in MODES:
            raise ValueError(f"mode must be one of {list(MODES)}")
        init = {"goal": goal, "mode": mode, "revisions": 0, "log": []}
        return self._drive(init, str(uuid.uuid4()), on_event)

    def resume(self, thread_id: str, decision: dict, on_event: Optional[EventFn] = None) -> dict:
        """decision = {"action": "approve" | "revise" | "reject", "feedback": "..."}"""
        return self._drive(Command(resume=decision), thread_id, on_event)

    def _drive(self, payload, thread_id: str, on_event: Optional[EventFn]) -> dict:
        cfg = {"configurable": {"thread_id": thread_id}}
        pending = None
        try:
            for chunk in self.graph.stream(payload, cfg, stream_mode="updates"):
                for node, update in chunk.items():
                    if node == "__interrupt__":
                        pending = update[0].value
                    elif isinstance(update, dict) and on_event:
                        for line in update.get("log", []):
                            on_event(node, line)
        except Exception as e:  # surface errors to the UI instead of crashing
            state = self.graph.get_state(cfg).values
            return {"thread_id": thread_id, "status": "error", "error": str(e), "state": state}
        state = self.graph.get_state(cfg).values
        status = "awaiting_review" if pending else state.get("status", "done")
        return {"thread_id": thread_id, "status": status, "review": pending, "state": state}


def _cli_review(payload: dict) -> dict:
    print("\n" + "=" * 70 + "\nDRAFT FOR REVIEW\n" + "=" * 70)
    print(payload["markdown"])
    print("=" * 70)
    c = payload.get("critique") or {}
    print(f"Self-critique score: {c.get('score')}/10")
    choice = input("[a]pprove / [r]evise / [x] reject > ").strip().lower()
    if choice.startswith("a"):
        return {"action": "approve"}
    if choice.startswith("r"):
        return {"action": "revise", "feedback": input("What should change? > ")}
    return {"action": "reject"}


def run_newsletter_agent(
    goal: str = DEFAULT_GOAL,
    mode: str = "autonomous",
    human_review_fn: Optional[Callable[[dict], dict]] = None,
    on_event: Optional[EventFn] = None,
) -> dict:
    """One call does the full job. In human mode, human_review_fn(review_payload) -> decision
    (defaults to an interactive terminal prompt)."""
    on_event = on_event or (lambda node, msg: print(f"[{node}] {msg}"))
    agent = NewsletterAgent()
    result = agent.start(goal, mode, on_event)
    while result["status"] == "awaiting_review":
        decision = (human_review_fn or _cli_review)(result["review"])
        result = agent.resume(result["thread_id"], decision, on_event)
    if result["status"] == "error":
        raise RuntimeError(result["error"])
    return result["state"]


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Newsletter Agent")
    ap.add_argument("--goal", default=DEFAULT_GOAL)
    ap.add_argument("--mode", choices=list(MODES), default="autonomous")
    args = ap.parse_args()
    run_newsletter_agent(args.goal, args.mode)
