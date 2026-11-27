"""AutoSLR-Lite: cyclic LangGraph agent for mini systematic literature reviews.

Flow: planner -> retriever -> synthesizer -> critic --(rejected, retries left)--> planner
                                                   \\--(approved / out of retries)--> END
"""

from __future__ import annotations

import os
import re
import uuid
import xml.etree.ElementTree as ET
from functools import lru_cache
from typing import Any, Iterator, TypedDict

import httpx
from dotenv import load_dotenv
from fastembed import TextEmbedding
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field
from pydantic_ai import Agent
from pydantic_ai.models.google import GoogleModel
from pydantic_ai.providers.google import GoogleProvider
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

load_dotenv()
os.environ.setdefault("PYDANTIC_AI_NO_BANNER", "1")

# ----------------------------------------------------------------------------
# Config
# ----------------------------------------------------------------------------
ARXIV_URL = "http://export.arxiv.org/api/query"
EMBED_MODEL = "BAAI/bge-small-en-v1.5"
EMBED_DIM = 384
DUP_THRESHOLD = 0.88          # cosine > this => semantic duplicate
RESULTS_PER_QUERY = 8
MAX_PAPERS = 15               # cap on unique papers passed to the synthesizer
MIN_CITED_PAPERS = 4
MAX_RETRIES = 2               # critic -> planner loops allowed
ATOM = {"a": "http://www.w3.org/2005/Atom"}
CITE_RE = re.compile(r"\[arXiv:([^\]\s]+)\]")

# ----------------------------------------------------------------------------
# Structured outputs
# ----------------------------------------------------------------------------
class SearchPlan(BaseModel):
    queries: list[str] = Field(
        description="Exactly 3 short arXiv search queries (keywords, no boolean syntax)",
        min_length=3,
        max_length=3,
    )
    inclusion_criteria: list[str] = Field(
        description="3-5 criteria a paper must meet to be included in the review"
    )


class CriticVerdict(BaseModel):
    approved: bool
    feedback: str


# ----------------------------------------------------------------------------
# State
# ----------------------------------------------------------------------------
class Paper(TypedDict):
    id: str
    title: str
    authors: str
    published: str
    summary: str
    url: str
    relevance: float


class SLRState(TypedDict, total=False):
    question: str
    queries: list[str]
    inclusion_criteria: list[str]
    critique: str
    papers: list[Paper]
    dedup_stats: dict[str, int]
    synthesis: str
    cited_ids: list[str]
    invalid_ids: list[str]
    approved: bool
    retries: int
    run_id: str


# ----------------------------------------------------------------------------
# Lazy singletons (model, embedder, vector store)
# ----------------------------------------------------------------------------
@lru_cache(maxsize=1)
def get_model() -> GoogleModel:
    key = os.environ.get("GEMINI_API_KEY")
    if not key:
        raise RuntimeError("GEMINI_API_KEY missing. Copy .env.example to .env and set it.")
    return GoogleModel("gemini-3.5-flash-lite", provider=GoogleProvider(api_key=key))


@lru_cache(maxsize=1)
def get_embedder() -> TextEmbedding:
    return TextEmbedding(EMBED_MODEL)


@lru_cache(maxsize=1)
def get_qdrant() -> QdrantClient:
    return QdrantClient(":memory:")


@lru_cache(maxsize=1)
def planner_agent() -> Agent[None, SearchPlan]:
    return Agent(
        get_model(),
        output_type=SearchPlan,
        instructions=(
            "You plan systematic literature searches on arXiv. Given a research question, "
            "produce exactly 3 complementary keyword queries (synonyms, sub-topics, methods) "
            "and clear inclusion criteria. If reviewer critique is provided, change the "
            "queries to fix the stated gaps instead of repeating earlier ones."
        ),
    )


@lru_cache(maxsize=1)
def synth_agent() -> Agent[None, str]:
    return Agent(
        get_model(),
        output_type=str,
        instructions=(
            "You write concise literature-review syntheses (250-400 words, markdown). "
            "Group findings into themes, note agreements, gaps, and open problems. "
            "Cite ONLY papers from the provided list, using the exact form [arXiv:ID] "
            "right after each claim. Cite at least 4 distinct relevant papers. "
            "Never invent IDs or findings not in the abstracts. Skip papers that fail "
            "the inclusion criteria."
        ),
    )


@lru_cache(maxsize=1)
def critic_agent() -> Agent[None, CriticVerdict]:
    return Agent(
        get_model(),
        output_type=CriticVerdict,
        instructions=(
            "You are a strict systematic-review referee. Approve ONLY if the synthesis "
            f"cites at least {MIN_CITED_PAPERS} distinct papers that are relevant to the "
            "question, and every cited claim is supported by that paper's abstract. "
            "If rejecting, give concrete feedback: missing sub-topics, irrelevant papers, "
            "misattributed claims, and better search directions."
        ),
    )


# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------
def _clean(text: str | None) -> str:
    return " ".join((text or "").split())


def search_arxiv(query: str, max_results: int = RESULTS_PER_QUERY) -> list[Paper]:
    params = {
        "search_query": f"all:{query}",
        "start": 0,
        "max_results": max_results,
        "sortBy": "relevance",
    }
    resp = httpx.get(ARXIV_URL, params=params, timeout=30, follow_redirects=True)
    resp.raise_for_status()
    root = ET.fromstring(resp.text)
    papers: list[Paper] = []
    for entry in root.findall("a:entry", ATOM):
        raw_id = _clean(entry.findtext("a:id", namespaces=ATOM))
        if not raw_id:
            continue
        arxiv_id = re.sub(r"v\d+$", "", raw_id.rsplit("/abs/", 1)[-1])
        authors = [_clean(a.findtext("a:name", namespaces=ATOM)) for a in entry.findall("a:author", ATOM)]
        papers.append(
            Paper(
                id=arxiv_id,
                title=_clean(entry.findtext("a:title", namespaces=ATOM)),
                authors=", ".join(authors[:3]) + (" et al." if len(authors) > 3 else ""),
                published=_clean(entry.findtext("a:published", namespaces=ATOM))[:10],
                summary=_clean(entry.findtext("a:summary", namespaces=ATOM)),
                url=f"https://arxiv.org/abs/{arxiv_id}",
                relevance=0.0,
            )
        )
    return papers


def _paper_block(papers: list[Paper]) -> str:
    return "\n\n".join(
        f"[arXiv:{p['id']}] {p['title']} ({p['published'][:4]}; {p['authors']})\n{p['summary']}"
        for p in papers
    )


# ----------------------------------------------------------------------------
# Nodes
# ----------------------------------------------------------------------------
def planner(state: SLRState) -> dict[str, Any]:
    prompt = f"Research question: {state['question']}"
    if state.get("critique"):
        prompt += (
            f"\n\nPrevious queries: {state.get('queries', [])}"
            f"\nReviewer critique to address: {state['critique']}"
        )
    plan = planner_agent().run_sync(prompt).output
    return {"queries": plan.queries, "inclusion_criteria": plan.inclusion_criteria}


def retriever(state: SLRState) -> dict[str, Any]:
    run_id = state["run_id"]
    client = get_qdrant()
    embedder = get_embedder()

    # One collection per run; it persists across critic loops so new results are
    # deduplicated against papers already accepted in earlier iterations.
    if not client.collection_exists(run_id):
        client.create_collection(run_id, vectors_config=VectorParams(size=EMBED_DIM, distance=Distance.COSINE))

    kept: list[Paper] = list(state.get("papers", []))
    seen_ids = {p["id"] for p in kept}

    fetched: list[Paper] = []
    for q in state["queries"]:
        try:
            fetched.extend(search_arxiv(q))
        except (httpx.HTTPError, ET.ParseError):
            continue

    exact_dups = 0
    candidates: list[Paper] = []
    for p in fetched:
        if p["id"] in seen_ids:
            exact_dups += 1
            continue
        seen_ids.add(p["id"])
        candidates.append(p)

    semantic_dups = 0
    if candidates:
        texts = [f"{p['title']}. {p['summary']}" for p in candidates]
        vectors = [v.tolist() for v in embedder.embed(texts)]
        q_vec = next(iter(embedder.query_embed(state["question"]))).tolist()
        for paper, vec in zip(candidates, vectors):
            hits = client.query_points(run_id, query=vec, limit=1).points
            if hits and hits[0].score > DUP_THRESHOLD:
                semantic_dups += 1
                continue
            paper["relevance"] = round(sum(a * b for a, b in zip(q_vec, vec)), 4)  # normalized => cosine
            client.upsert(
                run_id,
                points=[PointStruct(id=str(uuid.uuid4()), vector=vec, payload={"arxiv_id": paper["id"]})],
            )
            kept.append(paper)

    kept.sort(key=lambda p: p["relevance"], reverse=True)
    kept = kept[:MAX_PAPERS]
    return {
        "papers": kept,
        "dedup_stats": {
            "fetched": len(fetched),
            "exact_duplicates": exact_dups,
            "semantic_duplicates": semantic_dups,
            "unique_total": len(kept),
        },
    }


def synthesizer(state: SLRState) -> dict[str, Any]:
    papers = state.get("papers", [])
    if not papers:
        return {"synthesis": "_No papers retrieved._", "cited_ids": [], "invalid_ids": []}
    prompt = (
        f"Research question: {state['question']}\n"
        f"Inclusion criteria: {state.get('inclusion_criteria', [])}\n\n"
        f"Papers:\n{_paper_block(papers)}"
    )
    text = synth_agent().run_sync(prompt).output
    valid = {p["id"] for p in papers}
    cited = list(dict.fromkeys(CITE_RE.findall(text)))
    return {
        "synthesis": text,
        "cited_ids": [c for c in cited if c in valid],
        "invalid_ids": [c for c in cited if c not in valid],
    }


def critic(state: SLRState) -> dict[str, Any]:
    cited, invalid = state.get("cited_ids", []), state.get("invalid_ids", [])
    retries = state.get("retries", 0)

    # Deterministic guardrails first (no LLM call needed to reject these).
    if invalid or len(cited) < MIN_CITED_PAPERS:
        problems = []
        if invalid:
            problems.append(f"cites IDs not in the retrieved set: {invalid}")
        if len(cited) < MIN_CITED_PAPERS:
            problems.append(f"only {len(cited)} valid papers cited (need >= {MIN_CITED_PAPERS})")
        feedback = "Rejected: " + "; ".join(problems) + ". Broaden or diversify the queries."
        return {"approved": False, "critique": feedback, "retries": retries + 1}

    by_id = {p["id"]: p for p in state["papers"]}
    prompt = (
        f"Research question: {state['question']}\n"
        f"Inclusion criteria: {state.get('inclusion_criteria', [])}\n\n"
        f"Cited papers:\n{_paper_block([by_id[c] for c in cited])}\n\n"
        f"Synthesis to review:\n{state['synthesis']}"
    )
    verdict = critic_agent().run_sync(prompt).output
    return {
        "approved": verdict.approved,
        "critique": verdict.feedback,
        "retries": retries if verdict.approved else retries + 1,
    }


def route_after_critic(state: SLRState) -> str:
    if state.get("approved") or state.get("retries", 0) > MAX_RETRIES:
        return END
    return "planner"


# ----------------------------------------------------------------------------
# Graph
# ----------------------------------------------------------------------------
def build_graph():
    g = StateGraph(SLRState)
    g.add_node("planner", planner)
    g.add_node("retriever", retriever)
    g.add_node("synthesizer", synthesizer)
    g.add_node("critic", critic)
    g.add_edge(START, "planner")
    g.add_edge("planner", "retriever")
    g.add_edge("retriever", "synthesizer")
    g.add_edge("synthesizer", "critic")
    g.add_conditional_edges("critic", route_after_critic, {"planner": "planner", END: END})
    return g.compile()


GRAPH = build_graph()


def run_agent_stream(question: str) -> Iterator[tuple[str, dict[str, Any], SLRState]]:
    """Yield (node_name, node_update, accumulated_state) after each node finishes."""
    run_id = f"slr_{uuid.uuid4().hex[:10]}"
    state: SLRState = {"question": question, "retries": 0, "papers": [], "critique": "", "run_id": run_id}
    try:
        for chunk in GRAPH.stream(state, stream_mode="updates", config={"recursion_limit": 25}):
            for node, update in chunk.items():
                update = update or {}
                state.update(update)
                yield node, update, dict(state)
    finally:
        client = get_qdrant()
        if client.collection_exists(run_id):
            client.delete_collection(run_id)


if __name__ == "__main__":
    import sys

    q = " ".join(sys.argv[1:]) or "Retrieval-augmented generation for reducing LLM hallucination"
    for node, update, _ in run_agent_stream(q):
        print(f"\n=== {node} ===")
        for k, v in update.items():
            print(f"{k}: {str(v)[:300]}")