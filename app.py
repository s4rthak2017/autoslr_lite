"""Streamlit UI for AutoSLR-Lite."""

import streamlit as st

from agent import MAX_RETRIES, MIN_CITED_PAPERS, run_agent_stream

st.set_page_config(page_title="AutoSLR-Lite", page_icon="📚", layout="wide")
st.title("📚 AutoSLR-Lite")
st.caption("Autonomous Systematic Literature Review · Gemini 2.5 Flash · LangGraph · Qdrant · arXiv")

SAMPLES = [
    "How effective is retrieval-augmented generation at reducing hallucinations in large language models?",
    "What machine learning methods are used for low-power anomaly detection on IoT edge devices?",
]

if "question" not in st.session_state:
    st.session_state.question = ""

c1, c2 = st.columns(2)
if c1.button("🧠 Sample: RAG vs hallucination", use_container_width=True):
    st.session_state.question = SAMPLES[0]
if c2.button("📡 Sample: TinyML anomaly detection", use_container_width=True):
    st.session_state.question = SAMPLES[1]

question = st.text_area("Research question", key="question", height=90)
run = st.button("🚀 Run review", type="primary", disabled=not question.strip())

ICONS = {"planner": "🗺️", "retriever": "🔎", "synthesizer": "✍️", "critic": "⚖️"}


def render_step(node: str, update: dict, state: dict, attempt: int) -> None:
    label = f"{ICONS.get(node, '•')} {node.capitalize()} — attempt {attempt}"
    with st.status(label, state="complete", expanded=node in {"retriever", "critic"}):
        if node == "planner":
            st.markdown("**Queries**")
            for q in update.get("queries", []):
                st.code(q, language=None)
            st.markdown("**Inclusion criteria**")
            for c in update.get("inclusion_criteria", []):
                st.markdown(f"- {c}")
        elif node == "retriever":
            s = update.get("dedup_stats", {})
            m = st.columns(4)
            m[0].metric("Fetched", s.get("fetched", 0))
            m[1].metric("Exact dups", s.get("exact_duplicates", 0))
            m[2].metric("Semantic dups (cos > 0.88)", s.get("semantic_duplicates", 0))
            m[3].metric("Unique papers", s.get("unique_total", 0))
        elif node == "synthesizer":
            st.write(f"Valid citations: **{len(update.get('cited_ids', []))}**")
            if update.get("invalid_ids"):
                st.warning(f"Hallucinated IDs: {update['invalid_ids']}")
        elif node == "critic":
            if update.get("approved"):
                st.success("✅ Approved")
            else:
                retries = state.get("retries", 0)
                if retries > MAX_RETRIES:
                    st.error(f"❌ Rejected — retry budget ({MAX_RETRIES}) exhausted, returning best draft")
                else:
                    st.warning(f"🔁 Rejected — looping back to planner (retry {retries}/{MAX_RETRIES})")
            st.markdown(f"**Feedback:** {update.get('critique', '')}")


if run:
    final: dict = {}
    attempt = 1
    st.subheader("Execution trace")
    try:
        with st.spinner("Agent running…"):
            for node, update, state in run_agent_stream(question.strip()):
                render_step(node, update, state, attempt)
                if node == "critic" and not update.get("approved"):
                    attempt += 1
                final = state
    except Exception as e:  # surface API / network errors in the UI
        st.error(f"Run failed: {type(e).__name__}: {e}")

    if final.get("papers"):
        cited = set(final.get("cited_ids", []))
        st.subheader(f"Unique papers ({len(final['papers'])})")
        st.dataframe(
            [
                {
                    "Cited": "✅" if p["id"] in cited else "",
                    "arXiv ID": p["id"],
                    "Title": p["title"],
                    "Authors": p["authors"],
                    "Published": p["published"],
                    "Relevance": p["relevance"],
                    "Link": p["url"],
                }
                for p in final["papers"]
            ],
            column_config={"Link": st.column_config.LinkColumn("Link", display_text="open")},
            use_container_width=True,
            hide_index=True,
        )

    if final.get("synthesis"):
        status = "approved ✅" if final.get("approved") else "not approved ⚠️ (best effort)"
        st.subheader(f"Synthesis — {status}")
        st.caption(f"{len(final.get('cited_ids', []))} valid citations (minimum {MIN_CITED_PAPERS})")
        st.markdown(final["synthesis"])