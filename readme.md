![Execution Trace](demo1.png)
![Cited Output](demo2.png)

# AutoSLR-Lite

Autonomous Systematic Literature Review agent. Ask a research question; the agent plans arXiv searches, retrieves and deduplicates abstracts, writes a cited synthesis, and has a critic reject and loop back until the review is grounded.

**Stack:** Gemini `gemini-2.5-flash` via PydanticAI · LangGraph (cyclic `StateGraph`) · Qdrant `:memory:` + FastEmbed `BAAI/bge-small-en-v1.5` · arXiv API via httpx · Streamlit. No Docker, no Next.js.

## Workflow

```mermaid
flowchart TD
    S([Start: research question]) --> P[Planner<br/>3 arXiv queries + inclusion criteria<br/>uses critique on retries]
    P --> R[Retriever<br/>arXiv fetch → FastEmbed<br/>Qdrant dedup cos > 0.88]
    R --> Y[Synthesizer<br/>concise summary citing arXiv:ID]
    Y --> C{Critic<br/>CriticVerdict approved?<br/>≥ 4 relevant, accurate citations}
    C -- "rejected & retries ≤ 2" --> P
    C -- "approved" --> E([End: final synthesis])
    C -- "retry budget exhausted" --> E
```

| Node | Role |
|---|---|
| `planner` | PydanticAI agent → `SearchPlan(queries[3], inclusion_criteria)`; folds in critic feedback when looping |
| `retriever` | Queries arXiv, embeds title+abstract, drops exact-ID and semantic duplicates (cosine > 0.88) via an in-memory Qdrant collection that persists across loops, ranks by relevance to the question |
| `synthesizer` | Writes a 250–400 word themed synthesis citing `[arXiv:ID]`; citations are regex-checked against retrieved IDs |
| `critic` | Rejects hallucinated IDs or < 4 valid citations deterministically, then a PydanticAI agent returns `CriticVerdict(approved, feedback)`; max 2 retries |

## Setup

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env          # Windows: copy .env.example .env
# edit .env → GEMINI_API_KEY=... (get one at https://aistudio.google.com/apikey)
```

## Run

```bash
streamlit run app.py
```

CLI (no UI):

```bash
python agent.py "Graph neural networks for traffic forecasting"
```

First run downloads the FastEmbed model (~130 MB) once.

## Files

```
agent.py          LangGraph workflow + run_agent_stream(question)
app.py            Streamlit UI
requirements.txt
.env.example
.gitignore
```