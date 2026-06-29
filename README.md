# Agentic RAG over Financial Filings

A question-answering **agent** over SEC 10-K filings. It retrieves relevant passages from a
vector database, answers with **inline citations**, and **abstains** when the filings don't
support a claim. Built to be honest: every sentence is grounded in a cited source, or the agent
says it doesn't know.

**Stack:** Python · LangGraph · FastAPI (async) · Chroma · Hugging Face embeddings · Ollama (Llama 3.1, local)

---

## Why it's an "agent" and not just RAG

The graph has conditional edges and a retry loop, not a single straight chain:

```
question ─▶ retrieve ─▶ grade_context ─┬─(good)─▶ generate ─▶ check_support ─▶ answer + citations
              ▲                         │
              └──── rewrite_query ◀─────┘ (bad context, retries < 2)
```

| Node | Job |
|------|-----|
| `retrieve` | embed the question, pull top-8 from Chroma, re-rank to top-3 with a HF cross-encoder |
| `grade_context` | LLM decides whether the passages actually contain the answer |
| `rewrite_query` | if not, sharpen the query and loop back (hard cap of 2 retries) |
| `generate` | answer using **only** the passages, each claim tagged `[source#chunk]` |
| `check_support` | drop unsupported sentences; abstain if nothing is grounded |

---

## Quickstart

```bash
# 0. Install Ollama (https://ollama.com) and pull the model
ollama pull llama3.1:8b

# 1. Environment
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 2. Add data: drop 2-4 10-K filings (.htm/.txt) into ./data
#    (free from https://www.sec.gov/edgar, or run: python -c "import ingest; ingest.download_filings()")

# 3. Build the vector store
python ingest.py

# 4a. Ask from the CLI
python graph.py "What are the main risk factors disclosed?"

# 4b. Or run the API + web UI
uvicorn api:app --reload      # open http://localhost:8000
```

---

## Evaluation

A 20-question gold set (`eval/gold.jsonl`) including deliberately unanswerable questions to test
abstention. Run:

```bash
python eval/run_eval.py
```

Measured on a 27-question gold set (20 answerable, company-specific + 7 deliberately
unanswerable) with Llama 3.2 3B running locally via Ollama. Answer correctness is graded by
an LLM judge on a strict CORRECT / PARTIAL / WRONG rubric:

| Metric | Result |
|--------|--------|
| Answer correctness (CORRECT only) | **50%** (10/20) |
| Answer quality (CORRECT or PARTIAL) | **75%** (15/20) |
| Retrieval source accuracy (expected filing in top-3) | **100%** (20/20) |
| Abstention accuracy (correctly refuses unanswerable) | **86%** (6/7) |

What this says honestly: retrieval is the easy part with a three-document corpus, so it scores
high. The real bottleneck is answer quality on a small 3B local model — half the answers are
fully correct, three-quarters at least partly so. Abstention is solid but imperfect. A larger
model or stricter support check would lift correctness, and the eval harness makes any change
measurable rather than vibes-based.

---

## Project layout

```
agentic-rag-filings/
├── ingest.py          # load -> chunk -> embed -> Chroma
├── graph.py           # LangGraph agent (5 nodes, retrieve/grade/rewrite/generate/check)
├── api.py             # FastAPI async app + static UI
├── static/index.html  # vanilla-JS chat UI (no framework)
├── eval/gold.jsonl    # gold Q&A incl. unanswerable cases
├── eval/run_eval.py   # hit-rate + abstention + faithfulness
└── requirements.txt
```

## Notes & design choices

- **Local + free:** Llama 3.1 via Ollama, MiniLM embeddings on CPU, Chroma on disk — no paid APIs.
- **Abstention first:** the prompt and `check_support` node make refusing the default when evidence is thin.
- **Swap-friendly:** point `Chroma` at `pgvector` for a Postgres-backed store; swap `ChatOllama` for any hosted free tier.

## Possible extensions

- Postgres + **pgvector** instead of Chroma (adds Docker to the stack).
- A numeric **calculator tool** node for "year-over-year change" questions (true multi-tool agent).
- Token **streaming** to the UI via server-sent events.
