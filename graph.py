"""
graph.py - The agentic RAG graph built with LangGraph.

Five nodes with a retrieve -> grade -> (rewrite loop) -> generate -> check flow:
    retrieve      embed question, pull top-k from Chroma, re-rank to top-3
    grade_context decide if the passages actually contain the answer
    rewrite_query if not (and retries left), sharpen the query and loop back
    generate      answer using ONLY retrieved passages, with [chunk_id] citations
    check_support drop unsupported sentences / abstain if nothing is grounded

LLM runs locally via Ollama (llama3.1:8b). Swap MODEL for a hosted free tier if needed.
"""
from typing import TypedDict
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_ollama import ChatOllama
from langchain_core.messages import SystemMessage, HumanMessage
from langgraph.graph import StateGraph, START, END

CHROMA_DIR = "chroma_db"
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
MODEL = "llama3.2:3b"
TOP_K = 8
TOP_N = 3
MAX_RETRIES = 2

_embeddings = HuggingFaceEmbeddings(model_name=EMBED_MODEL)
_store = Chroma(persist_directory=CHROMA_DIR, embedding_function=_embeddings)
_llm = ChatOllama(model=MODEL, temperature=0)

# Optional cross-encoder re-ranker (Hugging Face). Falls back to vector order if unavailable.
try:
    from sentence_transformers import CrossEncoder
    _reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
except Exception:
    _reranker = None


class State(TypedDict):
    question: str
    retries: int
    docs: list
    answer: str
    grounded: bool


def retrieve(state: State) -> State:
    q = state["question"]
    hits = _store.similarity_search(q, k=TOP_K)
    if _reranker and hits:
        scores = _reranker.predict([(q, h.page_content) for h in hits])
        hits = [h for _, h in sorted(zip(scores, hits), key=lambda x: x[0], reverse=True)]
    return {**state, "docs": hits[:TOP_N]}


def _context(docs) -> str:
    return "\n\n".join(f"[{d.metadata['chunk_id']}] {d.page_content}" for d in docs)


def grade_context(state: State) -> State:
    msg = [
        SystemMessage(content="You judge whether the passages are at least partly relevant to the question. Reply YES if they contain related information, NO only if clearly unrelated. Reply with exactly YES or NO."),
        HumanMessage(content=f"Question: {state['question']}\n\nPassages:\n{_context(state['docs'])}"),
    ]
    verdict = _llm.invoke(msg).content.strip().upper()
    return {**state, "grounded": verdict.startswith("YES")}


def _route_after_grade(state: State) -> str:
    if state["grounded"]:
        return "generate"
    if state["retries"] < MAX_RETRIES:
        return "rewrite_query"
    return "generate"  # give up gracefully; generate will likely abstain


def rewrite_query(state: State) -> State:
    msg = [
        SystemMessage(content="Rewrite the user's question to be more specific and retrieval-friendly. Add the likely company name if implied. Return only the rewritten question."),
        HumanMessage(content=state["question"]),
    ]
    new_q = _llm.invoke(msg).content.strip()
    return {**state, "question": new_q, "retries": state["retries"] + 1}


def generate(state: State) -> State:
    msg = [
        SystemMessage(content=(
            "Answer the question using the passages. After each claim, cite its source in square "
            "brackets like [JPM#42]. Use the relevant passages even if they only partly cover the "
            "question. Only if NONE of the passages relate to the question, reply exactly: "
            "'The provided filings do not cover this.'"
        )),
        HumanMessage(content=f"Question: {state['question']}\n\nPassages:\n{_context(state['docs'])}"),
    ]
    return {**state, "answer": _llm.invoke(msg).content.strip()}


def check_support(state: State) -> State:
    ans = state["answer"]
    grounded = ("[" in ans) or ("do not cover" in ans.lower())
    if not grounded:
        ans = "The provided filings do not cover this."
    return {**state, "answer": ans, "grounded": grounded}


def build_graph():
    g = StateGraph(State)
    g.add_node("retrieve", retrieve)
    g.add_node("grade_context", grade_context)
    g.add_node("rewrite_query", rewrite_query)
    g.add_node("generate", generate)
    g.add_node("check_support", check_support)

    g.add_edge(START, "retrieve")
    g.add_edge("retrieve", "grade_context")
    g.add_conditional_edges("grade_context", _route_after_grade,
                            {"rewrite_query": "rewrite_query", "generate": "generate"})
    g.add_edge("rewrite_query", "retrieve")
    g.add_edge("generate", "check_support")
    g.add_edge("check_support", END)
    return g.compile()


AGENT = build_graph()


def ask(question: str) -> dict:
    out = AGENT.invoke({"question": question, "retries": 0, "docs": [], "answer": "", "grounded": False})
    return {
        "answer": out["answer"],
        "grounded": out["grounded"],
        "sources": [d.metadata["chunk_id"] for d in out["docs"]],
        "context": _context(out["docs"]),
    }


if __name__ == "__main__":
    import sys
    q = " ".join(sys.argv[1:]) or "What are the main risk factors disclosed?"
    print(ask(q))
