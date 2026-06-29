"""
api.py - FastAPI service (async) wrapping the LangGraph agent.

    uvicorn api:app --reload
    open http://localhost:8000

Endpoints:
    GET  /          static chat UI (no Streamlit)
    POST /ask       {"question": "..."} -> {answer, grounded, sources}
    GET  /healthz   liveness
"""
import asyncio
from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from graph import ask

app = FastAPI(title="Agentic RAG over Financial Filings")


class Query(BaseModel):
    question: str


@app.get("/healthz")
async def healthz():
    return {"ok": True}


@app.post("/ask")
async def ask_endpoint(q: Query):
    # the graph is sync/CPU+LLM bound; run it off the event loop so the server stays async
    result = await asyncio.to_thread(ask, q.question)
    return result


@app.get("/")
async def index():
    return FileResponse("static/index.html")


app.mount("/static", StaticFiles(directory="static"), name="static")
