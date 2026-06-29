"""
ingest.py - Load SEC 10-K filings from ./data, chunk, embed, and store in Chroma.

Usage:
    1. Put a few 10-K filings (.txt or .htm/.html) in ./data
       (download free from https://www.sec.gov/edgar  or use download_filings() below)
    2. python ingest.py

Re-run only when documents change; Chroma is persisted to ./chroma_db.
"""
import os
import glob
from bs4 import BeautifulSoup

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

DATA_DIR = "data"
CHROMA_DIR = "chroma_db"
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def load_text(path: str) -> str:
    raw = open(path, "r", encoding="utf-8", errors="ignore").read()
    if path.lower().endswith((".htm", ".html")):
        soup = BeautifulSoup(raw, "lxml")
        for tag in soup(["script", "style"]):
            tag.decompose()
        raw = soup.get_text(separator="\n")
    # collapse blank lines and strip boilerplate-ish whitespace
    lines = [ln.strip() for ln in raw.splitlines()]
    return "\n".join(ln for ln in lines if ln)


def _ticker_from_path(path: str) -> str:
    parts = os.path.normpath(path).split(os.sep)
    if "sec-edgar-filings" in parts:
        i = parts.index("sec-edgar-filings")
        if i + 1 < len(parts):
            return parts[i + 1]
    return os.path.splitext(os.path.basename(path))[0]


MAX_CHARS = 500_000  # cap per filing so chunk counts (and CPU embedding time) stay sane


def _pick_file_for_ticker(files: list[str]) -> str | None:
    # Prefer the clean primary 10-K document; never the giant raw SGML submission.
    files = [f for f in files if os.path.basename(f).lower() != "full-submission.txt"]
    primary = [f for f in files if "primary-document" in os.path.basename(f).lower()]
    if primary:
        return max(primary, key=os.path.getsize)
    html = [f for f in files if f.lower().endswith((".htm", ".html"))]
    if html:
        return max(html, key=os.path.getsize)
    txt = [f for f in files if f.lower().endswith(".txt")]
    return max(txt, key=os.path.getsize) if txt else None


def load_documents() -> list[Document]:
    # Group every candidate file by ticker, then pick one clean filing per ticker.
    by_ticker: dict[str, list[str]] = {}
    for dirpath, _, files in os.walk(DATA_DIR):
        for f in files:
            if f.lower().endswith((".htm", ".html", ".txt")):
                full = os.path.join(dirpath, f)
                by_ticker.setdefault(_ticker_from_path(full), []).append(full)

    if not by_ticker:
        raise SystemExit(
            f"No filings found under ./{DATA_DIR}. Run download_filings() first, "
            "or drop a few 10-K files (.txt/.html) into ./data."
        )

    docs = []
    for ticker in sorted(by_ticker):
        path = _pick_file_for_ticker(by_ticker[ticker])
        if not path:
            continue
        text = load_text(path)[:MAX_CHARS]
        if len(text) < 2000:
            continue
        docs.append(Document(page_content=text, metadata={"source": ticker}))
        print(f"  loaded {ticker}: {len(text):,} chars  ({os.path.basename(path)})")
    return docs


def main():
    print("Loading documents...")
    docs = load_documents()

    print("Chunking...")
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1200, chunk_overlap=150,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(docs)
    # give every chunk a stable id so the agent can cite it
    for i, c in enumerate(chunks):
        c.metadata["chunk_id"] = f"{c.metadata['source']}#{i}"
    print(f"  {len(chunks)} chunks")

    print(f"Embedding with {EMBED_MODEL} (first run downloads the model)...")
    embeddings = HuggingFaceEmbeddings(model_name=EMBED_MODEL)

    print("Writing to Chroma...")
    Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=CHROMA_DIR,
    )
    print(f"Done. Vector store at ./{CHROMA_DIR}")


def download_filings():
    """Optional helper: pull a few recent 10-Ks into ./data via SEC EDGAR."""
    from sec_edgar_downloader import Downloader
    os.makedirs(DATA_DIR, exist_ok=True)
    # SEC requires a contact email in the user-agent
    dl = Downloader("WeekendProject", "rishabhkramesh@gmail.com", DATA_DIR)
    for ticker in ["JPM", "GS", "NVDA"]:
        dl.get("10-K", ticker, limit=1, download_details=True)
    print("Filings downloaded under ./data/sec-edgar-filings — "
          "move the .htm/.txt files directly into ./data and delete the nested folders.")


if __name__ == "__main__":
    main()
