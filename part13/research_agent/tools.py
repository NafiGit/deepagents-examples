"""Search tools over a local corpus of saved docs (corpus/*.md).
No API key and no network: every run sees the same documents."""
import math
import re
from collections import Counter
from pathlib import Path

from langchain_core.tools import tool

CORPUS_DIR = Path(__file__).resolve().parent.parent / "corpus"
_WORD = re.compile(r"[a-z0-9_]+")


def _load():
    docs, chunks = {}, []
    for p in sorted(CORPUS_DIR.glob("*.md")):
        head, _, body = p.read_text().partition("\n\n")
        meta = dict(line.split(": ", 1) for line in head.splitlines())
        docs[p.stem] = {"source": meta["source"], "title": meta["title"], "body": body.strip()}
        for i, para in enumerate(body.strip().split("\n\n")):
            chunks.append((p.stem, i, para, Counter(_WORD.findall(para.lower()))))
    return docs, chunks


DOCS, CHUNKS = _load()
_DF = Counter(w for *_, tf in CHUNKS for w in tf)


def _score(query: str, tf: Counter) -> float:
    n = len(CHUNKS)
    return sum(tf[w] * math.log(1 + n / _DF[w]) for w in _WORD.findall(query.lower()) if w in tf)


@tool
def search_docs(query: str, k: int = 3) -> str:
    """Search the saved documentation. Returns the k best paragraphs with doc ids."""
    k = max(1, min(int(k), 5))
    ranked = sorted(CHUNKS, key=lambda c: _score(query, c[3]), reverse=True)
    hits = [c for c in ranked if _score(query, c[3]) > 0][:k]
    if not hits:
        return f"No results for {query!r}. Try fewer, more specific words."
    return "\n\n".join(f"[{d}#{i}] {para}" for d, i, para, _ in hits)


@tool
def read_doc(doc_id: str) -> str:
    """Read one saved document in full by its id (the part before # in search results)."""
    doc_id = doc_id.split("#")[0].strip()
    if doc_id not in DOCS:
        return f"Unknown doc_id {doc_id!r}. Known ids: {', '.join(sorted(DOCS))}"
    d = DOCS[doc_id]
    return f"title: {d['title']}\nsource: {d['source']}\n\n{d['body']}"
