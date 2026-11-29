"""Live demo: the part 13 research deep agent in a chat UI.

Two modes, picked automatically:
- REAL mode, when LLM_API_KEY (any OpenAI-compatible endpoint, Groq by default) or
  GOOGLE_API_KEY is set: a real model plans, sends a researcher subagent to search
  and read the live web, has a critic subagent check the draft, and writes a sourced
  report. Steps stream to the page as they happen (POST /api/run, NDJSON).
  Per-IP rate limit, input cap and per-run caps on time, model calls, searches and
  fetches are in real_agent.py / below. See real_agent.py for the env vars.
- SCRIPTED mode, when no key is set: the original offline demo below.

Scripted mode: no API key, no network calls, no cost. Each message builds a fresh agent and
runs it end to end: planner -> researcher subagent -> draft -> critic
subagent -> approval pause -> final report. The models are scripted (see
scenarios.py); the deepagents graph, tools, todos, files, subagents and the
approval interrupt are real.

Local run, from the repo root:
    pip install -r demo/requirements.txt
    uvicorn demo.app:app --port 8000
"""
import json
import os
import sys
import threading
import time
import uuid
from collections import deque
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
for candidate in (HERE / "part13", HERE.parent / "part13"):
    if (candidate / "research_agent").is_dir():
        sys.path.insert(0, str(candidate))
        break

from langgraph.types import Command  # noqa: E402

from research_agent.agent import build_research_agent  # noqa: E402
from research_agent.trace_logger import TraceLogger  # noqa: E402
import scenarios  # noqa: E402
import real_agent  # noqa: E402

app = FastAPI(title="Deep Agents examples demo")
PAGE = (HERE / "index.html").read_text()
MAIN = "research_lead"


class StepLogger(TraceLogger):
    """TraceLogger that also keeps each tool's arguments and a short output preview."""

    def on_tool_start(self, serialized, input_str, *, run_id, metadata=None, **kw):
        super().on_tool_start(serialized, input_str, run_id=run_id, metadata=metadata, **kw)
        ev = self._open.get(run_id)
        if ev is not None:
            inputs = kw.get("inputs")
            ev["args"] = {k: v for k, v in (inputs or {}).items()
                          if k not in ("runtime", "state", "tool_call_id")}

    def on_tool_end(self, output, *, run_id, **kw):
        ev = self._open.get(run_id)
        if ev is not None:
            update = getattr(output, "update", None)
            if isinstance(update, dict) and update.get("messages"):
                output = update["messages"][-1]
            ev["output"] = str(getattr(output, "content", output))
        super().on_tool_end(output, run_id=run_id, **kw)


def _clip(text, n=600):
    text = str(text or "")
    return text if len(text) <= n else text[:n].rstrip() + " ..."


def _todo_line(todos):
    done = sum(1 for t in todos if t.get("status") == "completed")
    return f"{done} of {len(todos)} done"


def build_chips(events, approvals):
    """Turn raw trace events into the working chips the page shows."""
    chips, sub_buffer = [], []
    pending = list(approvals)
    tools = [e for e in events if e["kind"] == "tool"]
    for i, e in enumerate(events):
        while pending and pending[0]["after_step"] <= i:
            a = pending.pop(0)
            chips.append({"kind": "approval", "title": f"Paused for approval before writing {a['file_path']}",
                          "meta": "auto-approved in this demo", "body": _clip(a["preview"], 1200)})
        if e["kind"] != "tool":
            continue
        args, name = e.get("args") or {}, e["name"]
        if e["agent"] != MAIN:
            sub_buffer.append(e)
            continue
        if name == "write_todos":
            todos = args.get("todos") or []
            chips.append({"kind": "todos", "title": "Updated the plan", "meta": _todo_line(todos),
                          "todos": [{"content": t.get("content"), "status": t.get("status")} for t in todos]})
        elif name == "task":
            kind = args.get("subagent_type", "subagent")
            steps = []
            for s in sub_buffer:
                a = s.get("args") or {}
                if s["name"] == "search_docs":
                    steps.append(f"search_docs: \"{a.get('query')}\"")
                elif s["name"] == "read_doc":
                    steps.append(f"read_doc: {a.get('doc_id')}")
                elif s["name"] in ("read_file", "write_file", "edit_file"):
                    steps.append(f"{s['name']}: {a.get('file_path')}")
                else:
                    steps.append(s["name"])
            chips.append({"kind": "subagent", "title": f"Asked the {kind} subagent",
                          "meta": f"{len(sub_buffer)} steps in its own context",
                          "task": _clip(args.get("description"), 300), "steps": steps,
                          "body": _clip(e.get("output"), 900)})
            sub_buffer = []
        elif name in ("write_file", "edit_file"):
            chips.append({"kind": "file", "title": f"Wrote {args.get('file_path')}",
                          "meta": f"{len(str(args.get('content', '')).splitlines())} lines",
                          "body": _clip(args.get("content"), 1500)})
        elif name == "read_file":
            chips.append({"kind": "file", "title": f"Read {args.get('file_path')}", "meta": "",
                          "body": _clip(e.get("output"), 900)})
        else:
            chips.append({"kind": "tool", "title": name, "meta": e.get("status", ""),
                          "body": _clip(e.get("output"), 600)})
    return chips, len(tools)


class ChatIn(BaseModel):
    message: str = ""
    scenario: str | None = None


@app.get("/", response_class=HTMLResponse)
def index():
    return PAGE


REAL_SUGGESTIONS = [
    "What changed in the latest deepagents release, and what does it add?",
    "Compare Groq, Cerebras and Together AI for serving open models: speed and price",
    "How do Indian startups import robot arms, and what duty applies?",
    "What is the Model Context Protocol and who supports it today?",
    "Which open-weight LLMs are best at tool calling right now?",
]
MAX_INPUT = 400
RATE_PER_HOUR = int(os.environ.get("RATE_LIMIT_PER_HOUR", "5"))
GLOBAL_PER_HOUR = int(os.environ.get("GLOBAL_RUNS_PER_HOUR", "60"))
_hits: dict[str, deque] = {}
_global: deque = deque()
_lock = threading.Lock()


def _client_ip(request: Request) -> str:
    fwd = request.headers.get("x-forwarded-for", "")
    return (fwd.split(",")[0].strip() or request.headers.get("x-real-ip", "")
            or (request.client.host if request.client else "unknown"))


def _allow(ip: str) -> tuple[bool, int]:
    """Sliding one-hour window per IP plus a global cap. In memory, so it is per server instance."""
    now = time.time()
    with _lock:
        dq = _hits.setdefault(ip, deque())
        for d in (dq, _global):
            while d and now - d[0] > 3600:
                d.popleft()
        if len(dq) >= RATE_PER_HOUR:
            return False, int(3600 - (now - dq[0])) + 1
        if len(_global) >= GLOBAL_PER_HOUR:
            return False, int(3600 - (now - _global[0])) + 1
        dq.append(now)
        _global.append(now)
        return True, 0


def _real() -> bool:
    return real_agent.model_info() is not None


@app.get("/api/health")
def health():
    return {"ok": True, "mode": "real" if _real() else "scripted", "model": real_agent.model_label()}


@app.get("/api/config")
def config():
    if _real():
        return {"mode": "real", "model": real_agent.model_label(),
                "suggestions": [{"id": None, "label": q} for q in REAL_SUGGESTIONS],
                "limits": {"runs_per_hour": RATE_PER_HOUR, "max_input": MAX_INPUT,
                           "searches": real_agent.LIMITS["max_searches"],
                           "fetches": real_agent.LIMITS["max_fetches"],
                           "seconds": int(real_agent.LIMITS["run_seconds"])}}
    return {"mode": "scripted", "model": real_agent.model_label(),
            "suggestions": [{"id": s["id"], "label": s["label"]} for s in scenarios.SCENARIOS]}


class RunIn(BaseModel):
    message: str = ""


@app.post("/api/run")
def run(body: RunIn, request: Request):
    question = " ".join((body.message or "").split())
    if not _real():
        return JSONResponse({"error": "Real mode is off: no model key is set on the server."}, status_code=409)
    if len(question) < 8:
        return JSONResponse({"error": "Ask a full question (at least a few words)."}, status_code=400)
    if len(question) > MAX_INPUT:
        return JSONResponse({"error": f"Keep questions under {MAX_INPUT} characters."}, status_code=400)
    ok, retry = _allow(_client_ip(request))
    if not ok:
        return JSONResponse({"error": f"Rate limit: {RATE_PER_HOUR} research runs per hour. "
                                      f"Try again in about {max(1, retry // 60)} minutes."},
                            status_code=429, headers={"Retry-After": str(retry)})

    def gen():
        yield json.dumps({"type": "start", "model": real_agent.model_label(), "question": question}) + "\n"
        try:
            for ev in real_agent.run_stream(question):
                yield json.dumps(ev) + "\n"
        except Exception as e:  # noqa: BLE001
            yield json.dumps({"type": "error", "message": f"{type(e).__name__}"}) + "\n"

    return StreamingResponse(gen(), media_type="application/x-ndjson",
                             headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"})


@app.get("/api/suggestions")
def suggestions():
    return {"suggestions": [{"id": s["id"], "label": s["label"]} for s in scenarios.SCENARIOS]}


@app.post("/api/chat")
def chat(body: ChatIn):
    s = scenarios.BY_ID.get(body.scenario or "") or scenarios.match(body.message)
    if s is None:
        return JSONResponse({
            "type": "fallback",
            "reply": ("This demo runs on a scripted model instead of a real LLM, so it can only research "
                      "the questions below, using six saved doc summaries. Tap one to watch the agent plan, "
                      "send work to two subagents, pause for approval and write a sourced report. To ask "
                      "anything you like, clone the repo and run part 13 with your own model key."),
            "suggestions": [{"id": x["id"], "label": x["label"]} for x in scenarios.SCENARIOS],
        })
    main, researcher, critic = scenarios.models(s)
    log = StepLogger(echo=False)
    agent = build_research_agent(main, researcher, critic)
    cfg = {"configurable": {"thread_id": str(uuid.uuid4())}, "callbacks": [log], "recursion_limit": 80}
    t0 = time.perf_counter()
    result = agent.invoke({"messages": [{"role": "user", "content": s["question"]}]}, config=cfg)
    approvals = []
    while result.get("__interrupt__"):
        action = result["__interrupt__"][0].value["action_requests"][0]
        approvals.append({"after_step": len(log.events), "file_path": action["args"].get("file_path"),
                          "preview": action["args"].get("content", "")})
        result = agent.invoke(Command(resume={"decisions": [{"type": "approve"}]}), config=cfg)
    chips, n_tools = build_chips(log.events, approvals)
    files = {p: d["content"] for p, d in result.get("files", {}).items()}
    summ = log.summary()
    return JSONResponse({
        "type": "run",
        "scenario": s["id"],
        "question": s["question"],
        "matched_from_text": body.scenario is None,
        "chips": chips,
        "files": files,
        "reply": result["messages"][-1].content,
        "stats": {"model_calls": summ["model_calls"], "tool_calls": n_tools,
                  "subagents": sum(1 for c in chips if c["kind"] == "subagent"),
                  "approvals": len(approvals), "seconds": round(time.perf_counter() - t0, 2)},
    })
