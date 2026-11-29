"""Live demo: the part 13 research deep agent in a chat UI, on scripted fake models.

No API key, no network calls, no cost. Each message builds a fresh agent and
runs it end to end: planner -> researcher subagent -> draft -> critic
subagent -> approval pause -> final report. The models are scripted (see
scenarios.py); the deepagents graph, tools, todos, files, subagents and the
approval interrupt are real.

Local run, from the repo root:
    pip install -r demo/requirements.txt
    uvicorn demo.app:app --port 8000
"""
import sys
import time
import uuid
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import HTMLResponse, JSONResponse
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


@app.get("/api/health")
def health():
    return {"ok": True, "model": "scripted fake (no key)"}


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
