"""Live demo: the part 13 research deep agent, run on scripted fake models.

No API key, no network calls, no cost. Every request builds a fresh agent,
runs it end to end (planner -> researcher subagent -> draft -> critic
subagent -> approval pause -> final report) and returns every step.

Local run:
    pip install -r demo/requirements.txt
    uvicorn demo.app:app --port 8000      # from the repo root
"""
import ast
import sys
import time
import uuid
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import HTMLResponse, JSONResponse

HERE = Path(__file__).resolve().parent
for candidate in (HERE / "part13", HERE.parent / "part13"):
    if (candidate / "research_agent").is_dir():
        sys.path.insert(0, str(candidate))
        break

from langgraph.types import Command  # noqa: E402

from research_agent.agent import build_research_agent  # noqa: E402
from research_agent.fake_models import critic_model, main_model, researcher_model  # noqa: E402
from research_agent.run import QUESTION  # noqa: E402
from research_agent.trace_logger import TraceLogger  # noqa: E402

app = FastAPI(title="Deep Agents examples demo")
PAGE = (HERE / "index.html").read_text()


class StepLogger(TraceLogger):
    """TraceLogger that also keeps a short preview of each tool's input and output."""

    def on_tool_start(self, serialized, input_str, *, run_id, metadata=None, **kw):
        super().on_tool_start(serialized, input_str, run_id=run_id, metadata=metadata, **kw)
        ev = self._open.get(run_id)
        if ev is not None:
            ev["input"] = _preview_input(kw.get("inputs"), input_str)

    def on_tool_end(self, output, *, run_id, **kw):
        ev = self._open.get(run_id)
        if ev is not None:
            text = getattr(output, "content", output)
            ev["output"] = str(text)[:400]
        super().on_tool_end(output, run_id=run_id, **kw)


def _preview_input(inputs, input_str):
    data = inputs
    if not isinstance(data, dict):
        try:
            data = ast.literal_eval(input_str)
        except Exception:
            return str(input_str)[:300]
    if not isinstance(data, dict):
        return str(data)[:300]
    out = {}
    for key, value in data.items():
        if key in ("runtime", "state", "tool_call_id"):
            continue
        text = value if isinstance(value, str) else repr(value)
        out[key] = text if len(text) <= 300 else text[:300] + "..."
    return out


@app.get("/", response_class=HTMLResponse)
def index():
    return PAGE


@app.get("/api/health")
def health():
    return {"ok": True, "model": "scripted fake (no key)"}


@app.post("/api/run")
def run_agent():
    log = StepLogger(echo=False)
    agent = build_research_agent(main_model(), researcher_model(), critic_model())
    cfg = {"configurable": {"thread_id": str(uuid.uuid4())}, "callbacks": [log],
           "recursion_limit": 80}
    t0 = time.perf_counter()
    result = agent.invoke({"messages": [{"role": "user", "content": QUESTION}]}, config=cfg)
    approvals = []
    while result.get("__interrupt__"):
        action = result["__interrupt__"][0].value["action_requests"][0]
        approvals.append({
            "after_step": len(log.events),
            "tool": action["name"],
            "file_path": action["args"].get("file_path"),
            "preview": action["args"].get("content", "")[:1500],
            "decision": "approve (auto-approved in this demo)",
        })
        result = agent.invoke(Command(resume={"decisions": [{"type": "approve"}]}), config=cfg)
    files = {p: d["content"] for p, d in result.get("files", {}).items()}
    return JSONResponse({
        "question": QUESTION,
        "model": "scripted fake models (common to the series; no LLM is called)",
        "steps": log.events,
        "approvals": approvals,
        "todos": result.get("todos", []),
        "files": files,
        "final_answer": result["messages"][-1].content,
        "summary": {**log.summary(), "wall_s": round(time.perf_counter() - t0, 2)},
    })
