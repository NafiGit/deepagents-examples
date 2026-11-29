"""Self-hosting option 3: a deep agent inside your own FastAPI app.
Run: uvicorn server:app --port 8012"""
import uuid
from fastapi import FastAPI
from pydantic import BaseModel
from langgraph.checkpoint.memory import InMemorySaver

from agent_app import build_agent
from scripted import happy_path_model   # swap in a real chat model in production
from trace_logger import TraceLogger

app = FastAPI()
agent = build_agent(happy_path_model(), checkpointer=InMemorySaver())


class Ask(BaseModel):
    message: str
    thread_id: str | None = None


@app.post("/runs")
def run(ask: Ask):
    thread_id = ask.thread_id or str(uuid.uuid4())
    log = TraceLogger(echo=False)
    out = agent.invoke(
        {"messages": [{"role": "user", "content": ask.message}]},
        config={"configurable": {"thread_id": thread_id}, "callbacks": [log]},
    )
    return {"thread_id": thread_id,
            "answer": out["messages"][-1].content,
            "files": sorted(out["files"]),
            "trace": log.summary()}


@app.get("/threads/{thread_id}/files")
def files(thread_id: str):
    state = agent.get_state({"configurable": {"thread_id": thread_id}})
    return {p: d["content"] for p, d in state.values.get("files", {}).items()}
