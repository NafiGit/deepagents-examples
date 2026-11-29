"""A small custom middleware: count model calls, time tools, block one path."""
import sys, time
from pathlib import Path
from langchain.agents.middleware import AgentMiddleware
from langchain_core.messages import ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
from fake import FakeToolModel, ai, call
from deepagents import create_deep_agent


class AuditMiddleware(AgentMiddleware):
    """Logs every model call and tool call. Refuses writes under /secrets/."""

    def __init__(self):
        super().__init__()
        self.model_calls = 0

    def before_agent(self, state, runtime):
        print(f"[before_agent] {len(state['messages'])} message(s) in")
        return None

    def before_model(self, state, runtime):
        self.model_calls += 1
        print(f"[before_model] model call #{self.model_calls}")
        return None

    def after_model(self, state, runtime):
        # HITL's after_model runs before ours and may append ToolMessages,
        # so find the last AI message instead of taking messages[-1].
        last = next(m for m in reversed(state["messages"]) if m.type == "ai")
        print(f"[after_model] model asked for {[c['name'] for c in last.tool_calls]}")
        return None

    def wrap_tool_call(self, request, handler):
        name, args = request.tool_call["name"], request.tool_call["args"]
        if name == "write_file" and str(args.get("file_path", "")).startswith("/secrets/"):
            print(f"[wrap_tool_call] BLOCKED {name} {args['file_path']}")
            return ToolMessage(content="Blocked by policy: /secrets/ is read-only.",
                               tool_call_id=request.tool_call["id"], name=name, status="error")
        t0 = time.perf_counter()
        out = handler(request)
        print(f"[wrap_tool_call] {name} took {(time.perf_counter() - t0) * 1000:.1f} ms")
        return out

    def after_agent(self, state, runtime):
        print(f"[after_agent] done after {self.model_calls} model call(s)")
        return None


model = FakeToolModel(responses=[
    ai("", call("write_file", {"file_path": "/secrets/key.txt", "content": "x"}, "c1"),
           call("write_file", {"file_path": "/notes/todo.md", "content": "- ship part 8"}, "c2")),
    ai("", call("delete", {"file_path": "/notes/todo.md"}, "c3")),
    ai("Done."),
])
agent = create_deep_agent(
    model=model,
    middleware=[AuditMiddleware()],
    # Pause on delete, but only for paths under /notes/.
    interrupt_on={"delete": {"allowed_decisions": ["approve", "reject"],
                             "when": lambda req: req.tool_call["args"].get("file_path", "").startswith("/notes/")}},
    checkpointer=InMemorySaver(),
)
cfg = {"configurable": {"thread_id": "audit-1"}}
r = agent.invoke({"messages": [{"role": "user", "content": "Save my todo, then clean up."}]}, cfg)
print("paused on:", [a["name"] + " " + a["args"]["file_path"] for a in r["__interrupt__"][0].value["action_requests"]])
r = agent.invoke(Command(resume={"decisions": [{"type": "reject"}]}), cfg)
print("files:", list(r["files"]))
for m in r["messages"]:
    if m.type == "tool":
        print(f"tool ({m.name}, {m.status}): {m.content}")
