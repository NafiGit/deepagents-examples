"""Scripted fake models for a repeatable, key-free run of the whole graph.
Each AIMessage carries tool calls, so the real tools, subagents, files,
todos and approval interrupt all run for real. Only the model is fake."""
import json
from typing import Any

from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage
from langchain_core.utils.function_calling import convert_to_openai_tool


class FakeToolModel(FakeMessagesListChatModel):
    """Scripted model that also measures the size of every request it gets
    (system prompt + messages + tool schemas) and reports it in
    response_metadata["prompt_chars"], so a trace shows how context grows."""

    _tool_chars: int = 0

    def bind_tools(self, tools: Any, **kwargs: Any):
        self._tool_chars = len(json.dumps([convert_to_openai_tool(t) for t in tools]))
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        result = super()._generate(messages, stop=stop, run_manager=run_manager, **kwargs)
        chars = self._tool_chars + sum(
            len(str(m.content)) + len(json.dumps(getattr(m, "tool_calls", []) or []))
            for m in messages)
        msg = result.generations[0].message.model_copy(deep=True)
        msg.response_metadata["prompt_chars"] = chars
        result.generations[0].message = msg
        return result


def call(name, args, id):
    return {"name": name, "args": args, "id": id, "type": "tool_call"}


def ai(text="", *calls):
    return AIMessage(content=text, tool_calls=list(calls))


S = "https://docs.langchain.com/oss/python/deepagents/"
NOTES = f"""# Research notes
- Task planning is opt-in since v0.7: pass TodoListMiddleware to get write_todos. ({S}overview)
- LangGraph checkpoints state at each step, so interrupted runs resume from the last checkpoint. ({S}going-to-production)
- Every invocation should carry a thread_id; the checkpointer uses it to resume history. ({S}going-to-production)
- Agent Server needs PostgreSQL for persistence and Redis for signaling; it injects its own checkpointer. (https://docs.langchain.com/langsmith/agent-server)
- Tracing turns on with LANGSMITH_TRACING=true and LANGSMITH_API_KEY; subagent runs carry lc_agent_name. (https://docs.langchain.com/langsmith/trace-deep-agents)
"""
DRAFT = f"""# Running a deep agent in production
Planning: add TodoListMiddleware, because planning is opt-in since v0.7. ({S}overview)
Persistence: pass a thread_id on every call; checkpoints let runs resume. ({S}going-to-production)
Deployment: Agent Server brings PostgreSQL and Redis.
Tracing: set LANGSMITH_TRACING=true and LANGSMITH_API_KEY. (https://docs.langchain.com/langsmith/trace-deep-agents)
"""
FINAL = DRAFT.replace(
    "Deployment: Agent Server brings PostgreSQL and Redis.",
    "Deployment: Agent Server uses PostgreSQL and Redis and injects its own checkpointer, "
    "so do not set one in deployed graph code. (https://docs.langchain.com/langsmith/agent-server)",
) + "Filter traces per subagent with the lc_agent_name metadata key. (https://docs.langchain.com/langsmith/trace-deep-agents)\n"

TODOS = ["Research the question", "Write /draft.md", "Get a critique", "Write /final_report.md"]


def todos(*statuses):
    return {"todos": [{"content": c, "status": s} for c, s in zip(TODOS, statuses)]}


def main_model():
    return FakeToolModel(responses=[
        ai("", call("write_todos", todos("in_progress", "pending", "pending", "pending"), "m1")),
        ai("", call("task", {"subagent_type": "researcher", "description":
            "Find what production deep agents need: planning, persistence, deployment, tracing. "
            "Save sourced notes to /notes/research.md."}, "m2")),
        ai("", call("write_todos", todos("completed", "in_progress", "pending", "pending"), "m3")),
        ai("", call("read_file", {"file_path": "/notes/research.md"}, "m4")),
        ai("", call("write_file", {"file_path": "/draft.md", "content": DRAFT}, "m5")),
        ai("", call("write_todos", todos("completed", "completed", "in_progress", "pending"), "m6")),
        ai("", call("task", {"subagent_type": "critic", "description":
            "Review /draft.md against /notes/research.md."}, "m7")),
        ai("", call("write_todos", todos("completed", "completed", "completed", "in_progress"), "m8")),
        ai("", call("write_file", {"file_path": "/final_report.md", "content": FINAL}, "m9")),
        ai("", call("write_todos", todos("completed", "completed", "completed", "completed"), "m10")),
        ai("The report is in /final_report.md. The critic found one unsourced claim and one gap, both fixed."),
    ])


def researcher_model():
    return FakeToolModel(responses=[
        ai("", call("search_docs", {"query": "todo planning opt-in", "k": 2}, "r1")),
        ai("", call("search_docs", {"query": "checkpoint thread_id persistence", "k": 3}, "r2")),
        ai("", call("read_doc", {"doc_id": "agent-server"}, "r3")),
        ai("", call("search_docs", {"query": "LANGSMITH_TRACING lc_agent_name", "k": 2}, "r4")),
        ai("", call("write_file", {"file_path": "/notes/research.md", "content": NOTES}, "r5")),
        ai("I saved 5 sourced findings to /notes/research.md."),
    ])


def critic_model():
    return FakeToolModel(responses=[
        ai("", call("read_file", {"file_path": "/draft.md"}, "c1"),
               call("read_file", {"file_path": "/notes/research.md"}, "c2")),
        ai("1. 'Agent Server brings PostgreSQL and Redis' has no source URL, and the draft misses "
           "that the server injects its own checkpointer.\n2. The note about lc_agent_name is missing."),
    ])
