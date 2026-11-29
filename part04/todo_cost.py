"""How much prompt text does planning add? Counted locally, no model calls."""
from langchain.agents.middleware import TodoListMiddleware
from langchain.agents.middleware.todo import WRITE_TODOS_SYSTEM_PROMPT, WRITE_TODOS_TOOL_DESCRIPTION

default = TodoListMiddleware()
short = TodoListMiddleware(
    system_prompt="Use write_todos for tasks with 3+ steps. Keep one item in_progress. Mark items completed right away.",
    tool_description="Replace the whole todo list. Each item: content and status (pending, in_progress, completed).",
)
for label, mw in [("default", default), ("short custom", short)]:
    p, d = len(mw.system_prompt), len(mw.tools[0].description)
    print(f"{label:13} system prompt {p:5} chars, tool description {d:5} chars, total ~{(p + d) // 4} tokens at 4 chars/token")
