"""The small deep agent that Part 12 traces, tests and serves."""
from langchain.agents.middleware import TodoListMiddleware
from langchain_core.tools import tool
from deepagents import create_deep_agent

SYSTEM_PROMPT = (
    "You count words for the user. First call write_todos with a short plan. "
    "Use the word_count tool, then save the answer to /report.md with write_file, "
    "mark every todo completed, and reply with one sentence."
)


@tool
def word_count(text: str) -> int:
    """Count the words in a piece of text."""
    return len(text.split())


def build_agent(model, checkpointer=None, debug=False, middleware=()):
    return create_deep_agent(
        model=model,
        tools=[word_count],
        system_prompt=SYSTEM_PROMPT,
        middleware=[TodoListMiddleware(), *middleware],
        checkpointer=checkpointer,
        debug=debug,
    )
