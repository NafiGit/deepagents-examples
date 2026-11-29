"""Shared setup for the part 2 comparison: one task, one tool, two agents.

The tool returns real text: the first 4,000 characters of a source file
from the installed deepagents package. Four reads add roughly 16,000
characters of tool output to the conversation.
"""
import pathlib
import deepagents
from langchain.agents import create_agent
from langchain.agents.middleware import TodoListMiddleware
from langchain_core.tools import tool
from deepagents import create_deep_agent, FilesystemMiddleware

PKG = pathlib.Path(deepagents.__file__).parent
MODULES = ["graph", "middleware/subagents", "middleware/memory", "middleware/skills"]

TASK = (
    "Read these four deepagents source modules with the read_module tool, one at a time: "
    + ", ".join(MODULES)
    + ". Then reply with exactly four lines, one per module, saying in plain words what that module does."
)


@tool
def read_module(name: str) -> str:
    """Return the first 4000 characters of a deepagents source module, e.g. 'graph' or 'middleware/memory'."""
    path = PKG / f"{name}.py"
    if not path.exists():
        return f"No module named {name}. Valid names: {MODULES}"
    return path.read_text()[:4000]


def build_plain(model):
    """A plain tool-calling loop: LangChain create_agent, one tool, short prompt."""
    return create_agent(model, tools=[read_module], system_prompt="You are a helpful assistant.")


def build_deep(model):
    """The same task as a deep agent: planning tool plus offloading of big tool results."""
    return create_deep_agent(
        model=model,
        tools=[read_module],
        system_prompt="You are a helpful assistant.",
        middleware=[
            TodoListMiddleware(),
            # Replace the default FilesystemMiddleware (matched by name) with a
            # lower offload threshold: results over ~500 tokens go to a file.
            FilesystemMiddleware(tool_token_limit_before_evict=500),
        ],
    )
