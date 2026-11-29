"""The four stream modes a UI cares about, on one deep agent run with a subagent.

Scripted fake model: the main agent delegates to a "counter" subagent through the
`task` tool; the subagent calls a tool that emits custom progress events.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "common"))
from fake import FakeToolModel, ai, call  # noqa: E402

from langchain_core.tools import tool  # noqa: E402
from langgraph.config import get_stream_writer  # noqa: E402

from deepagents import create_deep_agent  # noqa: E402


@tool
def count_lines(text: str) -> str:
    """Count lines in text, reporting progress as it goes."""
    writer = get_stream_writer()
    lines = text.splitlines()
    for i, _ in enumerate(lines, 1):
        writer({"progress": f"{i}/{len(lines)}"})
    return f"{len(lines)} lines"


def build():
    model = FakeToolModel(responses=[
        # main agent: delegate
        ai("", call("task", {"description": "Count the lines in: a\nb\nc",
                             "subagent_type": "counter"}, "t1")),
        # subagent: use its tool, then answer
        ai("", call("count_lines", {"text": "a\nb\nc"}, "c1")),
        ai("There are 3 lines."),
        # main agent: final answer
        ai("The counter subagent says: 3 lines."),
    ])
    return create_deep_agent(
        model=model,
        subagents=[{
            "name": "counter",
            "description": "Counts lines in text.",
            "system_prompt": "You count lines.",
            "tools": [count_lines],
        }],
    )


def short(x, n=110):
    s = repr(x).replace("\\n", " ")
    return s if len(s) <= n else s[:n] + "..."


msg = {"messages": [{"role": "user", "content": "How many lines?"}]}

print("=== stream_mode='updates' (subgraphs=True): (namespace, {node: update})")
for ns, update in build().stream(msg, stream_mode="updates", subgraphs=True):
    for node, val in update.items():
        keys = sorted(val.keys()) if isinstance(val, dict) else type(val).__name__
        print(f"  ns={ns!s:28.28} node={node:40s} keys={keys}")

print("\n=== stream_mode='values': full state after every step")
for i, state in enumerate(build().stream(msg, stream_mode="values")):
    print(f"  step {i}: {len(state['messages'])} messages, last={state['messages'][-1].type}")

print("\n=== stream_mode='messages' (subgraphs=True): (namespace, (chunk, metadata))")
for ns, (chunk, meta) in build().stream(msg, stream_mode="messages", subgraphs=True):
    print(f"  ns={ns!s:28.28} node={meta.get('langgraph_node'):6s} "
          f"agent={meta.get('lc_agent_name')} {chunk.type}: {short(chunk.content or chunk.tool_calls, 60)}")

print("\n=== stream_mode=['custom','updates'] (subgraphs=True): (namespace, mode, data)")
for ns, mode, data in build().stream(msg, stream_mode=["custom", "updates"], subgraphs=True):
    if mode == "custom":
        print(f"  CUSTOM ns={ns!s:28.28} {data}")
    else:
        print(f"  update ns={ns!s:28.28} nodes={list(data)}")
