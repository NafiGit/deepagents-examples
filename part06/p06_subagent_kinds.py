"""Part 6, run 2: SubAgent dict, CompiledSubAgent, general-purpose, parallel task calls.

Scripted fake models. Each subagent gets its own fake so parallel runs stay
deterministic. Two tools sleep for 1.5 s to make parallelism visible.
"""
import sys, pathlib, time
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "common"))
from fake import FakeToolModel, ai, call

from langchain_core.tools import tool
from langchain.agents import create_agent
from deepagents import create_deep_agent, CompiledSubAgent

TOOLS_SEEN = {}


class Peek(FakeToolModel):
    """Fake that remembers which tools it was given."""
    label: str = "main"

    def bind_tools(self, tools, **kw):
        TOOLS_SEEN[self.label] = tools
        return self


@tool
def web_search(query: str) -> str:
    """Search the web (slow stub)."""
    time.sleep(1.5)
    return f"3 results for {query!r}: A, B, C"


@tool
def fetch_price(ticker: str) -> str:
    """Fetch a price (slow stub)."""
    time.sleep(1.5)
    return f"{ticker}: 101.5"


def build(main_script):
    researcher_model = Peek(label="researcher", responses=[
        ai("", call("web_search", {"query": "gVisor users"}, "s1")),
        ai("", call("write_file", {"file_path": "/research/notes.md", "content": "A, B, C\n"}, "s2")),
        ai("Found A, B and C. Notes are in /research/notes.md."),
    ])
    pricer = create_agent(
        model=Peek(label="pricer", responses=[ai("", call("fetch_price", {"ticker": "ACME"}, "p1")), ai("ACME is 101.5.")]),
        tools=[fetch_price],
        system_prompt="Return the price only.",
        name="pricer",
    )
    main = Peek(label="main", responses=main_script)
    return create_deep_agent(
        model=main,
        system_prompt="You coordinate helpers.",
        subagents=[
            {   # 1. a declarative SubAgent dict
                "name": "researcher",
                "description": "Searches the web and saves notes to /research/.",
                "system_prompt": "Search, save notes, reply in one line.",
                "tools": [web_search],
                "model": researcher_model,
            },
            # 2. a CompiledSubAgent wrapping any graph with a "messages" key
            CompiledSubAgent(name="pricer", description="Looks up a stock price.", runnable=pricer),
        ],
    )


both = [call("task", {"description": "Find who uses gVisor. Save notes.", "subagent_type": "researcher"}, "t1"),
        call("task", {"description": "Price of ACME?", "subagent_type": "pricer"}, "t2")]

# Parallel: both task calls in ONE AIMessage.
agent = build([ai("", *both), ai("Done: A, B, C; ACME 101.5.")])
t0 = time.time()
out = agent.invoke({"messages": [{"role": "user", "content": "Research gVisor users and price ACME."}]})
par = time.time() - t0

# Sequential: one task call per turn.
agent_seq = build([ai("", both[0]), ai("", both[1]), ai("Done.")])
t0 = time.time()
agent_seq.invoke({"messages": [{"role": "user", "content": "Same, one at a time."}]})
seq = time.time() - t0

task_tool = next(t for t in TOOLS_SEEN["main"] if getattr(t, "name", None) == "task")
print("main agent tools:", [getattr(t, "name", t) for t in TOOLS_SEEN["main"]])
print("researcher tools:", [getattr(t, "name", t) for t in TOOLS_SEEN["researcher"]])
print("--- task tool description (agent list) ---")
desc = task_tool.description
print(desc[desc.index("Available agent types"):desc.index("Specify subagent_type")].strip())
print("--- main agent message log ---")
for m in out["messages"]:
    extra = [tc["args"]["subagent_type"] for tc in getattr(m, "tool_calls", [])]
    print(f"  {m.type:6s} {(m.content if isinstance(m.content, str) else '')[:70]!r} {extra or ''}")
print("files visible to main agent:", list(out["files"].keys()))
print(f"wall time, two task calls in one turn : {par:.2f} s")
print(f"wall time, one task call per turn     : {seq:.2f} s")
