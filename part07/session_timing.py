"""Time MCP tool calls: a new stdio session per call vs one reused session."""
import asyncio, sys, time
from pathlib import Path
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_mcp_adapters.tools import load_mcp_tools

HERE = Path(__file__).resolve().parent
CONN = {"notes": {"transport": "stdio", "command": sys.executable, "args": [str(HERE / "notes_server.py")]}}
N = 5


async def timed(tool):
    out = []
    for _ in range(N):
        t0 = time.perf_counter()
        await tool.ainvoke({"text": "one two three"})
        out.append(time.perf_counter() - t0)
    return out


async def main():
    client = MultiServerMCPClient(CONN)
    per_call = await timed(next(t for t in await client.get_tools() if t.name == "word_count"))
    async with client.session("notes") as session:
        tools = await load_mcp_tools(session)
        reused = await timed(next(t for t in tools if t.name == "word_count"))
    print("new session per call (s):", [round(x, 3) for x in per_call])
    print("one reused session (s):  ", [round(x, 3) for x in reused])
    print(f"mean per call: {sum(per_call)/N:.3f} s vs {sum(reused)/N:.3f} s")


asyncio.run(main())
