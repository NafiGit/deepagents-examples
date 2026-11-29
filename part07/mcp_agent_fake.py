"""Connect the stdio MCP server to create_deep_agent. Scripted model, no API key."""
import asyncio, sys
from pathlib import Path
from langchain_mcp_adapters.client import MultiServerMCPClient

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "common"))
sys.path.insert(0, str(HERE))
from fake import FakeToolModel, ai, call
from flatten import FlattenToolText
from deepagents import create_deep_agent


async def main():
    client = MultiServerMCPClient(
        {"notes": {"transport": "stdio", "command": sys.executable, "args": [str(HERE / "notes_server.py")]}}
    )
    mcp_tools = await client.get_tools()

    seen = {}

    class Recorder(FakeToolModel):
        def bind_tools(self, tools, **kw):
            seen["tools"] = [t.name if hasattr(t, "name") else t["name"] for t in tools]
            return self

    model = Recorder(responses=[
        ai("", call("search_notes", {"query": "stdio"}, "c1")),
        ai("", call("write_file", {"file_path": "/answer.md", "content": "stdio = child process over stdin/stdout"}, "c2")),
        ai("", call("word_count", {"text": "stdio = child process over stdin/stdout"}, "c3")),
        ai("Saved a 6-word answer to /answer.md."),
    ])
    agent = create_deep_agent(model=model, tools=mcp_tools, middleware=[FlattenToolText()])
    # MCP tools are async, so use ainvoke.
    result = await agent.ainvoke({"messages": [{"role": "user", "content": "What is the stdio transport? Save a short answer."}]})
    print("tools the model was offered:", seen["tools"])
    for m in result["messages"]:
        extra = f" calls={[c['name'] for c in m.tool_calls]}" if getattr(m, "tool_calls", None) else ""
        name = f" ({m.name})" if getattr(m, "name", None) else ""
        print(f"{m.type}{name}: {m.content!s}{extra}")
    print("files:", {k: v["content"] for k, v in result["files"].items()})


asyncio.run(main())
