"""Start the stdio MCP server, list its tools as LangChain tools, call one directly."""
import asyncio, json, sys
from pathlib import Path
from langchain_mcp_adapters.client import MultiServerMCPClient

SERVER = str(Path(__file__).with_name("notes_server.py"))


async def main():
    client = MultiServerMCPClient(
        {
            "notes": {
                "transport": "stdio",
                "command": sys.executable,
                "args": [SERVER],
            }
        }
    )
    tools = await client.get_tools()
    for t in tools:
        print(f"name: {t.name}")
        print(f"  type: {type(t).__name__}")
        print(f"  description: {t.description}")
        print(f"  args schema: {json.dumps(t.args_schema)}")
    search = next(t for t in tools if t.name == "search_notes")
    result = await search.ainvoke({"query": "stdio"})
    print("direct call search_notes('stdio') ->", result)


asyncio.run(main())
