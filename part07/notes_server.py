"""A tiny MCP server with two tools, served over stdio.

Run it by hand with:  python notes_server.py
An MCP client (like langchain-mcp-adapters) starts it as a subprocess.
"""
from mcp.server.fastmcp import FastMCP

mcp = FastMCP("notes")

NOTES = {
    "mcp": "MCP is an open protocol for connecting AI apps to tools and data.",
    "stdio": "The stdio transport runs the server as a child process and talks over stdin/stdout.",
    "deepagents": "deepagents is a LangChain library for long-running agents.",
}


@mcp.tool()
def search_notes(query: str) -> list[str]:
    """Search the team notes. Returns every note whose key or text contains the query."""
    q = query.lower()
    return [f"{k}: {v}" for k, v in NOTES.items() if q in k or q in v.lower()]


@mcp.tool()
def word_count(text: str) -> int:
    """Count the words in a piece of text."""
    return len(text.split())


if __name__ == "__main__":
    mcp.run(transport="stdio")
