"""Your first deep agent. Pass any tool-calling chat model, or a provider:model string."""
from deepagents import create_deep_agent


def build_agent(model="anthropic:claude-sonnet-4-6"):
    return create_deep_agent(
        model=model,
        system_prompt="You are a concise research assistant. Save your notes to files.",
    )


def show(result):
    for m in result["messages"]:
        calls = [c["name"] for c in getattr(m, "tool_calls", [])]
        print(f"{type(m).__name__:12} calls={calls} {str(m.content)[:70]!r}")
    for path, f in result["files"].items():
        print(f"\n--- {path} ---\n{f['content']}")


if __name__ == "__main__":
    agent = build_agent()
    show(agent.invoke({"messages": [{"role": "user", "content": "Write /notes.md with three facts about LangGraph."}]}))
