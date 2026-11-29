"""Part 6, run 3: the built-in general-purpose subagent and what it receives.

One scripted fake model is shared by the main agent and the general-purpose
subagent (it inherits the main model), so the script interleaves their turns.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "common"))
from fake import FakeToolModel, ai, call

from deepagents import create_deep_agent

REQUESTS = []


class Spy(FakeToolModel):
    def _generate(self, messages, *a, **k):
        REQUESTS.append(messages)
        return super()._generate(messages, *a, **k)


model = Spy(responses=[
    # main agent, call 1: delegate
    ai("Delegating.", call("task", {"description": "Count the words in /draft.md and write the number to /count.txt. Reply with the number only.",
                                    "subagent_type": "general-purpose"}, "t1")),
    # general-purpose subagent, calls 1-3
    ai("", call("read_file", {"file_path": "/draft.md"}, "g1")),
    ai("", call("write_file", {"file_path": "/count.txt", "content": "6\n"}, "g2")),
    ai("6"),
    # main agent, call 2
    ai("The draft has 6 words."),
])
agent = create_deep_agent(model=model, system_prompt="You are the main agent. SECRET-MAIN-PROMPT.")
out = agent.invoke({
    "messages": [{"role": "user", "content": "Earlier chat: my name is Asha. Now count words in my draft."}],
    "files": {"/draft.md": {"content": "Deep agents keep context small.\n", "encoding": "utf-8"}},
})

gp_first = REQUESTS[1]
print("general-purpose subagent, first request:")
for m in gp_first:
    text = m.content if isinstance(m.content, str) else str(m.content)
    print(f"  {m.type}: {text[:160]!r}{' ...' if len(text) > 160 else ''}")
print("sees main system prompt?", any("SECRET-MAIN-PROMPT" in str(m.content) for m in gp_first))
print("sees user's earlier chat?", any("Asha" in str(m.content) for m in gp_first))
print("main agent got back:", [m.content for m in out["messages"] if m.type == "tool"])
print("main agent message count:", len(out["messages"]), "| subagent requests made:", len(REQUESTS) - 2)
print("/count.txt in shared state:", out["files"]["/count.txt"]["content"].strip())
