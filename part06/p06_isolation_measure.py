"""Part 6, run 1: measure the main agent's context with and without a subagent.

Deterministic: scripted fake models, and every request the agent sends to a
model is recorded and counted with tiktoken (o200k_base). The count covers the
system message, every message in the request, and the JSON schemas of the
tools bound to that model.
"""
import sys, pathlib, json, random
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "common"))
from fake import FakeToolModel, ai, call

import tiktoken
from langchain_core.utils.function_calling import convert_to_openai_tool
from deepagents import create_deep_agent

enc = tiktoken.get_encoding("o200k_base")
LOG: list = []


def msg_text(m) -> str:
    parts = [m.type, m.content if isinstance(m.content, str) else json.dumps(m.content)]
    for tc in getattr(m, "tool_calls", []) or []:
        parts.append(json.dumps({"name": tc["name"], "args": tc["args"]}))
    return "\n".join(parts)


class Recorder(FakeToolModel):
    """Fake model that records the size of every request it receives."""
    label: str = "model"
    tool_tokens: int = 0

    def bind_tools(self, tools, **kw):
        schemas = [convert_to_openai_tool(t) for t in tools]
        self.tool_tokens = len(enc.encode(json.dumps(schemas)))
        return self

    def _generate(self, messages, *a, **k):
        msg_tokens = sum(len(enc.encode(msg_text(m))) for m in messages)
        LOG.append({"who": self.label, "messages": len(messages),
                         "input_tokens": msg_tokens + self.tool_tokens})
        return super()._generate(messages, *a, **k)


# Five synthetic log files, 100 lines each (one read_file page by default).
random.seed(7)
def log_file(svc):
    lines = []
    for i in range(100):
        code = random.choice([200] * 9 + [500])
        lines.append(f"2026-11-28T09:{i // 60:02d}:{i % 60:02d}Z {svc} req={random.randint(10**7, 10**8)} path=/v1/orders/{random.randint(1, 9999)} status={code} ms={random.randint(5, 900)}")
    return "\n".join(lines) + "\n"
SERVICES = ["api", "auth", "billing", "search", "worker"]
FILES = {f"/logs/{s}.log": {"content": log_file(s), "encoding": "utf-8"} for s in SERVICES}
SUMMARY = ("api 9 errors, auth 11, billing 12, search 8, worker 10. "
           "billing has the most 500s; check it first.")
FOLLOW_UPS = ["Which service is worst?", "Draft a one-line status update.", "Anything else to check?"]


def run(delegate: bool):
    LOG.clear()
    main = Recorder(responses=[], label="main")
    reads = [call("read_file", {"file_path": f"/logs/{s}.log"}, f"r{i}") for i, s in enumerate(SERVICES)]
    if delegate:
        sub = Recorder(label="subagent", responses=[*(ai("", r) for r in reads), ai(SUMMARY)])
        main.responses = [
            ai("", call("task", {"description": "Read every file in /logs/ and count status=500 lines per service. Return one short paragraph.",
                                 "subagent_type": "log-analyst"}, "t1")),
            ai(SUMMARY),
            *[ai(f"Answer {i + 1}.") for i in range(len(FOLLOW_UPS))],
        ]
        subagents = [{"name": "log-analyst", "description": "Reads log files and returns a short error summary.",
                      "system_prompt": "You read logs and return only a short summary.", "model": sub}]
    else:
        main.responses = [*(ai("", r) for r in reads), ai(SUMMARY),
                          *[ai(f"Answer {i + 1}.") for i in range(len(FOLLOW_UPS))]]
        subagents = None

    agent = create_deep_agent(model=main, subagents=subagents,
                              system_prompt="You are an on-call assistant.")
    state = agent.invoke({"messages": [{"role": "user", "content": "Summarize the errors in /logs/."}], "files": FILES})
    for q in FOLLOW_UPS:  # three more user turns on top of the same history
        state = agent.invoke({"messages": state["messages"] + [{"role": "user", "content": q}], "files": state["files"]})
    print(f"  (tool schemas bound to main model: {main.tool_tokens} tokens)")
    return list(LOG), state


for delegate in (False, True):
    log, state = run(delegate)
    name = "WITH subagent" if delegate else "NO subagent"
    main_calls = [r for r in log if r["who"] == "main"]
    sub_calls = [r for r in log if r["who"] == "subagent"]
    print(f"=== {name}")
    for i, r in enumerate(main_calls, 1):
        print(f"  main call {i:2d}: {r['messages']:2d} msgs, {r['input_tokens']:6d} input tokens")
    for i, r in enumerate(sub_calls, 1):
        print(f"  sub  call {i:2d}: {r['messages']:2d} msgs, {r['input_tokens']:6d} input tokens")
    print(f"  main-agent messages kept in state: {len(state['messages'])}")
    print(f"  main total input tokens: {sum(r['input_tokens'] for r in main_calls)}")
    print(f"  subagent total input tokens: {sum(r['input_tokens'] for r in sub_calls)}")
    print(f"  last main call input tokens: {main_calls[-1]['input_tokens']}")
