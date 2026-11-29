"""Count how big each model request gets, step by step, for a plain loop vs a deep agent.

No API key. A scripted fake model replays a fixed trajectory (the same tool
calls for both agents) and counts each request it receives with
langchain_core's count_tokens_approximately (about 4 characters per token,
tool schemas included). These are local estimates, not billed tokens.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "common"))
from typing import Any
from fake import FakeToolModel, ai, call
from langchain_core.messages.utils import count_tokens_approximately
from task_setup import build_plain, build_deep

LONG = ["graph", "middleware/subagents", "middleware/memory", "middleware/skills",
        "middleware/filesystem", "middleware/summarization", "middleware/async_subagents",
        "middleware/rubric", "backends/state", "backends/store", "backends/filesystem",
        "backends/composite"]


class CountingFake(FakeToolModel):
    counts: list = []
    tools_seen: Any = None

    def bind_tools(self, tools, **kw):
        self.tools_seen = tools
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kw):
        self.counts.append(count_tokens_approximately(messages, tools=self.tools_seen))
        return super()._generate(messages, stop=stop, run_manager=run_manager, **kw)


def run(build, responses):
    CountingFake.counts = []
    m = CountingFake(responses=responses)
    out = build(m).invoke({"messages": [{"role": "user", "content": "task"}]})
    return list(m.counts), out


# A) Replay of the real Llama 4 Scout plain run: 4 reads in one turn, then the answer.
four = ["graph", "middleware/subagents", "middleware/memory", "middleware/skills"]
replay = lambda: [ai("", *[call("read_module", {"name": n}, id=f"r{i}") for i, n in enumerate(four)]), ai("four lines")]
for label, build in [("plain", build_plain), ("deep", build_deep)]:
    c, _ = run(build, replay())
    print(f"A) 4 parallel reads, {label:5}: per call {c}, total {sum(c)}")

# B) A longer task: 12 reads, one per turn (the deep agent also plans first).
plan = [{"content": f"read {n}", "status": "pending"} for n in LONG]
plan[0]["status"] = "in_progress"
reads = [ai("", call("read_module", {"name": n}, id=f"s{i}")) for i, n in enumerate(LONG)]
plain_resp = reads + [ai("twelve lines")]
deep_resp = [ai("", call("write_todos", {"todos": plan}, id="plan"))] + reads + [ai("twelve lines")]

pc, pout = run(build_plain, plain_resp)
dc, dout = run(build_deep, deep_resp)
print(f"\nB) 12 sequential reads")
print(f"plain per call: {pc}")
print(f"deep  per call: {dc}")
print(f"plain total {sum(pc)}, last request {pc[-1]}")
print(f"deep  total {sum(dc)}, last request {dc[-1]}")
print("deep files:", len(dout['files']), "offloaded results under /large_tool_results/")

# C) The same pattern stretched to 30 reads (the 12 modules, cycled).
names30 = [LONG[i % len(LONG)] for i in range(30)]
reads30 = [ai("", call("read_module", {"name": n}, id=f"t{i}")) for i, n in enumerate(names30)]
plan30 = [{"content": "read all 30 modules", "status": "in_progress"}]
pc, _ = run(build_plain, reads30 + [ai("done")])
dc, _ = run(build_deep, [ai("", call("write_todos", {"todos": plan30}, id="p30"))] + reads30 + [ai("done")])
print(f"\nC) 30 sequential reads")
print(f"plain total {sum(pc)}, last request {pc[-1]}")
print(f"deep  total {sum(dc)}, last request {dc[-1]}")
for step in (1, 5, 10, 15, 20, 25, 30):
    print(f"  after {step:2} reads: plain {pc[step]:6}  deep {dc[step + 1]:6}")
