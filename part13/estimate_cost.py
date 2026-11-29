"""Estimate the cost of one capstone run from the fake run's measured request sizes.
Inputs: out/fake.jsonl (prompt chars per model call), the scripted outputs,
4.13 chars/token (logs/part13-chars-per-token.txt), and the Workers AI price page
(developers.cloudflare.com/workers-ai/platform/pricing, updated 2026-11-18):
Llama 4 Scout $0.270 / M input, $0.850 / M output, 24,545 / 77,273 neurons per M."""
import json
from research_agent import fake_models as fm

CPT = 4.13
events = [json.loads(l) for l in open("out/fake.jsonl")]
models = [e for e in events if e["kind"] == "model"]
in_chars = sum(e["prompt_chars"] for e in models)
outs = [*fm.main_model().responses, *fm.researcher_model().responses, *fm.critic_model().responses]
out_chars = sum(len(str(m.content)) + len(json.dumps(m.tool_calls)) for m in outs)
tin, tout = in_chars / CPT, out_chars / CPT
usd = tin / 1e6 * 0.270 + tout / 1e6 * 0.850
neurons = tin / 1e6 * 24545 + tout / 1e6 * 77273
by_agent = {}
for e in models:
    by_agent[e["agent"]] = by_agent.get(e["agent"], 0) + e["prompt_chars"] / CPT
print(f"model calls: {len(models)}")
print(f"input chars {in_chars} -> ~{tin:,.0f} input tokens")
print(f"output chars {out_chars} -> ~{tout:,.0f} output tokens")
print("input tokens by agent:", {k: round(v) for k, v in by_agent.items()})
print(f"cost per run: ~${usd:.4f}  | ~{neurons:,.0f} neurons (free tier 10,000/day)")
print(f"runs per free day: ~{10000 / neurons:.1f} | 1,000 runs: ~${usd * 1000:.2f}")
