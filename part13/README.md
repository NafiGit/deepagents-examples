# Research deep agent (blogllm.com Deep Agents series, part 13)

A planner agent with a todo list, a `researcher` subagent that searches a local
corpus of saved docs, a `critic` subagent, notes and drafts in the virtual
filesystem, and a human approval step before `/final_report.md` is written.
Tested with deepagents 0.7.42, langchain 1.5.2, langgraph 1.2.24, Python 3.12.

```
research_agent/
  agent.py         build_research_agent(): prompts, subagents, interrupt_on, checkpointer
  tools.py         search_docs and read_doc over corpus/*.md (no key, no network)
  run.py           CLI: runs the agent, handles the approval pause, saves out/
  trace_logger.py  callback handler: per-call latency, tokens, agent name
  fake_models.py   scripted models for a key-free run (also counts prompt chars)
corpus/            6 short summaries of public docs, each with its source URL
tests/             pytest evals on the fake models
estimate_cost.py   cost estimate from a fake run's measured request sizes
```

## Run it

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt

# 1. No key needed: scripted models, real tools, files, todos and approval
python -m research_agent.run --fake --yes
pytest tests -v

# 2. A real model (any tool-calling chat model init_chat_model accepts)
export ANTHROPIC_API_KEY=...
python -m research_agent.run --model anthropic:claude-sonnet-4-6
```

The real run stops before `/final_report.md` and prints the report. Type
`approve` to write it or `reject` to send the agent a reason. Results land in
`out/`: the files the agent wrote, `real.jsonl` (one line per model or tool
call) and `real-summary.json`.

To research your own material, drop `.md` files into `corpus/` with a first
block of `source: <url>` and `title: <text>` lines, then a blank line.
