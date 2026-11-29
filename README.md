# deepagents-examples

Runnable example code for the BlogLLM series **Deep Agents in Python, From Glossary to a Working Research Agent**: https://blogllm.com/series/deep-agents

Every part of the series has its scripts here, from listing the built-in tools (part 1) to a full research agent with subagents, a todo list, a virtual filesystem and a human approval step (part 13).

**Live demo:** https://deepagents-examples.vercel.app (runs the part 13 research agent on scripted fake models, no key, no cost)

> This is independent example code written for the series. It is not LangChain's code and is not affiliated with LangChain. It uses LangChain's open-source [`deepagents`](https://github.com/langchain-ai/deepagents) library (MIT).

## Versions

Pinned to `deepagents==0.7.42`, langchain 1.5.2, langchain-core 1.8.5, langgraph 1.2.24, Python 3.12. Full pins are in `requirements.txt`.

## Run it

```bash
python3.12 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
python part01/list_tools.py
```

Most scripts use a scripted fake chat model (`common/fake.py`), so they run offline, free and give the same output every time. No API key is needed for them.

The capstone research agent:

```bash
cd part13
python -m research_agent.run --fake --yes   # scripted models, no key
pytest tests -v
```

To use a real model, pass a provider string such as `anthropic:claude-sonnet-4-6` and set that provider's API key, for example `python -m research_agent.run --model anthropic:claude-sonnet-4-6` in `part13/`.

## Layout

| Folder | What it covers |
|---|---|
| `common/fake.py` | Scripted fake chat model used by most scripts |
| `part01` | The tools and graph nodes a deep agent starts with |
| `part02` | Why deep agents: context growth and offloading |
| `part03` | Your first deep agent, model providers, inspecting the agent |
| `part04` | Planning with the todo list |
| `part05` | The virtual filesystem: state, store, composite backends, permissions, offloading |
| `part06` | Subagents and context isolation |
| `part07` | Custom tools and MCP tools (includes a small stdio MCP server) |
| `part08` | Human approval and custom middleware |
| `part09` | Memory (AGENTS.md) and skills |
| `part10` | A gVisor (`runsc`) sandbox backend. Needs Linux, root and a `runsc` binary from https://gvisor.dev/docs/user_guide/install/ |
| `part11` | The graph underneath: streaming, checkpoints, summarisation |
| `part12` | Debugging and evaluating: trajectory checks, rubric evals, tests |
| `part13` | Capstone research agent with its own README and tests |
| `demo` | The web demo (FastAPI) that runs the part 13 agent on the fake models |

## Tested

On Nov 29, 2026 with the pinned versions and the fake model:

- `part13`: `python -m research_agent.run --fake --yes` finished with 19 model calls, 17 tool calls, 1 approval pause and all 4 todos completed; `pytest tests` passed 6 of 6.
- `part12`: `pytest tests` passed 8 of 8.
- Parts 1 to 12: every offline script ran to completion, except `part03/first_agent.py`, which calls a real Anthropic model and needs `ANTHROPIC_API_KEY`, and `part12/check_trajectory.py`, which takes a recorded events file as its argument. The part 10 gVisor scripts were not run here; they need Linux with root and `runsc`.

## Web demo

`demo/` is a small FastAPI app with a phone-first chat page. Tap a suggested question (or type one) and it builds the part 13 agent, runs it end to end and shows the work as collapsible steps above the reply: plan updates, the researcher and critic subagent calls (with what each one did in its own context), the files it read and wrote, the approval pause and the final sourced report.

```bash
pip install -r demo/requirements.txt
uvicorn demo.app:app --port 8000    # from the repo root
```

Files: `demo/app.py` (API), `demo/scenarios.py` (the scripted runs), `demo/index.html` (the page), `demo/screenshots/` (phone 390x844 and desktop 1440x900, plus `shoot.py`, the Playwright script that took them).

Limits of the live demo, honestly:

- No LLM is called. The models are scripted, so the demo knows five questions, each backed by the six saved doc summaries in `part13/corpus/`. Typed questions are matched to the closest of the five by keywords; anything else gets a reply listing what it can do. The searches, files, todos, subagents and the approval interrupt are real deepagents code.
- The approval pause is real, but the demo approves it automatically.
- Nothing is saved between runs.
- The gVisor sandbox (part 10) and the MCP server (part 7) are not part of the live demo.

## License

MIT, see `LICENSE`.
