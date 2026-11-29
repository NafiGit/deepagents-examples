# deepagents-examples

Runnable example code for the BlogLLM series **Deep Agents in Python, From Glossary to a Working Research Agent**: https://blogllm.com/series/deep-agents

Every part of the series has its scripts here, from listing the built-in tools (part 1) to a full research agent with subagents, a todo list, a virtual filesystem and a human approval step (part 13).

**Live demo:** https://deepagents-examples.vercel.app runs the part 13 research agent. Once a model key is set on the server, it runs in **real mode**: a real LLM plans, a researcher subagent searches and reads the live web, and a critic subagent checks the draft before the final report is written. With no key it falls back to scripted fake models and says so in a banner.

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
| `demo` | The web demo (FastAPI): the part 13 agent with a real LLM and live web search, or scripted fake models when no key is set |

## Tested

On Nov 29, 2026 with the pinned versions and the fake model:

- `part13`: `python -m research_agent.run --fake --yes` finished with 19 model calls, 17 tool calls, 1 approval pause and all 4 todos completed; `pytest tests` passed 6 of 6.
- `part12`: `pytest tests` passed 8 of 8.
- Parts 1 to 12: every offline script ran to completion, except `part03/first_agent.py`, which calls a real Anthropic model and needs `ANTHROPIC_API_KEY`, and `part12/check_trajectory.py`, which takes a recorded events file as its argument. The part 10 gVisor scripts were not run here; they need Linux with root and `runsc`.

## Web demo

`demo/` is a small FastAPI app with a phone-first chat page. It picks its mode from the environment.

### Real mode (a real LLM and the live web)

Set a model key and any question works. The page streams every step as it happens (NDJSON from `POST /api/run`):

1. The lead agent writes a todo list with `write_todos`.
2. It hands a research brief to the **researcher** subagent, which calls `web_search` and `fetch_page` on the live web and saves sourced notes to `/notes/research.md` in the deepagents virtual filesystem.
3. The lead writes `/draft.md`, then sends it to the **critic** subagent, which checks every claim against the notes.
4. The lead fixes what the critic found. Writing `/final_report.md` triggers the approval interrupt (shown as a card and auto-approved in the demo), and the report ends with numbered source URLs.

Environment variables:

| Variable | Needed | What it does |
| --- | --- | --- |
| `LLM_API_KEY` | yes (or `GOOGLE_API_KEY`) | Key for any OpenAI-compatible chat endpoint. Turns real mode on. |
| `LLM_BASE_URL` | no | Default `https://api.groq.com/openai/v1` (Groq). Any OpenAI-compatible URL works (OpenAI, OpenRouter, Together, a local Ollama at `http://localhost:11434/v1`). |
| `LLM_MODEL` | no | Default `openai/gpt-oss-120b`. It needs reliable tool calling. |
| `LLM_SUBAGENT_MODEL` | no | Model for the researcher and critic. On Groq it defaults to `openai/gpt-oss-20b`, because the free plan meters tokens per minute per model, so two models double the budget. Set `same` to use `LLM_MODEL` everywhere. |
| `GOOGLE_API_KEY` | alternative | Gemini via Google's OpenAI-compatible endpoint, used only when `LLM_API_KEY` is unset. `LLM_MODEL` then defaults to `gemini-2.5-flash`. |
| `TAVILY_API_KEY` or `BRAVE_API_KEY` | recommended | A proper search API. Without one, search falls back to Bing's and DuckDuckGo's public result pages and then Wikipedia. These keyless sources are often throttled for servers and give noisier results. |
| `RATE_LIMIT_PER_HOUR` | no | Runs per visitor IP per hour, default 5. |
| `GLOBAL_RUNS_PER_HOUR` | no | Runs per hour across all visitors per server instance, default 60. |
| `RUN_SECONDS`, `WRAP_UP_SECONDS`, `MAX_MODEL_CALLS`, `MAX_SEARCHES`, `MAX_FETCHES`, `LLM_MAX_TOKENS`, `FETCH_MAX_CHARS` | no | Per-run caps, defaults 265 s, 130 s, 28, 3, 3, 2,500 and 2,000 characters per page. |

Run it locally:

```bash
pip install -r demo/requirements.txt
export LLM_API_KEY=...            # e.g. a Groq key from console.groq.com
uvicorn demo.app:app --port 8000  # from the repo root
```

On Vercel, add the same variables under Project Settings > Environment Variables and redeploy. `vercel.json` sets `maxDuration` to 300 s, the Hobby plan maximum with Fluid compute.

Safety and cost limits in real mode:

- Questions are capped at 400 characters. Each visitor IP gets 5 runs an hour, with a global cap of 60 an hour. Both counters live in memory, so they are best effort on serverless, where each instance keeps its own count. Set a spending limit with your model provider as well.
- Each run is capped at 28 model calls, 3 searches and 3 page fetches. After 130 s the tools tell the agent to stop researching and write up. At 265 s the stream ends and the page shows the latest draft.
- Small free-tier models often ignore "budget used up, write your notes" and keep searching. So once the researcher's budget is spent, or it tries to re-read a page twice, or it stops without notes, the code writes the notes file itself from the pages and results it already has and hands control back to the lead (`AutoNotes` in `demo/real_agent.py`, tested offline by `python demo/test_autonotes.py`). One over-budget call is let through first, so page reads still in budget get used; the second ends the researcher.
- If the critic comes back empty, the lead gets "Critic returned no findings." instead of a blank result, and if the lead stops without writing `/final_report.md` while time remains, the code nudges it once (`CriticNonEmpty` and `LeadNudge`, tested offline by `python demo/test_followups.py`).
- Research has to rest on real page text. After two searches, more searches are refused until a page is read; if the researcher still reads nothing, the code opens the two most relevant results itself (same blocked-address rules) before saving notes. Notes tag each line `[page text]` or `[snippet only]`, and the critic rejects claims that something did not happen ("no new version") or version/date claims the page text does not back (tested offline by `python demo/test_readpages.py`). Added after a run that read no pages and reported an out-of-date "latest version".
- Every source gets a link. After the report is written, the code checks its Sources list: a source written as a title only gets its URL from the research notes when it clearly matches, and pages that were read but not cited are added at the end. Only URLs that appear in the notes are used; a source that matches nothing is left as written (tested offline by `python demo/test_sourcelinks.py`). Added after a run whose Sources list had titles and no links.
- There are no shell, code-execution or local-file tools. `fetch_page` only fetches public http(s) addresses. It blocks localhost, private and link-local IPs (re-checked on every redirect), caps downloads at 2 MB and clips the text it returns.
- Groq's free tier allows 8,000 tokens per minute on `openai/gpt-oss-120b`. One run sends several long prompts, so free-tier runs can be slowed or cut off by rate limits. A paid Developer key (about $0.15 in and $0.60 out per million tokens) avoids that.

Files: `demo/real_agent.py` (model from env, prompts, subagents, live events, caps), `demo/real_tools.py` (web search and page fetch with SSRF guards).

### Scripted mode (no key)

With no key the page shows a banner and runs the original offline demo. Tap a suggested question (or type one) and it builds the part 13 agent on scripted fake models, runs it end to end and shows the work as collapsible steps above the reply: plan updates, the researcher and critic subagent calls, the files it read and wrote, the approval pause and the final sourced report.

Files: `demo/app.py` (API), `demo/scenarios.py` (the scripted runs), `demo/index.html` (the page), `demo/screenshots/` (phone 390x844 and desktop 1440x900, plus `shoot.py`, the Playwright script that took them).

Limits of scripted mode, honestly:

- No LLM is called. The demo knows five questions, each backed by the six saved doc summaries in `part13/corpus/`. Typed questions are matched to the closest of the five by keywords. The searches, files, todos, subagents and the approval interrupt are real deepagents code.
- In both modes the approval pause is real, but the demo approves it automatically.
- Nothing is saved between runs.
- The gVisor sandbox (part 10) and the MCP server (part 7) are not part of the live demo.

## License

MIT, see `LICENSE`.

### Running on Groq's free plan

The free plan allows about 8,000 tokens per minute and 200,000 tokens per day per model. To fit, the demo
drops the filesystem tools this team never uses (`delete`, `glob`, `grep`, `edit_file`), shortens the long
tool descriptions, adds `write_todos` explicitly (deepagents 0.7 no longer adds it by default), clips pages
to 2,000 characters, refuses to read the same URL twice and retries rate-limited calls. A run still uses
roughly 30,000 to 60,000 tokens, so expect a handful of full runs per day on the free plan. A paid Developer
key removes the per-minute squeeze.
