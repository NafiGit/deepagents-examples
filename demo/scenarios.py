"""Scripted scenarios for the web demo.

The demo has no LLM. Each scenario scripts the three fake models (research
lead, researcher subagent, critic subagent) the same way part13's
fake_models.py does, so the real deepagents graph, tools, todos, virtual
files, subagents and approval pause all run for real. Every fact in the
notes comes from part13/corpus/*.md, and the researcher's searches run
against that corpus for real.
"""
from research_agent.fake_models import FakeToolModel, ai, call
from research_agent import fake_models as prod
from research_agent.run import QUESTION as PROD_QUESTION

S = "https://docs.langchain.com/oss/python/deepagents/"
OVERVIEW = S + "overview"
PROD = S + "going-to-production"
SERVER = "https://docs.langchain.com/langsmith/agent-server"
TRACE = "https://docs.langchain.com/langsmith/trace-deep-agents"
RUBRIC = "https://github.com/langchain-ai/deepagents (middleware/rubric.py, v0.7.42)"
PRICING = "https://developers.cloudflare.com/workers-ai/platform/pricing/"

TODOS = ["Research the question", "Write /draft.md", "Get a critique", "Write /final_report.md"]

SCENARIOS = [
    {
        "id": "production",
        "label": "What does a team need to run a deep agent in production?",
        "question": PROD_QUESTION,
        "keywords": ["production", "deploy", "persist", "checkpoint", "thread", "server", "postgres", "redis"],
        "searches": [("todo planning opt-in", 2), ("checkpoint thread_id persistence", 3),
                     ("LANGSMITH_TRACING lc_agent_name", 2)],
        "read_doc": "agent-server",
        "notes": prod.NOTES,
        "draft": prod.DRAFT,
        "critique": ("1. 'Agent Server brings PostgreSQL and Redis' has no source URL, and the draft misses "
                     "that the server injects its own checkpointer.\n2. The note about lc_agent_name is missing."),
        "final": prod.FINAL,
        "reply": ("You need four things: planning with TodoListMiddleware, a thread_id on every call so "
                  "checkpoints can resume a run, Agent Server (PostgreSQL plus Redis, with its own "
                  "checkpointer), and LangSmith tracing filtered per subagent with lc_agent_name. "
                  "The critic caught one unsourced claim and one gap, and both are fixed in /final_report.md."),
    },
    {
        "id": "what-is",
        "label": "What is a deep agent, and what does it add to a normal agent loop?",
        "question": "What is a deep agent, and what does it add on top of a normal tool calling loop? "
                    "Give a source URL for every claim.",
        "keywords": ["what is", "deep agent", "differ", "normal", "plain", "harness", "add", "explain"],
        "searches": [("agent harness planning filesystem subagent", 3), ("task tool subagents context", 2),
                     ("filesystem tools backends", 2)],
        "read_doc": "deepagents-overview",
        "notes": f"""# Research notes
- Deep Agents is an agent harness for complex, multi-step work built on LangChain and LangGraph. ({OVERVIEW})
- It is the same core tool calling loop as other frameworks, with built-in capabilities on top. ({OVERVIEW})
- It adds planning, a virtual filesystem for context, subagent spawning and long-term memory. ({OVERVIEW})
- Planning is opt-in since v0.7: write_todos appears only when you pass TodoListMiddleware. ({OVERVIEW})
- Filesystem tools: ls, read_file, write_file, edit_file, delete, glob and grep; execute only with sandbox backends. ({OVERVIEW})
- The task tool creates ephemeral subagents that return only a final report, keeping the main context small. ({OVERVIEW})
""",
        "draft": f"""# What a deep agent adds
A deep agent is an agent harness for multi-step work, built on LangChain and LangGraph. ({OVERVIEW})
Underneath it is the same tool calling loop as any agent framework.
It adds planning with a todo list, a virtual filesystem and subagents. ({OVERVIEW})
""",
        "critique": ("1. 'the same tool calling loop as any agent framework' has no source URL.\n"
                     "2. The draft leaves out that planning is opt-in since v0.7 and that subagents "
                     "return only a final report, which is why they keep the main context small."),
        "final": f"""# What a deep agent adds
A deep agent is an agent harness for complex, multi-step work, built on LangChain and LangGraph. ({OVERVIEW})
Underneath it is the same core tool calling loop as other agent frameworks, with built-in capabilities on top. ({OVERVIEW})
Planning: a todo list through write_todos, opt-in since v0.7 with TodoListMiddleware. ({OVERVIEW})
Files: ls, read_file, write_file, edit_file, delete, glob and grep over a virtual filesystem; execute appears only with sandbox backends. ({OVERVIEW})
Subagents: the task tool starts ephemeral subagents that return only a final report, so the main context stays small. ({OVERVIEW})
Memory: long-term memory is part of the harness too. ({OVERVIEW})
""",
        "reply": ("A deep agent is the normal tool calling loop plus built-ins: a todo list for planning, "
                  "a virtual filesystem, subagents that keep heavy work out of the main context, and "
                  "long-term memory. The critic flagged one unsourced line and two missing points, all fixed "
                  "in /final_report.md."),
    },
    {
        "id": "rubric",
        "label": "How does RubricMiddleware decide when an agent is done?",
        "question": "How does RubricMiddleware decide when an agent is done? Give a source for every claim.",
        "keywords": ["rubric", "grader", "done", "finish", "revision", "evaluate", "grade"],
        "searches": [("rubric grader done", 2), ("needs_revision max_iterations", 2),
                     ("grader last 30 messages tools", 2)],
        "read_doc": "rubric-middleware",
        "notes": f"""# Research notes
- RubricMiddleware lets the caller declare what done looks like as a rubric. ({RUBRIC})
- When the agent would finish, a separate grader agent evaluates the transcript. ({RUBRIC})
- A needs_revision verdict injects feedback as a HumanMessage and the loop resumes. ({RUBRIC})
- The loop ends when the grader returns satisfied or failed, or max_iterations (default 3) is reached. ({RUBRIC})
- The grader sees at most the last 30 messages, each cut to 4,000 characters. ({RUBRIC})
- The grader can be given verification tools; without them it reasons from the transcript alone. ({RUBRIC})
""",
        "draft": f"""# How RubricMiddleware decides an agent is done
You write a rubric for what done looks like. ({RUBRIC})
When the agent tries to finish, a grader agent checks the transcript and either accepts it or sends feedback. ({RUBRIC})
The grader reads the whole transcript.
""",
        "critique": ("1. 'The grader reads the whole transcript' is wrong: the notes say it sees at most the last "
                     "30 messages, each cut to 4,000 characters.\n2. The draft misses max_iterations (default 3) "
                     "and the failed verdict."),
        "final": f"""# How RubricMiddleware decides an agent is done
You declare what done looks like as a rubric. ({RUBRIC})
When the agent would finish, a separate grader agent evaluates the transcript. ({RUBRIC})
needs_revision: the feedback is injected as a HumanMessage and the agent keeps working. ({RUBRIC})
The loop stops on satisfied or failed, or after max_iterations, 3 by default. ({RUBRIC})
The grader sees at most the last 30 messages, each cut to 4,000 characters, and can be given verification tools. ({RUBRIC})
""",
        "reply": ("A separate grader agent checks the transcript against your rubric whenever the agent tries "
                  "to finish. needs_revision sends feedback back in and the loop continues, until the grader "
                  "says satisfied or failed or 3 rounds pass. The critic caught a wrong claim about how much "
                  "the grader reads, fixed in /final_report.md."),
    },
    {
        "id": "pricing",
        "label": "How much does Workers AI cost, and what is free each day?",
        "question": "How much does Cloudflare Workers AI cost, and what is free each day? Source every number.",
        "keywords": ["cost", "price", "pricing", "free", "workers ai", "cloudflare", "neuron", "dollar", "cheap"],
        "searches": [("workers ai price neurons free", 2), ("llama scout input output tokens", 2),
                     ("limits reset daily utc", 1)],
        "read_doc": "workers-ai-pricing",
        "notes": f"""# Research notes
- Workers AI costs 0.011 US dollars per 1,000 Neurons. ({PRICING})
- There is a free allocation of 10,000 Neurons per day. ({PRICING})
- Limits reset daily at 00:00 UTC. ({PRICING})
- @cf/meta/llama-4-scout-17b-16e-instruct: 0.270 dollars per million input tokens, 0.850 per million output tokens. ({PRICING})
- That is 24,545 neurons per million input tokens and 77,273 per million output tokens. ({PRICING})
- The saved summary is of the page as updated 2026-11-18, so prices may have changed since. ({PRICING})
""",
        "draft": f"""# Workers AI pricing
Price: 0.011 dollars per 1,000 Neurons. ({PRICING})
Free tier: 10,000 Neurons a day.
Example: Llama 4 Scout costs 0.270 dollars per million input tokens and 0.850 per million output tokens. ({PRICING})
""",
        "critique": ("1. 'Free tier: 10,000 Neurons a day' has no source URL.\n2. The draft leaves out that "
                     "limits reset at 00:00 UTC and that the summary is dated 2026-11-18."),
        "final": f"""# Workers AI pricing
Price: 0.011 US dollars per 1,000 Neurons. ({PRICING})
Free: 10,000 Neurons per day, resetting at 00:00 UTC. ({PRICING})
Example: @cf/meta/llama-4-scout-17b-16e-instruct costs 0.270 dollars per million input tokens and 0.850 per million output tokens, which is 24,545 and 77,273 neurons per million. ({PRICING})
These figures come from the pricing page as updated 2026-11-18; check the page for current prices. ({PRICING})
""",
        "reply": ("0.011 dollars per 1,000 Neurons, with 10,000 Neurons free every day (reset at 00:00 UTC). "
                  "Llama 4 Scout works out to 0.270 dollars per million input tokens and 0.850 per million "
                  "output tokens. These are from the saved page dated 2026-11-18, so check before you budget."),
    },
    {
        "id": "tracing",
        "label": "How do I see what each subagent did?",
        "question": "How do I trace a deep agent and see what each subagent did? Source every claim.",
        "keywords": ["trace", "tracing", "langsmith", "debug", "observe", "log", "each subagent", "see what"],
        "searches": [("tracing LANGSMITH_TRACING api key", 2), ("lc_agent_name subagent filter", 2),
                     ("tracing_context trajectory view", 2)],
        "read_doc": "tracing",
        "notes": f"""# Research notes
- Traces are sent automatically once LANGSMITH_TRACING=true and LANGSMITH_API_KEY are set. ({TRACE})
- Tracing needs a LangSmith account and API key. ({TRACE})
- A trace shows the top-level run, each LLM call and each tool run with inputs and outputs. ({TRACE})
- The Trajectory view shows a simplified chat-like history. ({TRACE})
- Every run a subagent produces carries its name in the lc_agent_name metadata key, so you can filter per subagent. ({TRACE})
- tracing_context turns tracing on for one part of a program, even when LANGSMITH_TRACING is unset. ({TRACE})
""",
        "draft": f"""# Seeing what each subagent did
Set LANGSMITH_TRACING=true and LANGSMITH_API_KEY and traces appear in LangSmith. ({TRACE})
Each trace shows every LLM call and tool run. ({TRACE})
Subagent runs are grouped automatically.
""",
        "critique": ("1. 'Subagent runs are grouped automatically' is not in the notes. The notes say each run "
                     "carries lc_agent_name, which you filter on.\n2. tracing_context is missing."),
        "final": f"""# Seeing what each subagent did
Turn tracing on with LANGSMITH_TRACING=true and LANGSMITH_API_KEY; it needs a LangSmith account. ({TRACE})
A trace shows the top-level run, every LLM call and every tool run with inputs and outputs, plus a simpler Trajectory view. ({TRACE})
Per subagent: filter on the lc_agent_name metadata key, which deepagents writes on every run a subagent produces. ({TRACE})
Just one section: wrap it in tracing_context, which works even when LANGSMITH_TRACING is unset. ({TRACE})
""",
        "reply": ("Set LANGSMITH_TRACING=true and LANGSMITH_API_KEY, then filter runs in LangSmith on the "
                  "lc_agent_name metadata key, which carries each subagent's name. tracing_context lets you "
                  "trace just one section. The critic caught an unsupported claim about grouping, fixed in "
                  "/final_report.md."),
    },
]

BY_ID = {s["id"]: s for s in SCENARIOS}


def match(message: str):
    """Pick a scenario for a free-text message, or None."""
    text = (message or "").lower()
    for s in SCENARIOS:
        if text.strip() == s["label"].lower() or text.strip() == s["question"].lower():
            return s
    best, best_score = None, 0
    for s in SCENARIOS:
        score = sum(1 for k in s["keywords"] if k in text)
        if score > best_score:
            best, best_score = s, score
    return best


def _todos(*statuses):
    return {"todos": [{"content": c, "status": st} for c, st in zip(TODOS, statuses)]}


def models(s):
    main = FakeToolModel(responses=[
        ai("", call("write_todos", _todos("in_progress", "pending", "pending", "pending"), "m1")),
        ai("", call("task", {"subagent_type": "researcher", "description":
                             f"Research: {s['question']} Save sourced notes to /notes/research.md."}, "m2")),
        ai("", call("write_todos", _todos("completed", "in_progress", "pending", "pending"), "m3")),
        ai("", call("read_file", {"file_path": "/notes/research.md"}, "m4")),
        ai("", call("write_file", {"file_path": "/draft.md", "content": s["draft"]}, "m5")),
        ai("", call("write_todos", _todos("completed", "completed", "in_progress", "pending"), "m6")),
        ai("", call("task", {"subagent_type": "critic", "description":
                             "Review /draft.md against /notes/research.md."}, "m7")),
        ai("", call("write_todos", _todos("completed", "completed", "completed", "in_progress"), "m8")),
        ai("", call("write_file", {"file_path": "/final_report.md", "content": s["final"]}, "m9")),
        ai("", call("write_todos", _todos("completed", "completed", "completed", "completed"), "m10")),
        ai(s["reply"]),
    ])
    research_steps = [ai("", call("search_docs", {"query": q, "k": k}, f"r{i}"))
                      for i, (q, k) in enumerate(s["searches"], 1)]
    n = len(s["notes"].strip().splitlines()) - 1
    researcher = FakeToolModel(responses=research_steps + [
        ai("", call("read_doc", {"doc_id": s["read_doc"]}, "rd")),
        ai("", call("write_file", {"file_path": "/notes/research.md", "content": s["notes"]}, "rw")),
        ai(f"I saved {n} sourced findings to /notes/research.md."),
    ])
    critic = FakeToolModel(responses=[
        ai("", call("read_file", {"file_path": "/draft.md"}, "c1"),
           call("read_file", {"file_path": "/notes/research.md"}, "c2")),
        ai(s["critique"]),
    ])
    return main, researcher, critic
