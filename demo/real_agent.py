"""Real mode: the part 13 research agent with a real LLM and live web tools.

Same deepagents shape as part 13 (planner -> researcher subagent -> draft ->
critic subagent -> approval pause -> final report), but the model is real and
the researcher searches and reads the live web instead of six saved docs.

The model comes from environment variables, so any OpenAI-compatible provider
works (Groq by default), or Gemini through GOOGLE_API_KEY:

    LLM_API_KEY   key for an OpenAI-compatible endpoint (required for real mode)
    LLM_BASE_URL  default https://api.groq.com/openai/v1
    LLM_MODEL     default openai/gpt-oss-120b
    GOOGLE_API_KEY  used only when LLM_API_KEY is not set (Gemini via Google's
                    OpenAI-compatible endpoint); LLM_MODEL then defaults to gemini-2.5-flash

run_stream() yields small dict events that the web page draws as cards while
the agent works. Caps on time, model calls, searches and fetches keep one run
inside a serverless function's time limit and a predictable token budget.
"""
from __future__ import annotations

import datetime as dt
import os
import queue
import threading
import time
import uuid
from typing import Any, Iterator

from langchain_core.callbacks import BaseCallbackHandler
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command
from deepagents import create_deep_agent
import re

from langchain.agents.middleware import AgentMiddleware, TodoListMiddleware, hook_config
from langchain_core.messages import AIMessage, HumanMessage

from real_tools import RunBudget, _relevant, auto_read, make_tools

MAIN = "research_lead"

# ---------------------------------------------------------------- limits
LIMITS = {
    "run_seconds": float(os.environ.get("RUN_SECONDS", "265")),   # Vercel Hobby max is 300 s
    "wrap_up_seconds": float(os.environ.get("WRAP_UP_SECONDS", "130")),  # leaves the lead ~2 min to draft, review, write
    "max_model_calls": int(os.environ.get("MAX_MODEL_CALLS", "28")),
    "max_searches": int(os.environ.get("MAX_SEARCHES", "3")),
    "max_fetches": int(os.environ.get("MAX_FETCHES", "3")),
    "max_tokens": int(os.environ.get("LLM_MAX_TOKENS", "2500")),
    "recursion_limit": 70,
}


# ---------------------------------------------------------------- model
def model_info() -> dict[str, str] | None:
    if os.environ.get("LLM_API_KEY"):
        return {"provider": "openai-compatible",
                "base_url": os.environ.get("LLM_BASE_URL", "https://api.groq.com/openai/v1"),
                "model": os.environ.get("LLM_MODEL", "openai/gpt-oss-120b")}
    if os.environ.get("GOOGLE_API_KEY"):
        # Gemini through Google's OpenAI-compatible endpoint, so no extra package is needed.
        return {"provider": "google", "base_url": "https://generativelanguage.googleapis.com/v1beta/openai/",
                "model": os.environ.get("LLM_MODEL", "gemini-2.5-flash")}
    return None


def model_from_env():
    """Build the chat model from env vars, or return None (the page then falls back to the scripted demo)."""
    info = model_info()
    if info is None:
        return None
    from langchain_openai import ChatOpenAI
    key = os.environ.get("LLM_API_KEY") or os.environ["GOOGLE_API_KEY"]
    return ChatOpenAI(model=info["model"], base_url=info["base_url"], api_key=key,
                      temperature=0.2, max_tokens=LIMITS["max_tokens"], timeout=60, max_retries=6)  # Groq free tier: retry 429s using its retry-after


def role_model_from_env(role: str):
    """Researcher and critic run on a second model by default. Groq's free plan meters tokens per minute
    per model, so splitting roles across two models doubles the usable budget. Set LLM_SUBAGENT_MODEL=same
    to use one model for everything."""
    info = model_info()
    if info is None or info["provider"] != "openai-compatible":
        return None
    name = os.environ.get("LLM_SUBAGENT_MODEL", "openai/gpt-oss-20b" if "groq.com" in info["base_url"] else "same")
    if name == "same" or name == info["model"]:
        return None
    from langchain_openai import ChatOpenAI
    return ChatOpenAI(model=name, base_url=info["base_url"], api_key=os.environ["LLM_API_KEY"],
                      temperature=0.2, max_tokens=LIMITS["max_tokens"], timeout=60, max_retries=6)  # Groq free tier: retry 429s using its retry-after


# Free tiers count every token, and deepagents' default tool schemas are about 3,700 tokens per call.
# Keep only the tools this team uses and give the long ones short descriptions.
DROP_TOOLS = {"delete", "glob", "grep", "edit_file"}
SHORT_DESC = {
    "read_file": "Read a file from the shared virtual filesystem. Args: file_path (absolute, e.g. /notes/research.md).",
    "write_file": "Write a whole file to the shared virtual filesystem. Args: file_path, content.",
    "ls": "List files in a directory of the shared virtual filesystem. Args: path (e.g. / or /notes).",
}
TODO_TOOL_DESC = ("Create or update the task list. Pass the full list each time; each item has content and "
                  "status (pending, in_progress or completed). Keep exactly one item in_progress while working.")
TODO_PROMPT = "## write_todos\nKeep a short todo list with write_todos and mark items completed as you finish them."


def _tool_name(t):
    if isinstance(t, dict):
        return t.get("name") or t.get("function", {}).get("name")
    return getattr(t, "name", None)


class SlimTools(AgentMiddleware):
    """Drop unused filesystem tools and shorten long descriptions before each model call.
    With a budget, once the research budget is spent, web_search and fetch_page stay in the list (Groq
    rejects calls to tools missing from the request) but their descriptions say they are switched off,
    so the researcher writes its notes instead of asking for more searches."""

    def __init__(self, budget: RunBudget | None = None):
        super().__init__()
        self.budget = budget

    def _slim(self, request):
        tools = []
        spent = self.budget is not None and self.budget.exhausted()
        for t in request.tools or []:
            name = _tool_name(t)
            if name in DROP_TOOLS:
                continue
            if spent and name in ("web_search", "fetch_page") and not isinstance(t, dict) and hasattr(t, "model_copy"):
                t = t.model_copy(update={"description": "SWITCHED OFF: the research budget is used up. "
                                         "Do not call this. Call write_file now with the notes you have."})
                tools.append(t)
                continue
            if (not spent and name == "web_search" and self.budget is not None and self.budget.search_blocked()
                    and not isinstance(t, dict) and hasattr(t, "model_copy")):
                t = t.model_copy(update={"description": "PAUSED: read a page first. Searches are refused until "
                                         "you call fetch_page on one of the results you already have."})
                tools.append(t)
                continue
            if name in SHORT_DESC and not isinstance(t, dict) and hasattr(t, "model_copy"):
                t = t.model_copy(update={"description": SHORT_DESC[name]})
            tools.append(t)
        return request.override(tools=tools)

    def wrap_model_call(self, request, handler):
        return handler(self._slim(request))

    async def awrap_model_call(self, request, handler):
        return await handler(self._slim(request))


def _keep_relevant(text: str, found: list[dict]) -> list[dict]:
    """Drop hits that share too few words with the brief or question; keep everything if nothing survives."""
    keep = _relevant(text, [{"title": f.get("title") or "", "snippet": f.get("snippet") or "",
                             "url": f.get("url") or "", "_f": f} for f in found])
    return [k["_f"] for k in keep] or list(found)


def auto_notes(found: list[dict], brief: str = "") -> str:
    """Notes built by code from what was found, when the model stops making progress. Every bullet says
    where it came from: [page text] was read from the page itself, [snippet only] is a search-result
    preview that nobody opened, too short to support claims like 'no newer version exists'."""
    items = _keep_relevant(brief, found) if brief else list(found)
    read = [f for f in items if f.get("read")]
    rest = [f for f in items if not f.get("read")][:6]
    lines = ["# Research notes (saved automatically)", "",
             "The researcher did not write its notes in time, so these were saved by code from the pages that "
             "were read and the search results. Text is quoted from each source, not checked further.",
             "Each line is tagged [page text] (read from the page) or [snippet only] (search preview, not "
             "opened). Base version, date and 'nothing else changed' claims on [page text] lines only.", ""]
    if read:
        lines.append("## Pages read")
        for f in read:
            body = " ".join(str(f.get("excerpt") or f.get("snippet") or "").split())[:900]
            lines.append(f"- [page text] {f.get('title') or f['url']}: {body} ({f['url']})")
        lines.append("")
    if rest:
        lines.append("## Search results not opened (snippet only)")
        for f in rest:
            snip = " ".join(str(f.get("snippet") or "").split())[:280]
            lines.append(f"- [snippet only] {f.get('title') or f['url']}: {snip} ({f['url']})")
    return "\n".join(lines).rstrip() + "\n"


def page_text_section(found: list[dict], urls: list[str]) -> str:
    """Extra notes section for pages the code opened after the researcher wrote snippet-only notes."""
    rows = [f for f in found if f.get("read") and f["url"] in urls]
    if not rows:
        return ""
    out = ["", "## Pages read by code (the researcher opened none)",
           "Use these [page text] lines over snippet-only notes for versions, dates and what changed."]
    for f in rows:
        body = " ".join(str(f.get("excerpt") or "").split())[:900]
        out.append(f"- [page text] {f.get('title') or f['url']}: {body} ({f['url']})")
    return "\n".join(out) + "\n"


NOTES_RE = re.compile(r"/notes/[\w.-]+\.md")


class AutoNotes(AgentMiddleware):
    """Researcher guard. Free-tier models often ignore 'budget used up, write your notes' and keep asking for
    more searches or re-reading the same page, burning the run. So the code takes over: once the budget is
    spent (or the model re-reads a page twice, or tries to finish without notes), it writes the notes file
    itself from what was already found and ends the researcher, handing control back to the lead."""

    def __init__(self, budget: RunBudget, notify=None, notify_read=None):
        super().__init__()
        self.budget, self.notify, self.notify_read = budget, notify, notify_read
        self.refusals = 0

    @staticmethod
    def _brief(state) -> str:
        for m in state.get("messages") or []:
            if isinstance(m, HumanMessage):
                return m.content if isinstance(m.content, str) else str(m.content)
        return ""

    def _notes_written(self, state, path: str) -> bool:
        files = state.get("files") or {}
        return path in files or any(k.startswith("/notes/") for k in files)

    def _finish(self, state, reason: str, replace_id: str | None = None):
        brief = self._brief(state)
        m = NOTES_RE.search(brief)
        path = m.group(0) if m else "/notes/research.md"
        if not self.budget.found:
            return None  # nothing to save; let the model answer normally
        from deepagents.backends.utils import create_file_data
        got = []
        if self.budget.reads() < 2:
            # Notes must rest on real page text: open the top results the model never read.
            got = auto_read(self.budget, brief, want=2)
            if got and self.notify_read:
                try:
                    self.notify_read(got)
                except Exception:  # noqa: BLE001
                    pass
        body = auto_notes(self.budget.found, brief)
        n_read = sum(1 for f in self.budget.found if f.get("read"))
        text = (f"Research stopped ({reason}). Notes were saved automatically to {path} from {n_read} pages read "
                f"and the search results. Read {path} and continue with the draft.")
        msg = AIMessage(content=text, id=replace_id) if replace_id else AIMessage(content=text)
        if self.notify:
            try:
                self.notify(path, body, reason)
            except Exception:  # noqa: BLE001
                pass
        return {"messages": [msg], "files": {path: create_file_data(body)}, "jump_to": "end"}

    @hook_config(can_jump_to=["end"])
    def before_model(self, state, runtime):
        if self.budget.time_left() <= 0:
            m = NOTES_RE.search(self._brief(state))
            if not self._notes_written(state, m.group(0) if m else "/notes/research.md"):
                return self._finish(state, "research time used up")
        return None

    @hook_config(can_jump_to=["end"])
    def after_model(self, state, runtime):
        msgs = state.get("messages") or []
        last = msgs[-1] if msgs else None
        if not isinstance(last, AIMessage):
            return None
        calls = getattr(last, "tool_calls", None) or []
        names = [c.get("name") for c in calls]
        if any(n == "write_file" for n in names):
            return self._top_up_notes(state, last, calls)
        m = NOTES_RE.search(self._brief(state))
        path = m.group(0) if m else "/notes/research.md"
        if self._notes_written(state, path):
            return None
        if not calls:
            return self._finish(state, "the researcher stopped without writing notes", last.id)
        research = [c for c in calls if c.get("name") in ("web_search", "fetch_page")]
        if not research:
            return None
        b = self.budget
        if b.exhausted():
            return self._finish(state, "search and read budget used up", last.id)
        refused = any(
            (c.get("name") == "web_search" and (b.left["search"] <= 0 or b.search_blocked())) or
            (c.get("name") == "fetch_page" and b.left["fetch"] <= 0) for c in research)
        if refused:
            # One over-budget call is allowed through (the tool refuses it and points at what is left, e.g.
            # unused page reads). The second refused call ends the researcher with auto notes.
            self.refusals += 1
            if self.refusals >= 2:
                return self._finish(state, "search and read budget used up", last.id)
        if self.budget.repeats >= 1 and any(
                c.get("name") == "fetch_page" and any(
                    f.get("read") and f["url"].rstrip("/") == str((c.get("args") or {}).get("url", "")).strip().rstrip("/")
                    for f in self.budget.found) for c in research):
            return self._finish(state, "it kept re-reading the same page", last.id)
        return None


    def _top_up_notes(self, state, last, calls):
        """The researcher is writing notes without having read a single page (run 8). Open the top results
        now and append their page text to the notes it is writing, so the lead and critic see real text."""
        if self.budget.reads() > 0 or not self.budget.found:
            return None
        got = auto_read(self.budget, self._brief(state), want=2)
        extra = page_text_section(self.budget.found, got)
        if not extra:
            return None
        if self.notify_read:
            try:
                self.notify_read(got)
            except Exception:  # noqa: BLE001
                pass
        new_calls = []
        for c in calls:
            if c.get("name") == "write_file" and str((c.get("args") or {}).get("file_path", "")).startswith("/notes/"):
                args = dict(c.get("args") or {})
                args["content"] = str(args.get("content", "")).rstrip() + "\n" + extra
                c = {**c, "args": args}
            new_calls.append(c)
        return {"messages": [AIMessage(content=last.content, tool_calls=new_calls, id=last.id)]}


NO_FINDINGS = "Critic returned no findings."


class CriticNonEmpty(AgentMiddleware):
    """Free-tier models sometimes end the critic turn with an empty message, which reaches the lead as a
    blank tool result. Replace an empty final reply with a plain note so the lead can carry on."""

    def after_model(self, state, runtime):
        msgs = state.get("messages") or []
        last = msgs[-1] if msgs else None
        if not isinstance(last, AIMessage) or getattr(last, "tool_calls", None):
            return None
        c = last.content
        text = c if isinstance(c, str) else " ".join(x.get("text", "") for x in c if isinstance(x, dict))
        if text.strip():
            return None
        return {"messages": [AIMessage(content=NO_FINDINGS, id=last.id)]}


LEAD_NUDGE = ("You have not written /final_report.md yet and there is still time. Write /final_report.md now, "
              "after the approval step, in the format from your instructions, with the numbered Sources list. "
              "Use the draft, the notes and the critic's review. Do not stop until it is written.")


class LeadNudge(AgentMiddleware):
    """The lead sometimes ends its turn with 'I will now write the final report' without writing it.
    If it stops without /final_report.md while time remains, push it once to write the report."""

    def __init__(self, deadline: float | None = None):
        super().__init__()
        self.deadline = deadline
        self.nudged = False

    @hook_config(can_jump_to=["model"])
    def after_model(self, state, runtime):
        if self.nudged:
            return None
        msgs = state.get("messages") or []
        last = msgs[-1] if msgs else None
        if not isinstance(last, AIMessage) or getattr(last, "tool_calls", None):
            return None
        if "/final_report.md" in (state.get("files") or {}):
            return None
        if self.deadline is not None and time.monotonic() >= self.deadline:
            return None
        self.nudged = True
        return {"messages": [HumanMessage(content=LEAD_NUDGE)], "jump_to": "model"}


def model_label() -> str:
    info = model_info()
    if info is None:
        return "scripted fake (no key)"
    host = info["base_url"].split("//")[-1].split("/")[0]
    sub = os.environ.get("LLM_SUBAGENT_MODEL", "openai/gpt-oss-20b" if "groq.com" in info["base_url"] else "same")
    extra = f" (subagents: {sub})" if info["provider"] == "openai-compatible" and sub not in ("same", info["model"]) else ""
    return f"{info['model']}{extra} via {host}"


# ---------------------------------------------------------------- prompts
def main_prompt(budget: RunBudget) -> str:
    today = dt.date.today().isoformat()
    return f"""You are a research lead. Today is {today}. You answer the user's question with a short,
sourced report built from the live web. You never answer from memory alone.

Work in this order:
1. Call write_todos with 4 or 5 concrete steps for this question.
2. Call the task tool with subagent_type "researcher". Give it one focused research brief and a notes
   path such as /notes/research.md. If the question has two clearly separate parts you may start two
   researchers in parallel, each with its own notes file. Never more than two.
3. Read the notes and write a draft to /draft.md. Every factual claim needs a source URL from the notes.
4. Call the task tool with subagent_type "critic" and ask it to review /draft.md against the notes files.
5. Fix every problem the critic lists, then write the result to /final_report.md in Markdown:
   a "# " title, a 2-3 sentence direct answer, "## Key findings" as bullets that end with [n] citations,
   and "## Sources" as a numbered list of "[n] Title - URL". Say plainly what the sources did not settle.
6. Mark all todos completed and reply to the user in two or three sentences.

Keep the todo list current as you go. Never invent facts, numbers or URLs that are not in the notes.
Notes lines tagged [page text] or "(page text)" were read from the page; "(snippet only)" lines are short
search previews. Base version numbers, dates and claims that something did NOT happen ("no new release",
"nothing else changed") on page text only. If the notes do not settle it, say the sources did not settle it.
The whole team shares a budget of {budget.left['search']} web searches and {budget.left['fetch']} page fetches
and about {int(budget.time_left() // 60)} minutes. If a tool says the budget or time is used up, stop
researching and finish the report with what you have."""


RESEARCHER_PROMPT = """You are a web researcher. Use web_search with short, specific queries, then call
fetch_page on the 2 or 3 most relevant results to read what they actually say. Prefer official docs,
primary sources, release notes and recent pages. Run at most 3 searches, and read at least one page
after your second search: searches are refused until you do.
When a tool says the budget or time is used up, or says it is switched off, call write_file right
away with what you have. Never finish without writing the notes file.

Save your findings with write_file to the notes path you were given, as bullet points. Each bullet is
one concrete fact (numbers, dates, names) and ends with its source URL in parentheses. If a fact only
came from a page you read, add "(page text)"; if it only came from a search snippet, add "(snippet only)".
Record version numbers and release dates exactly as the page states them. Do not add anything
the sources did not say. Reply with one short paragraph: how many findings you saved and where."""

def critic_prompt() -> str:
    return f"""You are a strict reviewer. Today is {dt.date.today().isoformat()}. Read /draft.md and every
file under /notes/ with ls and read_file (no more than 4 file reads). List every claim in the draft that
has no source, cites a URL that is not in the notes, or says more than the notes support, and any
important finding the draft left out.
Check these hardest, they are where reports go wrong:
- Claims of absence ("no new version", "no other changes", "nothing else was released"). Reject them
  unless a [page text] / (page text) note says so directly. Snippet-only notes cannot prove absence.
- Version numbers and dates. If any note mentions a newer version or a later date than the draft
  claims is the latest, flag it and quote that note.
- "Last month" or "recent" claims: check the dates in the notes against today.
Reply with a numbered list, or the single word APPROVED only if none of these problems remain."""


CRITIC_PROMPT = critic_prompt()


def _is_final_report(request) -> bool:
    return request.tool_call["args"].get("file_path", "").lstrip("/") == "final_report.md"


APPROVAL = {"allowed_decisions": ["approve", "edit", "reject"], "when": _is_final_report,
            "description": "Review the final report before it is written."}


def build_real_agent(model, budget: RunBudget, researcher_model=None, critic_model=None, on_auto_notes=None,
                     lead_deadline: float | None = None, on_auto_read=None):
    web_search, fetch_page = make_tools(budget)
    subagents = [
        {"name": "researcher",
         "description": "Searches the live web, reads the best pages and saves sourced notes to a notes file.",
         "system_prompt": RESEARCHER_PROMPT, "tools": [web_search, fetch_page],
         "middleware": [SlimTools(budget), AutoNotes(budget, on_auto_notes, on_auto_read)]},
        {"name": "critic",
         "description": "Reviews /draft.md against the notes files and lists unsupported claims.",
         "system_prompt": critic_prompt(), "tools": [], "middleware": [SlimTools(), CriticNonEmpty()]},
    ]
    if researcher_model is not None:
        subagents[0]["model"] = researcher_model
    if critic_model is not None:
        subagents[1]["model"] = critic_model
    return create_deep_agent(
        model=model,
        system_prompt=main_prompt(budget),
        subagents=subagents,
        # deepagents 0.7.x no longer adds the todo tool by default; the lead needs write_todos.
        middleware=[TodoListMiddleware(system_prompt=TODO_PROMPT, tool_description=TODO_TOOL_DESC), SlimTools(),
                    LeadNudge(lead_deadline)],
        interrupt_on={"write_file": APPROVAL, "edit_file": APPROVAL},
        checkpointer=InMemorySaver(),
        name=MAIN,
    )


# ---------------------------------------------------------------- live events
class StopRun(Exception):
    """Raised from a callback to end a run that hit its model-call or time cap."""


def _clip(text: Any, n: int) -> str:
    text = str(text if text is not None else "")
    return text if len(text) <= n else text[:n].rstrip() + " ..."


class LiveEvents(BaseCallbackHandler):
    """Turns LangChain callbacks into page events and enforces the run caps."""

    raise_error = True  # let StopRun end the run instead of being logged and ignored

    def __init__(self, emit, budget: RunBudget, max_model_calls: int, grace: float = 20.0):
        self.emit, self.budget, self.max_calls = emit, budget, max_model_calls
        self.grace = grace  # seconds past the research wrap-up still allowed for writing
        self.model_calls = 0
        self.tool_calls = 0
        self.usage = {"input_tokens": 0, "output_tokens": 0}
        self.files: dict[str, str] = {}
        self.open_tools: dict[Any, dict] = {}
        self.open_tasks: dict[str, list] = {}  # subagent kind -> stack of card ids
        self.stop_reason: str | None = None
        self.run_agent: dict[Any, str] = {}

    # model calls ------------------------------------------------------
    def on_chat_model_start(self, serialized, messages, *, run_id, metadata=None, **kw):
        agent = (metadata or {}).get("lc_agent_name") or MAIN
        if self.model_calls >= self.max_calls:
            self.stop_reason = f"hit the cap of {self.max_calls} model calls"
            raise StopRun(self.stop_reason)
        if self.budget.time_left() < -self.grace:
            self.stop_reason = "ran out of time"
            raise StopRun(self.stop_reason)
        self.model_calls += 1
        self.run_agent[run_id] = agent
        self.emit({"type": "model", "agent": agent, "n": self.model_calls})

    def on_llm_end(self, response, *, run_id, **kw):
        try:
            msg = response.generations[0][0].message
            u = getattr(msg, "usage_metadata", None) or {}
            self.usage["input_tokens"] += int(u.get("input_tokens") or 0)
            self.usage["output_tokens"] += int(u.get("output_tokens") or 0)
        except Exception:  # noqa: BLE001
            return
        # write_todos is applied by middleware without tool callbacks, so read the plan from the model's call.
        agent = self.run_agent.pop(run_id, MAIN)
        for tc in getattr(msg, "tool_calls", None) or []:
            if tc.get("name") == "write_todos" and agent == MAIN:
                todos = (tc.get("args") or {}).get("todos") or []
                self.emit({"type": "todos", "todos": [{"content": t.get("content"), "status": t.get("status")}
                                                      for t in todos if isinstance(t, dict)]})

    # tool calls -------------------------------------------------------
    def on_tool_start(self, serialized, input_str, *, run_id, metadata=None, inputs=None, **kw):
        name = (serialized or {}).get("name", "tool")
        agent = (metadata or {}).get("lc_agent_name") or MAIN
        args = {k: v for k, v in (inputs or {}).items() if k not in ("runtime", "state", "tool_call_id")}
        self.tool_calls += 1
        self.open_tools[run_id] = {"name": name, "agent": agent, "args": args}
        if name == "task":
            kind = args.get("subagent_type", "subagent")
            card = uuid.uuid4().hex[:8]
            self.open_tasks.setdefault(kind, []).append(card)
            self.emit({"type": "subagent_start", "id": card, "kind": kind,
                       "task": _clip(args.get("description"), 400)})
        elif agent != MAIN:
            self.emit({"type": "substep", "kind": agent, "id": self._card(agent),
                       "text": self._step_text(name, args)})

    def on_tool_end(self, output, *, run_id, **kw):
        t = self.open_tools.pop(run_id, None)
        if t is None:
            return
        update = getattr(output, "update", None)
        if isinstance(update, dict) and update.get("messages"):
            output = update["messages"][-1]
        text = str(getattr(output, "content", output))
        name, agent, args = t["name"], t["agent"], t["args"]
        if name in ("write_file", "edit_file"):
            path = args.get("file_path", "")
            if name == "write_file":
                self.files[path] = str(args.get("content", ""))
            if agent == MAIN and path.lstrip("/") != "final_report.md":
                self.emit({"type": "file", "op": "write" if name == "write_file" else "edit", "path": path,
                           "body": _clip(self.files.get(path) or args.get("new_string", ""), 4000)})
        elif name == "task":
            kind = args.get("subagent_type", "subagent")
            stack = self.open_tasks.get(kind) or [None]
            card = stack.pop(0)
            self.emit({"type": "subagent_end", "id": card, "kind": kind, "body": _clip(text, 1500)})
        elif agent == MAIN and name == "read_file":
            self.emit({"type": "file", "op": "read", "path": args.get("file_path", ""), "body": _clip(text, 1500)})
        elif agent != MAIN and name in ("web_search", "fetch_page"):
            self.emit({"type": "substep_result", "kind": agent, "id": self._card(agent),
                       "text": self._step_text(name, args), "body": _clip(text, 700)})

    def on_tool_error(self, error, *, run_id, **kw):
        t = self.open_tools.pop(run_id, None)
        if t and t["name"] == "task":
            kind = t["args"].get("subagent_type", "subagent")
            stack = self.open_tasks.get(kind) or [None]
            self.emit({"type": "subagent_end", "id": stack.pop(0), "kind": kind,
                       "body": f"Stopped: {_clip(error, 200)}"})

    # helpers ----------------------------------------------------------
    def _card(self, kind: str) -> str | None:
        stack = self.open_tasks.get(kind)
        return stack[0] if stack else None

    @staticmethod
    def _step_text(name: str, args: dict) -> str:
        if name == "web_search":
            return f'Searched the web: "{_clip(args.get("query"), 120)}"'
        if name == "fetch_page":
            return f"Read {_clip(args.get('url'), 140)}"
        if name in ("write_file", "edit_file", "read_file"):
            verb = {"write_file": "Wrote", "edit_file": "Edited", "read_file": "Read"}[name]
            return f"{verb} {args.get('file_path')}"
        if name == "ls":
            return "Listed files"
        return name


def _sources(report: str) -> list[str]:
    import re
    seen = []
    for u in re.findall(r"https?://[^\s)\]>\"']+", report or ""):
        u = u.rstrip(".,;")
        if u not in seen:
            seen.append(u)
    return seen


# Run 9 lesson: the lead wrote "## Sources" as titles only, so the report showed no links even though the
# notes had every URL. After the report is written, the code attaches URLs from the notes. It never
# invents one: only URLs that appear in the research notes can be added.
_STOP = {"the", "and", "for", "with", "that", "this", "from", "not", "are", "was", "page", "text", "same",
         "showing", "shows", "show", "does", "include", "includes", "source", "sources", "notes", "note", "which",
         "about", "into", "over", "only", "result", "results", "search", "snippet", "snippets", "opened",
         "https", "http", "www", "com"}
_ITEM_RE = re.compile(r"^(\s*(?:\[\d+\]|\d+[.)]|[-*])\s+)(.*\S)\s*$")
_URL_RE = re.compile(r"https?://[^\s)\]>\"']+")


def _words(text: str) -> set[str]:
    out = set()
    for w in re.findall(r"[a-z0-9]+", (text or "").lower()):
        if len(w) > 3 and w.endswith("s"):
            w = w[:-1]
        if len(w) >= 3 and w not in _STOP:
            out.add(w)
    return out


def note_sources(files: dict[str, str], found: list[dict]) -> list[dict]:
    """Sources the report may cite: URLs written in the research notes, with titles/snippets from the run."""
    notes = "\n".join(str(v) for k, v in files.items() if k.startswith("/notes/") and v)
    urls = [u.rstrip(".,;") for u in _URL_RE.findall(notes)]
    by_url = {f.get("url"): f for f in found}
    out, seen = [], set()
    for u in urls:
        if u in seen:
            continue
        seen.add(u)
        f = by_url.get(u) or {}
        title = f.get("title") or ""
        if not title:  # title from the notes line itself: "- [tag] Title: ... (url)"
            for line in notes.splitlines():
                if u in line:
                    m = re.match(r"\s*[-*]\s*(?:\[[^\]]+\]\s*)?([^:]+):", line)
                    title = m.group(1).strip() if m else ""
                    break
        out.append({"url": u, "title": title, "read": bool(f.get("read")),
                    "body": f"{f.get('snippet') or ''} {f.get('excerpt') or ''}"})
    return out


def _match_source(text: str, cands: list[dict]) -> str | None:
    """Best note URL for a titles-only source line, or None if nothing matches clearly."""
    words = _words(text)
    best, best_score = None, 0.0
    for c in cands:
        tw = _words(c["title"])
        hit = len(words & tw)
        score = 0.0
        if tw and hit >= 2 and hit / len(tw) >= 0.5:
            score = 10 + hit / len(tw)
        else:
            body_hit = len(words & _words(c["body"]))
            if body_hit >= 3:
                score = body_hit / 10
        if score and c["read"]:
            score += 0.05
        if score > best_score:
            best, best_score = c["url"], score
    return best


def attach_source_links(report: str, cands: list[dict]) -> tuple[str, int, int]:
    """Give every Sources item a URL from the notes when one clearly matches, and list pages that were read
    but not cited. Returns (report, links_added, pages_appended). Lines that match nothing stay as written."""
    if not report or not cands:
        return report, 0, 0
    lines = report.split("\n")
    start = next((i for i, l in enumerate(lines) if re.match(r"^\s*#{1,6}\s*sources\b", l, re.I)), None)
    if start is None:
        lines += ["", "## Sources"]
        start = len(lines) - 1
    end = next((i for i in range(start + 1, len(lines)) if re.match(r"^\s*#{1,6}\s", lines[i])), len(lines))
    added, cited, last_num = 0, set(), 0
    for i in range(start + 1, end):
        m = _ITEM_RE.match(lines[i])
        if not m:
            continue
        n = re.search(r"\d+", m.group(1))
        if n:
            last_num = max(last_num, int(n.group()))
        have = [u.rstrip(".,;") for u in _URL_RE.findall(m.group(2))]
        if have:
            cited.update(have)
            continue
        url = _match_source(m.group(2), cands)
        if url:
            lines[i] = f"{m.group(1)}{m.group(2).rstrip('.')} - {url}"
            cited.add(url)
            added += 1
    extra = []
    for c in cands:
        if c["read"] and c["url"] not in cited:
            last_num += 1
            extra.append(f"{last_num}. {c['title'] or c['url']} - {c['url']} (page read, not cited above)")
    while end > start + 1 and not lines[end - 1].strip():
        end -= 1
    lines[end:end] = extra
    return "\n".join(lines), added, len(extra)


def run_stream(question: str, model=None, researcher_model=None, critic_model=None,
               limits: dict | None = None, label: str | None = None) -> Iterator[dict]:
    """Run one real research job and yield page events as it works. Ends with a 'final' event."""
    lim = dict(LIMITS, **(limits or {}))
    if model is None:
        model = model_from_env()
        sub = role_model_from_env("subagent")
        researcher_model = researcher_model or sub
        critic_model = critic_model or sub
    if model is None:
        yield {"type": "error", "message": "No model key is set on the server."}
        return
    budget = RunBudget(searches=lim["max_searches"], fetches=lim["max_fetches"], seconds=lim["wrap_up_seconds"])
    q: queue.Queue = queue.Queue()
    events = LiveEvents(q.put, budget, lim["max_model_calls"],
                        grace=max(20.0, lim["run_seconds"] - lim["wrap_up_seconds"] - 25))
    result: dict[str, Any] = {}
    approvals: list[dict] = []
    t0 = time.monotonic()

    def work():
        try:
            def on_auto_notes(path, body, reason):
                events.files[path] = body
                q.put({"type": "substep", "kind": "researcher", "id": events._card("researcher"),
                       "text": f"Saved notes automatically to {path} ({reason})"})

            def on_auto_read(urls):
                for u in urls:
                    q.put({"type": "substep", "kind": "researcher", "id": events._card("researcher"),
                           "text": f"Read {_clip(u, 140)} (opened by the code, the researcher had read no pages)"})

            # Nudge only if there is still room for a report: leave ~45 s before the hard stop.
            agent = build_real_agent(model, budget, researcher_model, critic_model, on_auto_notes,
                                     lead_deadline=t0 + lim["run_seconds"] - 45, on_auto_read=on_auto_read)
            cfg = {"configurable": {"thread_id": uuid.uuid4().hex}, "callbacks": [events],
                   "recursion_limit": lim["recursion_limit"]}
            out = agent.invoke({"messages": [{"role": "user", "content": question}]}, config=cfg)
            while out.get("__interrupt__"):
                action = out["__interrupt__"][0].value["action_requests"][0]
                preview = action["args"].get("content", "")
                approvals.append({"path": action["args"].get("file_path"), "preview": preview})
                q.put({"type": "approval", "path": action["args"].get("file_path"),
                       "preview": _clip(preview, 4000)})
                out = agent.invoke(Command(resume={"decisions": [{"type": "approve"}]}), config=cfg)
            result["out"] = out
        except StopRun as e:
            result["stopped"] = str(e)
        except Exception as e:  # noqa: BLE001
            msg = str(e)
            if "StopRun" in type(e).__name__ or (events.stop_reason and events.stop_reason in msg):
                result["stopped"] = events.stop_reason
            else:
                result["error"] = f"{type(e).__name__}: {_clip(msg, 300)}"
        finally:
            q.put({"type": "_done"})

    threading.Thread(target=work, daemon=True).start()
    hard_deadline = t0 + lim["run_seconds"]
    last_beat = time.monotonic()
    while True:
        remaining = hard_deadline - time.monotonic()
        if remaining <= 0:
            result.setdefault("stopped", "ran out of time")
            break
        try:
            ev = q.get(timeout=min(5.0, remaining))
        except queue.Empty:
            if time.monotonic() - last_beat >= 5:
                last_beat = time.monotonic()
                yield {"type": "ping", "t": round(time.monotonic() - t0)}
            continue
        if ev["type"] == "_done":
            break
        last_beat = time.monotonic()
        yield ev

    out = result.get("out") or {}
    files = {p: (d.get("content") if isinstance(d, dict) else str(d)) for p, d in (out.get("files") or {}).items()}
    files = {**events.files, **files}
    if isinstance(files.get("/final_report.md"), list):
        files["/final_report.md"] = "\n".join(files["/final_report.md"])
    report = files.get("/final_report.md") or ""
    partial = False
    links_added = pages_appended = 0
    if report:
        report, links_added, pages_appended = attach_source_links(report, note_sources(files, budget.found))
        files["/final_report.md"] = report
    if not report:
        for p in ("/draft.md",) + tuple(k for k in files if k.startswith("/notes/")):
            if files.get(p):
                report, partial = files[p], True
                break
    if not report and budget.found:
        # Nobody wrote notes in time: show what the researcher actually found, clearly unreviewed.
        found = _keep_relevant(question, budget.found)
        read = [f for f in found if f["read"]]
        rest = [f for f in found if not f["read"]][: max(0, 8 - len(read))]
        lines = ["# Sources found (unfinished run)", "",
                 "The run ended before the team wrote and checked a report. These are the pages the "
                 "researcher found, unreviewed. Pages it opened and read come first.", "", "## Sources"]
        for i, f in enumerate(read + rest, 1):
            tag = "read" if f["read"] else "search result"
            snip = " ".join(str(f["snippet"]).split())[:220]
            lines.append(f"{i}. {f['title'] or f['url']} - {f['url']} ({tag})" + (f"\n   {snip}" if snip else ""))
        report, partial = "\n".join(lines), True
    reply = ""
    msgs = out.get("messages") or []
    if msgs:
        c = msgs[-1].content
        reply = c if isinstance(c, str) else " ".join(x.get("text", "") for x in c if isinstance(x, dict))
    stopped = result.get("stopped")
    if stopped and not reply:
        reply = f"The run {stopped}, so this is the best version it reached."
    if result.get("error") and not report:
        yield {"type": "error", "message": result["error"]}
        return
    yield {"type": "final", "reply": reply.strip(), "report": report, "partial": partial,
           "sources": _sources(report), "files": {k: _clip(v, 8000) for k, v in files.items()},
           "stopped": stopped, "error": result.get("error"),
           "stats": {"model_calls": events.model_calls, "tool_calls": events.tool_calls,
                     "searches": lim["max_searches"] - budget.left["search"],
                     "fetches": lim["max_fetches"] - budget.left["fetch"],
                     "pages_read": budget.reads(),
                     "pages_read_urls": [f["url"] for f in budget.found if f.get("read")],
                     "approvals": len(approvals), "source_links_added": links_added,
                     "read_pages_appended": pages_appended, "input_tokens": events.usage["input_tokens"],
                     "output_tokens": events.usage["output_tokens"],
                     "seconds": round(time.monotonic() - t0, 1), "model": label or model_label()}}
