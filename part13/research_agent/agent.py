"""Capstone: a research deep agent.

main planner (write_todos) -> researcher subagent (search_docs, read_doc, notes)
                           -> critic subagent (reads draft + notes, lists problems)
                           -> /final_report.md, written only after human approval
"""
from langchain.agents.middleware import TodoListMiddleware
from langgraph.checkpoint.memory import InMemorySaver
from deepagents import create_deep_agent

from .tools import search_docs, read_doc

MAIN_PROMPT = """You are a research lead. You answer one question with a short, sourced report.

Work in this order:
1. Call write_todos with 4 steps: research, draft, critique, final report.
2. Call the task tool with subagent_type "researcher". Ask it to save notes to /notes/research.md.
3. Read /notes/research.md and write a draft to /draft.md. Every claim needs a source URL from the notes.
4. Call the task tool with subagent_type "critic" and ask it to review /draft.md against /notes/research.md.
5. Fix every problem the critic lists, then write the result to /final_report.md.
6. Mark all todos completed and reply with two sentences.

Keep the todo list current. Never invent facts that are not in the notes."""

RESEARCHER_PROMPT = """You are a researcher. Use search_docs to find relevant paragraphs, and read_doc
when a whole document matters. Run at most 4 searches. Save your findings with write_file to
/notes/research.md as bullet points, each ending with its source URL. Reply with one short
paragraph that says how many findings you saved."""

CRITIC_PROMPT = """You are a strict reviewer. Read /draft.md and /notes/research.md with read_file.
List every claim in the draft that is missing a source or not supported by the notes, and any
important note the draft left out. Reply with a numbered list, or the single word APPROVED."""

SUBAGENTS = [
    {
        "name": "researcher",
        "description": "Searches the saved docs and writes sourced notes to /notes/research.md.",
        "system_prompt": RESEARCHER_PROMPT,
        "tools": [search_docs, read_doc],
    },
    {
        "name": "critic",
        "description": "Reviews /draft.md against /notes/research.md and lists unsupported claims.",
        "system_prompt": CRITIC_PROMPT,
        "tools": [],
    },
]


def _is_final_report(request) -> bool:
    return request.tool_call["args"].get("file_path", "").lstrip("/") == "final_report.md"


APPROVAL = {"allowed_decisions": ["approve", "edit", "reject"], "when": _is_final_report,
            "description": "Review the final report before it is written."}


def build_research_agent(model, researcher_model=None, critic_model=None, checkpointer=None):
    subagents = [dict(s) for s in SUBAGENTS]
    if researcher_model is not None:
        subagents[0]["model"] = researcher_model
    if critic_model is not None:
        subagents[1]["model"] = critic_model
    return create_deep_agent(
        model=model,
        system_prompt=MAIN_PROMPT,
        middleware=[TodoListMiddleware()],
        subagents=subagents,
        interrupt_on={"write_file": APPROVAL, "edit_file": APPROVAL},
        checkpointer=checkpointer or InMemorySaver(),
        name="research_lead",
    )
