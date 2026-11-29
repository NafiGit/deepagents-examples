"""Run the research agent end to end, pause for approval, then resume.

python -m research_agent.run --fake                     # scripted models, no key
python -m research_agent.run --model anthropic:claude-sonnet-4-6
"""
import argparse
import json
import time
import uuid
from pathlib import Path

from langgraph.types import Command

from .agent import build_research_agent
from .trace_logger import TraceLogger

QUESTION = ("What does a team need to run a deep agent in production? Cover planning, "
            "persistence, deployment and tracing, with a source URL for every claim.")


def run(model, researcher_model=None, critic_model=None, question=QUESTION,
        approve=None, out_dir="out", trace_name="trace"):
    """approve(request) -> decision dict. Defaults to asking on the terminal."""
    out = Path(out_dir)
    out.mkdir(exist_ok=True)
    log = TraceLogger(jsonl_path=str(out / f"{trace_name}.jsonl"))
    (out / f"{trace_name}.jsonl").write_text("")
    agent = build_research_agent(model, researcher_model, critic_model)
    cfg = {"configurable": {"thread_id": str(uuid.uuid4())}, "callbacks": [log],
           "recursion_limit": 80}
    t0 = time.perf_counter()
    result = agent.invoke({"messages": [{"role": "user", "content": question}]}, config=cfg)
    pauses = 0
    while result.get("__interrupt__"):
        pauses += 1
        req = result["__interrupt__"][0].value
        action = req["action_requests"][0]
        print(f"\n=== APPROVAL NEEDED: {action['name']} {action['args'].get('file_path')} ===")
        print(action["args"].get("content", "")[:600])
        decision = (approve or _ask)(action)
        print("decision:", decision["type"])
        result = agent.invoke(Command(resume={"decisions": [decision]}), config=cfg)
    wall = round(time.perf_counter() - t0, 1)

    files = {p: d["content"] for p, d in result.get("files", {}).items()}
    for path, content in files.items():
        target = out / path.lstrip("/")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content)
    summary = {**log.summary(), "wall_s": wall, "approval_pauses": pauses,
               "files": sorted(files), "todos": result.get("todos", [])}
    (out / f"{trace_name}-summary.json").write_text(json.dumps(summary, indent=1))
    print("\nfinal answer:", result["messages"][-1].content)
    print("summary:", json.dumps({k: v for k, v in summary.items() if k != "todos"}))
    for t in summary["todos"]:
        print("todo:", t["status"], "|", t["content"])
    return result, summary


def _ask(action):
    ans = input("approve / reject? ").strip().lower()
    if ans.startswith("r"):
        return {"type": "reject", "message": input("why? ")}
    return {"type": "approve"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", help="provider:model string for init_chat_model")
    ap.add_argument("--fake", action="store_true", help="use the scripted fake models")
    ap.add_argument("--yes", action="store_true", help="auto-approve the final write")
    args = ap.parse_args()
    approve = (lambda a: {"type": "approve"}) if args.yes else None
    if args.fake:
        from .fake_models import main_model, researcher_model, critic_model
        run(main_model(), researcher_model(), critic_model(), approve=approve, trace_name="fake")
    else:
        from langchain.chat_models import init_chat_model
        run(init_chat_model(args.model), approve=approve, trace_name="real")


if __name__ == "__main__":
    main()
