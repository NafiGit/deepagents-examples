"""RubricMiddleware (deepagents 0.7.42): a grader agent checks the transcript
each time the agent tries to finish. needs_revision -> feedback is injected and
the agent loops; satisfied -> the run ends. Both models are scripted fakes here."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "common"))
from deepagents import RubricMiddleware
from fake import FakeToolModel, ai, call
from agent_app import build_agent
from scripted import TEXT

RUBRIC = "1. The answer states the word count. 2. The answer is saved to /report.md."

agent_model = FakeToolModel(responses=[
    ai("The text has 7 words."),                       # tries to finish early
    ai("", call("write_file", {"file_path": "/report.md", "content": "Word count: 7\n"}, "f1")),
    ai("The text has 7 words. Saved to /report.md."),
])
grader_model = FakeToolModel(responses=[
    ai("", call("GraderResponse", {
        "result": "needs_revision",
        "explanation": "The count is right but nothing was saved.",
        "criteria": [
            {"name": "Answer states the word count", "passed": True},
            {"name": "Answer is saved to /report.md", "passed": False,
             "gap": "Call write_file to save the answer to /report.md."}]}, "g1")),
    ai("", call("GraderResponse", {
        "result": "satisfied",
        "explanation": "Both criteria pass.",
        "criteria": [
            {"name": "Answer states the word count", "passed": True},
            {"name": "Answer is saved to /report.md", "passed": True}]}, "g2")),
])


def show(ev):
    print(f"grader iteration {ev['iteration']}: {ev['result']} | {ev['explanation']}")
    for c in ev["criteria"]:
        print("   ", "PASS" if c["passed"] else "FAIL", c["name"], "|", c.get("gap", ""))


agent = build_agent(agent_model, middleware=[
    RubricMiddleware(model=grader_model, max_iterations=3, on_evaluation=show)])
out = agent.invoke({"messages": [{"role": "user", "content": f"How many words: {TEXT}"}],
                    "rubric": RUBRIC})
print("\n--- transcript ---")
for m in out["messages"]:
    tag = (m.additional_kwargs or {}).get("lc_source", "")
    print(f"{m.type:>6} {tag:<14} {str(m.content)[:110]!r}")
print("files:", list(out["files"]))
