"""skills=[...]: the prompt lists names + descriptions; the body is read on demand."""
import sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from recording import RecordingFake, ai, call, system_text
from deepagents import create_deep_agent
from deepagents.backends import FilesystemBackend

backend = FilesystemBackend(root_dir=HERE / "skills_root", virtual_mode=True)
model = RecordingFake(responses=[
    ai("", call("read_file", {"file_path": "/skills/release-notes/SKILL.md", "limit": 1000}, "c1")),
    ai("", call("write_file", {"file_path": "/release-notes.md",
                               "content": "New\n- You can pause a run for approval. (#88)\n"}, "c2")),
    ai("Release notes saved to /release-notes.md."),
])
agent = create_deep_agent(model=model, backend=backend, skills=["/skills/"])
result = agent.invoke({"messages": [{"role": "user", "content": "Write release notes for PR #88: approval pauses."}]})

sp = system_text(model.prompts[0])
sec = sp[sp.index("## Skills System"):]
print("--- skills section, first lines:")
print("\n".join(sec.splitlines()[:16]))
listing = sec[sec.index("**Available Skills:**"):sec.index("**How to Use Skills")]
print("--- available-skills listing chars:", len(listing))
body = (HERE / "skills_root/skills/release-notes/SKILL.md").read_text()
body2 = (HERE / "skills_root/skills/sql-review/SKILL.md").read_text()
print("--- full SKILL.md chars: release-notes", len(body), "| sql-review", len(body2))
print("--- whole skills section chars:", len(sec))
print("--- skill body in first prompt:", "Lead with what the user can now do" in sp)
tool_msg = next(m for m in result["messages"] if m.type == "tool" and m.name == "read_file")
print("--- skill body arrives via read_file:", "Lead with what the user can now do" in str(tool_msg.content))
print("--- wrote to disk:", (HERE / "skills_root/release-notes.md").exists())
