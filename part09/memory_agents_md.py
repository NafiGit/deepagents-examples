"""memory=[...] loads AGENTS.md files into the system prompt on every model call."""
import sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from recording import RecordingFake, ai, call, system_text
from deepagents import create_deep_agent
from deepagents.backends.utils import create_file_data

project_md = (HERE / "project" / "AGENTS.md").read_text()
user_md = "# User preferences\n- Answer in short bullet points.\n"

model = RecordingFake(responses=[
    ai("", call("edit_file", {"file_path": "/memory/user/AGENTS.md",
                              "old_string": "- Answer in short bullet points.\n",
                              "new_string": "- Answer in short bullet points.\n- Prefers pytest over unittest.\n"}, "c1")),
    ai("Noted: pytest from now on."),
])
agent = create_deep_agent(
    model=model,
    memory=["/memory/user/AGENTS.md", "/memory/project/AGENTS.md"],  # loaded in this order
)
result = agent.invoke({
    "messages": [{"role": "user", "content": "Remember that I prefer pytest."}],
    # Default StateBackend: seed the files on invoke.
    "files": {
        "/memory/user/AGENTS.md": create_file_data(user_md),
        "/memory/project/AGENTS.md": create_file_data(project_md),
    },
})
sp = system_text(model.prompts[0])
start = sp.index("<agent_memory>")
end = sp.index("</agent_memory>") + len("</agent_memory>")
print("--- <agent_memory> block in the first system prompt:")
print(sp[start:end])
print("--- HTML comment reached the model:", "authoring note" in sp)
print("--- memory guidelines block chars:", len(sp) - (sp.index("<memory_guidelines>")))
print("--- total system prompt chars:", len(sp))
print("--- user AGENTS.md after the turn:")
print(result["files"]["/memory/user/AGENTS.md"]["content"])
sp2 = system_text(model.prompts[1])
print("--- second model call sees the edit in its prompt:", "Prefers pytest" in sp2)
print("--- memory_contents in final state:", "memory_contents" in result)
