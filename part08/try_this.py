from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command
from deepagents import create_deep_agent

class Fake(FakeMessagesListChatModel):
    def bind_tools(self, tools, **kw): return self

m = Fake(responses=[AIMessage(content="", tool_calls=[{"name": "write_file", "id": "c1", "type": "tool_call",
          "args": {"file_path": "/a.md", "content": "hi"}}]), AIMessage(content="done")])
agent = create_deep_agent(model=m, interrupt_on={"write_file": True}, checkpointer=InMemorySaver())
cfg = {"configurable": {"thread_id": "t1"}}
print(agent.invoke({"messages": [{"role": "user", "content": "write a.md"}]}, cfg)["__interrupt__"][0].value)
print(agent.invoke(Command(resume={"decisions": [{"type": "reject", "message": "not now"}]}), cfg)["messages"][-2].content)
