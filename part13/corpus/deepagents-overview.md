source: https://docs.langchain.com/oss/python/deepagents/overview
title: Deep Agents overview (summary)

Deep Agents is an agent harness for complex, multi-step work. It adds planning, a virtual filesystem for context, subagent spawning and long-term memory on top of LangChain and LangGraph. It is the same core tool calling loop as other agent frameworks, with built-in capabilities on top.

Task planning is opt-in. Starting in v0.7, the write_todos tool is only added when you pass TodoListMiddleware in middleware=. In earlier versions it was included by default. Todo statuses are pending, in_progress and completed, and the list is kept in agent state.

The filesystem tools are ls, read_file, write_file, edit_file, delete, glob and grep. An execute tool for shell commands appears only with sandbox backends. Backends can be in-memory state, local disk, the LangGraph store, or a composite that routes paths.

The built-in task tool creates ephemeral subagents for isolated subtasks. Synchronous subagents block the supervisor until they return a single report. Subagents quarantine heavy work and return only final results, which keeps the main context small.

Context management covers skills (loaded progressively), memory from AGENTS.md files, summarization and offloading of large tool results, and prompt caching. Prompt caching is applied automatically for Anthropic and Amazon Bedrock models.
