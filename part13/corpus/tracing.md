source: https://docs.langchain.com/langsmith/trace-deep-agents
title: Trace Deep Agents (summary)

Deep Agents emit LangSmith traces automatically once tracing is enabled through environment variables: LANGSMITH_TRACING=true and LANGSMITH_API_KEY. Tracing needs a LangSmith account and API key.

A trace shows the top-level agent run, each LLM call and each tool run with inputs and outputs. The Trajectory view shows a simplified chat-like history.

Deep Agents write the subagent name to the lc_agent_name metadata key on every run that subagent produces, so you can filter runs per subagent.

The tracing_context block can turn tracing on for just one part of a program, with tags and metadata, even when LANGSMITH_TRACING is unset.
