source: https://docs.langchain.com/oss/python/deepagents/going-to-production
title: Going to production (summary)

The docs recommend Managed Deep Agents as the path to production. It is a CLI-first hosted runtime in LangSmith, in public beta on LangSmith Cloud and Bring Your Own Cloud. Teams that need custom code, custom routes or advanced auth can configure LangSmith Agent Server directly.

langgraph.json tells the LangGraph CLI and Agent Server how to build and run the app. Its key fields are dependencies, graphs (a map from graph id to ./file.py:variable) and env (a path to a .env file).

Every production invocation should carry a thread_id in config.configurable, which the checkpointer uses to persist and resume history, and a context object for per-run data such as user_id, defined with context_schema.

Deep Agents run on LangGraph, which checkpoints state at each step. A run interrupted by a failure, a timeout or a human-in-the-loop pause resumes from its last checkpoint, so a mid-run failure does not lose completed subagent work.

StateBackend is the default filesystem backend: files are thread-scoped and checkpointed at every step, so avoid writing large files. StoreBackend survives across conversations. CompositeBackend mixes both, for example routing /memories/ to the store.
