source: https://docs.langchain.com/langsmith/agent-server
title: LangSmith Agent Server (summary)

Agent Server is a runtime for agent workloads with an API for assistants, threads and runs. It streams output, pauses runs for human review, calls webhooks and can expose agents over MCP and A2A.

A deployment contains one or more graphs, a PostgreSQL database for persistence and a task queue. Redis carries signaling, cancellation and streaming between API servers and queue workers, and stores only ephemeral data.

The server injects its own checkpointer and store at runtime, so you should not configure them in the graph code you deploy. A compiled graph is loaded once at startup; a factory function is called for each run.

Queue workers execute graph code and write checkpoints. Each worker runs up to N_JOBS_PER_WORKER runs at once, 10 by default. At most one run executes per thread at a time.
