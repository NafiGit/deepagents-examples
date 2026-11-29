source: https://github.com/langchain-ai/deepagents (libs/deepagents/deepagents/middleware/rubric.py, v0.7.42)
title: RubricMiddleware (summary of the source docstrings)

RubricMiddleware lets a caller declare what done looks like as a rubric. When the agent would finish, a separate grader agent evaluates the transcript. A needs_revision verdict injects feedback as a HumanMessage and the loop resumes, until the grader returns satisfied or failed, or max_iterations (default 3) is reached.

The grader receives at most the last 30 messages of the transcript, each cut to 4,000 characters. It can be given verification tools; without tools it reasons from the transcript alone.
