"""Is LangSmith tracing on? With no LANGSMITH_* variables set, nothing is sent."""
import os
from langsmith import utils, tracing_context
from langsmith.run_helpers import get_tracing_context

print("LANGSMITH_TRACING =", os.environ.get("LANGSMITH_TRACING"))
print("LANGSMITH_API_KEY set:", bool(os.environ.get("LANGSMITH_API_KEY")))
print("tracing_is_enabled():", utils.tracing_is_enabled())
with tracing_context(enabled=False):
    print("inside tracing_context(enabled=False):", get_tracing_context()["enabled"])
