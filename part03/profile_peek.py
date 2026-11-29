"""Which built-in harness profiles change the prompt for a model string? Reads registered profiles only; no model calls."""
from deepagents.profiles.harness import harness_profiles as hp
from deepagents.profiles._builtin_profiles import _ensure_builtin_profiles_loaded

_ensure_builtin_profiles_loaded()
for key, prof in sorted(hp._HARNESS_PROFILES.items()):
    suffix = len(prof.system_prompt_suffix or "")
    base = len(prof.base_system_prompt or "")
    extra = "yes" if prof.extra_middleware else "no"
    print(f"{key:40} base={base:5} suffix={suffix:5} extra_middleware={extra}")
