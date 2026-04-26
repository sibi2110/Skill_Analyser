from __future__ import annotations

import os


def get_env(name: str, default: str | None = None) -> str | None:
    v = os.getenv(name)
    if v is None:
        return default
    v = v.strip()
    return v if v else default


GEMINI_API_KEY = get_env("GEMINI_API_KEY")
# You can override to any model your API key supports, e.g. "gemini-1.5-flash".
GEMINI_MODEL = get_env("GEMINI_MODEL", "gemini-1.5-flash") or "gemini-1.5-flash"

