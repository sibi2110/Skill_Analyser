from __future__ import annotations

import os


def get_env(name: str, default: str | None = None) -> str | None:
    v = os.getenv(name)
    if v is None:
        return default
    v = v.strip()
    return v if v else default


GEMINI_API_KEY = get_env("GEMINI_API_KEY")
APP_BUILD_TAG = get_env("APP_BUILD_TAG", "2026-04-26-gemini25-skillfocus")
# You can override to any model your API key supports.
GEMINI_MODEL = get_env("GEMINI_MODEL", "gemini-2.5-flash") or "gemini-2.5-flash"
