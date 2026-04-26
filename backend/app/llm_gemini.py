from __future__ import annotations

import json
import re
from typing import Any

import httpx

from .config import GEMINI_API_KEY, GEMINI_MODEL


class GeminiError(RuntimeError):
    pass


def _extract_json_object(text: str) -> Any:
    """
    Extracts the first JSON object/array from a model response.
    Gemini sometimes wraps JSON in markdown fences; this is tolerant.
    """
    if not text:
        raise GeminiError("Empty LLM response")

    fenced = re.search(r"```(?:json)?\s*(\{.*?\}|\[.*?\])\s*```", text, flags=re.S)
    if fenced:
        return json.loads(fenced.group(1))

    # find first object/array by braces
    first_obj = text.find("{")
    first_arr = text.find("[")
    if first_obj == -1 and first_arr == -1:
        raise GeminiError("No JSON found in LLM response")

    start = min([p for p in (first_obj, first_arr) if p != -1])
    chunk = text[start:].strip()
    return json.loads(chunk)


class GeminiClient:
    def __init__(self, api_key: str | None = None, model: str | None = None) -> None:
        self.api_key = (api_key or GEMINI_API_KEY or "").strip()
        self.model = (model or GEMINI_MODEL or "gemini-1.5-flash").strip()
        if not self.api_key:
            raise GeminiError("Missing GEMINI_API_KEY")

    async def generate_text(self, prompt: str, temperature: float = 0.2) -> str:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent"
        params = {"key": self.api_key}
        payload = {
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": {
                "temperature": temperature,
                "topP": 0.95,
                "maxOutputTokens": 1024,
            },
        }

        async with httpx.AsyncClient(timeout=30.0) as client:
            r = await client.post(url, params=params, json=payload)
            if r.status_code >= 400:
                raise GeminiError(f"Gemini API error {r.status_code}: {r.text}")
            data = r.json()

        try:
            parts = data["candidates"][0]["content"]["parts"]
            text = "".join(p.get("text", "") for p in parts)
            return text.strip()
        except Exception as e:  # pragma: no cover
            raise GeminiError(f"Unexpected Gemini response shape: {data}") from e

    async def generate_json(self, prompt: str, temperature: float = 0.1) -> Any:
        text = await self.generate_text(prompt, temperature=temperature)
        return _extract_json_object(text)

