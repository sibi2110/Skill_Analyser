from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable


DEFAULT_SKILLS: tuple[str, ...] = (
    "python",
    "java",
    "javascript",
    "typescript",
    "react",
    "node.js",
    "express",
    "fastapi",
    "django",
    "flask",
    "sql",
    "postgresql",
    "mysql",
    "mongodb",
    "docker",
    "kubernetes",
    "aws",
    "azure",
    "gcp",
    "git",
    "linux",
    "pandas",
    "numpy",
    "scikit-learn",
    "machine learning",
)


@dataclass(frozen=True)
class SkillResult:
    found: list[str]
    not_found: list[str]


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def extract_skills(text: str, catalog: Iterable[str] = DEFAULT_SKILLS) -> SkillResult:
    haystack = _normalize(text)

    found: list[str] = []
    not_found: list[str] = []

    for skill in catalog:
        needle = _normalize(skill)
        # crude but practical: word-boundary-ish match for most skills
        pattern = r"(?<![a-z0-9])" + re.escape(needle) + r"(?![a-z0-9])"
        if re.search(pattern, haystack):
            found.append(skill)
        else:
            not_found.append(skill)

    # stable output for UI
    return SkillResult(found=sorted(set(found), key=str.lower), not_found=sorted(set(not_found), key=str.lower))

