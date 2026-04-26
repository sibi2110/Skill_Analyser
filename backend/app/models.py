from __future__ import annotations

from datetime import datetime
from enum import StrEnum
from typing import Any, Literal
from uuid import UUID, uuid4

from pydantic import BaseModel, Field


class LevelLabel(StrEnum):
    none = "None"
    basic = "Basic"
    intermediate = "Intermediate"
    advanced = "Advanced"
    expert = "Expert"


LEVEL_ORDER: tuple[LevelLabel, ...] = (
    LevelLabel.none,
    LevelLabel.basic,
    LevelLabel.intermediate,
    LevelLabel.advanced,
    LevelLabel.expert,
)


def clamp_level_index(idx: int) -> int:
    return max(0, min(idx, len(LEVEL_ORDER) - 1))


def level_from_index(idx: int) -> LevelLabel:
    return LEVEL_ORDER[clamp_level_index(idx)]


def level_index(level: LevelLabel) -> int:
    return LEVEL_ORDER.index(level)


class SkillRequirement(BaseModel):
    name: str
    target_level: LevelLabel = LevelLabel.intermediate
    priority: int = Field(default=3, ge=1, le=5, description="1=low, 5=high")


class SkillAssessment(BaseModel):
    name: str
    level: LevelLabel
    score: int = Field(ge=0, le=4, description="0..4 mapped to None..Expert")
    evidence: list[str] = Field(default_factory=list)


class ChatRole(StrEnum):
    agent = "agent"
    candidate = "candidate"


class SessionMessage(BaseModel):
    role: ChatRole
    content: str
    ts: datetime = Field(default_factory=datetime.utcnow)
    skill: str | None = None
    meta: dict[str, Any] = Field(default_factory=dict)


class AgentPhase(StrEnum):
    assessing = "assessing"
    complete = "complete"


class AssessmentSession(BaseModel):
    id: UUID = Field(default_factory=uuid4)
    created_at: datetime = Field(default_factory=datetime.utcnow)

    job_description: str
    resume_text: str

    required_skills: list[SkillRequirement]
    messages: list[SessionMessage] = Field(default_factory=list)

    phase: AgentPhase = AgentPhase.assessing
    current_skill: str | None = None
    questions_asked: int = 0
    assessments: dict[str, SkillAssessment] = Field(default_factory=dict)

    # simple controls for MVP
    max_questions: int = Field(default=20, ge=3, le=60)


class CreateSessionRequest(BaseModel):
    job_description: str = Field(min_length=20)
    resume_text: str = Field(min_length=20)
    max_questions: int = Field(default=20, ge=3, le=60)


class CreateSessionResponse(BaseModel):
    session_id: UUID
    phase: AgentPhase
    required_skills: list[SkillRequirement]
    next_question: str
    current_skill: str


class MessageRequest(BaseModel):
    content: str = Field(min_length=1)


class MessageResponse(BaseModel):
    session_id: UUID
    phase: AgentPhase
    next_question: str | None = None
    current_skill: str | None = None
    progress: dict[str, Any]
    assessments: list[SkillAssessment]


class PlanResource(BaseModel):
    title: str
    url: str
    kind: Literal["docs", "course", "video", "article", "practice"] = "docs"


class PlanItem(BaseModel):
    skill: str
    current_level: LevelLabel
    target_level: LevelLabel
    estimated_hours: int = Field(ge=1, le=200)
    milestones: list[str]
    resources: list[PlanResource]


class LearningPlan(BaseModel):
    summary: str
    items: list[PlanItem]


class LLMRequiredSkills(BaseModel):
    skills: list[SkillRequirement]


class LLMNextStep(BaseModel):
    current_skill: str
    question: str
    done: bool = False


class LLMEvaluation(BaseModel):
    skill: str
    score: int = Field(ge=0, le=4)
    level: LevelLabel
    evidence: list[str] = Field(default_factory=list)
    should_continue_skill: bool = True
