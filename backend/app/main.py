from __future__ import annotations

from pathlib import Path
from typing import Any
from uuid import UUID

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from .agent import (
    add_agent_question,
    apply_candidate_message_async,
    build_assessment_queue,
    build_learning_plan,
    infer_skill_groups_async,
    next_question_async,
    progress_payload,
)
from .config import APP_BUILD_TAG, GEMINI_MODEL
from .models import (
    AgentPhase,
    AssessmentSession,
    CreateSessionRequest,
    CreateSessionResponse,
    LearningPlan,
    MessageRequest,
    MessageResponse,
)
from .session_store import InMemorySessionStore
from .resume_ingest import ResumeParseError, extract_text_from_bytes
from .skill_extract import DEFAULT_SKILLS, extract_skills


app = FastAPI(title="Skill Analyser API")
store = InMemorySessionStore()
ROOT_DIR = Path(__file__).resolve().parents[2]
FRONTEND_DIST_DIR = ROOT_DIR / "frontend" / "dist"

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class AnalyzeRequest(BaseModel):
    text: str = Field(min_length=1, description="Resume text (plain text).")


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "build_tag": APP_BUILD_TAG or "", "gemini_model": GEMINI_MODEL or ""}


@app.post("/analyze")
def analyze(req: AnalyzeRequest) -> dict[str, Any]:
    result = extract_skills(req.text)
    suggestions = result.not_found[:10]
    return {
        "skills_found": result.found,
        "skills_missing_suggested": suggestions,
        "catalog_size": len(DEFAULT_SKILLS),
    }


@app.post("/analyze-file")
async def analyze_file(file: UploadFile = File(...)) -> dict[str, Any]:
    data = await file.read()
    try:
        text = extract_text_from_bytes(file.filename or "", file.content_type, data)
    except ResumeParseError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e

    result = extract_skills(text)
    suggestions = result.not_found[:10]
    return {
        "skills_found": result.found,
        "skills_missing_suggested": suggestions,
        "catalog_size": len(DEFAULT_SKILLS),
        "filename": file.filename,
    }


@app.post("/resume/text")
async def resume_to_text(file: UploadFile = File(...)) -> dict[str, Any]:
    data = await file.read()
    try:
        text = extract_text_from_bytes(file.filename or "", file.content_type, data)
    except ResumeParseError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    return {"filename": file.filename, "text": text}


@app.post("/sessions", response_model=CreateSessionResponse)
async def create_session(req: CreateSessionRequest) -> CreateSessionResponse:
    skill_groups = await infer_skill_groups_async(req.job_description, req.resume_text)
    required = build_assessment_queue(skill_groups)
    session = AssessmentSession(
        job_description=req.job_description,
        resume_text=req.resume_text,
        required_skills=required,
        skill_groups=skill_groups,
        max_questions=req.max_questions,
    )

    q = await next_question_async(session)
    add_agent_question(session, q)
    store.create(session)
    return CreateSessionResponse(
        session_id=session.id,
        phase=session.phase,
        required_skills=session.required_skills,
        skill_groups=session.skill_groups,
        progress=progress_payload(session),
        build_tag=APP_BUILD_TAG,
        gemini_model=GEMINI_MODEL,
        next_question=q.text,
        current_skill=q.skill,
    )


@app.get("/sessions/{session_id}")
def get_session(session_id: UUID) -> dict[str, Any]:
    session = store.get(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found")
    return session.model_dump()


@app.post("/sessions/{session_id}/message", response_model=MessageResponse)
async def post_message(session_id: UUID, req: MessageRequest) -> MessageResponse:
    session = store.get(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found")
    if session.phase != AgentPhase.assessing:
        return MessageResponse(
            session_id=session.id,
            phase=session.phase,
            next_question=None,
            current_skill=None,
            progress=progress_payload(session),
            assessments=list(session.assessments.values()),
        )

    await apply_candidate_message_async(session, req.content)

    if session.phase == AgentPhase.complete:
        store.save(session)
        return MessageResponse(
            session_id=session.id,
            phase=session.phase,
            next_question=None,
            current_skill=None,
            progress=progress_payload(session),
            assessments=list(session.assessments.values()),
        )

    q = await next_question_async(session)
    add_agent_question(session, q)
    store.save(session)
    return MessageResponse(
        session_id=session.id,
        phase=session.phase,
        next_question=q.text,
        current_skill=q.skill,
        progress=progress_payload(session),
        assessments=list(session.assessments.values()),
    )


@app.post("/sessions/{session_id}/plan", response_model=LearningPlan)
def plan(session_id: UUID) -> LearningPlan:
    session = store.get(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found")

    # allow plan at any time; it becomes better after assessment completes
    payload = build_learning_plan(session)
    return LearningPlan.model_validate(payload)


if FRONTEND_DIST_DIR.exists():
    @app.get("/{full_path:path}", include_in_schema=False)
    async def serve_spa(full_path: str) -> FileResponse:
        requested = (FRONTEND_DIST_DIR / full_path).resolve()
        if full_path and requested.is_file() and FRONTEND_DIST_DIR in requested.parents:
            return FileResponse(requested)
        return FileResponse(FRONTEND_DIST_DIR / "index.html")
