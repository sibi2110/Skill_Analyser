from __future__ import annotations

import re
from dataclasses import dataclass

from .models import (
    AssessmentSession,
    AgentPhase,
    ChatRole,
    LevelLabel,
    LLMEvaluation,
    LLMNextStep,
    LLMRequiredSkills,
    SessionMessage,
    SkillAssessment,
    SkillRequirement,
    level_from_index,
    level_index,
)
from .skill_extract import DEFAULT_SKILLS, extract_skills
from .llm_gemini import GeminiClient
from .web_resources import search_web


STOPWORDS = {
    "and",
    "or",
    "the",
    "a",
    "an",
    "to",
    "with",
    "for",
    "of",
    "in",
    "on",
    "at",
    "as",
    "is",
    "are",
    "be",
    "must",
    "should",
    "will",
    "experience",
    "years",
    "strong",
    "good",
    "knowledge",
    "skills",
    "required",
    "preferred",
}


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def infer_required_skills(job_description: str, max_skills: int = 12) -> list[SkillRequirement]:
    """
    Agent-driven extraction:
    - Prefer Gemini (if configured) to pick the skills that matter for the JD
    - Fall back to a deterministic heuristic if Gemini isn't available
    """
    jd = _normalize(job_description)
    catalog_hits = extract_skills(jd, DEFAULT_SKILLS).found

    # Best-effort extra terms from bullets / commas:
    extra: list[str] = []
    for chunk in re.split(r"[\n,;/•\u2022]+", job_description):
        chunk = chunk.strip()
        if len(chunk) < 3:
            continue
        # pull up to 3-word phrases that look like skills
        words = [w for w in re.findall(r"[A-Za-z][A-Za-z0-9+.#-]{1,}", chunk) if w.lower() not in STOPWORDS]
        if 1 <= len(words) <= 3:
            phrase = " ".join(words)
            if 2 <= len(phrase) <= 40:
                extra.append(phrase)

    seen: set[str] = set()
    required: list[SkillRequirement] = []
    for name in (catalog_hits + extra):
        key = name.strip().lower()
        if not key or key in seen:
            continue
        seen.add(key)
        required.append(SkillRequirement(name=name, target_level=LevelLabel.intermediate, priority=4))
        if len(required) >= max_skills:
            break

    # never return empty: pick a generic bucket
    if not required:
        required = [SkillRequirement(name="problem solving", target_level=LevelLabel.intermediate, priority=4)]

    return required


async def infer_required_skills_async(job_description: str, max_skills: int = 12) -> list[SkillRequirement]:
    try:
        client = GeminiClient()
        prompt = (
            "You are an expert technical recruiter and interviewer.\n"
            "Given a Job Description, extract the MOST important skills to assess.\n"
            "Return ONLY valid JSON with this shape:\n"
            "{\n"
            '  "skills": [\n'
            '    {"name": "string", "target_level": "None|Basic|Intermediate|Advanced|Expert", "priority": 1..5}\n'
            "  ]\n"
            "}\n\n"
            f"Rules:\n"
            f"- Include at most {max_skills} skills.\n"
            "- Prefer concrete skills/technologies/methods over generic soft skills.\n"
            "- priority 5 = must-have, 1 = nice-to-have.\n\n"
            "Job Description:\n"
            f"{job_description}\n"
        )
        raw = await client.generate_json(prompt, temperature=0.1)
        parsed = LLMRequiredSkills.model_validate(raw)
        skills = parsed.skills[:max_skills]
        # never empty
        return skills if skills else infer_required_skills(job_description, max_skills=max_skills)
    except Exception:
        return infer_required_skills(job_description, max_skills=max_skills)


@dataclass(frozen=True)
class NextQuestion:
    skill: str
    text: str


QUESTION_TEMPLATES: dict[int, list[str]] = {
    0: [
        "In one or two sentences, what is {skill} and when would you use it?",
        "What problems does {skill} solve? Give a simple example.",
    ],
    1: [
        "Walk me through a small project where you used {skill}. What were the key steps?",
        "What are common pitfalls in {skill} that beginners hit, and how do you avoid them?",
    ],
    2: [
        "Explain a real-world scenario where {skill} improved performance or reliability. What tradeoffs did you make?",
        "How do you debug an issue in {skill}? Describe your approach and tools.",
    ],
    3: [
        "Design question: how would you architect a production feature using {skill}? Include failure cases and observability.",
        "Tell me about a tough bug you solved involving {skill}. What was the root cause and fix?",
    ],
    4: [
        "Advanced: explain an internal mechanism or deeper concept in {skill} that many people misunderstand, with an example.",
        "If you had to mentor someone on {skill}, what would your 3-step progression plan look like and why?",
    ],
}


def _score_answer(answer: str) -> tuple[int, list[str]]:
    """
    Heuristic scoring placeholder (0..4).
    Replace with an LLM rubric evaluator when you wire a model.
    """
    a = answer.strip()
    evidence: list[str] = []

    if len(a) < 20:
        return 0, ["Answer too short to evaluate depth."]

    word_count = len(re.findall(r"\w+", a))
    if word_count < 30:
        score = 1
        evidence.append("Short answer; limited detail.")
    elif word_count < 80:
        score = 2
        evidence.append("Reasonable detail; some specifics.")
    elif word_count < 160:
        score = 3
        evidence.append("Detailed answer with explanations and examples.")
    else:
        score = 4
        evidence.append("Very detailed answer; suggests strong familiarity.")

    if re.search(r"\b(for example|e\.g\.|i\.e\.|in my project|we built|i built|i implemented)\b", a, re.I):
        evidence.append("Includes concrete examples.")
        score = min(4, score + 1)

    return score, evidence


def _pick_next_skill(session: AssessmentSession) -> str:
    required = [r.name for r in session.required_skills]
    for name in required:
        if name not in session.assessments:
            return name
    # already assessed all -> stop
    return required[-1]


def _difficulty_for_skill(session: AssessmentSession, skill: str) -> int:
    existing = session.assessments.get(skill)
    if not existing:
        return 0
    # if they did well, increase difficulty; if poorly, stay low.
    if existing.score <= 1:
        return 0
    if existing.score == 2:
        return 1
    if existing.score == 3:
        return 2
    return 3


def next_question(session: AssessmentSession) -> NextQuestion:
    # Heuristic fallback (used when Gemini isn't configured/available).
    skill = session.current_skill or _pick_next_skill(session)
    difficulty = _difficulty_for_skill(session, skill)

    asked = {m.meta.get("template") for m in session.messages if m.role == ChatRole.agent and m.skill == skill}
    for t in QUESTION_TEMPLATES.get(difficulty, QUESTION_TEMPLATES[0]):
        if t not in asked:
            return NextQuestion(skill=skill, text=t.format(skill=skill))

    t = QUESTION_TEMPLATES[0][0]
    return NextQuestion(skill=skill, text=t.format(skill=skill))


async def next_question_async(session: AssessmentSession) -> NextQuestion:
    """
    Uses Gemini to decide:
    - which required skill to assess next
    - what question to ask next, based on chat history and prior scores
    """
    try:
        client = GeminiClient()
        history = [
            {"role": m.role, "skill": m.skill, "content": m.content, "meta": m.meta}
            for m in session.messages[-16:]
        ]
        req = [r.model_dump() for r in session.required_skills]
        assessments = [a.model_dump() for a in session.assessments.values()]

        prompt = (
            "You are a technical interviewer agent.\n"
            "Goal: assess proficiency per required skill from the JD, using adaptive follow-ups.\n"
            "Use the chat history to avoid repetition and to increase/decrease difficulty.\n\n"
            "Return ONLY valid JSON with this shape:\n"
            '{ "current_skill": "string", "question": "string", "done": true|false }\n\n'
            "Rules:\n"
            "- Ask ONE concise question.\n"
            "- Keep it answerable without external tools.\n"
            "- Prefer practical, job-relevant scenarios.\n"
            "- If enough evidence exists for all skills, set done=true.\n\n"
            f"Job Description:\n{session.job_description}\n\n"
            f"Resume (text):\n{session.resume_text}\n\n"
            f"Required skills:\n{req}\n\n"
            f"Current assessments:\n{assessments}\n\n"
            f"Chat history (most recent last):\n{history}\n"
        )
        raw = await client.generate_json(prompt, temperature=0.3)
        nxt = LLMNextStep.model_validate(raw)
        if nxt.done:
            return NextQuestion(skill=session.current_skill or _pick_next_skill(session), text="Thanks — assessment complete.")
        return NextQuestion(skill=nxt.current_skill, text=nxt.question)
    except Exception:
        return next_question(session)


def _skill_answer_scores(session: AssessmentSession, skill: str) -> list[int]:
    scores: list[int] = []
    for m in session.messages:
        if m.role != ChatRole.candidate or m.skill != skill:
            continue
        s = m.meta.get("score")
        if isinstance(s, int):
            scores.append(s)
    return scores


def _completed_skill_count(session: AssessmentSession) -> int:
    completed = 0
    for req in session.required_skills:
        if len(_skill_answer_scores(session, req.name)) >= 2:
            completed += 1
    return completed


def apply_candidate_message(session: AssessmentSession, content: str) -> None:
    if not session.current_skill:
        session.current_skill = _pick_next_skill(session)

    score, evidence = _score_answer(content)
    session.messages.append(
        SessionMessage(
            role=ChatRole.candidate,
            content=content,
            skill=session.current_skill,
            meta={"score": score, "evidence": evidence},
        )
    )

    scores = _skill_answer_scores(session, session.current_skill)
    avg_score = int(round(sum(scores) / max(1, len(scores))))
    combined_evidence = []
    for m in session.messages:
        if m.role == ChatRole.candidate and m.skill == session.current_skill:
            ev = m.meta.get("evidence")
            if isinstance(ev, list):
                combined_evidence.extend([str(x) for x in ev][:2])

    session.assessments[session.current_skill] = SkillAssessment(
        name=session.current_skill,
        score=avg_score,
        level=level_from_index(avg_score),
        evidence=(combined_evidence[:6] + [f"Avg score over {len(scores)} answer(s)."])[:7],
    )

    # Move on to next skill after 2 questions for that skill (MVP)
    asked_for_skill = [
        m for m in session.messages if m.role == ChatRole.agent and m.skill == session.current_skill
    ]
    if len(asked_for_skill) >= 2:
        session.current_skill = _pick_next_skill(session)

    if session.questions_asked >= session.max_questions or _completed_skill_count(session) >= len(session.required_skills):
        session.phase = AgentPhase.complete


async def apply_candidate_message_async(session: AssessmentSession, content: str) -> None:
    """
    Uses Gemini to evaluate the candidate answer for the current skill and decide whether
    to continue probing that skill or move on.
    Falls back to heuristic scoring if Gemini isn't configured.
    """
    if not session.current_skill:
        session.current_skill = _pick_next_skill(session)

    # Find the last agent question for this skill (best-effort)
    last_q = None
    for m in reversed(session.messages):
        if m.role == ChatRole.agent and m.skill == session.current_skill:
            last_q = m.content
            break

    try:
        client = GeminiClient()
        prompt = (
            "You are a strict technical interviewer.\n"
            "Evaluate the candidate's answer for the given skill and question.\n"
            "Return ONLY valid JSON with this shape:\n"
            '{ "skill": "string", "score": 0..4, "level": "None|Basic|Intermediate|Advanced|Expert", '
            '"evidence": ["..."], "should_continue_skill": true|false }\n\n'
            "Scoring rubric (0..4):\n"
            "0=None/doesn't know, 1=basic definitions, 2=can apply in simple cases, 3=solid real-world ability, 4=expert depth.\n\n"
            f"Job Description:\n{session.job_description}\n\n"
            f"Resume (text):\n{session.resume_text}\n\n"
            f"Skill:\n{session.current_skill}\n\n"
            f"Question:\n{last_q or ''}\n\n"
            f"Candidate answer:\n{content}\n"
        )
        raw = await client.generate_json(prompt, temperature=0.1)
        ev = LLMEvaluation.model_validate(raw)

        session.messages.append(
            SessionMessage(
                role=ChatRole.candidate,
                content=content,
                skill=session.current_skill,
                meta={"score": ev.score, "evidence": ev.evidence, "llm": "gemini"},
            )
        )
        session.assessments[session.current_skill] = SkillAssessment(
            name=session.current_skill,
            score=ev.score,
            level=ev.level,
            evidence=ev.evidence[:8],
        )

        if not ev.should_continue_skill:
            session.current_skill = _pick_next_skill(session)

        if session.questions_asked >= session.max_questions or _completed_skill_count(session) >= len(session.required_skills):
            session.phase = AgentPhase.complete
        return
    except Exception:
        apply_candidate_message(session, content)


def add_agent_question(session: AssessmentSession, q: NextQuestion) -> None:
    session.current_skill = q.skill
    session.messages.append(
        SessionMessage(
            role=ChatRole.agent,
            content=q.text,
            skill=q.skill,
            meta={"template": q.text.replace(q.skill, "{skill}")},
        )
    )
    session.questions_asked += 1


def progress_payload(session: AssessmentSession) -> dict[str, object]:
    assessed = len(session.assessments)
    total = len(session.required_skills)
    return {
        "assessed_skills": assessed,
        "total_skills": total,
        "questions_asked": session.questions_asked,
        "max_questions": session.max_questions,
    }


def build_learning_plan(session: AssessmentSession) -> dict[str, object]:
    items: list[dict[str, object]] = []
    for req in session.required_skills:
        assessed = session.assessments.get(req.name)
        current = assessed.level if assessed else LevelLabel.none
        target = req.target_level
        gap = max(0, level_index(target) - level_index(current))
        if gap == 0:
            continue

        hours = 10 + gap * 15
        web = search_web(req.name, max_results=4)
        resources = [{"title": r.title, "url": r.url, "kind": "docs"} for r in web]
        milestones = [
            f"Complete fundamentals of {req.name}",
            f"Build a small project using {req.name}",
            f"Practice interview questions for {req.name}",
        ]
        items.append(
            {
                "skill": req.name,
                "current_level": current,
                "target_level": target,
                "estimated_hours": int(hours),
                "milestones": milestones,
                "resources": resources,
            }
        )

    summary = "Personalised plan prioritised by job requirements and measured gaps."
    return {"summary": summary, "items": items}
