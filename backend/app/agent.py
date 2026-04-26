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
    LLMSkillExtraction,
    SessionMessage,
    SkillGroups,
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


def _dedupe_skill_requirements(skills: list[SkillRequirement]) -> list[SkillRequirement]:
    seen: set[str] = set()
    deduped: list[SkillRequirement] = []
    for skill in skills:
        key = skill.name.strip().lower()
        if not key or key in seen:
            continue
        seen.add(key)
        deduped.append(skill)
    return deduped


def _unique_strings(values: list[str]) -> list[str]:
    seen: set[str] = set()
    output: list[str] = []
    for value in values:
        key = value.strip().lower()
        if not key or key in seen:
            continue
        seen.add(key)
        output.append(value.strip())
    return output


def infer_required_skills(job_description: str, max_skills: int = 12) -> list[SkillRequirement]:
    """
    Agent-driven extraction:
    - Prefer Gemini (if configured) to pick the skills that matter for the JD
    - Fall back to a deterministic heuristic if Gemini isn't available
    """
    jd = _normalize(job_description)
    catalog_hits = extract_skills(jd, DEFAULT_SKILLS).found

    seen: set[str] = set()
    required: list[SkillRequirement] = []
    for name in catalog_hits:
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


def _fallback_skill_groups(job_description: str, resume_text: str, max_skills: int = 8) -> SkillGroups:
    jd_skills = infer_required_skills(job_description, max_skills=max_skills)
    resume_hits = extract_skills(resume_text, DEFAULT_SKILLS).found
    resume_hit_keys = {skill.lower() for skill in resume_hits}

    overlap = [skill for skill in jd_skills if skill.name.lower() in resume_hit_keys]
    jd_only = [skill for skill in jd_skills if skill.name.lower() not in resume_hit_keys]

    must_test = overlap[:3] if overlap else jd_only[:3]
    return SkillGroups(
        must_test=_dedupe_skill_requirements(must_test),
        overlap=_dedupe_skill_requirements(overlap),
        jd_only=_dedupe_skill_requirements(jd_only),
        resume_claimed=_unique_strings(resume_hits),
        skip=[],
    )


def build_assessment_queue(skill_groups: SkillGroups, max_skills: int = 8, max_jd_only: int = 2) -> list[SkillRequirement]:
    queue: list[SkillRequirement] = []
    seen: set[str] = set()

    def add(skills: list[SkillRequirement], limit: int | None = None) -> None:
        added = 0
        for skill in sorted(skills, key=lambda item: item.priority, reverse=True):
            key = skill.name.strip().lower()
            if not key or key in seen:
                continue
            queue.append(skill)
            seen.add(key)
            added += 1
            if limit is not None and added >= limit:
                break
            if len(queue) >= max_skills:
                break

    add(skill_groups.overlap)
    if len(queue) < max_skills:
        add(skill_groups.must_test)
    if len(queue) < max_skills:
        add(skill_groups.jd_only, limit=max_jd_only)

    if not queue:
        return [SkillRequirement(name="problem solving", target_level=LevelLabel.intermediate, priority=4)]

    return queue[:max_skills]


async def infer_skill_groups_async(job_description: str, resume_text: str, max_skills: int = 8) -> SkillGroups:
    try:
        client = GeminiClient()
        prompt = (
            "You are an expert technical recruiter and interviewer.\n"
            "Read the Job Description and the candidate resume together.\n"
            "Decide which skills are truly worth assessing, reducing noise.\n"
            "Your job is to extract ASSESSABLE PROFESSIONAL SKILLS, not mission-domain subject matter.\n"
            "Return ONLY valid JSON with this shape:\n"
            "{\n"
            '  "must_test": [{"name": "string", "target_level": "None|Basic|Intermediate|Advanced|Expert", "priority": 1..5}],\n'
            '  "overlap": [{"name": "string", "target_level": "None|Basic|Intermediate|Advanced|Expert", "priority": 1..5}],\n'
            '  "jd_only": [{"name": "string", "target_level": "None|Basic|Intermediate|Advanced|Expert", "priority": 1..5}],\n'
            '  "resume_claimed": ["string"],\n'
            '  "skip": ["string"]\n'
            "}\n\n"
            "Rules:\n"
            f"- Keep the total of must_test + overlap + jd_only to about {max_skills} or fewer skills.\n"
            "- overlap = important JD skills that are also claimed or strongly implied by the resume.\n"
            "- must_test = highest-signal skills to verify in the interview.\n"
            "- jd_only = critical JD skills missing from the resume; keep this small.\n"
            "- resume_claimed = skills the candidate appears to claim from the resume.\n"
            "- skip = noisy, generic, redundant, or low-value skills that should not be tested.\n"
            "- Prefer concrete technologies, tools, or methods over vague terms.\n"
            "- Avoid testing every keyword from the JD.\n"
            "- Do NOT treat domain nouns, data sources, or operating context as skills.\n"
            "- Examples to SKIP unless framed as an actual capability: intercepted communications, field reports, foreign organizations, military personnel, defense, intelligence.\n"
            "- Prefer skills like entity resolution, multilingual NLP, OCR error handling, information extraction, knowledge graphs, graph retrieval, hybrid search, anomaly detection, hallucination detection, provenance tracking, embeddings, LLM evaluation.\n"
            "- priority 5 = must-have, 1 = nice-to-have.\n\n"
            "Job Description:\n"
            f"{job_description}\n\n"
            "Resume:\n"
            f"{resume_text}\n"
        )
        raw = await client.generate_json(prompt, temperature=0.1)
        parsed = LLMSkillExtraction.model_validate(raw)
        groups = SkillGroups(
            must_test=_dedupe_skill_requirements(parsed.must_test),
            overlap=_dedupe_skill_requirements(parsed.overlap),
            jd_only=_dedupe_skill_requirements(parsed.jd_only),
            resume_claimed=_unique_strings(parsed.resume_claimed),
            skip=_unique_strings(parsed.skip),
        )
        return groups
    except Exception:
        return _fallback_skill_groups(job_description, resume_text, max_skills=max_skills)


@dataclass(frozen=True)
class NextQuestion:
    skill: str
    text: str


QUESTION_TEMPLATES: dict[int, list[str]] = {
    0: [
        "Describe a practical, real-world scenario where you would choose to use {skill}. Why is it the right tool for the job?",
        "Imagine you are explaining {skill} to a new team member. What is a common use case for it?",
    ],
    1: [
        "Walk me through a recent task or project where you applied {skill}. What was your specific role and outcome?",
        "What are some common real-world challenges when working with {skill}, and how do you handle them?",
    ],
    2: [
        "Explain a scenario where using {skill} solved a specific problem for your project. What tradeoffs did you consider?",
        "Walk me through your typical debugging or troubleshooting process for an application using {skill}.",
    ],
    3: [
        "If you were tasked with integrating {skill} into an existing production system, what would be your main priorities and concerns?",
        "Describe a challenging bug or roadblock you encountered with {skill}. What steps did you take to identify the root cause?",
    ],
    4: [
        "What are the best practices you follow to ensure your {skill} implementations are robust and maintainable?",
        "If you were reviewing a colleague's code involving {skill}, what critical issues, security flaws, or anti-patterns would you look out for?",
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
        if name not in session.completed_skills:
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
            "You are a practical technical interviewer agent.\n"
            "Goal: assess practical, real-world proficiency per required skill from the JD, using adaptive follow-ups.\n"
            "Use the chat history to avoid repetition and to increase/decrease difficulty.\n\n"
            "Return ONLY valid JSON with this shape:\n"
            '{ "current_skill": "string", "question": "string", "done": true|false }\n\n'
            "Rules:\n"
            "- Ask ONE concise question.\n"
            "- Keep it answerable without external tools.\n"
            "- Focus on practical, applied scenarios (e.g. debugging, tradeoffs, best practices, integration).\n"
            "- Do NOT ask for basic textbook definitions (e.g. 'what is X').\n"
            "- Do NOT ask for obscure internal mechanics unless the candidate has proven expert, and even then prefer real-world relevance.\n"
            "- Ask about the candidate's applied experience with the SKILL in the selected topic, not about domain facts from the JD.\n"
            "- Do not ask questions that test knowledge of intercepted communications, defense operations, military organizations, or business fronts unless the selected skill itself is about analyzing those data types.\n"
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
    return len(session.completed_skills)


def _mark_skill_complete(session: AssessmentSession, skill: str | None) -> None:
    if not skill:
        return
    if skill not in session.completed_skills:
        session.completed_skills.append(skill)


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

    asked_for_skill = [m for m in session.messages if m.role == ChatRole.agent and m.skill == session.current_skill]
    if avg_score >= 2 or len(asked_for_skill) >= 2:
        _mark_skill_complete(session, session.current_skill)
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
            "Rules:\n"
            "- Prefer stopping after one strong, specific answer.\n"
            "- Continue probing only if evidence is weak, vague, or contradictory.\n"
            "- Keep the interview short and focused on the most relevant skills.\n\n"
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
            level=level_from_index(ev.score),
            evidence=ev.evidence[:8],
        )

        if not ev.should_continue_skill or session.questions_asked >= session.max_questions:
            _mark_skill_complete(session, session.current_skill)
            session.current_skill = _pick_next_skill(session)

        # Only complete if we've asked enough questions OR exhausted all required skills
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
        # If user is below expert, always suggest improvement even if they met target
        target = req.target_level if level_index(req.target_level) > level_index(current) else LevelLabel.expert
        
        gap = max(0, level_index(target) - level_index(current))
        if gap == 0 and current == LevelLabel.expert:
            continue

        hours = 10 + gap * 15
        web = search_web(req.name, max_results=4)
        resources = [{"title": r.title, "url": r.url, "kind": "docs"} for r in web]
        milestones = [
            f"Master {req.name} fundamentals and best practices",
            f"Implement an advanced real-world project feature with {req.name}",
            f"Achieve {target} proficiency level",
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
