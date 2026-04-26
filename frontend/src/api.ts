const API_BASE = import.meta.env.VITE_API_BASE ?? "";

export type LevelLabel = "None" | "Basic" | "Intermediate" | "Advanced" | "Expert";

export type SkillRequirement = {
  name: string;
  target_level: LevelLabel;
  priority: number;
};

export type SkillGroups = {
  must_test: SkillRequirement[];
  overlap: SkillRequirement[];
  jd_only: SkillRequirement[];
  resume_claimed: string[];
  skip: string[];
};

export type SkillAssessment = {
  name: string;
  level: LevelLabel;
  score: number;
  evidence: string[];
};

export type CreateSessionResponse = {
  session_id: string;
  phase: "assessing" | "complete";
  required_skills: SkillRequirement[];
  skill_groups: SkillGroups;
  progress: {
    assessed_skills: number;
    total_skills: number;
    questions_asked: number;
    max_questions: number;
  };
  build_tag: string | null;
  gemini_model: string | null;
  next_question: string;
  current_skill: string;
};

export type MessageResponse = {
  session_id: string;
  phase: "assessing" | "complete";
  next_question: string | null;
  current_skill: string | null;
  progress: {
    assessed_skills: number;
    total_skills: number;
    questions_asked: number;
    max_questions: number;
  };
  assessments: SkillAssessment[];
};

export type LearningPlan = {
  summary: string;
  items: Array<{
    skill: string;
    current_level: LevelLabel;
    target_level: LevelLabel;
    estimated_hours: number;
    milestones: string[];
    resources: Array<{ title: string; url: string; kind: string }>;
  }>;
};

async function postJson<T>(path: string, body: unknown): Promise<T> {
  const res = await fetch(`${API_BASE}${path}`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  if (!res.ok) throw new Error(await res.text());
  return (await res.json()) as T;
}

async function postForm<T>(path: string, formData: FormData): Promise<T> {
  const res = await fetch(`${API_BASE}${path}`, {
    method: "POST",
    body: formData,
  });
  if (!res.ok) throw new Error(await res.text());
  return (await res.json()) as T;
}

export async function createSession(jobDescription: string, resumeText: string): Promise<CreateSessionResponse> {
  return await postJson<CreateSessionResponse>("/sessions", {
    job_description: jobDescription,
    resume_text: resumeText,
    max_questions: 8,
  });
}

export async function extractResumeText(file: File): Promise<{ filename: string; text: string }> {
  const formData = new FormData();
  formData.append("file", file);
  return await postForm<{ filename: string; text: string }>("/resume/text", formData);
}

export async function sendMessage(sessionId: string, content: string): Promise<MessageResponse> {
  return await postJson<MessageResponse>(`/sessions/${sessionId}/message`, { content });
}

export async function getPlan(sessionId: string): Promise<LearningPlan> {
  return await postJson<LearningPlan>(`/sessions/${sessionId}/plan`, {});
}
