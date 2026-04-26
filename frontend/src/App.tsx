import { useMemo, useState } from "react";
import { createSession, extractResumeText, getPlan, sendMessage, type LearningPlan, type MessageResponse, type SkillAssessment } from "./api";
import "./styles.css";

type ChatMessage = { role: "agent" | "candidate"; content: string; skill?: string };

export default function App() {
  const [jobDescription, setJobDescription] = useState("");
  const [resumeText, setResumeText] = useState("");
  const [resumeFile, setResumeFile] = useState<File | null>(null);
  const [sessionId, setSessionId] = useState<string | null>(null);
  const [currentSkill, setCurrentSkill] = useState<string | null>(null);
  const [phase, setPhase] = useState<"assessing" | "complete">("assessing");
  const [progress, setProgress] = useState<MessageResponse["progress"] | null>(null);
  const [assessments, setAssessments] = useState<SkillAssessment[]>([]);
  const [plan, setPlan] = useState<LearningPlan | null>(null);
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [answer, setAnswer] = useState("");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [buildTag, setBuildTag] = useState<string | null>(null);
  const [geminiModel, setGeminiModel] = useState<string | null>(null);

  const canStart = useMemo(
    () => jobDescription.trim().length >= 20 && (resumeText.trim().length >= 20 || resumeFile !== null) && !sessionId,
    [jobDescription, resumeText, resumeFile, sessionId],
  );

  async function start() {
    setLoading(true);
    setError(null);
    setPlan(null);
    try {
      let nextResumeText = resumeText;

      if (resumeFile) {
        const extracted = await extractResumeText(resumeFile);
        nextResumeText = extracted.text;
        setResumeText(extracted.text);
      }

      const session = await createSession(jobDescription, nextResumeText);
      setSessionId(session.session_id);
      setCurrentSkill(session.current_skill);
      setPhase(session.phase);
      setBuildTag(session.build_tag);
      setGeminiModel(session.gemini_model);
      setMessages([{ role: "agent", content: session.next_question, skill: session.current_skill }]);
      setAssessments([]);
      setProgress(session.progress);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setLoading(false);
    }
  }

  const canSend = useMemo(
    () => Boolean(sessionId) && answer.trim().length > 0 && !loading && phase === "assessing",
    [sessionId, answer, loading, phase],
  );

  async function send() {
    if (!sessionId) return;
    const content = answer.trim();
    if (!content) return;

    setLoading(true);
    setError(null);
    setAnswer("");
    setMessages((current) => [...current, { role: "candidate", content, skill: currentSkill ?? undefined }]);

    try {
      const response = await sendMessage(sessionId, content);
      setPhase(response.phase);
      setProgress(response.progress);
      setAssessments(response.assessments);
      setCurrentSkill(response.current_skill);

      const nextQuestion = response.next_question;
      if (nextQuestion) {
        setMessages((current) => [
          ...current,
          { role: "agent", content: nextQuestion, skill: response.current_skill ?? undefined },
        ]);
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setLoading(false);
    }
  }

  async function buildPlan() {
    if (!sessionId) return;
    setLoading(true);
    setError(null);
    try {
      const nextPlan = await getPlan(sessionId);
      setPlan(nextPlan);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setLoading(false);
    }
  }

  return (
    <div className="container">
      <div className="header">
        <div>
          <h1 className="title">AI Skill Assessment Agent (MVP)</h1>
          <p className="subtitle">Paste a job description and upload a resume, then run an adaptive interview.</p>
        </div>
        <div className="hint">
          Build {buildTag ?? "unknown"} | Model {geminiModel ?? "unknown"} | Session cap {progress?.max_questions ?? "?"}
        </div>
      </div>

      <div className="grid">
        <div className="card">
          {!sessionId ? (
            <>
              <label className="label">Job Description</label>
              <textarea value={jobDescription} onChange={(event) => setJobDescription(event.target.value)} placeholder="Paste the JD here..." />
              <div style={{ height: 10 }} />
              <label className="label">Resume upload</label>
              <input
                className="input"
                type="file"
                accept=".pdf,.doc,.docx,.txt,application/pdf,application/msword,application/vnd.openxmlformats-officedocument.wordprocessingml.document,text/plain"
                onChange={(event) => setResumeFile(event.target.files?.[0] ?? null)}
              />
              <div className="row">
                <div className="hint">
                  {resumeFile ? `Selected file: ${resumeFile.name}` : "Supported formats: PDF, DOCX, DOC, TXT"}
                </div>
                {resumeFile ? (
                  <button onClick={() => setResumeFile(null)} disabled={loading}>
                    Remove file
                  </button>
                ) : null}
              </div>
              <label className="label">Or paste resume text</label>
              <textarea
                value={resumeText}
                onChange={(event) => setResumeText(event.target.value)}
                placeholder="Paste the resume text here..."
              />
              <div className="row">
                <div className="hint">If a file is selected, the app extracts the text first and then starts the interview.</div>
                <button onClick={start} disabled={!canStart || loading}>
                  {loading ? "Starting..." : "Start assessment"}
                </button>
              </div>
            </>
          ) : (
            <>
              <div className="row">
                <div className="hint">
                  Phase: <span className="pill">{phase}</span>
                  {progress ? (
                    <>
                      {" "}
                      | Questions: <span className="pill">{progress.questions_asked}/{progress.max_questions}</span> | Skills assessed:{" "}
                      <span className="pill">{progress.assessed_skills}/{progress.total_skills}</span>
                    </>
                  ) : null}
                </div>
                {phase === "complete" ? (
                  <button onClick={buildPlan} disabled={loading}>
                    {loading ? "Building..." : plan ? "Refresh plan" : "Generate learning plan"}
                  </button>
                ) : null}
              </div>

              <div className="chat">
                {messages.map((message, index) => (
                  <div key={index} className={`bubble ${message.role === "agent" ? "agent" : "candidate"}`}>
                    <div className="meta">
                      {message.role === "agent" ? "Agent" : "You"}
                      {message.skill ? ` | ${message.skill}` : ""}
                    </div>
                    <div className="content">{message.content}</div>
                  </div>
                ))}
              </div>

              {phase === "assessing" ? (
                <div className="row">
                  <input
                    className="input"
                    value={answer}
                    onChange={(event) => setAnswer(event.target.value)}
                    placeholder="Type your answer..."
                    onKeyDown={(event) => {
                      if (event.key === "Enter" && !event.shiftKey) {
                        event.preventDefault();
                        if (canSend) void send();
                      }
                    }}
                  />
                  <button onClick={send} disabled={!canSend}>
                    {loading ? "Sending..." : "Send"}
                  </button>
                </div>
              ) : null}
            </>
          )}
        </div>

        <div className="card">
          {error ? <pre>{error}</pre> : null}

          {sessionId ? (
            <>
              <div className="sectionTitle">Assessments</div>
              <pre>{JSON.stringify(assessments, null, 2)}</pre>
              {plan ? (
                <>
                  <div className="sectionTitle">Learning Plan</div>
                  <pre>{JSON.stringify(plan, null, 2)}</pre>
                </>
              ) : null}
            </>
          ) : (
            <pre>{JSON.stringify({ status: "ready" }, null, 2)}</pre>
          )}
        </div>
      </div>
    </div>
  );
}
