---
title: Skill Analyzer
emoji: "🧠"
colorFrom: blue
colorTo: green
sdk: docker
app_port: 7860
pinned: false
---

# Skill Analyzer

This Space is an AI-powered skill assessment app that:
- reads a job description and a candidate resume
- uses Gemini to decide which skills are most important to test
- runs an adaptive interview based on previous answers
- generates a personalized learning plan with time estimates and learning resources

## How it works

1. Paste a job description and either upload a resume file or paste resume text into the app.
2. The backend asks Gemini to identify the most important skills from the JD.
3. The app starts a conversational assessment and adapts follow-up questions using prior answers.
4. After the assessment, the app generates a learning plan focused on the measured gaps.

## Tech stack

- Frontend: React + Vite
- Backend: FastAPI
- LLM: Gemini API
- Resume parsing: TXT, PDF, DOC, and DOCX

## Required secret

Add this secret in your Hugging Face Space settings:

- `GEMINI_API_KEY`

Optional:

- `GEMINI_MODEL` default is `gemini-2.5-flash`

## Local development

Backend:

```powershell
cd backend
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
$env:GEMINI_API_KEY="YOUR_KEY_HERE"
uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

Frontend:

```powershell
cd frontend
npm install
npm run dev
```

Open:

- Frontend: `http://localhost:5173`
- Backend docs: `http://127.0.0.1:8000/docs`
