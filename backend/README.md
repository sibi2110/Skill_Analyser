# Backend (FastAPI)

## Run

```powershell
cd backend
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
setx GEMINI_API_KEY "YOUR_KEY_HERE"
# Optional:
# setx GEMINI_MODEL "gemini-2.5-flash"
uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

API docs: http://127.0.0.1:8000/docs

## Agent endpoints

- `POST /sessions` with `job_description` and `resume_text`
- `POST /sessions/{session_id}/message` with `{ "content": "..." }`
- `POST /sessions/{session_id}/plan` returns a learning plan JSON

## Notes

- Session storage is in-memory (MVP). For production, persist sessions in a DB.
- Web resources use `duckduckgo-search` (best-effort) and fall back to generic sources if unavailable.
- Resume parsing supports `.txt`, `.pdf`, `.docx` via `backend/app/resume_ingest.py`.
- The interview agent uses Gemini via `GEMINI_API_KEY` (required) and `GEMINI_MODEL` (optional, default `gemini-2.5-flash`).
