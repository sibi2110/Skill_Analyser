from __future__ import annotations

from io import BytesIO


class ResumeParseError(RuntimeError):
    pass


def extract_text_from_bytes(filename: str, content_type: str | None, data: bytes) -> str:
    """
    Converts common resume formats into plain text.

    Supported:
    - .txt
    - .pdf (via pypdf)
    - .docx (via python-docx)
    """
    name = (filename or "").lower().strip()
    ctype = (content_type or "").lower().strip()

    if name.endswith(".txt") or ctype.startswith("text/") or ctype == "application/octet-stream":
        try:
            return data.decode("utf-8")
        except UnicodeDecodeError:
            return data.decode("latin-1", errors="replace")

    if name.endswith(".pdf") or ctype == "application/pdf":
        try:
            from pypdf import PdfReader  # type: ignore
        except Exception as e:  # pragma: no cover
            raise ResumeParseError("Missing dependency for PDF parsing. Install `pypdf`.") from e

        try:
            reader = PdfReader(BytesIO(data))
            parts: list[str] = []
            for page in reader.pages:
                text = page.extract_text() or ""
                text = text.strip()
                if text:
                    parts.append(text)
            return "\n\n".join(parts).strip()
        except Exception as e:
            raise ResumeParseError("Failed to parse PDF resume.") from e

    if name.endswith(".docx") or ctype in {
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        "application/msword",
    }:
        try:
            import docx  # type: ignore
        except Exception as e:  # pragma: no cover
            raise ResumeParseError("Missing dependency for DOCX parsing. Install `python-docx`.") from e

        try:
            document = docx.Document(BytesIO(data))
            lines = [p.text.strip() for p in document.paragraphs if p.text and p.text.strip()]
            return "\n".join(lines).strip()
        except Exception as e:
            raise ResumeParseError("Failed to parse DOCX resume.") from e

    raise ResumeParseError("Unsupported resume file type. Use .txt, .pdf, or .docx.")

