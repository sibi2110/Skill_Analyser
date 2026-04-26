from __future__ import annotations

from collections.abc import Iterable
from threading import RLock
from uuid import UUID

from .models import AssessmentSession


class InMemorySessionStore:
    def __init__(self) -> None:
        self._lock = RLock()
        self._sessions: dict[UUID, AssessmentSession] = {}

    def create(self, session: AssessmentSession) -> AssessmentSession:
        with self._lock:
            self._sessions[session.id] = session
            return session

    def get(self, session_id: UUID) -> AssessmentSession | None:
        with self._lock:
            return self._sessions.get(session_id)

    def save(self, session: AssessmentSession) -> None:
        with self._lock:
            self._sessions[session.id] = session

    def all(self) -> Iterable[AssessmentSession]:
        with self._lock:
            return list(self._sessions.values())

