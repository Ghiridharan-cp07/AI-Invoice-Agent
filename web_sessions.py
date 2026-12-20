"""Small, process-local chat sessions; no credentials or history in the browser."""

import secrets
import time
from dataclasses import dataclass, field
from threading import Lock
from typing import Any


class SessionBusyError(Exception):
    """A session is already processing, or all available slots are busy."""


@dataclass
class ChatSession:
    agent: Any = None
    last_used: float = field(default_factory=time.monotonic)
    lock: Any = field(default_factory=Lock)


class SessionStore:
    """Bound memory and serialize calls on each mutable Agno agent."""

    def __init__(self, ttl_seconds: int = 3600, max_sessions: int = 100):
        self.ttl_seconds = ttl_seconds
        self.max_sessions = max_sessions
        self.sessions: dict[str, ChatSession] = {}
        self.lock = Lock()

    def acquire(self, token: str | None) -> tuple[str, ChatSession]:
        """Return a locked session; unknown/expired cookies receive a fresh identity."""
        with self.lock:
            now = time.monotonic()
            expired = [key for key, value in self.sessions.items()
                       if now - value.last_used > self.ttl_seconds and not value.lock.locked()]
            for key in expired:
                del self.sessions[key]
            if token not in self.sessions:
                if len(self.sessions) >= self.max_sessions:
                    idle = [(value.last_used, key) for key, value in self.sessions.items()
                            if not value.lock.locked()]
                    if not idle:
                        raise SessionBusyError
                    del self.sessions[min(idle)[1]]
                token = secrets.token_urlsafe(32)
                self.sessions[token] = ChatSession()
            session = self.sessions[token]
            if not session.lock.acquire(blocking=False):
                raise SessionBusyError
            session.last_used = now
            return token, session

    def release(self, session: ChatSession) -> None:
        with self.lock:
            session.last_used = time.monotonic()
            session.lock.release()

    def reset(self, token: str | None) -> None:
        with self.lock:
            session = self.sessions.get(token)
            if session is not None:
                if session.lock.locked():
                    raise SessionBusyError
                del self.sessions[token]
