"""
Session Manager for Conversation History

This module provides the SessionManager and Session classes for managing
conversation sessions with persistent storage. Sessions maintain the
message history across multiple interactions with the agent.

Session Architecture
-------------------
Sessions provide conversation continuity by storing message history:

    Session Structure:
        sessions/
        {session_id}/
        └── history.json

    Message Format (history.json):
        [
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi there!"},
            {"role": "user", "content": "Analyze Redis"},
            {"role": "assistant", "content": "Let me check..."}
        ]

Session Lifecycle
---------------
    1. Creation: Session is created when first referenced
    2. Loading: Existing history is loaded on first access
    3. Updates: Messages are appended during conversation
    4. Persistence: Session is saved after each update

Usage Pattern
------------
    manager = SessionManager(workspace)

    session = manager.get_or_create("user-123")
    session.add_message("user", "Hello")
    session.add_message("assistant", "Hi!")
    session.save()

    history = session.get_history()
    session.clear()
"""

import json
from pathlib import Path
from typing import Any


class SessionManager:
    """
    Manager for conversation sessions with persistent storage.

    The SessionManager creates and manages Session instances. It provides
    the primary interface for session operations and handles the underlying
    storage (disk-based with optional Redis support).

    Storage Format
    -------------
    Sessions are stored in the sessions directory:

        {workspace}/
        └── sessions/
            ├── session-1/
            │   └── history.json
            └── session-2/
                └── history.json

    Each session is a directory containing a history.json file with
    the message array.
    """

    def __init__(
        self,
        workspace: Path,
        redis_client: Any | None = None,
    ):
        """
        Initialize the session manager.

        Parameters
        ----------
        workspace : Path
            Base workspace directory. Sessions are stored in
            {workspace}/sessions/.
        redis_client : Any | None, optional
            Optional Redis client for distributed sessions.
            Currently unused but available for future enhancement.
        """
        self.workspace = Path(workspace)
        self.sessions_dir = self.workspace / "sessions"
        self.redis_client = redis_client
        self.sessions_dir.mkdir(parents=True, exist_ok=True)

    def get_or_create(self, session_id: str) -> "Session":
        """
        Get an existing session or create a new one.

        This is the primary method for accessing sessions. If the session
        exists, its history is loaded. If not, a new empty session is created.

        Parameters
        ----------
        session_id : str
            Unique identifier for the session.

        Returns
        -------
        Session
            Session instance with loaded history or empty message list.
        """
        return Session(session_id, self.sessions_dir, redis_client=self.redis_client)

    def list_sessions(self, limit: int = 50) -> list[str]:
        """
        List available session IDs.

        Parameters
        ----------
        limit : int, optional
            Maximum number of session IDs to return. Defaults to 50.

        Returns
        -------
        list[str]
            List of session directory names (session IDs).
        """
        if not self.sessions_dir.exists():
            return []

        sessions = []
        for d in self.sessions_dir.iterdir():
            if d.is_dir():
                sessions.append(d.name)

        return sessions[:limit]


class Session:
    """
    Conversation session with message history.

    The Session class represents a single conversation thread. It stores
    messages in OpenAI format and provides methods for adding messages,
    retrieving history, and clearing the session.

    Message Format
    -------------
    Messages are stored as dictionaries:

        {"role": "user", "content": "Hello"}
        {"role": "assistant", "content": "Hi!"}
        {"role": "tool", "tool_call_id": "abc", "name": "read_file", "content": "..."}

    Attributes
    ----------
    session_id : str
        Unique identifier for this session.
    """

    def __init__(
        self,
        session_id: str,
        sessions_dir: Path,
        redis_client: Any | None = None,
    ):
        """
        Initialize a session.

        Parameters
        ----------
        session_id : str
            Unique identifier for this session.
        sessions_dir : Path
            Base directory for session storage.
        redis_client : Any | None, optional
            Optional Redis client for distributed sessions.
        """
        self.session_id = session_id
        self.sessions_dir = Path(sessions_dir)
        self.session_dir = self.sessions_dir / session_id
        self.redis_client = redis_client
        self._messages: list[dict[str, Any]] = []
        self._load()

    def _load(self) -> None:
        """
        Load session history from disk.

        If the session directory exists and contains history.json,
        the messages are loaded. Otherwise, an empty message list is used.
        """
        if self.session_dir.exists():
            history_file = self.session_dir / "history.json"
            if history_file.exists():
                try:
                    self._messages = json.loads(history_file.read_text())
                    return
                except Exception:
                    pass
        self._messages = []

    def save(self) -> None:
        """
        Save session history to disk.

        The message list is serialized to JSON and written to history.json
        in the session directory. Parent directories are created if needed.
        """
        self.session_dir.mkdir(parents=True, exist_ok=True)
        history_file = self.session_dir / "history.json"
        history_file.write_text(json.dumps(self._messages, indent=2))

    def add_message(self, role: str, content: str) -> None:
        """
        Add a message to the session history.

        Parameters
        ----------
        role : str
            Message role: "user", "assistant", or "tool".
        content : str
            Message content text.
        """
        self._messages.append(
            {
                "role": role,
                "content": content,
            }
        )

    def get_history(self) -> list[dict[str, Any]]:
        """
        Get the conversation history.

        Returns
        -------
        list[dict[str, Any]]
            Copy of the message history list.
        """
        return self._messages.copy()

    def clear(self) -> None:
        """
        Clear the session history.

        After calling this method, the session is empty. The session
        is also saved to persist the cleared state.
        """
        self._messages = []
        self.save()
