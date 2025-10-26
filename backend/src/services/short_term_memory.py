"""Service for managing short-term conversation memory using LangGraph checkpointing."""

import asyncio
from typing import Any, ContextManager, Optional, TYPE_CHECKING

try:  # pragma: no cover - optional dependency
    from langgraph.checkpoint.postgres import PostgresSaver
except Exception:  # pragma: no cover - dependency might be optional in tests
    PostgresSaver = None  # type: ignore[misc, assignment]

if TYPE_CHECKING:  # pragma: no cover - typing helpers only
    from langgraph.checkpoint.postgres import PostgresSaver as _PostgresSaver
    PostgresSaverType = _PostgresSaver
else:  # pragma: no cover - runtime fallback when dependency missing
    PostgresSaverType = Any  # type: ignore[misc]

try:  # pragma: no cover - optional dependency
    from langsmith.run_helpers import traceable  # type: ignore
except Exception:  # pragma: no cover - optional dependency
    # Fallback decorator if langsmith not available
    def traceable(name=None, run_type=None):  # type: ignore
        def decorator(func):  # type: ignore
            return func

        return decorator


class ShortTermMemoryService:
    """
    Service for managing short-term conversation memory.

    Uses LangGraph's PostgreSQL checkpointing to maintain the last N messages
    of the current session.
    """

    def __init__(
        self,
        database_url: str,
        memory_size: int = 10,
    ):
        """
        Initialize the short-term memory service.

        Args:
            database_url: PostgreSQL connection URL
            memory_size: Number of recent messages to keep in short-term memory
        """
        self.memory_size = memory_size
        self.database_url = database_url
        self._conn_string = self._normalize_conn_string(database_url)
        self._enabled = PostgresSaver is not None and bool(self._conn_string)

        if not self._enabled:
            print(
                "Short-term memory disabled: langgraph.checkpoint.postgres not available or DATABASE_URL missing"
            )

        # These are initialised during setup to keep the connection managed
        self._checkpointer_cm: ContextManager[PostgresSaverType] | None = None
        self.checkpointer: Optional[PostgresSaverType] = None

    @staticmethod
    def _normalize_conn_string(url: str) -> str:
        """Convert SQLAlchemy-style URLs (postgresql+asyncpg://) into psycopg-compatible ones."""
        if not url:
            return ""

        if "+" in url.split("://", 1)[0]:
            scheme, rest = url.split("://", 1)
            base = scheme.split("+", 1)[0]
            return f"{base}://{rest}"
        return url

    def setup(self) -> None:
        """Set up the checkpointer (create tables if needed)."""
        if not self._enabled or PostgresSaver is None:
            return

        if self.checkpointer is not None:
            return

        try:
            # Create and enter the context manager manually so we can reuse the saver
            cm = PostgresSaver.from_conn_string(self._conn_string)
            self._checkpointer_cm = cm
            self.checkpointer = cm.__enter__()
            self.checkpointer.setup()
        except Exception as e:
            print(f"Failed to setup short-term memory checkpointer: {e}")
            self._enabled = False
            self._checkpointer_cm = None
            self.checkpointer = None
            return

    def get_checkpointer(self) -> Optional[PostgresSaverType]:
        """
        Get the LangGraph checkpointer instance.

        This is used by the LangGraph workflow for automatic state persistence.

        Returns:
            PostgresSaver instance
        """
        if not self._enabled:
            return None
        return self.checkpointer

    @traceable(name="short_term_memory_get_messages", run_type="retriever")
    async def get_recent_messages(
        self,
        conversation_id: str,
        thread_id: str | None = None,
    ) -> list[dict[str, Any]]:
        """
        Get recent messages from short-term memory.

        Args:
            conversation_id: Conversation identifier
            thread_id: Optional thread ID for LangGraph (defaults to conversation_id)

        Returns:
            List of recent messages (up to memory_size)
        """
        thread_id = thread_id or conversation_id

        try:
            if not self._enabled or not self.checkpointer:
                return []

            # Get the latest checkpoint for this thread
            checkpoint = await asyncio.to_thread(
                self.checkpointer.get,
                {"configurable": {"thread_id": thread_id}},
            )

            if checkpoint is None:
                return []

            # Extract conversation history from checkpoint
            # The exact structure depends on how the graph stores state
            conversation_history = (
                checkpoint.get("channel_values", {}).get("conversation_history", [])
            )

            # Return only the last N messages
            return conversation_history[-self.memory_size :]

        except Exception as e:
            print(f"Failed to retrieve short-term memory: {e}")
            return []

    def close(self) -> None:
        """Close the checkpointer connection."""
        if not self._enabled:
            return

        try:
            if self._checkpointer_cm:
                self._checkpointer_cm.__exit__(None, None, None)
                self._checkpointer_cm = None
                self.checkpointer = None
        except Exception as e:
            print(f"Failed to close short-term memory service: {e}")
