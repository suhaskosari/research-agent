# agent/memory.py
# Provides two distinct memory layers for the Multi-Agent Research Assistant:
#
#   1. MemoryManager  — conversational memory backed by Zep Cloud (zep-cloud).
#                       Falls back to a simple in-memory store when ZEP_API_KEY
#                       is not set, so local development works without credentials.
#
#   2. get_memory()   — returns a LangGraph checkpointer for within-graph state
#                       persistence (separate concern from conversational memory).

from __future__ import annotations

import logging
import os
from typing import Any, Dict, List

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# MemoryManager — Zep Cloud-backed conversational memory
# ---------------------------------------------------------------------------

class MemoryManager:
    """Async conversational memory manager backed by Zep Cloud.

    When ZEP_API_KEY is present in the environment the manager stores and
    retrieves messages via the Zep Cloud API.  When the key is absent it
    falls back to a lightweight in-memory list so the rest of the agent can
    work without any external service during local development.

    Usage::

        manager = MemoryManager(session_id="user-abc-session-1")

        await manager.add_memory("user", "What is LangGraph?")
        await manager.add_memory("assistant", "LangGraph is …")

        recent = await manager.get_recent_messages(n=5)
        hits   = await manager.get_memory("LangGraph")
    """

    def __init__(self, session_id: str) -> None:
        """Initialise the manager for a specific conversation session.

        Args:
            session_id: A unique identifier for the conversation session.
                        Zep uses this to scope all memory operations.
        """
        self.session_id = session_id
        self._session_ready = False  # deferred — created on first write

        api_key = os.environ.get("ZEP_API_KEY")
        if api_key:
            from zep_cloud.client import AsyncZep  # imported lazily so the module
                                                   # loads even without zep-cloud
            self._client = AsyncZep(api_key=api_key)
            self._mode = "zep"
            logger.debug("MemoryManager: using Zep Cloud (session=%s)", session_id)
        else:
            logger.warning(
                "ZEP_API_KEY not set — MemoryManager falling back to in-memory store. "
                "Memory will NOT persist across process restarts."
            )
            self._client = None
            self._mode = "local"
            self._store: List[Dict[str, str]] = []

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    async def _ensure_session(self) -> None:
        """Create the Zep session on the first write, idempotently."""
        if self._session_ready:
            return
        try:
            await self._client.memory.add_session(session_id=self.session_id)
        except Exception as exc:
            # Zep raises an error if the session already exists.
            # Treat any "conflict / already exists" condition as success;
            # re-raise everything else.
            msg = str(exc).lower()
            if "already exists" in msg or "conflict" in msg or "409" in msg:
                logger.debug(
                    "Zep session %s already exists — reusing.", self.session_id
                )
            else:
                raise
        self._session_ready = True

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    async def add_memory(self, role: str, content: str) -> None:
        """Append a single message to the session memory.

        Args:
            role:    Speaker role — ``"user"`` or ``"assistant"``.
            content: The message text.
        """
        if self._mode == "zep":
            from zep_cloud import Message  # lazy import

            await self._ensure_session()
            await self._client.memory.add(
                self.session_id,
                messages=[Message(role_type=role, role=role, content=content)],
            )
        else:
            self._store.append({"role": role, "content": content})

    async def get_memory(self, query: str) -> List[Dict[str, Any]]:
        """Retrieve messages relevant to *query* using semantic search.

        Args:
            query: Natural-language search string.

        Returns:
            A list of dicts with keys ``role``, ``content``, and ``score``
            (relevance score, 0–1).  Returns an empty list when nothing is
            found or when an error occurs.
        """
        if self._mode == "zep":
            from zep_cloud import MemorySearchPayload  # lazy import

            try:
                results = await self._client.memory.search(
                    self.session_id,
                    search_payload=MemorySearchPayload(
                        text=query,
                        search_scope="messages",
                        search_type="similarity",
                    ),
                    limit=5,
                )
            except Exception as exc:
                logger.error("Zep memory search failed: %s", exc)
                return []

            if not results:
                return []

            return [
                {
                    "role": r.message.role_type,
                    "content": r.message.content,
                    "score": r.score,
                }
                for r in results
                if r.message is not None
            ]
        else:
            # Naive keyword scan for the local fallback
            q = query.lower()
            hits = [
                {"role": entry["role"], "content": entry["content"], "score": 1.0}
                for entry in self._store
                if q in entry["content"].lower()
            ]
            return hits[:5]

    async def get_recent_messages(self, n: int = 10) -> List[Dict[str, str]]:
        """Fetch the *n* most recent messages from the session.

        Args:
            n: Maximum number of messages to return (default 10).

        Returns:
            A list of dicts with keys ``role`` and ``content``, ordered
            oldest-first.  Returns an empty list on error.
        """
        if self._mode == "zep":
            try:
                memory = await self._client.memory.get(
                    self.session_id, lastn=n
                )
            except Exception as exc:
                logger.error("Zep memory.get failed: %s", exc)
                return []

            messages = memory.messages or []
            return [
                {"role": m.role_type, "content": m.content}
                for m in messages
            ]
        else:
            return [
                {"role": e["role"], "content": e["content"]}
                for e in self._store[-n:]
            ]


# ---------------------------------------------------------------------------
# LangGraph checkpointer  (separate from MemoryManager)
# ---------------------------------------------------------------------------
# This function returns a LangGraph-compatible checkpointer that persists the
# agent's GraphState between node calls within a single run.  It is a
# different concern from MemoryManager, which handles conversational history.
#
# Usage in graph.py:
#   graph.compile(checkpointer=get_memory())

def get_memory():
    """Return a LangGraph checkpointer for within-session graph-state persistence.

    Uncomment one of the options below once langgraph-checkpoint-sqlite (or the
    Postgres variant) is installed and configured.
    """
    # --- Option A: SQLite (local dev) ---
    # from langgraph.checkpoint.sqlite import SqliteSaver
    # return SqliteSaver.from_conn_string("checkpoints.db")

    # --- Option B: PostgreSQL (production) ---
    # from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
    # return AsyncPostgresSaver.from_conn_string(os.environ["DATABASE_URL"])

    raise NotImplementedError(
        "Uncomment a checkpointer in get_memory() inside agent/memory.py."
    )
