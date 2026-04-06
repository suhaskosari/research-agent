from __future__ import annotations

from dotenv import load_dotenv
load_dotenv()

# api/main.py
# FastAPI application for the Multi-Agent Research Assistant.
#
# Endpoints:
#   POST   /query                — stream agent reasoning + final answer via SSE
#   GET    /history/{session_id} — last 20 messages for a session
#   DELETE /session/{session_id} — clear a session's memory
#   GET    /health               — liveness probe
#
# Run locally:
#   uvicorn api.main:app --reload --port 8000

import json
import logging
import os
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from typing import List

from fastapi import FastAPI, HTTPException, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from langchain_core.messages import HumanMessage
from pydantic import BaseModel, Field

from agent.graph import build_graph
from agent.memory import MemoryManager

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Lifespan — compile the LangGraph agent once at startup
# ---------------------------------------------------------------------------

# Compiled graph singleton; populated inside lifespan before the first request
_graph = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Build the agent graph on startup; log shutdown on exit."""
    global _graph
    logger.info("Compiling LangGraph ReAct agent…")
    try:
        _graph = build_graph()
        logger.info("Agent compiled and ready.")
    except Exception:
        logger.exception("Failed to compile agent graph — /query will return 503.")
    yield
    logger.info("Research Assistant API shutting down.")


# ---------------------------------------------------------------------------
# App + CORS
# ---------------------------------------------------------------------------

app = FastAPI(
    title="Multi-Agent Research Assistant",
    version="0.1.0",
    description="LangGraph ReAct agent with Zep memory, exposed via SSE streaming.",
    lifespan=lifespan,
)

# Allow all origins so the Streamlit UI (and local dev) can reach the API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Pydantic schemas
# ---------------------------------------------------------------------------

class QueryRequest(BaseModel):
    query: str = Field(..., min_length=1, description="The research question.")
    session_id: str = Field(..., min_length=1, description="Unique conversation session ID.")


class MessageItem(BaseModel):
    role: str
    content: str


class HistoryResponse(BaseModel):
    session_id: str
    messages: List[MessageItem]


class DeleteResponse(BaseModel):
    session_id: str
    deleted: bool


class HealthResponse(BaseModel):
    status: str


# ---------------------------------------------------------------------------
# SSE helpers
# ---------------------------------------------------------------------------

def _sse(event_type: str, content: str) -> str:
    """Encode one Server-Sent Event data line.

    Browser clients and Streamlit's ``sseclient`` parse the ``data:`` prefix
    and the double-newline terminator automatically.

    Event shape:
        data: {"type": "trace"|"answer"|"error", "content": "..."}
    """
    payload = json.dumps({"type": event_type, "content": content}, ensure_ascii=False)
    return f"data: {payload}\n\n"


# ---------------------------------------------------------------------------
# POST /query
# ---------------------------------------------------------------------------

@app.post("/query", summary="Run the research agent and stream its output via SSE.")
async def query(req: QueryRequest, request: Request) -> StreamingResponse:
    """Stream the agent's reasoning trace and final answer as Server-Sent Events.

    The client receives a sequence of events:

    * ``{"type": "trace", "content": "[Memory] …"}`` — one per agent step,
      emitted immediately as each graph node completes.
    * ``{"type": "answer", "content": "…"}`` — the synthesized final answer,
      emitted when the synthesizer node finishes.
    * ``{"type": "error", "content": "…"}`` — emitted if the agent raises an
      unhandled exception.
    * A final ``data: [DONE]`` sentinel signals end-of-stream to the client.
    """
    if _graph is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Agent graph is not ready yet — try again in a moment.",
        )

    initial_state = {
        "messages": [HumanMessage(content=req.query)],
        "session_id": req.session_id,
        "reasoning_trace": [],
    }

    async def event_stream() -> AsyncGenerator[str, None]:
        try:
            # stream_mode="updates" yields {node_name: node_return_dict} after
            # each node completes.  The dicts contain only the keys that node
            # returned, so reasoning_trace holds only the NEW entries from that
            # node and messages holds only the NEW messages it produced.
            async for update in _graph.astream(initial_state, stream_mode="updates"):
                # Check if the client has disconnected; bail out early if so
                if await request.is_disconnected():
                    logger.info(
                        "Client disconnected mid-stream (session=%s).", req.session_id
                    )
                    return

                for node_name, node_output in update.items():
                    # Emit every new reasoning trace step as a "trace" event
                    for step in node_output.get("reasoning_trace", []):
                        yield _sse("trace", step)

                    # The synthesizer node produces the final answer
                    if node_name == "synthesizer":
                        for msg in node_output.get("messages", []):
                            content = getattr(msg, "content", None)
                            if content:
                                if not isinstance(content, str):
                                    content = str(content)
                                yield _sse("answer", content)

        except Exception as exc:
            logger.exception(
                "Unhandled agent error (session=%s): %s", req.session_id, exc
            )
            yield _sse("error", str(exc))

        yield "data: [DONE]\n\n"

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            # Disable proxy buffering so events reach the browser immediately.
            # Nginx respects X-Accel-Buffering; other proxies may need their own header.
            "X-Accel-Buffering": "no",
        },
    )


# ---------------------------------------------------------------------------
# GET /history/{session_id}
# ---------------------------------------------------------------------------

@app.get(
    "/history/{session_id}",
    response_model=HistoryResponse,
    summary="Retrieve the last 20 messages for a session.",
)
async def get_history(session_id: str) -> HistoryResponse:
    """Fetch recent conversation history from Zep (or the local in-memory store).

    Returns up to 20 messages ordered oldest-first.  Returns an empty list for
    sessions that have not yet exchanged any messages.
    """
    manager = MemoryManager(session_id)
    try:
        raw = await manager.get_recent_messages(n=20)
    except Exception as exc:
        logger.error("Failed to fetch history for session %s: %s", session_id, exc)
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"Memory retrieval failed: {exc}",
        )

    return HistoryResponse(
        session_id=session_id,
        messages=[MessageItem(role=m["role"], content=m["content"]) for m in raw],
    )


# ---------------------------------------------------------------------------
# DELETE /session/{session_id}
# ---------------------------------------------------------------------------

@app.delete(
    "/session/{session_id}",
    response_model=DeleteResponse,
    summary="Clear all memory for a session.",
)
async def delete_session(session_id: str) -> DeleteResponse:
    """Delete a Zep session (and all its messages) by session ID.

    When ``ZEP_API_KEY`` is not configured the call is a no-op — the local
    in-memory fallback is process-scoped and ephemeral, so there is nothing
    to delete explicitly.

    Always returns ``{"deleted": true}`` unless the Zep API returns an
    unexpected server error (5xx), in which case a 502 is raised.
    """
    api_key = os.environ.get("ZEP_API_KEY")

    if api_key:
        try:
            from zep_cloud.client import AsyncZep  # lazy import

            client = AsyncZep(api_key=api_key)
            await client.memory.delete(session_id)
            logger.info("Deleted Zep session: %s", session_id)
        except Exception as exc:
            err = str(exc).lower()
            if "not found" in err or "404" in err:
                # Session never existed — idempotent, treat as success
                logger.debug("Session %s not found in Zep — nothing to delete.", session_id)
            else:
                logger.error("Zep delete failed for session %s: %s", session_id, exc)
                raise HTTPException(
                    status_code=status.HTTP_502_BAD_GATEWAY,
                    detail=f"Failed to delete session from Zep: {exc}",
                )
    else:
        logger.debug(
            "ZEP_API_KEY not set — skip remote delete for session %s.", session_id
        )

    return DeleteResponse(session_id=session_id, deleted=True)


# ---------------------------------------------------------------------------
# GET /health
# ---------------------------------------------------------------------------

@app.get(
    "/health",
    response_model=HealthResponse,
    summary="Liveness probe.",
)
async def health() -> HealthResponse:
    """Return ``{"status": "ok"}`` if the API process is running.

    Does not check whether the agent graph compiled successfully; use the
    absence of errors in the startup log for that.
    """
    return HealthResponse(status="ok")
