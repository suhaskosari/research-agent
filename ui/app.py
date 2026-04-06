# ui/app.py
# Streamlit front-end for the Multi-Agent Research Assistant.
#
# Run (with the API already running on port 8000):
#   streamlit run ui/app.py

from __future__ import annotations

import json
import os
import uuid
from typing import Optional

import httpx
import markdown as md_lib
import streamlit as st

# ---------------------------------------------------------------------------
# Config  (override API_BASE_URL in .env or environment)
# ---------------------------------------------------------------------------

API_BASE = os.environ.get("API_BASE_URL", "http://localhost:8000").rstrip("/")

# ---------------------------------------------------------------------------
# Page config  — MUST be the very first Streamlit call
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="Research Assistant",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# CSS injection
# ---------------------------------------------------------------------------

_CSS = """
<style>
/* ── Chat bubbles ─────────────────────────────────────────────────── */

.chat-wrapper {
    display: flex;
    flex-direction: column;
    gap: 14px;
    padding: 4px 0 16px 0;
}

/* Role label above each bubble */
.role-label {
    font-size: 0.72rem;
    color: #6B7280;
    margin-bottom: 3px;
    padding: 0 4px;
}
.role-label-user { text-align: right; }
.role-label-asst  { text-align: left;  }

/* Row aligns the bubble left or right */
.row-user { display: flex; justify-content: flex-end;   }
.row-asst { display: flex; justify-content: flex-start; }

/* The bubbles themselves */
.bubble-user {
    background: #1E88E5;
    color: #ffffff;
    padding: 10px 15px;
    border-radius: 18px 18px 4px 18px;
    max-width: 80%;
    font-size: 0.92rem;
    line-height: 1.55;
    word-wrap: break-word;
    box-shadow: 0 1px 4px rgba(0,0,0,0.25);
}

.bubble-asst {
    background: #1F2937;
    color: #E5E7EB;
    padding: 10px 15px;
    border-radius: 18px 18px 18px 4px;
    max-width: 80%;
    font-size: 0.92rem;
    line-height: 1.65;
    word-wrap: break-word;
    box-shadow: 0 1px 4px rgba(0,0,0,0.25);
}

/* Markdown inside assistant bubble */
.bubble-asst p  { margin: 0 0 8px 0; }
.bubble-asst p:last-child { margin-bottom: 0; }
.bubble-asst ul, .bubble-asst ol { margin: 4px 0 8px 18px; padding: 0; }
.bubble-asst li { margin-bottom: 3px; }
.bubble-asst h1,.bubble-asst h2,.bubble-asst h3 {
    font-size: 1rem; font-weight: 700; margin: 10px 0 4px 0;
}
.bubble-asst code {
    background: #374151;
    border-radius: 4px;
    padding: 1px 5px;
    font-family: 'Courier New', monospace;
    font-size: 0.85em;
}
.bubble-asst pre {
    background: #111827;
    border-radius: 6px;
    padding: 10px;
    overflow-x: auto;
}
.bubble-asst pre code { background: none; padding: 0; }
.bubble-asst a { color: #60A5FA; }

/* Thinking / loading indicator */
.bubble-thinking {
    background: #1F2937;
    color: #6B7280;
    padding: 10px 15px;
    border-radius: 18px 18px 18px 4px;
    font-style: italic;
    font-size: 0.88rem;
    animation: pulse 1.4s ease-in-out infinite;
}
@keyframes pulse {
    0%,100% { opacity: 1; }
    50%      { opacity: 0.45; }
}

/* ── Terminal / reasoning trace ───────────────────────────────────── */

.terminal {
    background-color: #0D1117;
    color: #C9D1D9;
    font-family: 'Courier New', 'Lucida Console', 'Consolas', monospace;
    font-size: 0.78rem;
    line-height: 1.65;
    padding: 14px 16px;
    border-radius: 8px;
    height: 430px;
    overflow-y: auto;
    white-space: pre-wrap;
    word-break: break-all;
    border: 1px solid #21262D;
    box-shadow: inset 0 0 8px rgba(0,0,0,0.4);
}
.terminal-placeholder { color: #30363D; }

/* Per-node colour coding */
.t-memory  { color: #58A6FF; }   /* blue  — Memory node    */
.t-planner { color: #3FB950; }   /* green — Planner node   */
.t-tool    { color: #FFA657; }   /* amber — Tool results   */
.t-synth   { color: #BC8CFF; }   /* lilac — Synthesizer    */
.t-error   { color: #FF6B6B; }   /* red   — Errors         */

/* ── Sidebar session badge ────────────────────────────────────────── */

.session-badge {
    font-family: 'Courier New', monospace;
    font-size: 0.72rem;
    background: #161B22;
    color: #58A6FF;
    padding: 6px 10px;
    border-radius: 6px;
    border: 1px solid #21262D;
    word-break: break-all;
    display: block;
    margin: 4px 0 2px 0;
}

/* Remove default form border that Streamlit adds */
div[data-testid="stForm"] { border: none !important; padding: 0 !important; }
</style>
"""

st.markdown(_CSS, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Session-state initialisation  (runs once per browser session)
# ---------------------------------------------------------------------------

if "session_id" not in st.session_state:
    st.session_state.session_id = str(uuid.uuid4())
if "conversation" not in st.session_state:
    st.session_state.conversation: list[dict] = []   # {"role": str, "content": str}
if "trace_steps" not in st.session_state:
    st.session_state.trace_steps: list[str] = []


# ---------------------------------------------------------------------------
# Pure HTML-rendering helpers
# ---------------------------------------------------------------------------

def _escape(text: str) -> str:
    """Minimal HTML escaping for user-supplied plain text."""
    return (
        text
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
    )


def render_chat_html(messages: list[dict], thinking: bool = False) -> str:
    """Return a single HTML string for the full chat history.

    User messages are plain-text bubbles (right-aligned, blue).
    Assistant messages are Markdown-rendered bubbles (left-aligned, dark).
    When *thinking* is True an animated placeholder bubble is appended.
    """
    parts = ['<div class="chat-wrapper">']

    for msg in messages:
        role = msg["role"]
        content = msg["content"]

        if role == "user":
            safe = _escape(content).replace("\n", "<br>")
            parts += [
                '<div class="role-label role-label-user">You</div>',
                f'<div class="row-user"><div class="bubble-user">{safe}</div></div>',
            ]
        else:
            # Convert Markdown → HTML for rich formatting in the assistant bubble
            html_body = md_lib.markdown(
                content,
                extensions=["fenced_code", "tables", "nl2br"],
            )
            parts += [
                '<div class="role-label role-label-asst">Assistant</div>',
                f'<div class="row-asst"><div class="bubble-asst">{html_body}</div></div>',
            ]

    if thinking:
        parts += [
            '<div class="role-label role-label-asst">Assistant</div>',
            '<div class="row-asst"><div class="bubble-thinking">⠋ Researching…</div></div>',
        ]

    parts.append("</div>")
    return "\n".join(parts)


def _trace_css_class(step: str) -> str:
    """Map a trace step prefix to its terminal CSS colour class."""
    if "[Memory]" in step:
        return "t-memory"
    if "[Planner]" in step:
        return "t-planner"
    if "[Tool" in step:
        return "t-tool"
    if "[Synthesizer]" in step:
        return "t-synth"
    if "error" in step.lower():
        return "t-error"
    return "t-planner"


def render_terminal_html(steps: list[str]) -> str:
    """Return a terminal-style HTML div with colour-coded reasoning trace lines."""
    if not steps:
        return (
            '<div class="terminal">'
            '<span class="terminal-placeholder">— Waiting for agent output… —</span>'
            "</div>"
        )

    lines = []
    for step in steps:
        cls = _trace_css_class(step)
        safe = _escape(step)
        lines.append(f'<span class="{cls}">&gt; {safe}</span>')

    body = "\n".join(lines)
    # The JS scrolls the terminal div to the bottom whenever it's re-rendered
    scroll_js = (
        "<script>"
        "var t=document.querySelector('.terminal');"
        "if(t){t.scrollTop=t.scrollHeight;}"
        "</script>"
    )
    return f'<div class="terminal">{body}</div>{scroll_js}'


# ---------------------------------------------------------------------------
# API helpers
# ---------------------------------------------------------------------------

def _url(path: str) -> str:
    return f"{API_BASE}{path}"


def _api_health() -> bool:
    """Return True if the API /health endpoint is reachable."""
    try:
        r = httpx.get(_url("/health"), timeout=2.0)
        return r.status_code == 200
    except Exception:
        return False


def _api_delete_session(session_id: str) -> bool:
    """Call DELETE /session/{session_id}. Return True on success."""
    try:
        r = httpx.delete(_url(f"/session/{session_id}"), timeout=10.0)
        return r.status_code == 200
    except Exception:
        return False


def stream_query(
    query: str,
    session_id: str,
    chat_slot: "st.delta_generator.DeltaGenerator",
    trace_slot: "st.delta_generator.DeltaGenerator",
) -> tuple[Optional[str], Optional[str]]:
    """POST /query and consume the SSE stream, updating slots in real-time.

    SSE event shapes expected from the API:
        {"type": "trace",  "content": "..."}   — one per agent step
        {"type": "answer", "content": "..."}   — final synthesized answer
        {"type": "error",  "content": "..."}   — agent-level error
        data: [DONE]                            — end-of-stream sentinel

    Returns:
        (final_answer, error_message) — exactly one will be non-None on completion,
        both None if the stream ended without a recognised terminal event.
    """
    accumulated_traces: list[str] = []
    final_answer: Optional[str] = None
    error_msg: Optional[str] = None

    # Show user message + animated thinking bubble immediately
    chat_slot.markdown(
        render_chat_html(st.session_state.conversation, thinking=True),
        unsafe_allow_html=True,
    )
    trace_slot.markdown(render_terminal_html([]), unsafe_allow_html=True)

    try:
        with httpx.Client(timeout=httpx.Timeout(None, connect=10.0)) as client:
            with client.stream(
                "POST",
                _url("/query"),
                json={"query": query, "session_id": session_id},
                headers={"Accept": "text/event-stream"},
            ) as response:
                response.raise_for_status()

                for raw_line in response.iter_lines():
                    if not raw_line.startswith("data: "):
                        continue  # skip empty lines between SSE events

                    payload = raw_line[6:]  # strip "data: " prefix

                    if payload == "[DONE]":
                        break

                    try:
                        event = json.loads(payload)
                    except json.JSONDecodeError:
                        continue

                    event_type = event.get("type", "")
                    content: str = event.get("content", "")

                    if event_type == "trace":
                        accumulated_traces.append(content)
                        trace_slot.markdown(
                            render_terminal_html(accumulated_traces),
                            unsafe_allow_html=True,
                        )

                    elif event_type == "answer":
                        final_answer = content
                        # Immediately show the answer in the chat column so the
                        # user doesn't have to wait for the rerun
                        preview_convo = st.session_state.conversation + [
                            {"role": "assistant", "content": final_answer}
                        ]
                        chat_slot.markdown(
                            render_chat_html(preview_convo, thinking=False),
                            unsafe_allow_html=True,
                        )

                    elif event_type == "error":
                        error_msg = content

    except httpx.ConnectError:
        error_msg = (
            f"Cannot connect to the API at {API_BASE}. "
            "Make sure `uvicorn api.main:app --port 8000` is running."
        )
    except httpx.HTTPStatusError as exc:
        error_msg = f"API returned HTTP {exc.response.status_code}: {exc.response.text[:200]}"
    except Exception as exc:
        error_msg = str(exc)

    # Persist accumulated trace so it survives the upcoming st.rerun()
    st.session_state.trace_steps = accumulated_traces

    return final_answer, error_msg


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------

with st.sidebar:
    st.markdown("## 🔬 Research Assistant")
    st.divider()

    # ── Session ID ──────────────────────────────────────────────────────
    st.markdown("**Active Session**")
    st.markdown(
        f'<span class="session-badge">{st.session_state.session_id}</span>',
        unsafe_allow_html=True,
    )
    st.caption("Copy this ID to resume the session later.")

    st.divider()

    # ── Session controls ────────────────────────────────────────────────
    btn_new, btn_clear = st.columns(2)

    with btn_new:
        if st.button("New Session", use_container_width=True, help="Start a fresh session with a new ID."):
            st.session_state.session_id = str(uuid.uuid4())
            st.session_state.conversation = []
            st.session_state.trace_steps = []
            st.rerun()

    with btn_clear:
        if st.button(
            "Clear Memory",
            use_container_width=True,
            help="Delete this session's memory from Zep and clear the chat.",
        ):
            with st.spinner("Clearing…"):
                _api_delete_session(st.session_state.session_id)
            st.session_state.conversation = []
            st.session_state.trace_steps = []
            st.rerun()

    st.divider()

    # ── Stats ───────────────────────────────────────────────────────────
    n_user = sum(1 for m in st.session_state.conversation if m["role"] == "user")
    n_asst = sum(1 for m in st.session_state.conversation if m["role"] == "assistant")
    st.markdown(f"**Turns:** {n_user} user · {n_asst} assistant")
    st.markdown(f"**Trace steps:** {len(st.session_state.trace_steps)}")

    st.divider()

    # ── API health indicator ────────────────────────────────────────────
    if _api_health():
        st.success("API online", icon="✅")
    else:
        st.error(f"API offline — {API_BASE}", icon="🔴")


# ---------------------------------------------------------------------------
# Main layout: two equal columns
# ---------------------------------------------------------------------------

st.markdown("## 🔬 Multi-Agent Research Assistant")

col_chat, col_trace = st.columns(2, gap="medium")

with col_chat:
    st.markdown("### 💬 Conversation")
    chat_slot = st.empty()

with col_trace:
    st.markdown("### 🧠 Reasoning Trace")
    trace_slot = st.empty()

# Render persisted state on every (non-submission) page load
chat_slot.markdown(
    render_chat_html(st.session_state.conversation),
    unsafe_allow_html=True,
)
trace_slot.markdown(
    render_terminal_html(st.session_state.trace_steps),
    unsafe_allow_html=True,
)

st.divider()

# ---------------------------------------------------------------------------
# Input form  — clear_on_submit=True wipes the text box after Send
# ---------------------------------------------------------------------------

with st.form("query_form", clear_on_submit=True):
    input_col, btn_col = st.columns([10, 1])
    with input_col:
        query_text = st.text_input(
            label="question",
            placeholder="Ask anything — web search, academic papers, calculations, code…",
            label_visibility="collapsed",
        )
    with btn_col:
        submitted = st.form_submit_button(
            "Send ➤",
            type="primary",
            use_container_width=True,
        )


# ---------------------------------------------------------------------------
# Handle submission
# ---------------------------------------------------------------------------

if submitted and query_text.strip():
    user_query = query_text.strip()

    # Append user turn immediately so the bubble appears during streaming
    st.session_state.conversation.append({"role": "user", "content": user_query})
    st.session_state.trace_steps = []  # reset trace for this new query

    with st.spinner("Agent is researching…"):
        final_answer, error_msg = stream_query(
            query=user_query,
            session_id=st.session_state.session_id,
            chat_slot=chat_slot,
            trace_slot=trace_slot,
        )

    if final_answer:
        st.session_state.conversation.append(
            {"role": "assistant", "content": final_answer}
        )
    elif error_msg:
        st.error(f"**Error:** {error_msg}")
        # Store as an assistant message so it persists in the chat panel
        st.session_state.conversation.append(
            {"role": "assistant", "content": f"⚠️ {error_msg}"}
        )

    # Full rerender with the completed conversation and final trace
    st.rerun()
