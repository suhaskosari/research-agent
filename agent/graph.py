# agent/graph.py
# LangGraph ReAct agent for the Multi-Agent Research Assistant.
#
# Flow:
#   START
#     └─► memory_retrieval_node   (fetch past context from Zep)
#           └─► planner_node      (GPT-4o-mini decides: call tools or conclude)
#                 ├─► tool_executor_node  (run tool calls, loop back to planner)
#                 └─► synthesizer_node   (final answer + save to memory)
#                         └─► END

from __future__ import annotations

import logging
import operator
from typing import Annotated, List

from langchain_core.messages import AIMessage, BaseMessage, SystemMessage, ToolMessage
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from typing_extensions import TypedDict

from agent.memory import MemoryManager
from agent.tools import get_tools

logger = logging.getLogger(__name__)

MAX_TOOL_ITERATIONS = 5  # maximum planner→tool_executor cycles before forcing synthesis


# ---------------------------------------------------------------------------
# State
# ---------------------------------------------------------------------------

class GraphState(TypedDict):
    """Shared state threaded through every node in the graph.

    Attributes:
        messages:        Full conversation history.  Uses LangGraph's
                         ``add_messages`` reducer which merges by message ID,
                         correctly handling ToolMessage deduplication.
        reasoning_trace: Human-readable log of every agent step, accumulated
                         across nodes with list concatenation.  The UI reads
                         this to show live progress.
        session_id:      Identifies the Zep Cloud conversation session.
    """
    messages: Annotated[List[BaseMessage], add_messages]
    reasoning_trace: Annotated[List[str], operator.add]
    session_id: str


# ---------------------------------------------------------------------------
# Module-level singletons  (created once, reused for every graph invocation)
# ---------------------------------------------------------------------------

_tools = get_tools()

# GPT-4o-mini bound with tools for the planner — can emit tool_calls
_planner_llm = ChatOpenAI(
    model="gpt-4o-mini",
    temperature=0,
    max_tokens=4096,
).bind_tools(_tools)

# Plain GPT-4o-mini for the synthesizer — only produces text
_synthesizer_llm = ChatOpenAI(
    model="gpt-4o-mini",
    temperature=0,
    max_tokens=4096,
)

# LangGraph ToolNode wraps all @tool functions and handles parallel calls
_tool_node = ToolNode(_tools)


# ---------------------------------------------------------------------------
# System prompts
# ---------------------------------------------------------------------------

_PLANNER_SYSTEM = """\
You are an expert research assistant with access to the following tools:
  • web_search     — search the open web via DuckDuckGo
  • arxiv_search   — search academic papers on ArXiv
  • calculator     — evaluate math expressions safely
  • code_executor  — run Python snippets in a sandbox

Approach every question methodically:
1. Identify what information is needed.
2. Choose the most appropriate tool for each piece of information.
3. Analyse each tool result before deciding whether to call another tool.
4. When you have enough information to answer confidently, stop calling tools.
   The synthesizer will turn your gathered evidence into the final answer.

Be specific in your queries — targeted searches outperform broad ones.
"""

_SYNTHESIZER_SYSTEM = """\
You are a senior research analyst. Using the tool results and reasoning steps
in this conversation, produce a final, well-structured answer to the user's question.

Guidelines:
- Write in clear prose; use markdown headers or bullet points only where they
  genuinely improve readability.
- Cite sources inline (URL, paper title, or tool name) wherever the evidence
  came from a tool result.
- Do not introduce facts that are not supported by the tool results.
- If tool results conflict, briefly acknowledge the discrepancy.
- Do not mention the tools or the internal reasoning process — write as if
  you researched this yourself.
"""

_MEMORY_HEADER = "## Context from previous conversations\n"


# ---------------------------------------------------------------------------
# Node 1 — memory_retrieval_node
# ---------------------------------------------------------------------------

async def memory_retrieval_node(state: GraphState) -> dict:
    """Retrieve relevant past memories and inject them as a leading SystemMessage.

    Runs once at the start of every graph invocation.  Two sources are merged:
      - Semantic search results (most relevant past exchanges for this query)
      - The last 5 messages from this session (recent context)
    """
    session_id = state["session_id"]
    manager = MemoryManager(session_id)

    # Use the latest human message text as the semantic search query
    query = ""
    for msg in reversed(state["messages"]):
        if hasattr(msg, "type") and msg.type == "human":
            query = msg.content if isinstance(msg.content, str) else ""
            break

    relevant: list = []
    recent: list = []

    if query:
        relevant = await manager.get_memory(query)
    recent = await manager.get_recent_messages(n=5)

    context_lines: List[str] = []

    if relevant:
        context_lines.append("**Relevant past exchanges (semantic search):**")
        for hit in relevant:
            label = "User" if hit["role"] == "user" else "Assistant"
            context_lines.append(f"  [{label}] {hit['content']}")

    if recent:
        context_lines.append("**Recent messages from this session:**")
        for msg in recent:
            label = "User" if msg["role"] == "user" else "Assistant"
            context_lines.append(f"  [{label}] {msg['content']}")

    new_messages: List[BaseMessage] = []
    if context_lines:
        memory_text = _MEMORY_HEADER + "\n".join(context_lines)
        new_messages.append(SystemMessage(content=memory_text))
        trace = (
            f"[Memory] Injected {len(relevant)} relevant + {len(recent)} recent "
            f"messages for session '{session_id}'."
        )
    else:
        trace = f"[Memory] No prior memory for session '{session_id}' — starting fresh."

    return {
        "messages": new_messages,
        "reasoning_trace": [trace],
    }


# ---------------------------------------------------------------------------
# Node 2 — planner_node
# ---------------------------------------------------------------------------

async def planner_node(state: GraphState) -> dict:
    """Ask Claude to reason about the query and decide which tools to call next.

    Claude either:
      a) emits one or more tool_calls  →  routed to tool_executor_node
      b) produces a final text answer  →  routed to synthesizer_node
    """
    messages = list(state["messages"])

    # Prepend planner system prompt if not already present
    has_planner_system = any(
        isinstance(m, SystemMessage) and "research assistant" in m.content.lower()
        for m in messages
    )
    if not has_planner_system:
        messages = [SystemMessage(content=_PLANNER_SYSTEM)] + messages

    response: AIMessage = await _planner_llm.ainvoke(messages)

    if response.tool_calls:
        calls_desc = ", ".join(
            f"{tc['name']}({', '.join(f'{k}={v!r}' for k, v in tc['args'].items())})"
            for tc in response.tool_calls
        )
        trace = f"[Planner] Calling tools: {calls_desc}"
    else:
        preview = response.content
        if isinstance(preview, str) and len(preview) > 140:
            preview = preview[:140] + "…"
        trace = f"[Planner] No more tools needed. Conclusion: \"{preview}\""

    return {
        "messages": [response],
        "reasoning_trace": [trace],
    }


# ---------------------------------------------------------------------------
# Node 3 — tool_executor_node
# ---------------------------------------------------------------------------

async def tool_executor_node(state: GraphState) -> dict:
    """Execute all tool calls present in the last AIMessage.

    Delegates to LangGraph's ToolNode which runs each @tool function,
    handles parallel calls, and returns ToolMessage results.  Sync tools
    are automatically offloaded to a thread-pool executor.
    """
    result = await _tool_node.ainvoke(state)
    tool_messages: List[ToolMessage] = result["messages"]

    traces: List[str] = []
    for tm in tool_messages:
        content_preview = tm.content
        if isinstance(content_preview, str) and len(content_preview) > 240:
            content_preview = content_preview[:240] + "…"
        traces.append(f"[Tool → {tm.name}] {content_preview}")

    return {
        "messages": tool_messages,
        "reasoning_trace": traces,
    }


# ---------------------------------------------------------------------------
# Node 4 — synthesizer_node
# ---------------------------------------------------------------------------

async def synthesizer_node(state: GraphState) -> dict:
    """Produce the polished final answer and persist it to Zep memory.

    Swaps in the synthesizer system prompt so Claude writes as an analyst,
    not as a planner who might want to call more tools.
    """
    # Rebuild message list, replacing the planner system prompt with the
    # synthesizer one so the model knows its role has changed.
    cleaned: List[BaseMessage] = []
    injected_synthesizer = False
    for msg in state["messages"]:
        if (
            isinstance(msg, SystemMessage)
            and "research assistant" in msg.content.lower()
        ):
            cleaned.append(SystemMessage(content=_SYNTHESIZER_SYSTEM))
            injected_synthesizer = True
        else:
            cleaned.append(msg)

    if not injected_synthesizer:
        cleaned = [SystemMessage(content=_SYNTHESIZER_SYSTEM)] + cleaned

    final: AIMessage = await _synthesizer_llm.ainvoke(cleaned)

    # Persist the user question and final answer to Zep / in-memory store
    session_id = state["session_id"]
    manager = MemoryManager(session_id)

    user_query = ""
    for msg in state["messages"]:
        if hasattr(msg, "type") and msg.type == "human":
            user_query = msg.content if isinstance(msg.content, str) else ""
            break

    try:
        if user_query:
            await manager.add_memory("user", user_query)
        final_text = final.content if isinstance(final.content, str) else str(final.content)
        await manager.add_memory("assistant", final_text)
        trace = "[Synthesizer] Final answer produced and saved to memory."
    except Exception as exc:
        logger.error("Failed to save answer to memory: %s", exc)
        trace = f"[Synthesizer] Final answer produced (memory save failed: {exc})."

    return {
        "messages": [final],
        "reasoning_trace": [trace],
    }


# ---------------------------------------------------------------------------
# Conditional routing
# ---------------------------------------------------------------------------

def route_after_planner(state: GraphState) -> str:
    """Route to 'tool_executor' if there are pending tool calls, else 'synthesizer'.

    Also enforces MAX_TOOL_ITERATIONS by counting completed ToolMessages and
    forcing synthesis once the cap is reached — preventing infinite loops.
    """
    last_msg = state["messages"][-1]

    if not (isinstance(last_msg, AIMessage) and last_msg.tool_calls):
        return "synthesizer"

    completed_rounds = sum(1 for m in state["messages"] if isinstance(m, ToolMessage))
    if completed_rounds >= MAX_TOOL_ITERATIONS:
        logger.warning(
            "Max tool iterations (%d) reached — forcing synthesis.", MAX_TOOL_ITERATIONS
        )
        return "synthesizer"

    return "tool_executor"


# ---------------------------------------------------------------------------
# Graph assembly
# ---------------------------------------------------------------------------

def build_graph():
    """Compile and return the runnable LangGraph ReAct agent.

    Returns a ``CompiledGraph`` that accepts and returns a ``GraphState`` dict.

    Minimal invocation example::

        import asyncio
        from langchain_core.messages import HumanMessage
        from agent.graph import build_graph

        graph = build_graph()

        result = asyncio.run(graph.ainvoke({
            "messages": [HumanMessage(content="What are the latest papers on RAG?")],
            "session_id": "demo-session-001",
            "reasoning_trace": [],
        }))

        print(result["messages"][-1].content)
        for step in result["reasoning_trace"]:
            print(step)
    """
    graph = StateGraph(GraphState)

    graph.add_node("memory_retrieval", memory_retrieval_node)
    graph.add_node("planner",          planner_node)
    graph.add_node("tool_executor",    tool_executor_node)
    graph.add_node("synthesizer",      synthesizer_node)

    graph.add_edge(START,              "memory_retrieval")
    graph.add_edge("memory_retrieval", "planner")
    graph.add_conditional_edges(
        "planner",
        route_after_planner,
        {"tool_executor": "tool_executor", "synthesizer": "synthesizer"},
    )
    graph.add_edge("tool_executor",    "planner")
    graph.add_edge("synthesizer",      END)

    return graph.compile()
