# agent/tools.py
# LangChain @tool implementations for the Multi-Agent Research Assistant.
# Tools are registered in get_tools() and bound to the agent graph in graph.py.

from __future__ import annotations

import subprocess
import sys
import textwrap
from typing import List

import arxiv
import numexpr
from duckduckgo_search import DDGS
from langchain_core.tools import tool


# ---------------------------------------------------------------------------
# 1. Web Search — DuckDuckGo
# ---------------------------------------------------------------------------

@tool
def web_search(query: str) -> str:
    """Search the web using DuckDuckGo and return the top 5 results.

    Each result includes the title, a short snippet, and the source URL.
    Use this tool to find recent news, general information, or any topic
    that benefits from a broad web search.

    Args:
        query: The search query string.

    Returns:
        A formatted string with up to 5 results (title, snippet, url).
    """
    try:
        with DDGS() as ddgs:
            raw = list(ddgs.text(query, max_results=5))

        if not raw:
            return f"No results found for query: {query!r}"

        lines: List[str] = []
        for i, r in enumerate(raw, 1):
            title = r.get("title", "No title").strip()
            snippet = r.get("body", "No snippet").strip()
            url = r.get("href", "No URL").strip()
            lines.append(
                f"[{i}] {title}\n"
                f"    {snippet}\n"
                f"    URL: {url}"
            )
        return "\n\n".join(lines)

    except Exception as exc:
        return f"Web search failed: {exc}"


# ---------------------------------------------------------------------------
# 2. Academic Search — ArXiv
# ---------------------------------------------------------------------------

@tool
def arxiv_search(query: str) -> str:
    """Search ArXiv for academic papers matching the query and return the top 3.

    Each result includes the paper title, authors, abstract summary, and a
    direct link to the PDF. Use this tool when the research question involves
    scientific literature, recent academic findings, or technical papers.

    Args:
        query: Keywords or a natural-language description of the paper topic.

    Returns:
        A formatted string with up to 3 papers (title, authors, summary, pdf_url).
    """
    try:
        client = arxiv.Client()
        search = arxiv.Search(
            query=query,
            max_results=3,
            sort_by=arxiv.SortCriterion.Relevance,
        )
        results = list(client.results(search))

        if not results:
            return f"No ArXiv papers found for query: {query!r}"

        lines: List[str] = []
        for i, paper in enumerate(results, 1):
            authors = ", ".join(a.name for a in paper.authors[:5])
            if len(paper.authors) > 5:
                authors += " et al."
            summary = paper.summary.replace("\n", " ").strip()
            short_summary = textwrap.shorten(summary, width=300, placeholder="…")
            lines.append(
                f"[{i}] {paper.title}\n"
                f"    Authors : {authors}\n"
                f"    Summary : {short_summary}\n"
                f"    PDF     : {paper.pdf_url}"
            )
        return "\n\n".join(lines)

    except Exception as exc:
        return f"ArXiv search failed: {exc}"


# ---------------------------------------------------------------------------
# 3. Calculator — numexpr
# ---------------------------------------------------------------------------

@tool
def calculator(expression: str) -> str:
    """Evaluate a mathematical expression safely using numexpr.

    Supports arithmetic operators (+, -, *, /, **, %), comparison operators,
    and common math functions (sin, cos, log, exp, sqrt, abs, etc.).
    Does NOT support arbitrary Python code — only numeric expressions.

    Args:
        expression: A math expression string, e.g. "2 ** 10 + sqrt(144)".

    Returns:
        The numeric result as a string, or an error message.
    """
    # Strip surrounding whitespace and quotes that an LLM might add
    expression = expression.strip().strip("\"'")
    try:
        result = numexpr.evaluate(expression, local_dict={}, global_dict={})
        # evaluate() can return a 0-d numpy array — cast to Python scalar
        scalar = result.item() if hasattr(result, "item") else result
        return str(scalar)
    except Exception as exc:
        return f"Calculator error: {exc}  (expression: {expression!r})"


# ---------------------------------------------------------------------------
# 4. Code Executor — sandboxed subprocess
# ---------------------------------------------------------------------------

@tool
def code_executor(code: str) -> str:
    """Execute a Python code snippet in a sandboxed subprocess with a 10-second timeout.

    Runs the code in a fresh Python interpreter so that imports, state, and
    side-effects are isolated from the agent process. Only stdout and stderr
    are captured; file system and network access follow OS-level permissions.

    Args:
        code: A valid Python code string to execute.

    Returns:
        A string containing stdout and/or stderr from the execution, or a
        timeout / error message if the process does not finish in time.
    """
    try:
        proc = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            timeout=10,
        )
        output_parts: List[str] = []
        if proc.stdout:
            output_parts.append(f"stdout:\n{proc.stdout.rstrip()}")
        if proc.stderr:
            output_parts.append(f"stderr:\n{proc.stderr.rstrip()}")
        if not output_parts:
            return "(no output)"
        return "\n".join(output_parts)

    except subprocess.TimeoutExpired:
        return "Code execution timed out after 10 seconds."
    except Exception as exc:
        return f"Code execution failed: {exc}"


# ---------------------------------------------------------------------------
# Tool registry
# ---------------------------------------------------------------------------

def get_tools() -> list:
    """Return all registered tools for LangGraph / LangChain binding."""
    return [web_search, arxiv_search, calculator, code_executor]
