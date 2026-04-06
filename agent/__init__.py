# agent/__init__.py
# Exposes the core agent components for the Multi-Agent Research Assistant.
# Import the compiled LangGraph app and supporting modules here so other
# parts of the codebase can do `from agent import graph, tools, memory, prompts`.

from agent.graph import build_graph

__all__ = ["build_graph"]
