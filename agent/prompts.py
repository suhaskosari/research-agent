# agent/prompts.py
# System and human prompt templates for every agent node.
# Using LangChain's ChatPromptTemplate keeps prompts version-controlled and
# separates them cleanly from the orchestration logic in graph.py.

# from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

# ---------------------------------------------------------------------------
# Planner — decomposes the research question into an ordered list of sub-tasks
# ---------------------------------------------------------------------------

PLANNER_SYSTEM = """\
You are a research planning expert. Given a research question, break it down into
3-5 specific, searchable sub-tasks that together will answer the question completely.
Output ONLY a numbered list — no extra commentary.
"""

PLANNER_PROMPT = None  # TODO: uncomment below
# PLANNER_PROMPT = ChatPromptTemplate.from_messages([
#     ("system", PLANNER_SYSTEM),
#     ("human", "Research question: {research_question}"),
# ])


# ---------------------------------------------------------------------------
# Analyst — synthesises search results into a coherent answer
# ---------------------------------------------------------------------------

ANALYST_SYSTEM = """\
You are a senior research analyst. Using only the provided search results,
write a thorough, well-structured answer to the original research question.
Cite sources inline using [1], [2], … notation.
"""

ANALYST_PROMPT = None  # TODO: uncomment below
# ANALYST_PROMPT = ChatPromptTemplate.from_messages([
#     ("system", ANALYST_SYSTEM),
#     ("human", (
#         "Research question: {research_question}\n\n"
#         "Search results:\n{search_results}"
#     )),
# ])


# ---------------------------------------------------------------------------
# Critic — evaluates the draft and decides whether another loop is needed
# ---------------------------------------------------------------------------

CRITIC_SYSTEM = """\
You are a rigorous research critic. Evaluate the draft answer below against the
original question. If it is complete and well-supported, respond with:
  VERDICT: APPROVED
Otherwise respond with:
  VERDICT: NEEDS_REVISION
  REASON: <one-sentence explanation>
  MISSING: <comma-separated list of missing topics>
"""

CRITIC_PROMPT = None  # TODO: uncomment below
# CRITIC_PROMPT = ChatPromptTemplate.from_messages([
#     ("system", CRITIC_SYSTEM),
#     ("human", (
#         "Original question: {research_question}\n\n"
#         "Draft answer:\n{draft_answer}"
#     )),
# ])
