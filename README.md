# 🔬 Multi-Agent Research Assistant

**An autonomous AI research agent with memory, tool use, and visible reasoning — built with LangGraph, FastAPI, and Streamlit**

---

## 🎯 What Problem It Solves

Traditional AI chatbots answer questions from training data alone — they can't browse the web, read the latest papers, or remember what you asked last week.

This project builds a **fully autonomous research agent** that closes those gaps:

- **Searches the open web** via DuckDuckGo to find current information, news, and documentation
- **Reads academic papers** from ArXiv to ground answers in peer-reviewed research
- **Executes code** in a sandboxed subprocess to verify calculations, run simulations, or prototype ideas on the fly
- **Evaluates math expressions** safely using `numexpr` without risking arbitrary code injection
- **Remembers context across sessions** via Zep Cloud — ask a follow-up question days later and the agent recalls what was discussed
- **Shows its reasoning live** — every agent step (memory lookup, tool call, result) streams to the UI in real time so you can follow along, not just wait for an answer

Rather than a single LLM call, the agent runs a **LangGraph state machine** that loops through planning, tool execution, and synthesis — deciding autonomously when it has gathered enough evidence to answer confidently.

---

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                        User (Browser)                           │
└───────────────────────────┬─────────────────────────────────────┘
                            │  HTTP (SSE streaming)
                            ▼
┌─────────────────────────────────────────────────────────────────┐
│                  Streamlit UI  (ui/app.py)                       │
│   ┌─────────────────────┐   ┌─────────────────────────────────┐ │
│   │  💬 Conversation     │   │  🧠 Reasoning Trace (terminal)  │ │
│   │  chat bubbles        │   │  live step-by-step stream       │ │
│   └─────────────────────┘   └─────────────────────────────────┘ │
└───────────────────────────┬─────────────────────────────────────┘
                            │  POST /query  (SSE)
                            ▼
┌─────────────────────────────────────────────────────────────────┐
│               FastAPI Backend  (api/main.py)                     │
│   POST /query · GET /history/{id} · DELETE /session/{id}        │
└───────────────────────────┬─────────────────────────────────────┘
                            │
                            ▼
┌─────────────────────────────────────────────────────────────────┐
│            LangGraph ReAct Agent  (agent/graph.py)               │
│                                                                  │
│   START                                                          │
│     └─► [Memory Retrieval] ──► [Planner: GPT-4o-mini]           │
│                                      │                           │
│                  ┌───────────────────┤                           │
│                  │  tool calls?      │  no → [Synthesizer]       │
│                  ▼                   │              │             │
│           [Tool Executor] ◄──────────┘              ▼            │
│                  │                                END            │
│                  └──────────► loop (max 5×)                      │
└──────────┬──────────────────────────────┬───────────────────────┘
           │  Tools                       │  Memory
           ▼                              ▼
┌──────────────────────┐    ┌─────────────────────────────────────┐
│  🌐 DuckDuckGo Search │    │           Zep Cloud                 │
│  📄 ArXiv API         │    │  · Semantic search over history     │
│  🧮 Calculator        │    │  · Recent message retrieval         │
│  🐍 Code Executor     │    │  · Persists across sessions         │
└──────────────────────┘    └─────────────────────────────────────┘
```

### Agent Flow

| Step | Node | What Happens |
|---|---|---|
| 1 | **Memory Retrieval** | Semantic search + recent messages fetched from Zep; injected as context |
| 2 | **Planner** | GPT-4o-mini decides which tools to call (or concludes it has enough info) |
| 3 | **Tool Executor** | Selected tools run in parallel; results appended to message history |
| 4 | **Loop** | Planner re-evaluates — repeats up to 5 times until confident |
| 5 | **Synthesizer** | GPT-4o-mini writes the final answer; saves Q&A to Zep memory |

---

## 🛠️ Tech Stack

| Layer | Technology | Purpose |
|---|---|---|
| **Orchestration** | [LangGraph](https://github.com/langchain-ai/langgraph) | Stateful ReAct agent graph with conditional edges and cycle detection |
| **LLM** | [OpenAI GPT-4o-mini](https://platform.openai.com) | Planning, reasoning, and synthesis — via `langchain-openai` |
| **API** | [FastAPI](https://fastapi.tiangolo.com) | Async HTTP backend with Server-Sent Events streaming |
| **UI** | [Streamlit](https://streamlit.io) | Real-time chat interface with live reasoning trace panel |
| **Web Search** | [DuckDuckGo Search](https://pypi.org/project/duckduckgo-search/) | Privacy-respecting web search — no API key required |
| **Academic Search** | [ArXiv API](https://pypi.org/project/arxiv/) | Peer-reviewed paper search with abstracts and PDF links |
| **Calculator** | [numexpr](https://numexpr.readthedocs.io) | Safe mathematical expression evaluation |
| **Code Execution** | Python `subprocess` | Sandboxed code runner with 10-second timeout |
| **Memory** | [Zep Cloud](https://www.getzep.com) | Persistent conversational memory with semantic search |
| **Streaming** | Server-Sent Events (SSE) | Real-time token and trace delivery to the browser |

---

## 🚀 How To Run

### Prerequisites

- Python 3.11+
- An [OpenAI API key](https://platform.openai.com/api-keys)
- *(Optional)* A [Zep Cloud API key](https://app.getzep.com) for persistent memory — the app falls back to in-memory storage without it

### 1. Clone the repository

```bash
git clone https://github.com/your-username/research-agent.git
cd research-agent
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Configure environment variables

```bash
cp .env.example .env
```

Open `.env` and fill in your keys:

```env
OPENAI_API_KEY=sk-proj-...      # required
ZEP_API_KEY=z_...               # optional — leave blank for local memory fallback
APP_ENV=development
```

### 4. Start the FastAPI backend

```bash
uvicorn api.main:app --reload --port 8000
```

The API will be available at `http://localhost:8000`.  
Interactive docs: `http://localhost:8000/docs`

### 5. Start the Streamlit frontend

Open a second terminal:

```bash
streamlit run ui/app.py
```

The UI will open automatically at `http://localhost:8501`.

### Verify everything is working

```
http://localhost:8000/health  →  {"status": "ok"}
http://localhost:8501         →  Streamlit app with green "API online" indicator
```

---

## 📸 Screenshots

> [Add screenshot here]

---

## 💡 Key Features

### 🧠 Persistent Memory Across Sessions
Every conversation is saved to Zep Cloud with semantic indexing. Ask a follow-up question in a new session and the agent retrieves relevant past context automatically — no need to repeat yourself.

### 🔧 Four Specialised Tools
The agent selects the right tool for each sub-task:
- **Web Search** — current events, documentation, general knowledge
- **ArXiv Search** — peer-reviewed papers, abstracts, PDF links
- **Calculator** — safe arithmetic and math functions via `numexpr`
- **Code Executor** — runs Python snippets in an isolated subprocess with a hard timeout

### 🔍 Visible Reasoning Trace
A live terminal panel streams every agent step as it happens — memory lookups, tool calls, and results — so you can follow the agent's thinking in real time rather than staring at a spinner.

### ⚡ Streaming SSE Responses
The FastAPI backend uses Server-Sent Events to push reasoning steps and the final answer to the UI incrementally. No polling, no waiting for the full response — each node's output appears the moment it completes.

### 🔄 Self-Directed Research Loop
The LangGraph ReAct loop lets the agent call multiple tools in sequence, evaluate intermediate results, and decide when it has gathered sufficient evidence — up to 5 tool-use rounds before forcing synthesis. This mirrors how a human researcher actually works.

### 🛡️ Safe by Design
- Code execution is isolated in a subprocess with a 10-second hard timeout
- Math expressions are evaluated with `numexpr` (no `eval`)
- The API validates all input with Pydantic models
- CORS is configured explicitly; `.env` is git-ignored by default

---

## 📁 Project Structure

```
research-agent/
├── agent/
│   ├── graph.py       # LangGraph ReAct agent (nodes, edges, routing)
│   ├── tools.py       # Web search, ArXiv, calculator, code executor
│   ├── memory.py      # Zep Cloud memory manager with local fallback
│   └── prompts.py     # System prompt templates
├── api/
│   └── main.py        # FastAPI app — SSE streaming, history, session mgmt
├── ui/
│   └── app.py         # Streamlit UI — chat bubbles + live reasoning trace
├── .env.example       # Environment variable template
├── requirements.txt
├── Dockerfile
└── docker-compose.yml
```

---

## 🐳 Docker

Run the full stack with a single command:

```bash
cp .env.example .env   # fill in your API keys first
docker compose up --build
```

Services:
- `api` → `http://localhost:8000`
- `ui` → `http://localhost:8501`
- `chromadb` → `http://localhost:8200` (vector store)

---

*Built with LangGraph · FastAPI · Streamlit · OpenAI · Zep*
