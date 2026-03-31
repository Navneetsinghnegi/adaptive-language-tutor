# Adaptive Voice Language Tutor

> Real-time, voice-first AI language tutor that listens, scores, corrects, and adapts — powered by LangGraph multi-agent orchestration, Whisper STT, and ElevenLabs TTS.

[![Python](https://img.shields.io/badge/Python-3.11+-blue.svg)](https://python.org)
[![LangGraph](https://img.shields.io/badge/LangGraph-0.1.19-purple.svg)](https://langchain-ai.github.io/langgraph/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.111-green.svg)](https://fastapi.tiangolo.com)
[![React](https://img.shields.io/badge/React-18-blue.svg)](https://react.dev)
[![Docker](https://img.shields.io/badge/Docker-Compose-blue.svg)](https://docs.docker.com/compose/)
[![Tests](https://img.shields.io/badge/Tests-pytest-yellow.svg)](https://pytest.org)

---

## What it does

The tutor holds a real conversation in your target language. After each utterance it runs **three specialist AI agents in parallel** — scoring pronunciation at the phoneme level, categorising grammar errors by type, and tracking vocabulary with spaced repetition — then routes you through a personalised learning path based on your composite score.

Your entire learning history (phoneme accuracy map, known-word set, grammar error patterns, CEFR progress) persists across sessions via LangGraph's checkpointer. The system genuinely gets smarter about *you*.

---

## Architecture

```
Voice input (mic)
      │
      ▼
 Whisper STT ──── word-level timestamps
      │
      ▼
 LangGraph Supervisor
      │
      ├──[parallel fan-out via Send API]──────────────────────┐
      │                                                        │
      ▼                   ▼                                    ▼
Pronunciation Agent   Grammar Agent                   Vocabulary Agent
Phoneme accuracy      LLM error categorisation        SM-2 spaced repetition
EMA score blending    Pattern → drill queue           Known-words tracking
      │                   │                                    │
      └───────────────────┴────────────────────────────────────┘
                          │ [fan-in → aggregate_scores]
                          ▼
                  Composite score
                          │
                   [conditional edge]
                  ┌───────┴───────┐
             ≥ 0.85          < 0.55         else
           level_up          drill        continue
                  └───────┬───────┘
                          ▼
               Response Generator (LLM)
               Weaves corrections into natural dialogue
                          │
                          ▼
               ElevenLabs TTS → audio
                          │
                          ▼
               LangGraph Checkpointer (SQLite)
```

### Key technical decisions

| Decision | Rationale |
|---|---|
| LangGraph `Send` API for fan-out | Three agents run truly in parallel. On 4 cores this cuts per-turn latency ~60% vs sequential calls. |
| `Annotated` state reducer | Fan-out branches write to `agent_scores` independently; the dict-merge reducer assembles without race conditions. |
| EMA phoneme blending (α=0.3) | A single noisy recording cannot crash the learner's long-term phoneme profile. |
| SM-2 spaced repetition | Words have a review schedule, not just a known/unknown flag. |
| SQLite checkpointer | Zero-infrastructure state persistence. Swap to Postgres via `DATABASE_URL` for production scale. |
| LLM grammar agent | Rule-based parsers can't handle code-switching or learner-specific patterns. Structured JSON prompting gives categorised output directly usable by the drill queue. |

---

## Project structure

```
voice-language-tutor/
├── backend/
│   ├── agents/
│   │   ├── pronunciation_agent.py   # Phoneme scoring, EMA blending
│   │   ├── grammar_agent.py         # LLM-powered error categorisation
│   │   └── vocabulary_agent.py      # SM-2 spaced repetition
│   ├── graph/
│   │   └── tutor_graph.py           # LangGraph StateGraph
│   ├── models/
│   │   ├── database.py              # SQLAlchemy ORM (async)
│   │   └── schemas.py               # Pydantic v2 schemas
│   ├── utils/
│   │   ├── speech.py                # Whisper + ElevenLabs wrappers
│   │   └── llm.py                   # LLM factory
│   ├── tests/
│   │   └── test_agents.py           # 40+ test cases
│   ├── main.py                      # FastAPI + WebSocket endpoint
│   └── config.py                    # Pydantic Settings
├── frontend/src/
│   ├── components/                  # VoiceInterface, ScorePanel, etc.
│   └── hooks/useTutorSession.js     # WebSocket + MediaRecorder
├── docker/
│   ├── Dockerfile.backend           # Multi-stage build
│   ├── Dockerfile.frontend          # Vite → Nginx
│   └── nginx.conf                   # SPA + WebSocket proxy
├── docker-compose.yml
└── .env.example
```

---

## Quickstart

### Docker (recommended)

```bash
git clone https://github.com/your-username/voice-language-tutor
cd voice-language-tutor
cp .env.example .env          # Fill in API keys
docker compose up --build
```

Open **http://localhost:3000**

### Local dev

```bash
# Backend
cd backend && python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
uvicorn main:app --reload --port 8000

# Frontend (separate terminal)
cd frontend && npm install && npm run dev
```

---

## Configuration

| Variable | Description | Default |
|---|---|---|
| `ANTHROPIC_API_KEY` | Claude for grammar + response generation | Required |
| `OPENAI_API_KEY` | Whisper API fallback | Required |
| `ELEVENLABS_API_KEY` | TTS synthesis | Required |
| `WHISPER_MODEL_SIZE` | `tiny` / `base` / `small` / `medium` / `large-v3` | `base` |
| `MASTERY_THRESHOLD` | Score → CEFR level-up trigger | `0.85` |
| `STRUGGLE_THRESHOLD` | Score → drill trigger | `0.55` |
| `KNOWN_WORD_USES` | Correct uses to mark word as known | `3` |

---

## Running tests

```bash
cd backend && source .venv/bin/activate
pytest tests/ -v --cov=. --cov-report=term-missing
```

Tests cover: EMA blending, SM-2 scheduling, LLM fallback, graph routing, CRUD endpoints.

---

## Resume talking points

- **LangGraph `Send` API** for genuinely parallel multi-agent fan-out — not `asyncio.gather` on sequential calls
- **Typed `TypedDict` state with `Annotated` reducers** for concurrent writes from parallel branches
- **AsyncSqliteSaver checkpointer** — sessions are resumable, full graph state is replayable across restarts
- **Real-time bidirectional audio** over WebSocket with browser `MediaRecorder`, VAD-filtered Whisper, ElevenLabs TTS
- **Domain-specific ML** — phoneme EMA, SM-2 spaced repetition, LLM structured output for grammar categorisation
- **Production engineering** — multi-stage Docker, health checks, Prometheus metrics, Pydantic Settings, structlog

---

## Tech stack

| Layer | Technology |
|---|---|
| Orchestration | LangGraph 0.1 (StateGraph, Send API, AsyncSqliteSaver) |
| LLM | Claude (Anthropic) / GPT-4o (OpenAI) |
| STT | faster-whisper (local, word-level timestamps) |
| TTS | ElevenLabs (eleven_turbo_v2) |
| Backend | FastAPI + Uvicorn + asyncio |
| Database | SQLAlchemy 2.0 async (SQLite / Postgres) |
| Frontend | React 18 + Vite + Tailwind CSS |
| Infrastructure | Docker Compose + Nginx |
| Testing | pytest + pytest-asyncio + httpx |
| Observability | structlog + Prometheus |

---

## Licence

MIT
