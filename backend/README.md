# AI Companion Backend

A FastAPI + LangGraph-powered backend with intelligent agent routing, async fact extraction, and PostgreSQL persistence. Routes user messages to specialized agents (friend, coach, consultant, assistant) and automatically extracts facts for personalization.

## System Overview

```
API Request (FastAPI)
    ↓
Router Agent (LLM evaluates recent conversation turns)
    ↓
[Friend | Coach | Consultant | Assistant]
    ↓
Response + Async Fact Extraction
    ↓
PostgreSQL Storage
```

### Key Features

- **FastAPI REST API**: `/chat` endpoint with OpenAPI documentation
- **LangGraph Routing**: LLM-first agent selection with fallback heuristics
- **Fact Extraction**: Async background processing with confidence scoring
- **Database Persistence**: PostgreSQL with async SQLAlchemy and Alembic migrations
- **Context Awareness**: Configurable conversation history depth
- **High Test Coverage**: Unit and integration tests with mocked LLM calls

### Routing Strategy

- **LLM-first:** The router builds a prompt that includes the latest *N* turns
  (configurable) plus the incoming message and asks an LLM to choose the agent.
- **Context awareness:** The router works with conversation history supplied by
  `GraphConfig.routing_history_length` (default: three messages).
- **Robust fallback:** If the LLM call fails or returns invalid JSON, a keyword
  heuristic keeps the system responsive and honors the previous agent when
  possible.

## Available Agents

| Agent      | Ideal For                         | Personality/Style                          |
|------------|-----------------------------------|--------------------------------------------|
| Friend     | Casual chats, emotional support   | Warm, empathetic, humorous, supportive     |
| Coach      | Motivation, goals, productivity   | Action-oriented, empowering, strategic     |
| Consultant | Professional and technical advice | Analytical, evidence-based, structured     |
| Assistant  | Task execution and organisation   | Practical, concise, list- and plan-oriented |

Each agent builds an LLM prompt that includes recent conversation turns and has
hand-crafted fallbacks for offline testing.

## Installation & Environment

```bash
# Install backend dependencies
make install

# Copy environment template and configure
cp .env.example .env
# Edit .env and set:
# - OPENAI_API_KEY
# - DATABASE_URL (if not using Docker)
```

The codebase is compatible with Python 3.11+. Using a virtual environment is
recommended (e.g., `python -m venv venv && source venv/bin/activate`).

### Database Setup

```bash
# Start PostgreSQL (Docker)
docker compose up -d postgres

# Or use the full stack
make run-full

# Run migrations
make migrate

# Create new migration
make revision MESSAGE="Add new table"
```

## Usage

### API Server

```bash
# Start FastAPI backend (development)
make run

# Or with Docker
docker compose up backend

# API available at:
# - http://localhost:8000
# - http://localhost:8000/docs (OpenAPI/Swagger)
# - http://localhost:8000/health (health check)
```

### Console Demo

```bash
# Run the scripted demo that showcases routing across agents
make demo

# Start an interactive console chat session
make interactive
```

### API Endpoints

#### POST /chat
Send a message and get a response from the appropriate agent.

```bash
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{
    "message": "I feel stressed about my career",
    "user_id": "user123",
    "conversation_id": "conv456"
  }'
```

Response:
```json
{
  "response": "I understand that career stress can feel...",
  "conversation_id": "conv456",
  "selected_agent": "coach",
  "routing_confidence": 0.85
}
```

#### GET /users/{user_id}/facts
Retrieve extracted facts for a user.

```bash
curl http://localhost:8000/users/user123/facts?min_confidence=0.5
```

Response:
```json
{
  "user_id": "user123",
  "facts": [
    {
      "type": "preferences",
      "category": "career",
      "key": "career_concern",
      "value": "stressed about career",
      "confidence": 0.8,
      "last_updated": "2025-09-30T12:00:00Z",
      "extraction_count": 1
    }
  ],
  "count": 1
}
```

### Programmatic Usage

```python
from src.graph import AgentGraph, GraphConfig, MessageInput

config = GraphConfig(enable_memory=True, routing_history_length=5)
graph = AgentGraph(config)

message = MessageInput(content="Help me plan my week", user_id="user42")
result = graph.process(message)

print(result.selected_agent)
print(result.response)
```

## Configuration Highlights

`GraphConfig` exposes the primary knobs for the conversation manager:

- `available_agents`: enabled personas
- `default_agent`: fallback when routing is ambiguous
- `enable_memory`: persist conversation state between turns
- `max_conversation_length`: cap on stored messages per conversation
- `routing_history_length`: number of recent turns to include in router prompts

Adjust these either directly in code or via the environment-driven
`SystemConfig` helper (`src/config.py`).

## Development Workflow

Key targets from the root-level Makefile:

| Command            | Description                                  |
|--------------------|----------------------------------------------|
| `make install`     | Install backend dependencies                 |
| `make test`        | Run the full pytest suite with coverage      |
| `make coverage`    | Generate coverage report (HTML in `htmlcov/`)|
| `make demo`        | Run the canned multi-agent walkthrough       |
| `make interactive` | Launch REPL-style chat with the agents       |
| `make clean`       | Remove caches (`__pycache__`, `.pytest_cache`) |

All targets call commands within the `backend/` directory.

## Testing

```bash
# Run individual suites
pytest tests/unit/test_router_agent.py -v
pytest tests/integration -v

# Regenerate coverage locally
make coverage
```

Fixtures in `tests/conftest.py` stub every LLM invocation, so the suite runs
offline and deterministically.

## Fact Extraction System

The backend includes an async fact extraction agent that:

1. **Extracts facts** from conversations using LLM analysis
2. **Assigns confidence scores** (0.0-1.0) based on extraction quality
3. **Stores facts** in PostgreSQL with history tracking
4. **Manages confidence decay** over time
5. **Handles updates** when new observations conflict with existing facts

### Fact Types

- **Demographics**: Age, location, occupation, etc.
- **Preferences**: Likes, dislikes, interests
- **Personality**: Traits, behaviors, communication style
- **Context**: Goals, challenges, relationships

See [README_FACT_EXTRACTION.md](../README_FACT_EXTRACTION.md) for detailed documentation.

## Extending the System

### Adding a New Agent

1. Implement a new agent by inheriting from `AgentNode` (see
   `src/agents/friend.py` for a template).
2. Register it via `AgentFactory` or call `AgentGraph.add_agent()` at runtime.
3. Update `GraphConfig.available_agents` so the router can select it.
4. Add unit tests that exercise both happy paths and fallbacks.

### Adding a New API Endpoint

1. Add route to `src/api/main.py`
2. Define request/response models using Pydantic
3. Implement business logic (use async functions)
4. Add tests in `tests/integration/`

### Database Changes

```bash
# Create a new migration
make revision MESSAGE="Add user preferences table"

# Edit the generated file in alembic/versions/
# Then apply the migration
make migrate
```

## Metrics

`AgentGraph.get_metrics()` tracks total messages, per-agent usage, average
processing time, and a rolling routing confidence value supplied by the router.

## Troubleshooting

- **Missing API key:** Provide `OPENAI_API_KEY` in `.env` or the system
  environment.
- **Database connection:** Ensure PostgreSQL is running and `DATABASE_URL` is correct.
- **LLM failures:** The router and agents emit deterministic fallback responses
  and will continue operating, but logs may note the fallback path.
- **Unexpected routing:** Increase `routing_history_length` or provide richer
  conversation history; double-check the mocked router LLM when running tests.
- **Migration errors:** Check database schema, run `make alembic-head` to ensure all migrations are applied.

## Architecture Components

### Core Modules

- `src/agents/` - Agent implementations (Friend, Coach, Consultant, Assistant, FactExtractor)
- `src/graph/` - LangGraph orchestration and routing logic
- `src/api/` - FastAPI application and endpoints
- `src/db/` - Database models, connection, and repositories
- `src/services/` - Business logic (FactProcessor, etc.)
- `src/config.py` - Configuration management

### Database Schema

- `user_facts` - Extracted facts with confidence scores
- `fact_history` - Audit trail of confidence changes

## Roadmap Ideas

- ✅ Fact extraction with confidence scoring
- ✅ FastAPI REST API
- ✅ PostgreSQL persistence
- ✅ Frontend web interface
- [ ] WebSocket support for real-time updates
- [ ] Tool-using agents (calendar APIs, task boards)
- [ ] Retrieval-augmented memories for long-lived sessions
- [ ] Multi-modal extensions (documents, images)
- [ ] Live evaluation dashboards for routing decisions
- [ ] Fact editing and manual corrections
- [ ] Export/import conversation history

## License

MIT
