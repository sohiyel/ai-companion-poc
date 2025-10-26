# AI Companion

Conversational AI system with intelligent agent routing, fact extraction, and a modern web interface. User messages are routed to specialized agents (friend, coach, consultant, assistant) and facts are automatically extracted and stored for personalization.

## Project Structure

- `backend/` – FastAPI backend with LangGraph multi-agent system, fact extraction, and PostgreSQL database
- `frontend/` – React + TypeScript + Vite web interface for testing the AI companion
- `venv/` *(optional)* – local virtual environment (recommended)

## Features

- **Multi-Agent System**: LLM-driven router selects the best agent based on conversation context
- **Fact Extraction & Updating**: Async background processing extracts and stores user facts with confidence scores, automatically detecting and updating outdated or conflicting information
- **LangSmith Integration**: Real-time monitoring and tracing of LangGraph workflows ([setup guide](docs/LANGSMITH_INTEGRATION.md))
- **Modern UI**: Split-panel interface showing chat and extracted facts in real-time
- **Database Persistence**: PostgreSQL with async SQLAlchemy and Alembic migrations
- **REST API**: FastAPI backend with OpenAPI documentation
- **High Test Coverage**: Comprehensive unit and integration tests

## Quick Start

### Full Stack (Docker)

```bash
# Start all services (backend + frontend + database)
make run-full

# Or manually with Docker Compose
docker compose up -d
```

- Frontend: http://localhost:3000
- Backend API: http://localhost:8000
- API Docs: http://localhost:8000/docs

### Development Mode

```bash
# Install all dependencies
make setup

# Terminal 1: Start backend
make run

# Terminal 2: Start frontend
make run-frontend
```

### Backend Only

```bash
# Install backend dependencies
make install

# Run console demo
make demo

# Interactive chat mode
make interactive

# Run tests
make test
```

## Configuration

Copy `.env.example` to `backend/.env` and configure:

```env
# Required
OPENAI_API_KEY=your_key_here

# Database
DATABASE_URL=postgresql+asyncpg://aicompanion:aicompanion_secret@localhost:5432/ai_companion_db

# Features
FACT_EXTRACTION_ENABLED=true

# LangSmith Monitoring (optional - see docs/LANGSMITH_INTEGRATION.md)
LANGCHAIN_TRACING_V2=true
LANGCHAIN_API_KEY=your_langsmith_api_key
LANGCHAIN_PROJECT=ai-companion
```

## Architecture

```
┌─────────────┐      ┌──────────────┐      ┌─────────────┐
│   Frontend  │─────▶│  FastAPI API │─────▶│  PostgreSQL │
│  (React)    │◀─────│  (Backend)   │◀─────│  (Database) │
└─────────────┘      └──────────────┘      └─────────────┘
                            │
                     ┌──────┴──────┐
                     │             │
              ┌──────▼────┐  ┌─────▼──────┐
              │  LangGraph │  │    Fact    │
              │   Router   │  │ Extractor  │
              └──────┬─────┘  └────────────┘
                     │
      ┌──────────────┼──────────────┐
      │              │              │
┌─────▼─────┐  ┌────▼───┐  ┌───────▼───┐
│  Friend   │  │ Coach  │  │Consultant │
└───────────┘  └────────┘  └───────────┘
```

## Available Make Commands

| Command            | Description                                    |
|--------------------|------------------------------------------------|
| `make setup`       | Install all dependencies (backend + frontend)  |
| `make run-full`    | Start full stack with Docker                   |
| `make run`         | Start backend development server               |
| `make run-frontend`| Start frontend development server              |
| `make test`        | Run backend tests                              |
| `make coverage`    | Generate HTML coverage report                  |
| `make lint`        | Run code quality checks                        |
| `make format`      | Format code with Black and Ruff                |
| `make migrate`     | Apply database migrations                      |
| `make clean`       | Remove caches and build artifacts              |

## Documentation

- [Backend README](backend/README.md) – Agent system, API, and architecture details
- [Fact Extraction](README_FACT_EXTRACTION.md) – Fact extraction feature documentation
- [Frontend README](frontend/README.md) – Frontend development and components

## Recent Updates

- ✅ **Fact Updater Agent**: Intelligent parallel fact validation and updating system
  - Detects contradictions, updates, and conflicts between facts
  - Supports deprecation, merging, and conflict flagging
  - Maintains full audit trail in FactHistory
- ✅ Fixed panel header overlap issue when chat becomes long (flex-shrink-0)
- ✅ Async fact extraction with confidence scoring
- ✅ FastAPI backend with OpenAPI documentation
- ✅ React frontend with split-panel interface
- ✅ PostgreSQL integration with Alembic migrations
- ✅ Docker Compose setup for full stack deployment

## License

This project is distributed under the MIT License.
