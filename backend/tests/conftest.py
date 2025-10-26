"""Test configuration and fixtures."""

import json
import os
import sys
import types
from collections.abc import Generator
from unittest.mock import Mock

import pytest

try:  # pragma: no cover - optional dependency
    from langchain_openai import ChatOpenAI  # type: ignore
except Exception:
    from src.agents.llm_stub import StubLLM

    stub_module = types.ModuleType("langchain_openai")

    class ChatOpenAI(StubLLM):
        """Fallback ChatOpenAI implementation for tests."""

        def __init__(self, *args, **kwargs):
            response = kwargs.pop("response", "{}")
            super().__init__(response=response)

    stub_module.ChatOpenAI = ChatOpenAI
    sys.modules["langchain_openai"] = stub_module

try:  # Provide minimal schema types if LangChain is unavailable
    from langchain.schema import AIMessage, HumanMessage, SystemMessage  # type: ignore
except Exception:
    from src.agents.message_utils import AIMessage, HumanMessage, SystemMessage

    schema_module = types.ModuleType("langchain.schema")
    schema_module.AIMessage = AIMessage
    schema_module.HumanMessage = HumanMessage
    schema_module.SystemMessage = SystemMessage

    langchain_pkg = sys.modules.setdefault("langchain", types.ModuleType("langchain"))
    langchain_pkg.schema = schema_module
    sys.modules["langchain.schema"] = schema_module


try:  # Provide lightweight Vector placeholder if pgvector is unavailable
    from pgvector.sqlalchemy import Vector  # type: ignore  # noqa: F401
except Exception:
    from sqlalchemy.types import Float, TypeDecorator

    vector_module = types.ModuleType("pgvector.sqlalchemy")

    class Vector(TypeDecorator):  # type: ignore
        """Minimal Vector stub used solely for model declarations."""

        impl = Float
        cache_ok = True

        def __init__(self, _dimension: int, **kwargs) -> None:
            super().__init__(**kwargs)
            self.dimension = _dimension

        def process_bind_param(self, value, dialect):  # pragma: no cover
            return value

        def process_result_value(self, value, dialect):  # pragma: no cover
            return value

        def cosine_distance(self, _embedding):  # pragma: no cover - mock invariant
            """Return a neutral distance to satisfy SQLAlchemy expressions."""
            return 0.0

    vector_module.Vector = Vector
    pgvector_pkg = sys.modules.setdefault("pgvector", types.ModuleType("pgvector"))
    pgvector_pkg.sqlalchemy = vector_module
    sys.modules["pgvector.sqlalchemy"] = vector_module


from src.agents.assistant import AssistantAgent
from src.agents.coach import CoachAgent
from src.agents.consultant import ConsultantAgent
from src.agents.friend import FriendAgent
from src.agents.router import RouterAgent
from src.db.database import DatabaseManager
from src.graph.workflow import AgentGraph, GraphConfig


@pytest.fixture(autouse=True)
def setup_environment() -> Generator[None, None, None]:
    """Set up test environment with mock API key and disabled LangSmith tracing."""
    # Set mock API key for all tests
    original_key = os.environ.get("OPENAI_API_KEY")
    os.environ["OPENAI_API_KEY"] = "sk-test-key-for-testing"
    original_skip = os.environ.get("SKIP_OPENAI_CONNECTIVITY_CHECK")
    os.environ["SKIP_OPENAI_CONNECTIVITY_CHECK"] = "true"
    original_agent_fallbacks = os.environ.get("ALLOW_AGENT_FALLBACKS")
    os.environ["ALLOW_AGENT_FALLBACKS"] = "true"
    original_router_fallback = os.environ.get("ALLOW_ROUTER_FALLBACK")
    os.environ["ALLOW_ROUTER_FALLBACK"] = "true"

    # Disable LangSmith tracing during tests
    original_langchain_tracing = os.environ.get("LANGCHAIN_TRACING_V2")
    os.environ["LANGCHAIN_TRACING_V2"] = "false"

    yield

    # Restore original key
    if original_key:
        os.environ["OPENAI_API_KEY"] = original_key
    elif "OPENAI_API_KEY" in os.environ:
        del os.environ["OPENAI_API_KEY"]

    if original_skip is not None:
        os.environ["SKIP_OPENAI_CONNECTIVITY_CHECK"] = original_skip
    elif "SKIP_OPENAI_CONNECTIVITY_CHECK" in os.environ:
        del os.environ["SKIP_OPENAI_CONNECTIVITY_CHECK"]

    if original_agent_fallbacks is not None:
        os.environ["ALLOW_AGENT_FALLBACKS"] = original_agent_fallbacks
    elif "ALLOW_AGENT_FALLBACKS" in os.environ:
        del os.environ["ALLOW_AGENT_FALLBACKS"]

    if original_router_fallback is not None:
        os.environ["ALLOW_ROUTER_FALLBACK"] = original_router_fallback
    elif "ALLOW_ROUTER_FALLBACK" in os.environ:
        del os.environ["ALLOW_ROUTER_FALLBACK"]

    # Restore LangSmith tracing setting
    if original_langchain_tracing is not None:
        os.environ["LANGCHAIN_TRACING_V2"] = original_langchain_tracing
    elif "LANGCHAIN_TRACING_V2" in os.environ:
        del os.environ["LANGCHAIN_TRACING_V2"]


@pytest.fixture
def mock_llm() -> Mock:
    """Create a mock LLM for testing."""
    mock_llm = Mock()
    mock_response = Mock()
    mock_response.content = "Mock response for testing"
    mock_llm.invoke.return_value = mock_response
    return mock_llm


@pytest.fixture
def mock_router_llm() -> Mock:
    """Create a mock LLM specifically for router testing."""
    mock_llm = Mock()

    def _invoke(messages):
        prompt = messages[-1].content
        user_line = ""
        for line in reversed(prompt.splitlines()):
            if line.startswith("User:"):
                user_line = line[len("User:") :].strip().lower()
                break

        agent = "friend"
        if any(
            keyword in user_line
            for keyword in [
                "schedule",
                "organize",
                "list",
                "email",
                "meeting",
                "todo",
                "summarize",
            ]
        ):
            agent = "assistant"
        elif any(
            keyword in user_line
            for keyword in [
                "motivat",
                "goal",
                "focus",
                "improve",
                "productiv",
                "progress",
            ]
        ):
            agent = "coach"
        elif any(
            keyword in user_line
            for keyword in [
                "architecture",
                "business",
                "strategy",
                "project",
                "code review",
                "analyze",
                "consult",
            ]
        ):
            agent = "consultant"

        payload = json.dumps(
            {
                "agent": agent,
                "confidence": 0.9,
                "reasoning": f"Mock routing for {agent}",
            }
        )

        mock_response = Mock()
        mock_response.content = payload
        return mock_response

    mock_llm.invoke.side_effect = _invoke
    return mock_llm


@pytest.fixture
def friend_agent(mock_llm: Mock) -> FriendAgent:
    """Create a FriendAgent instance with mock LLM."""
    return FriendAgent(llm=mock_llm)


@pytest.fixture
def coach_agent(mock_llm: Mock) -> CoachAgent:
    """Create a CoachAgent instance with mock LLM."""
    return CoachAgent(llm=mock_llm)


@pytest.fixture
def consultant_agent(mock_llm: Mock) -> ConsultantAgent:
    """Create a ConsultantAgent instance with mock LLM."""
    return ConsultantAgent(llm=mock_llm)


@pytest.fixture
def assistant_agent(mock_llm: Mock) -> AssistantAgent:
    """Create an AssistantAgent instance with mock LLM."""
    return AssistantAgent(llm=mock_llm)


@pytest.fixture
def router_agent(mock_router_llm: Mock) -> RouterAgent:
    """Create a RouterAgent instance with mock LLM."""
    return RouterAgent(llm=mock_router_llm)


@pytest.fixture
def graph_config() -> GraphConfig:
    """Create a test GraphConfig."""
    return GraphConfig(
        available_agents=["friend", "coach", "consultant", "assistant"],
        default_agent="assistant",
        enable_memory=True,  # Enable memory for state management tests
        max_conversation_length=10,
    )


@pytest.fixture
def agent_graph(graph_config: GraphConfig) -> AgentGraph:
    """Create an AgentGraph instance for testing."""
    return AgentGraph(config=graph_config)


@pytest.fixture
async def db_manager():
    """Create an in-memory SQLite database manager for testing."""
    from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine
    from sqlalchemy.orm import sessionmaker
    from contextlib import asynccontextmanager
    from unittest.mock import MagicMock
    from src.db.models import Base

    # Create in-memory SQLite database
    engine = create_async_engine(
        "sqlite+aiosqlite:///:memory:",
        echo=False,
    )

    # Create all tables
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)

    # Create session factory
    async_session_factory = sessionmaker(
        engine, class_=AsyncSession, expire_on_commit=False
    )

    # Create database manager
    mock_db = MagicMock(spec=DatabaseManager)

    @asynccontextmanager
    async def session_context():
        async with async_session_factory() as session:
            try:
                yield session
            except Exception:
                await session.rollback()
                raise
            finally:
                await session.close()

    mock_db.get_session = session_context

    yield mock_db

    # Cleanup
    await engine.dispose()


@pytest.fixture
def embedding_service_stub():
    """Create a stub embedding service for testing."""
    from unittest.mock import AsyncMock, MagicMock
    from pydantic import BaseModel

    class EmbeddingResult(BaseModel):
        embedding: list[float]

    service = MagicMock()
    service.generate_embedding = AsyncMock(
        return_value=EmbeddingResult(embedding=[0.1] * 1536)
    )

    return service
