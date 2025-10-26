"""Tests for the ContextRetrieverAgent."""

from datetime import UTC, datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from src.agents.base import AgentResponse
from src.agents.context_retriever import ContextRetrieverAgent
from src.db.models import UserFact


@pytest.mark.asyncio
async def test_retrieve_facts_prefers_semantic_results():
    """Ensure semantic search results are preferred when available."""
    fact = UserFact(
        user_id="user-1",
        fact_type="preferences",
        fact_key="favorite_color",
        fact_value="blue",
        confidence_score=0.85,
    )

    fact_processor = SimpleNamespace()
    fact_processor.semantic_search_facts = AsyncMock(return_value=[(fact, 0.87)])
    fact_processor.get_user_facts = AsyncMock()

    retriever = ContextRetrieverAgent(fact_processor=fact_processor, max_facts=5)

    results = await retriever._retrieve_facts("user-1", "What's my favorite color?")

    fact_processor.semantic_search_facts.assert_awaited_once()
    fact_processor.get_user_facts.assert_not_called()
    assert len(results) == 1
    assert results[0]["key"] == "favorite_color"
    assert results[0]["relevance"] == pytest.approx(0.87)
    assert results[0]["source"] == "fact_extraction"


@pytest.mark.asyncio
async def test_retrieve_facts_keyword_fallback_ranks_results():
    """Verify keyword fallback ranks facts using relevance and confidence."""
    timely_fact = UserFact(
        user_id="user-42",
        fact_type="professional",
        fact_key="profession",
        fact_value="software engineer",
        fact_category="work",
        confidence_score=0.6,
        last_updated=datetime.now(UTC),
    )
    confident_fact = UserFact(
        user_id="user-42",
        fact_type="preferences",
        fact_key="favorite_food",
        fact_value="sushi",
        fact_category="food",
        confidence_score=0.95,
        last_updated=datetime.now(UTC),
    )

    fact_processor = SimpleNamespace()
    fact_processor.semantic_search_facts = AsyncMock(return_value=[])
    fact_processor.get_user_facts = AsyncMock(
        return_value=[timely_fact, confident_fact]
    )

    retriever = ContextRetrieverAgent(fact_processor=fact_processor, max_facts=5)

    message = "I work as a software engineer and love coding."
    results = await retriever._retrieve_facts("user-42", message)

    fact_processor.semantic_search_facts.assert_awaited_once()
    fact_processor.get_user_facts.assert_awaited_once()
    assert [item["key"] for item in results] == ["profession", "favorite_food"]
    for item in results:
        assert item["source"] == "fact_extraction"
        assert item["confidence"] >= 0.6
        assert 0.0 <= item["relevance"] <= 1.0


@pytest.mark.asyncio
async def test_retrieve_short_term_messages_enriches_source():
    """Ensure short-term memory retrieval normalizes message payloads."""
    short_term_memory = SimpleNamespace()
    short_term_memory.get_recent_messages = AsyncMock(
        return_value=[
            {
                "role": "assistant",
                "content": "Remember to breathe.",
                "timestamp": datetime.now(UTC).isoformat(),
            }
        ]
    )

    retriever = ContextRetrieverAgent(short_term_memory=short_term_memory)

    messages = await retriever._retrieve_short_term("conversation-123")

    short_term_memory.get_recent_messages.assert_awaited_once_with("conversation-123")
    assert len(messages) == 1
    assert messages[0]["role"] == "assistant"
    assert messages[0]["source"] == "short_term_memory"


class _DummyLongTermMessage:
    """Simple container mimicking ConversationMessage."""

    def __init__(self) -> None:
        self.role = "user"
        self.content = "Past discussion about habits."
        self.timestamp = datetime.now(UTC)
        self.conversation_id = "conv-old"
        self.agent_name = "friend"


@pytest.mark.asyncio
async def test_retrieve_long_term_messages_with_scores():
    """Ensure long-term memory results are transformed with similarity scores."""
    message = _DummyLongTermMessage()

    long_term_memory = SimpleNamespace()
    long_term_memory.semantic_search = AsyncMock(
        return_value=[(message, 0.82)]
    )

    retriever = ContextRetrieverAgent(long_term_memory=long_term_memory)

    messages, scores = await retriever._retrieve_long_term(
        user_id="user-7",
        query="Tell me about my past habits",
        conversation_id="conv-current",
    )

    long_term_memory.semantic_search.assert_awaited_once()
    assert scores == [pytest.approx(0.82)]
    assert len(messages) == 1
    payload = messages[0]
    assert payload["role"] == "user"
    assert payload["source"] == "long_term_memory"
    assert payload["similarity"] == pytest.approx(0.82)
    assert payload["conversation_id"] == "conv-old"


@pytest.mark.asyncio
async def test_aprocess_combines_sources_and_summarizes(monkeypatch: pytest.MonkeyPatch):
    """Confirm aprocess aggregates results and produces meaningful metadata."""
    retriever = ContextRetrieverAgent()

    facts = [{"key": "profession", "value": "engineer", "relevance": 0.5}]
    short_term = [{"role": "assistant", "content": "Previously noted."}]
    long_term = ([{"role": "user", "content": "Earlier conversation"}], [0.77])

    monkeypatch.setattr(retriever, "_retrieve_facts", AsyncMock(return_value=facts))
    monkeypatch.setattr(
        retriever, "_retrieve_short_term", AsyncMock(return_value=short_term)
    )
    monkeypatch.setattr(
        retriever, "_retrieve_long_term", AsyncMock(return_value=long_term)
    )

    response = await retriever.aprocess(
        "Do you remember my job?",
        {"user_id": "user-9", "conversation_id": "conv-9"},
    )

    assert isinstance(response, AgentResponse)
    assert response.agent_name == "context_retriever"
    assert "retrieved_context" in response.metadata
    context_payload = response.metadata["retrieved_context"]
    assert context_payload["fact_count"] == 1
    assert context_payload["short_term_count"] == 1
    assert context_payload["long_term_count"] == 1
    assert response.metadata["total_items"] == 3
    assert "facts" in context_payload
    assert response.content.startswith("Retrieved 1 facts +")


def test_process_runs_async_wrapper(monkeypatch: pytest.MonkeyPatch):
    """Ensure the synchronous process helper delegates to aprocess."""
    retriever = ContextRetrieverAgent()

    mock_response = AgentResponse(
        content="ok",
        agent_name="context_retriever",
        metadata={},
        timestamp=datetime.now(UTC),
    )
    async_mock = AsyncMock(return_value=mock_response)
    monkeypatch.setattr(retriever, "aprocess", async_mock)

    result = retriever.process("Hello", {"user_id": "user-sync"})

    async_mock.assert_awaited_once()
    assert result is mock_response


@pytest.mark.asyncio
async def test_retrieve_facts_respects_max_facts_limit():
    """Verify that only max_facts are returned even when more are available."""
    # Create 20 facts
    facts = []
    for i in range(20):
        facts.append(
            UserFact(
                user_id="user-test",
                fact_type="test",
                fact_key=f"fact_{i}",
                fact_value=f"value_{i}",
                fact_category="test",
                confidence_score=0.5 + (i * 0.01),  # Varying confidence
                last_updated=datetime.now(UTC),
            )
        )

    fact_processor = SimpleNamespace()
    fact_processor.semantic_search_facts = AsyncMock(return_value=[])
    fact_processor.get_user_facts = AsyncMock(return_value=facts)

    # Set max_facts to 10
    retriever = ContextRetrieverAgent(fact_processor=fact_processor, max_facts=10)

    message = "test message with fact keywords"
    results = await retriever._retrieve_facts("user-test", message)

    fact_processor.semantic_search_facts.assert_awaited_once()
    fact_processor.get_user_facts.assert_awaited_once()

    # Verify only 10 facts are returned
    assert len(results) <= 10, f"Expected at most 10 facts, got {len(results)}"

    # Verify they are facts
    for item in results:
        assert item["source"] == "fact_extraction"
        assert "key" in item
        assert "value" in item
