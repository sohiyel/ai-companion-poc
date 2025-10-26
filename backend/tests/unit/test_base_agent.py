"""Unit tests for AgentNode base class helper methods."""

from typing import Any

import pytest

from src.agents.base import AgentNode, AgentResponse


class ConcreteAgentForTesting(AgentNode):
    """Concrete implementation of AgentNode for testing."""

    def __init__(self):
        super().__init__()
        self._name = "test_agent"
        self._description = "Test agent"

    def process(self, message: str, context: dict[str, Any] | None = None) -> AgentResponse:
        """Synchronous process method."""
        return AgentResponse(
            content=f"Processed: {message}",
            agent_name=self.name,
        )

    async def aprocess(
        self, message: str, context: dict[str, Any] | None = None
    ) -> AgentResponse:
        """Async process method."""
        return AgentResponse(
            content=f"Async processed: {message}",
            agent_name=self.name,
        )


class TestAgentNodeBase:
    """Test suite for AgentNode base class."""

    @pytest.fixture
    def agent(self):
        """Create a test agent."""
        return ConcreteAgentForTesting()

    def test_agent_properties(self, agent):
        """Test agent basic properties."""
        assert agent.name == "test_agent"
        assert agent.description == "Test agent"
        assert isinstance(agent.allow_llm_fallback, bool)

    def test_format_retrieved_context_empty(self, agent):
        """Test formatting empty context."""
        assert agent._format_retrieved_context(None) == ""
        assert agent._format_retrieved_context({}) == ""
        assert agent._format_retrieved_context("not a dict") == ""  # type: ignore

    def test_format_retrieved_context_with_facts(self, agent):
        """Test formatting context with facts."""
        context = {
            "facts": [
                {
                    "category": "Personal",
                    "key": "name",
                    "value": "John Doe",
                    "confidence": 0.95,
                },
                {
                    "category": "Personal",
                    "key": "age",
                    "value": "30",
                    "confidence": 0.85,
                },
                {"key": "hobby", "value": "reading", "confidence": 0.75},
            ]
        }

        result = agent._format_retrieved_context(context)

        assert "User Facts:" in result
        assert "John Doe" in result
        assert "30" in result
        assert "reading" in result

    def test_format_retrieved_context_sorts_by_confidence(self, agent):
        """Test that facts are sorted by confidence."""
        context = {
            "facts": [
                {"key": "low", "value": "value1", "confidence": 0.3},
                {"key": "high", "value": "value2", "confidence": 0.9},
                {"key": "medium", "value": "value3", "confidence": 0.6},
            ]
        }

        result = agent._format_retrieved_context(context)

        # Find positions of values in the result
        pos_high = result.find("value2")
        pos_medium = result.find("value3")
        pos_low = result.find("value1")

        # High confidence should come first
        assert pos_high < pos_medium < pos_low

    def test_format_retrieved_context_limits_to_5_facts(self, agent):
        """Test that only top 5 facts are included."""
        context = {
            "facts": [
                {"key": f"fact{i}", "value": f"value{i}", "confidence": 1.0 - i * 0.1}
                for i in range(10)
            ]
        }

        result = agent._format_retrieved_context(context)

        # Count how many facts are in the result
        fact_count = result.count("value")
        assert fact_count == 5

    def test_format_retrieved_context_with_category_and_key(self, agent):
        """Test formatting with both category and key."""
        context = {
            "facts": [
                {
                    "category": "Work",
                    "key": "title",
                    "value": "Engineer",
                    "confidence": 0.9,
                },
                {"category": "Work", "key": "Work", "value": "Company", "confidence": 0.8},
            ]
        }

        result = agent._format_retrieved_context(context)

        # First should show "Work - title" (different category and key)
        assert "Work - title" in result
        # Second should show just "Work" (same category and key)
        assert result.count("Work - Work") == 0

    def test_format_retrieved_context_with_short_term_messages(self, agent):
        """Test formatting with short-term messages."""
        context = {
            "short_term_messages": [
                {"role": "user", "content": "Hello"},
                {"role": "assistant", "content": "Hi there"},
            ]
        }

        result = agent._format_retrieved_context(context)

        assert "Recent Short-Term Notes:" in result
        assert "User: Hello" in result
        assert "Assistant: Hi there" in result

    def test_format_retrieved_context_with_long_term_messages(self, agent):
        """Test formatting with long-term messages."""
        context = {
            "long_term_messages": [
                {"role": "user", "content": "I like pizza"},
                {"role": "assistant", "content": "That's great"},
            ]
        }

        result = agent._format_retrieved_context(context)

        assert "Similar Past Moments:" in result
        assert "User: I like pizza" in result
        assert "Assistant: That's great" in result

    def test_format_retrieved_context_limits_messages(self, agent):
        """Test that messages are limited to 2 per category."""
        context = {
            "short_term_messages": [
                {"role": "user", "content": f"Message {i}"} for i in range(5)
            ]
        }

        result = agent._format_retrieved_context(context)

        # Should only include first 2 messages
        assert "Message 0" in result
        assert "Message 1" in result
        assert "Message 2" not in result

    def test_format_retrieved_context_skips_invalid_messages(self, agent):
        """Test that invalid messages are skipped."""
        context = {
            "short_term_messages": [
                {"role": "user", "content": "Valid message"},
                "not a dict",  # Invalid
                {"role": "user", "content": ""},  # Empty content
                {"role": "user"},  # Missing content
            ]
        }

        result = agent._format_retrieved_context(context)

        assert "Valid message" in result
        # Only one valid message
        assert result.count("User:") == 1

    def test_format_retrieved_context_combined(self, agent):
        """Test formatting with all types of context."""
        context = {
            "facts": [{"key": "name", "value": "Alice", "confidence": 0.9}],
            "short_term_messages": [{"role": "user", "content": "Recent message"}],
            "long_term_messages": [{"role": "user", "content": "Old message"}],
        }

        result = agent._format_retrieved_context(context)

        assert "User Facts:" in result
        assert "Alice" in result
        assert "Recent Short-Term Notes:" in result
        assert "Recent message" in result
        assert "Similar Past Moments:" in result
        assert "Old message" in result

    def test_get_fact_value_no_context(self, agent):
        """Test getting fact value with no context."""
        assert agent._get_fact_value(None, "name") is None
        assert agent._get_fact_value({}, "name") is None
        assert agent._get_fact_value("not a dict", "name") is None  # type: ignore

    def test_get_fact_value_by_key(self, agent):
        """Test getting fact value by key."""
        context = {
            "facts": [
                {"key": "name", "value": "John", "confidence": 0.9},
                {"key": "age", "value": "30", "confidence": 0.8},
            ]
        }

        assert agent._get_fact_value(context, "name") == "John"
        assert agent._get_fact_value(context, "age") == "30"
        assert agent._get_fact_value(context, "nonexistent") is None

    def test_get_fact_value_case_insensitive(self, agent):
        """Test that key matching is case-insensitive."""
        context = {
            "facts": [{"key": "Name", "value": "John", "confidence": 0.9}]
        }

        assert agent._get_fact_value(context, "name") == "John"
        assert agent._get_fact_value(context, "NAME") == "John"
        assert agent._get_fact_value(context, "NaMe") == "John"

    def test_get_fact_value_by_category(self, agent):
        """Test getting fact value with category filter."""
        context = {
            "facts": [
                {
                    "category": "personal",
                    "key": "name",
                    "value": "John",
                    "confidence": 0.9,
                },
                {
                    "category": "work",
                    "key": "name",
                    "value": "JohnDoe",
                    "confidence": 0.8,
                },
            ]
        }

        assert agent._get_fact_value(context, "name", category="personal") == "John"
        assert agent._get_fact_value(context, "name", category="work") == "JohnDoe"
        assert (
            agent._get_fact_value(context, "name", category="nonexistent") is None
        )

    def test_get_fact_value_highest_confidence(self, agent):
        """Test that highest confidence fact is returned."""
        context = {
            "facts": [
                {"key": "name", "value": "Low", "confidence": 0.5},
                {"key": "name", "value": "High", "confidence": 0.95},
                {"key": "name", "value": "Medium", "confidence": 0.7},
            ]
        }

        assert agent._get_fact_value(context, "name") == "High"

    def test_get_fact_value_matches_type(self, agent):
        """Test that fact type can be used for matching."""
        context = {
            "facts": [
                {"type": "preference", "value": "Coffee", "confidence": 0.9}
            ]
        }

        assert agent._get_fact_value(context, "preference") == "Coffee"

    def test_get_fact_value_matches_category_as_key(self, agent):
        """Test that category can match key when no explicit key."""
        context = {
            "facts": [
                {"category": "hobby", "value": "Reading", "confidence": 0.9}
            ]
        }

        assert agent._get_fact_value(context, "hobby") == "Reading"

    def test_get_fact_value_skips_invalid_facts(self, agent):
        """Test that invalid facts are skipped."""
        context = {
            "facts": [
                "not a dict",  # Invalid
                {"key": "name"},  # Missing value
                {"key": "name", "value": ""},  # Empty value
                {"key": "name", "value": "Valid", "confidence": 0.9},
            ]
        }

        assert agent._get_fact_value(context, "name") == "Valid"

    def test_get_fact_value_no_matching_facts(self, agent):
        """Test when no facts match."""
        context = {
            "facts": [
                {"key": "other", "value": "value", "confidence": 0.9}
            ]
        }

        assert agent._get_fact_value(context, "name") is None

    def test_get_fact_value_empty_facts_list(self, agent):
        """Test with empty facts list."""
        context = {"facts": []}

        assert agent._get_fact_value(context, "name") is None

    def test_get_fact_value_facts_not_list(self, agent):
        """Test when facts is not a list."""
        context = {"facts": "not a list"}

        assert agent._get_fact_value(context, "name") is None

    @pytest.mark.asyncio
    async def test_aprocess(self, agent):
        """Test async process method."""
        response = await agent.aprocess("test message")

        assert response.content == "Async processed: test message"
        assert response.agent_name == "test_agent"

    def test_process(self, agent):
        """Test sync process method."""
        response = agent.process("test message")

        assert response.content == "Processed: test message"
        assert response.agent_name == "test_agent"

    def test_format_retrieved_context_fact_without_value(self, agent):
        """Test that facts without values are skipped."""
        context = {
            "facts": [
                {"key": "no_value", "confidence": 0.9},  # Missing value
                {"key": "empty_value", "value": "", "confidence": 0.8},  # Empty value
                {"key": "valid", "value": "has_value", "confidence": 0.7},
            ]
        }

        result = agent._format_retrieved_context(context)

        assert "has_value" in result
        assert "no_value" not in result
        assert "empty_value" not in result

    def test_format_retrieved_context_fact_labels(self, agent):
        """Test different fact label combinations."""
        context = {
            "facts": [
                # Only category, no key
                {"category": "Location", "value": "USA", "confidence": 0.9},
                # Only type, no category or key
                {"type": "preference", "value": "Coffee", "confidence": 0.8},
                # No category, key, or type
                {"value": "Something", "confidence": 0.7},
            ]
        }

        result = agent._format_retrieved_context(context)

        assert "Location: USA" in result or "Location" in result
        assert "Coffee" in result
        assert "Something" in result
