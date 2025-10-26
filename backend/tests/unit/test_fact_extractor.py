"""Tests for the FactExtractionAgent."""

from unittest.mock import MagicMock

import pytest

from src.agents.base import AgentResponse
from src.agents.fact_extractor import (
    FactExtractionAgent,
)


class TestFactExtractionAgent:
    """Test suite for FactExtractionAgent."""

    @pytest.fixture
    def mock_llm(self):
        """Create a mock LLM."""
        mock = MagicMock()
        mock.invoke = MagicMock()
        return mock

    @pytest.fixture
    def agent(self, mock_llm):
        """Create a FactExtractionAgent with mock LLM."""
        return FactExtractionAgent(llm=mock_llm)

    def test_initialization(self):
        """Test agent initialization."""
        agent = FactExtractionAgent()
        assert agent is not None
        assert agent.llm is not None

    def test_process_with_extracted_facts(self, agent, mock_llm):
        """Test processing with successfully extracted facts."""
        # Mock LLM response
        mock_response = MagicMock()
        mock_response.content = """
        {
            "facts": [
                {
                    "fact_type": "demographics",
                    "fact_category": "location",
                    "fact_key": "city",
                    "fact_value": "San Francisco",
                    "confidence_score": 0.9,
                    "reasoning": "User explicitly mentioned living in San Francisco"
                },
                {
                    "fact_type": "preferences",
                    "fact_category": "food",
                    "fact_key": "favorite_cuisine",
                    "fact_value": "Italian",
                    "confidence_score": 0.85,
                    "reasoning": "User expressed love for Italian food"
                }
            ],
            "conversation_context": "User discussing their location and food preferences"
        }
        """
        mock_llm.invoke.return_value = mock_response

        # Process message
        response = agent.process(
            "I live in San Francisco and I love Italian food",
            context={"conversation_history": []},
        )

        # Assertions
        assert isinstance(response, AgentResponse)
        assert response.agent_name == "fact_extractor"
        assert "facts" in response.metadata
        assert len(response.metadata["facts"]) == 2
        assert response.metadata["fact_count"] == 2

        # Check first fact
        fact1 = response.metadata["facts"][0]
        assert fact1["fact_type"] == "demographics"
        assert fact1["fact_key"] == "city"
        assert fact1["fact_value"] == "San Francisco"
        assert fact1["confidence_score"] == 0.9

    def test_process_with_no_facts(self, agent, mock_llm):
        """Test processing when no facts are extracted."""
        # Mock empty LLM response
        mock_response = MagicMock()
        mock_response.content = """
        {
            "facts": [],
            "conversation_context": "General conversation with no extractable facts"
        }
        """
        mock_llm.invoke.return_value = mock_response

        # Process message
        response = agent.process(
            "The weather is nice today",
            context={"conversation_history": []},
        )

        # Assertions
        assert isinstance(response, AgentResponse)
        assert response.metadata["fact_count"] == 0
        assert "No new facts were extracted" in response.content

    def test_heuristic_extraction_age(self, agent):
        """Test heuristic extraction of age."""
        facts = agent._apply_heuristic_extraction("I'm 25 years old")

        assert len(facts) == 1
        assert facts[0].fact_type == "demographics"
        assert facts[0].fact_key == "age"
        assert facts[0].fact_value == "25"
        assert facts[0].confidence_score == 0.9

    def test_heuristic_extraction_location(self, agent):
        """Test heuristic extraction of location."""
        facts = agent._apply_heuristic_extraction("I live in New York")

        assert len(facts) == 1
        assert facts[0].fact_type == "demographics"
        assert facts[0].fact_key == "location"
        assert facts[0].fact_value == "New York"
        assert facts[0].confidence_score == 0.85

    def test_heuristic_extraction_preferences(self, agent):
        """Test heuristic extraction of preferences."""
        facts = agent._apply_heuristic_extraction("I really love hiking")

        assert len(facts) == 1
        assert facts[0].fact_type == "preferences"
        assert "hiking" in facts[0].fact_value
        assert facts[0].confidence_score == 0.7

    def test_process_with_llm_failure(self, agent, mock_llm):
        """Test graceful handling of LLM failure."""
        # Mock LLM exception
        mock_llm.invoke.side_effect = Exception("LLM error")

        # Process should still work with heuristics
        response = agent.process(
            "I'm 30 years old",
            context={"conversation_history": []},
        )

        # Should still extract age via heuristics
        assert isinstance(response, AgentResponse)
        assert response.metadata["fact_count"] >= 1
        facts = response.metadata["facts"]
        age_facts = [f for f in facts if f["fact_key"] == "age"]
        assert len(age_facts) == 1
        assert age_facts[0]["fact_value"] == "30"

    def test_process_with_conversation_context(self, agent, mock_llm):
        """Test processing with conversation history context."""
        # Mock LLM response
        mock_response = MagicMock()
        mock_response.content = """
        {
            "facts": [
                {
                    "fact_type": "personality",
                    "fact_key": "trait_helpful",
                    "fact_value": "helpful and supportive",
                    "confidence_score": 0.7,
                    "reasoning": "User consistently offers help in conversation"
                }
            ],
            "conversation_context": "User showing helpful personality traits"
        }
        """
        mock_llm.invoke.return_value = mock_response

        # Process with context
        context = {
            "conversation_history": [
                {"role": "user", "content": "Can I help you with that?"},
                {"role": "assistant", "content": "That would be great!"},
                {"role": "user", "content": "I'd be happy to assist"},
            ]
        }

        response = agent.process(
            "Let me know if you need any other help",
            context=context,
        )

        # Should extract personality trait
        assert response.metadata["fact_count"] == 1
        fact = response.metadata["facts"][0]
        assert fact["fact_type"] == "personality"

    @pytest.mark.asyncio
    async def test_aprocess(self, agent, mock_llm):
        """Test async process method."""
        # Mock LLM response
        mock_response = MagicMock()
        mock_response.content = """
        {
            "facts": [
                {
                    "fact_type": "demographics",
                    "fact_key": "occupation",
                    "fact_value": "software engineer",
                    "confidence_score": 0.85,
                    "reasoning": "User mentioned their job"
                }
            ],
            "conversation_context": "User discussing work"
        }
        """
        mock_llm.invoke.return_value = mock_response

        # Process asynchronously
        response = await agent.aprocess(
            "I work as a software engineer",
            context={"conversation_history": []},
        )

        # Assertions
        assert isinstance(response, AgentResponse)
        assert response.metadata["fact_count"] == 1
        fact = response.metadata["facts"][0]
        assert fact["fact_value"] == "software engineer"

    def test_fallback_response(self, agent):
        """Test fallback response generation."""
        fallback = agent.get_fallback_response()
        assert isinstance(fallback, str)
        assert "fact extraction" in fallback.lower()

    def test_merge_llm_and_heuristic_facts(self, agent, mock_llm):
        """Test merging of LLM and heuristic facts."""
        # Mock LLM response with one fact
        mock_response = MagicMock()
        mock_response.content = """
        {
            "facts": [
                {
                    "fact_type": "preferences",
                    "fact_key": "hobby",
                    "fact_value": "reading",
                    "confidence_score": 0.8,
                    "reasoning": "User mentioned enjoying books"
                }
            ],
            "conversation_context": "User discussing hobbies"
        }
        """
        mock_llm.invoke.return_value = mock_response

        # Message with both LLM-extractable and heuristic-extractable facts
        response = agent.process(
            "I'm 28 years old and I enjoy reading books",
            context={"conversation_history": []},
        )

        # Should have both facts
        assert response.metadata["fact_count"] == 2
        facts = response.metadata["facts"]

        # Check for both facts
        fact_keys = [f["fact_key"] for f in facts]
        assert "age" in fact_keys  # From heuristics
        assert "hobby" in fact_keys  # From LLM

    def test_invalid_json_response(self, agent, mock_llm):
        """Test handling of invalid JSON response from LLM."""
        # Mock invalid JSON response
        mock_response = MagicMock()
        mock_response.content = "This is not valid JSON"
        mock_llm.invoke.return_value = mock_response

        # Should still process with heuristics
        response = agent.process(
            "I live in London",
            context={"conversation_history": []},
        )

        # Should extract location via heuristics
        assert isinstance(response, AgentResponse)
        facts = response.metadata["facts"]
        location_facts = [f for f in facts if f["fact_key"] == "location"]
        assert len(location_facts) == 1
        assert location_facts[0]["fact_value"] == "London"
