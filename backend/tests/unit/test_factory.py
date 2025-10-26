"""Unit tests for agent factory."""

from unittest.mock import Mock

import pytest

from src.agents.assistant import AssistantAgent
from src.agents.base import AgentNode, AgentResponse
from src.agents.coach import CoachAgent
from src.agents.consultant import ConsultantAgent
from src.agents.factory import AgentFactory
from src.agents.friend import FriendAgent


class MockAgent(AgentNode):
    """Mock agent for testing."""

    def __init__(self, llm=None):
        super().__init__()
        self._name = "mock"
        self._description = "Mock agent for testing"
        self.llm = llm

    def process(self, message: str, context=None) -> AgentResponse:
        return AgentResponse(
            content="Mock response",
            agent_name=self.name,
        )

    async def aprocess(self, message: str, context=None) -> AgentResponse:
        return self.process(message, context)


class TestAgentFactory:
    """Test suite for AgentFactory."""

    def test_create_agent_friend(self) -> None:
        """Test creating a friend agent."""
        mock_llm = Mock()
        agent = AgentFactory.create_agent("friend", llm=mock_llm)

        assert isinstance(agent, FriendAgent)
        assert agent.name == "friend"
        assert agent.llm is mock_llm

    def test_create_agent_coach(self) -> None:
        """Test creating a coach agent."""
        mock_llm = Mock()
        agent = AgentFactory.create_agent("coach", llm=mock_llm)

        assert isinstance(agent, CoachAgent)
        assert agent.name == "coach"
        assert agent.llm is mock_llm

    def test_create_agent_consultant(self) -> None:
        """Test creating a consultant agent."""
        mock_llm = Mock()
        agent = AgentFactory.create_agent("consultant", llm=mock_llm)

        assert isinstance(agent, ConsultantAgent)
        assert agent.name == "consultant"
        assert agent.llm is mock_llm

    def test_create_agent_assistant(self) -> None:
        """Test creating an assistant agent."""
        mock_llm = Mock()
        agent = AgentFactory.create_agent("assistant", llm=mock_llm)

        assert isinstance(agent, AssistantAgent)
        assert agent.name == "assistant"
        assert agent.llm is mock_llm

    def test_create_agent_without_llm(self) -> None:
        """Test creating an agent without providing LLM."""
        # This should work with the fallback logic
        agent = AgentFactory.create_agent("friend")
        assert isinstance(agent, FriendAgent)
        assert agent.name == "friend"

    def test_create_agent_unknown_type(self) -> None:
        """Test creating an unknown agent type raises ValueError."""
        with pytest.raises(ValueError, match="Unknown agent type: unknown_agent"):
            AgentFactory.create_agent("unknown_agent")

    def test_register_agent(self) -> None:
        """Test registering a new agent type."""
        original_registry = AgentFactory._agent_registry.copy()

        try:
            AgentFactory.register_agent("mock", MockAgent)
            assert "mock" in AgentFactory._agent_registry
            assert AgentFactory._agent_registry["mock"] == MockAgent

            # Test creating the registered agent
            agent = AgentFactory.create_agent("mock")
            assert isinstance(agent, MockAgent)
            assert agent.name == "mock"

        finally:
            # Restore original registry
            AgentFactory._agent_registry = original_registry

    def test_get_available_agents(self) -> None:
        """Test getting available agent types."""
        available = AgentFactory.get_available_agents()

        assert "friend" in available
        assert "coach" in available
        assert "consultant" in available
        assert "assistant" in available
        assert len(available) >= 4

    def test_create_all_agents_default(self) -> None:
        """Test creating all agents with default types."""
        mock_llm = Mock()
        agents = AgentFactory.create_all_agents(llm=mock_llm)

        assert len(agents) >= 4
        assert "friend" in agents
        assert "coach" in agents
        assert "consultant" in agents
        assert "assistant" in agents

        assert isinstance(agents["friend"], FriendAgent)
        assert isinstance(agents["coach"], CoachAgent)
        assert isinstance(agents["consultant"], ConsultantAgent)
        assert isinstance(agents["assistant"], AssistantAgent)

        # Check that LLM was passed to all agents
        for agent in agents.values():
            assert agent.llm is mock_llm

    def test_create_all_agents_specific_types(self) -> None:
        """Test creating specific agent types."""
        mock_llm = Mock()
        agent_types = ["friend", "assistant"]
        agents = AgentFactory.create_all_agents(agent_types, llm=mock_llm)

        assert len(agents) == 2
        assert "friend" in agents
        assert "assistant" in agents
        assert "coach" not in agents
        assert "consultant" not in agents

        assert isinstance(agents["friend"], FriendAgent)
        assert isinstance(agents["assistant"], AssistantAgent)

    def test_create_all_agents_without_llm(self) -> None:
        """Test creating all agents without LLM."""
        agents = AgentFactory.create_all_agents()

        assert len(agents) >= 4
        assert all(isinstance(agent, AgentNode) for agent in agents.values())

    def test_create_all_agents_empty_list(self) -> None:
        """Test creating agents with empty type list."""
        agents = AgentFactory.create_all_agents([])
        assert len(agents) == 0
        assert isinstance(agents, dict)

    def test_create_all_agents_with_registered_agent(self) -> None:
        """Test creating all agents including a registered custom agent."""
        original_registry = AgentFactory._agent_registry.copy()

        try:
            AgentFactory.register_agent("mock", MockAgent)
            agent_types = ["friend", "mock"]
            agents = AgentFactory.create_all_agents(agent_types)

            assert len(agents) == 2
            assert "friend" in agents
            assert "mock" in agents
            assert isinstance(agents["friend"], FriendAgent)
            assert isinstance(agents["mock"], MockAgent)

        finally:
            # Restore original registry
            AgentFactory._agent_registry = original_registry

    def test_agent_factory_registry_isolation(self) -> None:
        """Test that registry modifications don't affect other tests."""
        # This test ensures our registry modifications are properly isolated
        available_before = set(AgentFactory.get_available_agents())

        # Register a temporary agent
        AgentFactory.register_agent("temp_agent", MockAgent)
        available_during = set(AgentFactory.get_available_agents())

        # Remove the temporary agent
        del AgentFactory._agent_registry["temp_agent"]
        available_after = set(AgentFactory.get_available_agents())

        assert "temp_agent" not in available_before
        assert "temp_agent" in available_during
        assert "temp_agent" not in available_after
        assert available_before == available_after

    def test_create_agent_with_agent_without_llm_attribute(self) -> None:
        """Test creating an agent class that doesn't have llm parameter."""

        class SimpleMockAgent(AgentNode):
            def __init__(self):
                super().__init__()
                self._name = "simple_mock"

            def process(self, message: str, context=None) -> AgentResponse:
                return AgentResponse(content="Simple mock", agent_name=self.name)

            async def aprocess(self, message: str, context=None) -> AgentResponse:
                return self.process(message, context)

        original_registry = AgentFactory._agent_registry.copy()

        try:
            AgentFactory.register_agent("simple_mock", SimpleMockAgent)

            # This should work even though SimpleMockAgent doesn't accept llm parameter
            agent = AgentFactory.create_agent("simple_mock")
            assert isinstance(agent, SimpleMockAgent)
            assert agent.name == "simple_mock"

        finally:
            AgentFactory._agent_registry = original_registry
