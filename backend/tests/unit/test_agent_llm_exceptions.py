"""Unit tests for agent LLM exception handling and edge cases."""

from unittest.mock import Mock

import pytest

from src.agents.assistant import AssistantAgent
from src.agents.coach import CoachAgent
from src.agents.consultant import ConsultantAgent
from src.agents.friend import FriendAgent
from src.agents.router import RouterAgent


class TestAgentLLMExceptions:
    """Test LLM exception handling in agents."""

    def test_friend_agent_llm_exception_handling(self) -> None:
        """Test FriendAgent handles LLM exceptions gracefully."""
        # Create agent with mock LLM that raises exception
        mock_llm = Mock()
        mock_llm.invoke.side_effect = Exception("LLM connection failed")

        agent = FriendAgent(llm=mock_llm)

        # Test different fallback responses
        response = agent.process("I'm feeling sad")
        assert "sorry to hear you're feeling down" in response.content

        response = agent.process("Tell me a joke")
        assert "atoms" in response.content and "everything" in response.content

        response = agent.process("Let's talk about movies")
        assert "movies" in response.content

        response = agent.process("How's your day going?")
        assert "day's been pretty good" in response.content

        response = agent.process("Random message")
        assert "interesting" in response.content

    def test_friend_agent_fallback_remembers_conversation(self) -> None:
        """FriendAgent fallback should keep context for follow-up messages."""
        mock_llm = Mock()
        mock_llm.invoke.side_effect = Exception("LLM connection failed")

        agent = FriendAgent(llm=mock_llm)

        conversation_history: list[dict[str, str]] = []
        context = {"conversation_history": conversation_history}

        # Seed the conversation with the initial exchange so follow-up has history
        first_response = agent.process("hello", context=context)
        conversation_history.extend(
            [
                {"role": "user", "content": "hello"},
                {
                    "role": "assistant",
                    "content": first_response.content,
                    "agent": "friend",
                },
            ]
        )

        follow_up = agent.process(
            "I'm looking for deep conversation about love", context=context
        )

        assert "deep conversation" in follow_up.content.lower()
        assert follow_up.agent_name == "friend"

    def test_coach_agent_llm_exception_handling(self) -> None:
        """Test CoachAgent handles LLM exceptions gracefully."""
        mock_llm = Mock()
        mock_llm.invoke.side_effect = Exception("LLM connection failed")

        agent = CoachAgent(llm=mock_llm)

        # Test fitness/exercise fallback
        response = agent.process("I need motivation to start exercising")
        assert "commitment to getting fit" in response.content
        assert "Start Small" in response.content

        # Test goal setting fallback
        response = agent.process("Help me set goals")
        assert "goals is the first step" in response.content
        assert "Be Specific" in response.content

        # Test productivity fallback
        response = agent.process("How can I improve my productivity?")
        assert "supercharge your productivity" in response.content
        assert "Power Hour Method" in response.content

        # Test general fallback
        response = agent.process("I need general motivation")
        assert "drive to improve" in response.content

    def test_consultant_agent_llm_exception_handling(self) -> None:
        """Test ConsultantAgent handles LLM exceptions gracefully."""
        mock_llm = Mock()
        mock_llm.invoke.side_effect = Exception("LLM connection failed")

        agent = ConsultantAgent(llm=mock_llm)

        # Test architecture fallback
        response = agent.process("What's the best system architecture?")
        assert "Microservices vs Monolithic" in response.content
        assert "API Gateway" in response.content

        # Test business strategy fallback
        response = agent.process("I need business strategy advice")
        assert "Strategic Framework" in response.content
        assert "Market Analysis" in response.content

        # Test project management fallback
        response = agent.process("Help with project management")
        assert "Project Framework" in response.content
        assert "Initiation" in response.content

        # Test with data context
        context = {"data": {"revenue": 100000, "costs": 70000}}
        response = agent.process("What's the profit margin?", context=context)
        assert "Profit Margin Analysis" in response.content
        assert "30%" in response.content

        # Test general fallback
        response = agent.process("General consultation request")
        assert "Areas I Can Help With" in response.content

    def test_assistant_agent_llm_exception_handling(self) -> None:
        """Test AssistantAgent handles LLM exceptions gracefully."""
        mock_llm = Mock()
        mock_llm.invoke.side_effect = Exception("LLM connection failed")

        agent = AssistantAgent(llm=mock_llm)

        # Test email fallback
        response = agent.process("Help me write an email")
        assert "Email Draft" in response.content
        assert "Subject:" in response.content

        # Test scheduling fallback
        response = agent.process("Schedule a meeting for Tuesday")
        assert "Meeting Details" in response.content
        assert "Tuesday" in response.content

        # Test list creation fallback
        response = agent.process("Create a shopping list")
        assert "shopping list" in response.content
        assert "Beverages" in response.content

        # Test summarization with context
        context = {"document": "Test document content"}
        response = agent.process("Summarize this document", context=context)
        assert "Document Summary" in response.content

        # Test summarization without context
        response = agent.process("Summarize a document")
        assert "share the document" in response.content

        # Test general fallback
        response = agent.process("Help me with something")
        assert "Task Management" in response.content

    def test_router_agent_llm_exception_handling(self) -> None:
        """Test RouterAgent handles LLM exceptions gracefully."""
        mock_llm = Mock()
        mock_llm.invoke.side_effect = Exception("LLM connection failed")

        router = RouterAgent(llm=mock_llm)

        # Test that it falls back to pattern-based routing
        decision = router.route("I need motivation to exercise")
        assert decision.agent == "coach"
        assert "fallback" in decision.reasoning.lower()

        # Test architecture routing
        decision = router.route("What's the best system architecture?")
        assert decision.agent == "consultant"

        # Test assistant routing
        decision = router.route("Help me create a todo list")
        assert decision.agent == "assistant"

        # Test friend routing
        decision = router.route("How's your day going?")
        assert decision.agent == "friend"

    def test_router_agent_invalid_llm_response(self) -> None:
        """Test RouterAgent handles invalid LLM JSON responses."""
        mock_llm = Mock()
        mock_response = Mock()
        mock_response.content = "Invalid JSON response"
        mock_llm.invoke.return_value = mock_response

        router = RouterAgent(llm=mock_llm)

        decision = router.route("I need help with goals")
        assert decision.agent in router.available_agents
        assert "fallback" in decision.reasoning.lower()

    def test_friend_agent_raises_when_fallbacks_disabled(self, monkeypatch) -> None:
        """FriendAgent should raise when LLM fails and fallbacks are disabled."""
        monkeypatch.setenv("ALLOW_AGENT_FALLBACKS", "false")
        monkeypatch.setenv("SKIP_OPENAI_CONNECTIVITY_CHECK", "false")

        mock_llm = Mock()
        mock_llm.invoke.side_effect = Exception("LLM connection failed")

        agent = FriendAgent(llm=mock_llm)

        with pytest.raises(RuntimeError):
            agent.process("Let's chat")

    def test_router_agent_raises_when_fallbacks_disabled(self, monkeypatch) -> None:
        """RouterAgent should raise when fallbacks are disabled and LLM fails."""
        monkeypatch.setenv("ALLOW_ROUTER_FALLBACK", "false")
        monkeypatch.setenv("SKIP_OPENAI_CONNECTIVITY_CHECK", "false")

        mock_llm = Mock()
        mock_llm.invoke.side_effect = Exception("LLM connection failed")

        router = RouterAgent(llm=mock_llm)

        with pytest.raises(RuntimeError):
            router.route("Help me plan")

    def test_router_agent_llm_returns_invalid_agent(self) -> None:
        """Test RouterAgent handles LLM returning invalid agent name."""
        mock_llm = Mock()
        mock_response = Mock()
        mock_response.content = (
            '{"agent": "invalid_agent", "confidence": 0.9, "reasoning": "test"}'
        )
        mock_llm.invoke.return_value = mock_response

        router = RouterAgent(llm=mock_llm)

        decision = router.route("I need help")
        assert decision.agent in router.available_agents
        assert "fallback" in decision.reasoning.lower()

    async def test_async_methods_coverage(self) -> None:
        """Test async methods that just call sync versions."""
        mock_llm = Mock()
        mock_llm.invoke.side_effect = Exception("Force fallback")

        # Test FriendAgent async
        friend = FriendAgent(llm=mock_llm)
        response = await friend.aprocess("Hello")
        assert response.agent_name == "friend"

        # Test CoachAgent async
        coach = CoachAgent(llm=mock_llm)
        response = await coach.aprocess("I need motivation")
        assert response.agent_name == "coach"

        # Test ConsultantAgent async
        consultant = ConsultantAgent(llm=mock_llm)
        response = await consultant.aprocess("Business advice")
        assert response.agent_name == "consultant"

        # Test AssistantAgent async
        assistant = AssistantAgent(llm=mock_llm)
        response = await assistant.aprocess("Help me")
        assert response.agent_name == "assistant"

        # Test RouterAgent async
        router = RouterAgent(llm=mock_llm)
        decision = await router.aroute("Help me")
        assert decision.agent in router.available_agents

    def test_router_context_consideration(self) -> None:
        """Test RouterAgent context consideration feature."""
        mock_llm = Mock()
        router = RouterAgent(llm=mock_llm)

        # Test with context that has previous agent
        context = {"previous_agent": "coach"}
        decision = router.route("Continue helping me", context=context)

        if decision.agent == "coach":
            # If routed to same agent, confidence should be boosted
            assert decision.context_considered is True
        else:
            # Different agent is also valid
            assert decision.context_considered is True

    def test_agent_emotional_context_detection(self) -> None:
        """Test FriendAgent emotional context detection."""
        mock_llm = Mock()
        mock_llm.invoke.side_effect = Exception("Force fallback")

        agent = FriendAgent(llm=mock_llm)

        # Test sad emotion detection
        response = agent.process("I'm feeling sad and depressed")
        assert response.metadata["detected_emotion"] == "sad"
        assert response.metadata["empathy_level"] == 0.8

        # Test happy emotion detection
        response = agent.process("I'm so happy and excited!")
        assert response.metadata["detected_emotion"] == "happy"
        assert response.metadata["empathy_level"] == 0.6

        # Test anxious emotion detection
        response = agent.process("I'm worried and stressed")
        assert response.metadata["detected_emotion"] == "anxious"
        assert response.metadata["empathy_level"] == 0.8

        # Test neutral emotion
        response = agent.process("What's the weather like?")
        assert response.metadata["detected_emotion"] == "neutral"
        assert response.metadata["empathy_level"] == 0.5

    def test_coach_analysis_methods(self) -> None:
        """Test CoachAgent analysis methods."""
        mock_llm = Mock()
        mock_llm.invoke.side_effect = Exception("Force fallback")

        agent = CoachAgent(llm=mock_llm)

        # Test goal setting detection
        response = agent.process("Help me set some goals")
        assert response.metadata["response_type"] == "goal_setting"

        # Test productivity detection
        response = agent.process("How can I be more productive?")
        assert response.metadata["action_steps"] is True

    def test_consultant_advice_type_detection(self) -> None:
        """Test ConsultantAgent advice type detection."""
        mock_llm = Mock()
        mock_llm.invoke.side_effect = Exception("Force fallback")

        agent = ConsultantAgent(llm=mock_llm)

        # Test technical advice
        response = agent.process("What's the best database architecture?")
        assert response.metadata["advice_type"] == "technical"

        # Test business advice
        response = agent.process("How should I grow my business?")
        assert response.metadata["advice_type"] == "business"

        # Test with data context
        context = {"data": {"revenue": 50000}}
        response = agent.process("Analyze performance", context=context)
        assert response.metadata["data_driven"] is True

    def test_assistant_task_type_identification(self) -> None:
        """Test AssistantAgent task type identification."""
        mock_llm = Mock()
        mock_llm.invoke.side_effect = Exception("Force fallback")

        agent = AssistantAgent(llm=mock_llm)

        # Test email task
        response = agent.process("Draft an email")
        assert response.metadata["task_type"] == "email_writing"

        # Test scheduling task
        response = agent.process("Schedule a meeting")
        assert response.metadata["task_type"] == "scheduling"

        # Test list creation task
        response = agent.process("Make a shopping list")
        assert response.metadata["task_type"] == "list_creation"

    def test_router_pattern_scores_edge_cases(self) -> None:
        """Test RouterAgent pattern scoring edge cases."""
        mock_llm = Mock()
        router = RouterAgent(llm=mock_llm)

        # Test message with no patterns
        decision = router.route("xyz")
        assert decision.agent in router.available_agents
        assert decision.confidence >= 0.0

        # Test message with multiple pattern matches
        decision = router.route("I need motivation to improve my business architecture")
        assert decision.agent in ["coach", "consultant"]
        assert decision.confidence > 0.5
