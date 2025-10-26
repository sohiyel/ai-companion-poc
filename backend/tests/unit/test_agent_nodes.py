"""Unit tests for individual agent nodes."""

import pytest
from langchain.schema import AIMessage, HumanMessage

from src.agents.assistant import AssistantAgent
from src.agents.base import AgentNode, AgentResponse, ConversationState
from src.agents.coach import CoachAgent
from src.agents.consultant import ConsultantAgent
from src.agents.friend import FriendAgent


class TestAgentNode:
    """Test suite for base AgentNode interface."""

    def test_agent_node_interface(self) -> None:
        """Test AgentNode interface requirements."""
        # AgentNode is abstract, so we'll skip this test
        # The interface is tested through concrete implementations
        pass

    def test_agent_response_structure(self) -> None:
        """Test AgentResponse data structure."""
        response = AgentResponse(
            content="Test response",
            agent_name="test_agent",
            metadata={"confidence": 0.9},
        )
        assert response.content == "Test response"
        assert response.agent_name == "test_agent"
        assert response.metadata["confidence"] == 0.9

    def test_conversation_state(self) -> None:
        """Test ConversationState structure."""
        state = ConversationState(
            messages=[{"role": "user", "content": "Hello"}],
            current_agent="friend",
            context={"mood": "casual"},
        )
        assert len(state.messages) == 1
        assert state.current_agent == "friend"
        assert state.context["mood"] == "casual"


class TestFriendAgent:
    """Test suite for FriendAgent."""

    def test_friend_agent_initialization(self, friend_agent: FriendAgent) -> None:
        """Test FriendAgent initializes correctly."""
        assert friend_agent.name == "friend"
        assert "casual" in friend_agent.description.lower()
        assert friend_agent.personality_traits is not None

    def test_friend_agent_process_casual_message(
        self, friend_agent: FriendAgent
    ) -> None:
        """Test FriendAgent processes casual messages."""
        message = "How's your day going?"
        response = friend_agent.process(message)

        assert isinstance(response, AgentResponse)
        assert response.agent_name == "friend"
        assert response.content is not None
        assert len(response.content) > 0
        assert response.metadata.get("tone") == "friendly"

    def test_friend_agent_empathetic_response(self, friend_agent: FriendAgent) -> None:
        """Test FriendAgent provides empathetic responses."""
        message = "I'm feeling a bit down today"
        response = friend_agent.process(message)

        assert isinstance(response, AgentResponse)
        assert response.metadata.get("empathy_level", 0) > 0.5

    def test_friend_agent_with_context(self, friend_agent: FriendAgent) -> None:
        """Test FriendAgent uses conversation context."""
        context = {
            "user_mood": "happy",
            "previous_topics": ["movies", "music"],
        }
        message = "What else should we talk about?"
        response = friend_agent.process(message, context=context)

        assert isinstance(response, AgentResponse)
        assert response.metadata.get("context_aware") is True

    def test_friend_agent_structures_conversation_history(
        self, friend_agent: FriendAgent, mock_llm
    ) -> None:
        """FriendAgent should send prior turns as chat messages to the LLM."""
        context = {
            "conversation_history": [
                {"role": "user", "content": "hello sunshine"},
                {
                    "role": "assistant",
                    "content": "Hey there! How are you feeling today?",
                    "agent": "friend",
                },
            ]
        }

        friend_agent.process("I'm feeling great", context=context)

        assert mock_llm.invoke.called is True
        messages = mock_llm.invoke.call_args[0][0]

        # Expect: system prompt + prior user/assistant turns + new user input
        assert len(messages) == 4
        assert isinstance(messages[1], HumanMessage)
        assert messages[1].content == "hello sunshine"
        assert isinstance(messages[2], AIMessage)
        assert messages[2].content == "Hey there! How are you feeling today?"
        assert isinstance(messages[3], HumanMessage)
        assert messages[3].content == "I'm feeling great"

    async def test_friend_agent_async(self, friend_agent: FriendAgent) -> None:
        """Test FriendAgent async processing."""
        message = "Tell me a joke!"
        response = await friend_agent.aprocess(message)
        assert isinstance(response, AgentResponse)


class TestCoachAgent:
    """Test suite for CoachAgent."""

    @pytest.fixture
    def coach_agent(self) -> CoachAgent:
        """Create a CoachAgent instance."""
        return CoachAgent()

    def test_coach_agent_initialization(self, coach_agent: CoachAgent) -> None:
        """Test CoachAgent initializes correctly."""
        assert coach_agent.name == "coach"
        assert "motivat" in coach_agent.description.lower()
        assert coach_agent.coaching_style is not None

    def test_coach_agent_motivational_response(self, coach_agent: CoachAgent) -> None:
        """Test CoachAgent provides motivational responses."""
        message = "I want to start exercising but I lack motivation"
        response = coach_agent.process(message)

        assert isinstance(response, AgentResponse)
        assert response.agent_name == "coach"
        assert response.metadata.get("motivation_level", 0) > 0.7

    def test_coach_agent_goal_setting(self, coach_agent: CoachAgent) -> None:
        """Test CoachAgent helps with goal setting."""
        message = "Help me set goals for this month"
        response = coach_agent.process(message)

        assert isinstance(response, AgentResponse)
        assert response.metadata.get("response_type") == "goal_setting"

    def test_coach_agent_action_plan(self, coach_agent: CoachAgent) -> None:
        """Test CoachAgent creates action plans."""
        message = "How can I improve my productivity?"
        response = coach_agent.process(message)

        assert isinstance(response, AgentResponse)
        assert "action_steps" in response.metadata or "plan" in response.content.lower()

    def test_coach_agent_structures_conversation_history(self, mock_llm) -> None:
        """CoachAgent should preserve prior turns when prompting the LLM."""
        coach_agent = CoachAgent(llm=mock_llm)
        context = {
            "conversation_history": [
                {"role": "user", "content": "I need help staying motivated"},
                {
                    "role": "assistant",
                    "content": "Let's build a routine that keeps your momentum going!",
                    "agent": "coach",
                },
            ]
        }

        coach_agent.process("Can you suggest next steps?", context=context)

        assert mock_llm.invoke.called
        messages = mock_llm.invoke.call_args[0][0]

        assert len(messages) == 4
        assert isinstance(messages[1], HumanMessage)
        assert messages[1].content == "I need help staying motivated"
        assert isinstance(messages[2], AIMessage)
        assert (
            messages[2].content
            == "Let's build a routine that keeps your momentum going!"
        )
        assert isinstance(messages[3], HumanMessage)
        assert messages[3].content == "Can you suggest next steps?"

    async def test_coach_agent_async(self, coach_agent: CoachAgent) -> None:
        """Test CoachAgent async processing."""
        message = "I need motivation"
        response = await coach_agent.aprocess(message)
        assert isinstance(response, AgentResponse)


class TestConsultantAgent:
    """Test suite for ConsultantAgent."""

    @pytest.fixture
    def consultant_agent(self) -> ConsultantAgent:
        """Create a ConsultantAgent instance."""
        return ConsultantAgent()

    def test_consultant_agent_initialization(
        self, consultant_agent: ConsultantAgent
    ) -> None:
        """Test ConsultantAgent initializes correctly."""
        assert consultant_agent.name == "consultant"
        assert "professional" in consultant_agent.description.lower()
        assert consultant_agent.expertise_areas is not None

    def test_consultant_agent_professional_advice(
        self, consultant_agent: ConsultantAgent
    ) -> None:
        """Test ConsultantAgent provides professional advice."""
        message = "What's the best approach for system architecture?"
        response = consultant_agent.process(message)

        assert isinstance(response, AgentResponse)
        assert response.agent_name == "consultant"
        assert response.metadata.get("advice_type") == "technical"

    def test_consultant_agent_business_analysis(
        self, consultant_agent: ConsultantAgent
    ) -> None:
        """Test ConsultantAgent performs business analysis."""
        message = "Analyze the pros and cons of this strategy"
        response = consultant_agent.process(message)

        assert isinstance(response, AgentResponse)
        assert response.metadata.get("analysis_depth", 0) > 0.5

    def test_consultant_agent_with_data(
        self, consultant_agent: ConsultantAgent
    ) -> None:
        """Test ConsultantAgent handles data-driven requests."""
        context = {"data": {"revenue": 100000, "costs": 70000}}
        message = "What's the profit margin?"
        response = consultant_agent.process(message, context=context)

        assert isinstance(response, AgentResponse)
        assert response.metadata.get("data_driven") is True

    async def test_consultant_agent_async(
        self, consultant_agent: ConsultantAgent
    ) -> None:
        """Test ConsultantAgent async processing."""
        message = "Provide business advice"
        response = await consultant_agent.aprocess(message)
        assert isinstance(response, AgentResponse)

    def test_consultant_agent_structures_conversation_history(self, mock_llm) -> None:
        """ConsultantAgent should include prior turns for context."""
        consultant_agent = ConsultantAgent(llm=mock_llm)
        context = {
            "conversation_history": [
                {"role": "user", "content": "What's the best cloud strategy?"},
                {
                    "role": "assistant",
                    "content": "We should evaluate multi-cloud vs single-cloud first.",
                    "agent": "consultant",
                },
            ]
        }

        consultant_agent.process("Can you compare the options?", context=context)

        assert mock_llm.invoke.called
        messages = mock_llm.invoke.call_args[0][0]

        assert len(messages) == 4
        assert isinstance(messages[1], HumanMessage)
        assert messages[1].content == "What's the best cloud strategy?"
        assert isinstance(messages[2], AIMessage)
        assert (
            messages[2].content
            == "We should evaluate multi-cloud vs single-cloud first."
        )
        assert isinstance(messages[3], HumanMessage)
        assert messages[3].content == "Can you compare the options?"


class TestAssistantAgent:
    """Test suite for AssistantAgent."""

    @pytest.fixture
    def assistant_agent(self) -> AssistantAgent:
        """Create an AssistantAgent instance."""
        return AssistantAgent()

    def test_assistant_agent_initialization(
        self, assistant_agent: AssistantAgent
    ) -> None:
        """Test AssistantAgent initializes correctly."""
        assert assistant_agent.name == "assistant"
        assert "task" in assistant_agent.description.lower()
        assert assistant_agent.capabilities is not None

    def test_assistant_agent_task_execution(
        self, assistant_agent: AssistantAgent
    ) -> None:
        """Test AssistantAgent executes tasks."""
        message = "Help me write an email to my team"
        response = assistant_agent.process(message)

        assert isinstance(response, AgentResponse)
        assert response.agent_name == "assistant"
        assert response.metadata.get("task_type") == "email_writing"

    def test_assistant_agent_scheduling(self, assistant_agent: AssistantAgent) -> None:
        """Test AssistantAgent handles scheduling tasks."""
        message = "Schedule a meeting for next Tuesday at 2 PM"
        response = assistant_agent.process(message)

        assert isinstance(response, AgentResponse)
        assert response.metadata.get("task_type") == "scheduling"

    def test_assistant_agent_list_creation(
        self, assistant_agent: AssistantAgent
    ) -> None:
        """Test AssistantAgent creates lists."""
        message = "Create a shopping list for a dinner party"
        response = assistant_agent.process(message)

        assert isinstance(response, AgentResponse)
        assert response.metadata.get("task_type") in ["list_creation", "organization"]

    def test_assistant_agent_summarization(
        self, assistant_agent: AssistantAgent
    ) -> None:
        """Test AssistantAgent summarizes content."""
        context = {
            "document": "Long document content here...",
        }
        message = "Summarize this document"
        response = assistant_agent.process(message, context=context)

        assert isinstance(response, AgentResponse)
        assert response.metadata.get("task_type") == "summarization"

    def test_assistant_agent_structures_conversation_history(self, mock_llm) -> None:
        """AssistantAgent should send multi-turn context to the LLM."""
        assistant_agent = AssistantAgent(llm=mock_llm)
        context = {
            "conversation_history": [
                {"role": "user", "content": "Help me plan a trip"},
                {
                    "role": "assistant",
                    "content": "Sure! Where would you like to go?",
                    "agent": "assistant",
                },
            ]
        }

        assistant_agent.process("I'm thinking about Paris in spring.", context=context)

        assert mock_llm.invoke.called
        messages = mock_llm.invoke.call_args[0][0]

        assert len(messages) == 4
        assert isinstance(messages[1], HumanMessage)
        assert messages[1].content == "Help me plan a trip"
        assert isinstance(messages[2], AIMessage)
        assert messages[2].content == "Sure! Where would you like to go?"
        assert isinstance(messages[3], HumanMessage)
        assert messages[3].content == "I'm thinking about Paris in spring."

    async def test_assistant_agent_async(self, assistant_agent: AssistantAgent) -> None:
        """Test AssistantAgent async processing."""
        message = "Help me with a task"
        response = await assistant_agent.aprocess(message)
        assert isinstance(response, AgentResponse)


class TestAgentInteroperability:
    """Test suite for agent interoperability."""

    @pytest.fixture
    def all_agents(self) -> dict[str, AgentNode]:
        """Create all agent instances."""
        return {
            "friend": FriendAgent(),
            "coach": CoachAgent(),
            "consultant": ConsultantAgent(),
            "assistant": AssistantAgent(),
        }

    def test_all_agents_implement_interface(
        self, all_agents: dict[str, AgentNode]
    ) -> None:
        """Test all agents implement the AgentNode interface."""
        for name, agent in all_agents.items():
            assert isinstance(agent, AgentNode)
            assert hasattr(agent, "process")
            assert hasattr(agent, "aprocess")
            assert agent.name == name

    def test_agent_response_consistency(self, all_agents: dict[str, AgentNode]) -> None:
        """Test all agents return consistent response format."""
        message = "Hello, can you help me?"

        for name, agent in all_agents.items():
            response = agent.process(message)
            assert isinstance(response, AgentResponse)
            assert response.agent_name == name
            assert isinstance(response.content, str)
            assert isinstance(response.metadata, dict)
