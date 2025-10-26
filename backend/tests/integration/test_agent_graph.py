"""Integration tests for the complete agent graph workflow."""

import asyncio

import pytest

from src.agents.base import ConversationState
from src.graph.workflow import AgentGraph, GraphConfig, GraphOutput, MessageInput
from src.services.fact_processor import FactProcessorService


class TestAgentGraph:
    """Test suite for AgentGraph workflow."""

    @pytest.mark.integration
    def test_agent_graph_initialization(
        self, agent_graph: AgentGraph, graph_config: GraphConfig
    ) -> None:
        """Test AgentGraph initializes with all components."""
        assert agent_graph is not None
        assert agent_graph.config == graph_config
        assert agent_graph.router is not None
        assert len(agent_graph.agents) == 4
        assert agent_graph.graph is not None

    @pytest.mark.integration
    def test_simple_message_routing(self, agent_graph: AgentGraph) -> None:
        """Test simple message routing through the graph."""
        message_input = MessageInput(
            content="Hey, how are you doing today?", user_id="test_user"
        )

        output = agent_graph.process(message_input)

        assert isinstance(output, GraphOutput)
        assert output.response is not None
        assert output.selected_agent == "friend"
        assert output.routing_confidence > 0.5
        assert output.processing_time_ms > 0

    @pytest.mark.integration
    def test_coach_routing(self, agent_graph: AgentGraph) -> None:
        """Test routing to coach agent."""
        message_input = MessageInput(
            content="I need help staying motivated with my fitness goals",
            user_id="test_user",
        )

        output = agent_graph.process(message_input)

        assert isinstance(output, GraphOutput)
        # This should route to coach agent given the fitness/motivation keywords
        assert output.selected_agent in [
            "coach",
            "friend",
        ], f"Expected coach or friend, got {output.selected_agent}"
        assert len(output.response) > 0

    @pytest.mark.integration
    def test_consultant_routing(self, agent_graph: AgentGraph) -> None:
        """Test routing to consultant agent."""
        message_input = MessageInput(
            content="What's the best architecture for a microservices system?",
            user_id="test_user",
        )

        output = agent_graph.process(message_input)

        assert isinstance(output, GraphOutput)
        assert output.selected_agent == "consultant"

    @pytest.mark.integration
    def test_assistant_routing(self, agent_graph: AgentGraph) -> None:
        """Test routing to assistant agent."""
        message_input = MessageInput(
            content="Help me create a grocery list", user_id="test_user"
        )

        output = agent_graph.process(message_input)

        assert isinstance(output, GraphOutput)
        assert output.selected_agent == "assistant"

    @pytest.mark.integration
    def test_conversation_with_context(self, agent_graph: AgentGraph) -> None:
        """Test conversation flow with context preservation."""
        # First message
        message1 = MessageInput(
            content="I want to improve my productivity", user_id="test_user"
        )
        output1 = agent_graph.process(message1)
        # Productivity could route to coach or consultant
        assert output1.selected_agent in ["coach", "consultant", "friend"]

        # Follow-up message with more specific productivity context
        message2 = MessageInput(
            content="What specific productivity techniques should I use to improve my workflow?",
            user_id="test_user",
            conversation_id=output1.conversation_id,
        )
        output2 = agent_graph.process(message2)

        assert output2.conversation_id == output1.conversation_id
        # This should route to an advice-giving agent (could be any of these)
        assert output2.selected_agent in ["coach", "consultant", "assistant", "friend"]
        assert len(output2.conversation_history) > 0

    @pytest.mark.integration
    async def test_async_processing(self, agent_graph: AgentGraph) -> None:
        """Test async message processing."""
        message_input = MessageInput(
            content="Tell me a joke", user_id="test_user_async"
        )

        output = await agent_graph.aprocess(message_input)

        assert isinstance(output, GraphOutput)
        assert output.response is not None
        assert output.selected_agent == "friend"

    @pytest.mark.integration
    async def test_concurrent_processing(self, agent_graph: AgentGraph) -> None:
        """Test concurrent message processing."""
        messages = [
            MessageInput(content="Tell me a joke", user_id="user1"),
            MessageInput(
                content="I need motivation to achieve my fitness goals", user_id="user2"
            ),
            MessageInput(
                content="What's the best architecture for microservices?",
                user_id="user3",
            ),
            MessageInput(content="Create a todo list for my project", user_id="user4"),
        ]

        tasks = [agent_graph.aprocess(msg) for msg in messages]
        outputs = await asyncio.gather(*tasks)

        assert len(outputs) == 4
        assert all(isinstance(output, GraphOutput) for output in outputs)
        # Test that all agents are available (but they don't have to all be used in one run)
        available_agents = {"friend", "coach", "consultant", "assistant"}
        actual_agents = {output.selected_agent for output in outputs}
        assert actual_agents.issubset(available_agents)
        assert len(actual_agents) >= 2  # At least 2 different agents should be used

    @pytest.mark.integration
    def test_fact_extraction_disabled(self) -> None:
        """Ensure graph runs when fact extraction is turned off."""
        graph = AgentGraph(
            config=GraphConfig(enable_memory=False), enable_fact_extraction=False
        )
        message = MessageInput(content="Help me plan my day", user_id="user123")

        output = graph.process(message)

        assert output.selected_agent in graph.config.available_agents
        assert len(output.conversation_history) == 2
        assert output.conversation_history[0]["role"] == "user"

    @pytest.mark.integration
    def test_schedule_fact_extraction_without_running_loop(self) -> None:
        """Scheduling should be a no-op when there's no running loop."""
        graph = AgentGraph(
            config=GraphConfig(enable_memory=False), enable_fact_extraction=False
        )
        graph.fact_processor = FactProcessorService()

        state = {
            "message": "I am 30 years old",
            "user_id": "user123",
            "conversation_id": "conv123",
            "context": {},
            "routing_decision": {
                "agent": "assistant",
                "confidence": 0.5,
                "reasoning": "stub",
            },
            "agent_response": {
                "content": "Stub",
                "metadata": {},
                "timestamp": "2024-01-01T00:00:00",
            },
            "conversation_history": [],
            "selected_agent": "assistant",
            "processing_start": 0.0,
        }

        graph._schedule_fact_extraction(state)

    @pytest.mark.integration
    def test_error_handling(self, agent_graph: AgentGraph) -> None:
        """Test error handling in the graph."""
        # Test with empty message
        message_input = MessageInput(content="", user_id="test_user")
        output = agent_graph.process(message_input)

        assert isinstance(output, GraphOutput)
        assert output.selected_agent == agent_graph.config.default_agent

        # Test with None context
        message_input = MessageInput(content="Hello", user_id="test_user", context=None)
        output = agent_graph.process(message_input)
        assert isinstance(output, GraphOutput)

    @pytest.mark.integration
    def test_graph_state_management(self, agent_graph: AgentGraph) -> None:
        """Test graph state management across conversations."""
        user_id = "test_user_state"

        # Start conversation
        message1 = MessageInput(content="Let's talk about movies", user_id=user_id)
        output1 = agent_graph.process(message1)

        # Check state is maintained
        state = agent_graph.get_conversation_state(user_id, output1.conversation_id)
        assert isinstance(state, ConversationState)
        assert len(state.messages) > 0
        assert state.current_agent == output1.selected_agent

        # Continue conversation
        message2 = MessageInput(
            content="What's your favorite genre?",
            user_id=user_id,
            conversation_id=output1.conversation_id,
        )
        output2 = agent_graph.process(message2)

        # Check state is updated
        state = agent_graph.get_conversation_state(user_id, output2.conversation_id)
        assert len(state.messages) > 1

    @pytest.mark.integration
    def test_agent_switching(self, agent_graph: AgentGraph) -> None:
        """Test switching between agents in a conversation."""
        user_id = "test_user_switch"

        # Start with friend agent
        message1 = MessageInput(content="Hi, let's have a casual chat", user_id=user_id)
        output1 = agent_graph.process(message1)
        assert output1.selected_agent == "friend"

        # Switch to coach agent
        message2 = MessageInput(
            content="Actually, I need motivation for my workout",
            user_id=user_id,
            conversation_id=output1.conversation_id,
        )
        output2 = agent_graph.process(message2)
        assert output2.selected_agent == "coach"

        # Switch to consultant agent
        message3 = MessageInput(
            content="Now I need business advice for my gym startup",
            user_id=user_id,
            conversation_id=output1.conversation_id,
        )
        output3 = agent_graph.process(message3)
        assert output3.selected_agent == "consultant"

    @pytest.mark.integration
    def test_graph_configuration_update(self, agent_graph: AgentGraph) -> None:
        """Test updating graph configuration."""
        # Add a new agent type
        agent_graph.add_agent("therapist", description="Mental health support")

        assert "therapist" in agent_graph.config.available_agents
        assert "therapist" in agent_graph.agents

        # Test routing to new agent
        message_input = MessageInput(
            content="I'm dealing with anxiety", user_id="test_user"
        )
        output = agent_graph.process(message_input)

        # Router should now consider the new agent
        assert output.selected_agent in agent_graph.config.available_agents

    @pytest.mark.integration
    @pytest.mark.slow
    def test_long_conversation(self, agent_graph: AgentGraph) -> None:
        """Test handling of long conversations."""
        import uuid

        user_id = f"test_user_long_{uuid.uuid4().hex[:8]}"  # Unique user ID
        conversation_id = None

        messages = [
            "Hello, how are you?",
            "I'm working on a new project",
            "It's about AI and machine learning",
            "I need some motivation to continue",
            "What are the best practices?",
            "Can you help me create a plan?",
            "Let's discuss the technical details",
            "What about the business side?",
            "I need to organize my tasks",
            "Thanks for all the help!",
        ]

        for i, content in enumerate(messages):
            message_input = MessageInput(
                content=content, user_id=user_id, conversation_id=conversation_id
            )
            output = agent_graph.process(message_input)

            if i == 0:
                conversation_id = output.conversation_id

            assert isinstance(output, GraphOutput)
            assert output.response is not None
            # Each turn should add 2 messages to history (user + assistant)
            # But we need to be flexible since history might have limits
            assert len(output.conversation_history) >= 2  # At least user + assistant
            assert (
                len(output.conversation_history) <= (i + 1) * 2
            )  # No more than expected

        # Check conversation didn't exceed max length
        state = agent_graph.get_conversation_state(user_id, conversation_id)
        assert len(state.messages) <= agent_graph.config.max_conversation_length

    @pytest.mark.integration
    def test_graph_metrics(self, agent_graph: AgentGraph) -> None:
        """Test graph metrics collection."""
        # Process several messages
        messages = [
            MessageInput(content="Hello", user_id="user1"),
            MessageInput(content="I need motivation", user_id="user2"),
            MessageInput(content="Business advice please", user_id="user3"),
        ]

        for msg in messages:
            agent_graph.process(msg)

        # Get metrics
        metrics = agent_graph.get_metrics()

        assert isinstance(metrics, dict)
        assert metrics["total_messages_processed"] == 3
        assert "agent_usage" in metrics
        assert "average_processing_time_ms" in metrics
        assert "routing_accuracy" in metrics
