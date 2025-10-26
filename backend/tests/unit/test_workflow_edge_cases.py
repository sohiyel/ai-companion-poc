"""Unit tests for workflow edge cases and missing coverage."""

import uuid
from unittest.mock import AsyncMock, Mock, patch

import pytest

from src.agents.base import ConversationState
from src.graph.workflow import AgentGraph, GraphConfig, GraphOutput, MessageInput


class TestWorkflowEdgeCases:
    """Test edge cases in workflow that aren't covered by integration tests."""

    @pytest.fixture
    def minimal_config(self) -> GraphConfig:
        """Create minimal config for testing."""
        return GraphConfig(
            available_agents=["friend", "assistant"],
            default_agent="assistant",
            enable_memory=True,
            max_conversation_length=4,  # Small for testing limits
        )

    @pytest.fixture
    def minimal_graph(self, minimal_config: GraphConfig) -> AgentGraph:
        """Create minimal graph for testing."""
        return AgentGraph(config=minimal_config)

    def test_graph_initialization_with_custom_config(
        self, minimal_config: GraphConfig
    ) -> None:
        """Test graph initialization with custom configuration."""
        graph = AgentGraph(config=minimal_config)

        assert graph.config == minimal_config
        assert len(graph.agents) == 2
        assert "friend" in graph.agents
        assert "assistant" in graph.agents
        assert "coach" not in graph.agents  # Not in minimal config

    def test_graph_initialization_without_config(self) -> None:
        """Test graph initialization without providing config."""
        graph = AgentGraph()

        assert graph.config is not None
        assert len(graph.agents) == 4  # Default agents
        assert "friend" in graph.agents
        assert "coach" in graph.agents
        assert "consultant" in graph.agents
        assert "assistant" in graph.agents

    def test_response_to_dict_conversion(self, minimal_graph: AgentGraph) -> None:
        """Test internal _response_to_dict method."""
        from datetime import datetime

        from src.agents.base import AgentResponse

        response = AgentResponse(
            content="Test response",
            agent_name="test_agent",
            metadata={"test": "data"},
            timestamp=datetime.now(),
        )

        result_dict = minimal_graph._response_to_dict(response)

        assert result_dict["content"] == "Test response"
        assert result_dict["agent_name"] == "test_agent"
        assert result_dict["metadata"] == {"test": "data"}
        assert "timestamp" in result_dict

    def test_conversation_state_storage(self, minimal_graph: AgentGraph) -> None:
        """Test conversation state storage and retrieval."""
        user_id = "test_user"
        conversation_id = str(uuid.uuid4())

        # Initially no state
        state = minimal_graph.get_conversation_state(user_id, conversation_id)
        assert state is None

        # Process a message to create state
        message_input = MessageInput(
            content="Hello",
            user_id=user_id,
            conversation_id=conversation_id,
        )
        output = minimal_graph.process(message_input)

        # Now state should exist
        state = minimal_graph.get_conversation_state(user_id, output.conversation_id)
        assert state is not None
        assert isinstance(state, ConversationState)
        assert state.user_id == user_id
        assert len(state.messages) > 0

    def test_conversation_history_truncation(self, minimal_graph: AgentGraph) -> None:
        """Test conversation history gets truncated at max length."""
        user_id = "test_truncation"
        conversation_id = None

        # Send more messages than max_conversation_length (4)
        messages = ["Hello", "How are you?", "Tell me more", "Keep going", "One more"]

        for message in messages:
            message_input = MessageInput(
                content=message,
                user_id=user_id,
                conversation_id=conversation_id,
            )
            output = minimal_graph.process(message_input)
            if conversation_id is None:
                conversation_id = output.conversation_id

        # Check that conversation history is limited
        state = minimal_graph.get_conversation_state(user_id, conversation_id)
        assert len(state.messages) <= minimal_graph.config.max_conversation_length

    def test_metrics_initialization_and_update(self, minimal_graph: AgentGraph) -> None:
        """Test metrics tracking functionality."""
        # Initial metrics
        metrics = minimal_graph.get_metrics()
        assert metrics["total_messages_processed"] == 0
        assert metrics["agent_usage"] == {}

        # Process some messages
        for i in range(3):
            message_input = MessageInput(
                content=f"Test message {i}",
                user_id=f"user_{i}",
            )
            minimal_graph.process(message_input)

        # Check updated metrics
        metrics = minimal_graph.get_metrics()
        assert metrics["total_messages_processed"] == 3
        assert "average_processing_time_ms" in metrics
        assert "routing_accuracy" in metrics
        assert len(metrics["agent_usage"]) > 0

    def test_add_agent_functionality(self, minimal_graph: AgentGraph) -> None:
        """Test adding a new agent to the graph."""
        initial_agents = set(minimal_graph.config.available_agents)

        # Add new agent
        minimal_graph.add_agent("therapist", "Mental health support")

        # Check agent was added to config
        assert "therapist" in minimal_graph.config.available_agents
        assert "therapist" in minimal_graph.agents
        assert "therapist" in minimal_graph.router.available_agents

        # Check original agents still exist
        for agent in initial_agents:
            assert agent in minimal_graph.config.available_agents

    def test_select_agent_method(self, minimal_graph: AgentGraph) -> None:
        """Test the _select_agent method with different states."""
        # Test with valid routing decision
        state_with_decision = {"routing_decision": {"agent": "friend"}}
        result = minimal_graph._select_agent(state_with_decision)
        assert result == "friend"

        # Test without routing decision (should return default)
        state_without_decision = {}
        result = minimal_graph._select_agent(state_without_decision)
        assert result == minimal_graph.config.default_agent

    def test_memory_disabled_behavior(self) -> None:
        """Test behavior when memory is disabled."""
        config = GraphConfig(
            available_agents=["friend"],
            enable_memory=False,
        )
        graph = AgentGraph(config=config)

        user_id = "test_user_no_memory"
        message_input = MessageInput(content="Hello", user_id=user_id)

        output = graph.process(message_input)

        # State should not be stored when memory is disabled
        state = graph.get_conversation_state(user_id, output.conversation_id)
        assert state is None

    def test_llm_connectivity_check_runs(
        self, minimal_graph: AgentGraph, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Ensure the connectivity check executes when not skipped."""
        from src.agents.llm_stub import StubLLM

        monkeypatch.setenv("SKIP_OPENAI_CONNECTIVITY_CHECK", "false")

        # Replace all LLMs with stubs to keep the check local-only
        minimal_graph.router.llm = StubLLM("ok")
        for agent in minimal_graph.agents.values():
            agent.llm = StubLLM("ok")

        minimal_graph._verify_llm_connections()

    @pytest.mark.asyncio
    async def test_queue_fact_extraction_handles_errors(
        self, minimal_graph: AgentGraph
    ) -> None:
        """Queueing facts should swallow exceptions and log them."""
        minimal_graph.fact_processor = Mock()
        minimal_graph.fact_processor.queue_extraction = AsyncMock(
            side_effect=RuntimeError("queue failure")
        )

        state = {
            "user_id": "user",
            "conversation_id": "conv",
            "message": "Hello",
            "conversation_history": [],
            "selected_agent": "friend",
        }

        with patch("src.graph.workflow.logger") as mock_logger:
            await minimal_graph._queue_fact_extraction(state)

        mock_logger.error.assert_called_once()

    def test_workflow_state_initialization(self, minimal_graph: AgentGraph) -> None:
        """Test proper state initialization in workflow."""
        message_input = MessageInput(
            content="Test message",
            user_id="test_user",
            context={"custom": "data"},
        )

        # Mock the graph to intercept initial state
        original_invoke = minimal_graph.graph.invoke

        def mock_invoke(state, config=None):
            # Verify initial state structure
            assert "message" in state
            assert "user_id" in state
            assert "conversation_id" in state
            assert "context" in state
            assert state["context"]["custom"] == "data"
            assert "routing_decision" in state
            assert "agent_response" in state
            assert "conversation_history" in state
            assert "selected_agent" in state
            assert "processing_start" in state
            return original_invoke(state, config=config)

        minimal_graph.graph.invoke = mock_invoke

        output = minimal_graph.process(message_input)
        assert isinstance(output, GraphOutput)

    def test_get_conversation_state_edge_cases(self, minimal_graph: AgentGraph) -> None:
        """Test edge cases for getting conversation state."""
        # Test with non-existent user
        state = minimal_graph.get_conversation_state("nonexistent", "conversation")
        assert state is None

        # Test with empty strings
        state = minimal_graph.get_conversation_state("", "")
        assert state is None

    def test_metrics_calculation_edge_cases(self, minimal_graph: AgentGraph) -> None:
        """Test edge cases in metrics calculation."""
        # Test metrics with zero messages
        metrics = minimal_graph.get_metrics()
        assert metrics["total_messages_processed"] == 0
        assert metrics["routing_accuracy"] == 0.0

        # Process one message
        message_input = MessageInput(content="Test", user_id="test")
        minimal_graph.process(message_input)

        # Test metrics with one message
        metrics = minimal_graph.get_metrics()
        assert metrics["total_messages_processed"] == 1
        assert metrics["routing_accuracy"] > 0.0
        assert "average_processing_time_ms" in metrics

    def test_agent_node_processing_methods(self, minimal_graph: AgentGraph) -> None:
        """Test individual agent node processing methods."""
        # Test _process_with_friend
        state = {
            "message": "Hello friend",
            "context": {},
        }
        result_state = minimal_graph._process_with_friend(state)
        assert "agent_response" in result_state
        assert result_state["agent_response"]["agent_name"] == "friend"

        # Test _process_with_assistant
        state = {
            "message": "Help me with a task",
            "context": {},
        }
        result_state = minimal_graph._process_with_assistant(state)
        assert "agent_response" in result_state
        assert result_state["agent_response"]["agent_name"] == "assistant"

    @patch("src.graph.workflow.time.time")
    def test_processing_time_calculation(
        self, mock_time, minimal_graph: AgentGraph
    ) -> None:
        """Test processing time calculation."""
        # Mock time to return predictable values - workflow calls time.time() multiple times
        # Need enough values for start time, intermediate calls, and final calculations
        mock_time.side_effect = [1.0] + [1.5] * 50  # start: 1.0, all subsequent: 1.5

        message_input = MessageInput(content="Test timing", user_id="test")
        output = minimal_graph.process(message_input)

        # Processing time should be (1.5 - 1.0) * 1000 = 500ms
        assert output.processing_time_ms == 500.0

    def test_conversation_id_generation(self, minimal_graph: AgentGraph) -> None:
        """Test conversation ID generation and consistency."""
        user_id = "test_user"

        # First message should generate new conversation ID
        message1 = MessageInput(content="First message", user_id=user_id)
        output1 = minimal_graph.process(message1)
        assert output1.conversation_id is not None

        # Second message with same conversation ID should maintain it
        message2 = MessageInput(
            content="Second message",
            user_id=user_id,
            conversation_id=output1.conversation_id,
        )
        output2 = minimal_graph.process(message2)
        assert output2.conversation_id == output1.conversation_id

        # New message without conversation ID should generate new one
        message3 = MessageInput(content="Third message", user_id=user_id)
        output3 = minimal_graph.process(message3)
        assert output3.conversation_id != output1.conversation_id

    def test_graph_handles_empty_message(self, minimal_graph: AgentGraph) -> None:
        """Test that graph handles empty messages."""
        message_input = MessageInput(content="", user_id="test")
        output = minimal_graph.process(message_input)

        # Should still produce a response
        assert output.response
        assert output.selected_agent

    def test_graph_with_very_long_message(self, minimal_graph: AgentGraph) -> None:
        """Test graph with very long input message."""
        long_message = "Hello " * 1000  # Very long message
        message_input = MessageInput(content=long_message, user_id="test")
        output = minimal_graph.process(message_input)

        assert output.response
        assert output.selected_agent
        assert output.processing_time_ms > 0

    def test_graph_with_special_characters(self, minimal_graph: AgentGraph) -> None:
        """Test graph handles special characters in messages."""
        special_message = "Test @#$% special chars 你好 🎉"
        message_input = MessageInput(content=special_message, user_id="test")
        output = minimal_graph.process(message_input)

        assert output.response
        assert output.selected_agent

    def test_graph_response_metadata_structure(self, minimal_graph: AgentGraph) -> None:
        """Test that response metadata has expected structure."""
        message_input = MessageInput(content="Test", user_id="test")
        output = minimal_graph.process(message_input)

        assert isinstance(output.metadata, dict)
        assert "routing_reasoning" in output.metadata
        assert "agent_metadata" in output.metadata

    def test_graph_multiple_sequential_messages(self, minimal_graph: AgentGraph) -> None:
        """Test processing multiple messages sequentially."""
        user_id = "test_user"
        conversation_id = "test_conv"

        messages = [
            "Hello",
            "How are you?",
            "Tell me a joke",
            "Thanks!",
        ]

        for msg in messages:
            message_input = MessageInput(
                content=msg, user_id=user_id, conversation_id=conversation_id
            )
            output = minimal_graph.process(message_input)

            assert output.response
            assert output.conversation_id == conversation_id
            assert output.processing_time_ms > 0
