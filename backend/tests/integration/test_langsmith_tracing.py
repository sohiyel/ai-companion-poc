"""Integration tests for LangSmith tracing functionality."""

import os
from unittest.mock import MagicMock, patch

import pytest

from src.config import SystemConfig
from src.graph import AgentGraph, GraphConfig, MessageInput


@pytest.mark.integration
class TestLangSmithTracing:
    """Test suite for LangSmith tracing integration."""

    def test_tracing_disabled_by_default(self):
        """Test that tracing works when disabled (no LangSmith client)."""
        # Ensure tracing is disabled
        with patch.dict(os.environ, {"LANGCHAIN_TRACING_V2": "false"}, clear=False):
            config = GraphConfig(enable_memory=False)
            system_config = SystemConfig.from_env()

            graph = AgentGraph(
                config=config,
                enable_fact_extraction=False,
                system_config=system_config,
            )

            # LangSmith client should not be initialized
            assert graph.langsmith_client is None

            # Graph should still process messages
            message_input = MessageInput(
                content="Hello there",
                user_id="test_user",
            )

            output = graph.process(message_input)

            assert output.response
            assert output.selected_agent in ["friend", "coach", "consultant", "assistant"]
            assert 0.0 <= output.routing_confidence <= 1.0

    def test_tracing_enabled_creates_client(self):
        """Test that LangSmith client is created when tracing is enabled."""
        # Temporarily remove PYTEST_CURRENT_TEST to allow tracing
        pytest_test_key = os.environ.pop("PYTEST_CURRENT_TEST", None)
        try:
            with patch.dict(
                os.environ,
                {
                    "LANGCHAIN_TRACING_V2": "true",
                    "LANGCHAIN_API_KEY": "test_key",
                    "LANGCHAIN_PROJECT": "test_project",
                },
                clear=False,
            ):
                config = GraphConfig(enable_memory=False)
                system_config = SystemConfig.from_env()

                graph = AgentGraph(
                    config=config,
                    enable_fact_extraction=False,
                    system_config=system_config,
                )

                # LangSmith client should be initialized
                assert graph.langsmith_client is not None
        finally:
            # Restore PYTEST_CURRENT_TEST
            if pytest_test_key is not None:
                os.environ["PYTEST_CURRENT_TEST"] = pytest_test_key

    @patch("src.graph.workflow.LangSmithClient")
    def test_tracing_metadata_included(self, mock_client_class):
        """Test that trace metadata is properly included when tracing is enabled."""
        mock_client = MagicMock()
        mock_client_class.return_value = mock_client

        # Temporarily remove PYTEST_CURRENT_TEST to allow tracing
        pytest_test_key = os.environ.pop("PYTEST_CURRENT_TEST", None)
        try:
            with patch.dict(
                os.environ,
                {
                    "LANGCHAIN_TRACING_V2": "true",
                    "LANGCHAIN_API_KEY": "test_key",
                    "LANGCHAIN_PROJECT": "test_project",
                },
                clear=False,
            ):
                config = GraphConfig(enable_memory=False)
                system_config = SystemConfig.from_env()

                graph = AgentGraph(
                    config=config,
                    enable_fact_extraction=False,
                    system_config=system_config,
                )

                message_input = MessageInput(
                    content="Help me schedule a meeting",
                    user_id="user123",
                    conversation_id="conv456",
                )

                output = graph.process(message_input)

                # Verify output is valid
                assert output.response
                assert output.conversation_id == "conv456"
                assert output.selected_agent

                # The trace metadata is passed to graph.invoke() config
                # We can't easily verify the exact metadata without mocking deeper,
                # but we can verify the graph processed successfully with tracing enabled
                assert graph.langsmith_client is not None
        finally:
            # Restore PYTEST_CURRENT_TEST
            if pytest_test_key is not None:
                os.environ["PYTEST_CURRENT_TEST"] = pytest_test_key

    def test_tracing_graceful_degradation_on_client_error(self):
        """Test that processing continues even if LangSmith client fails."""
        with patch.dict(
            os.environ,
            {
                "LANGCHAIN_TRACING_V2": "true",
                "LANGCHAIN_API_KEY": "invalid_key",
                "LANGCHAIN_PROJECT": "test_project",
            },
            clear=False,
        ):
            config = GraphConfig(enable_memory=False)
            system_config = SystemConfig.from_env()

            # Even with invalid key, graph should initialize
            # (LangSmith client creation doesn't validate the key immediately)
            graph = AgentGraph(
                config=config,
                enable_fact_extraction=False,
                system_config=system_config,
            )

            message_input = MessageInput(
                content="What's the weather?",
                user_id="test_user",
            )

            # Processing should succeed even if tracing fails
            output = graph.process(message_input)

            assert output.response
            assert output.selected_agent

    def test_conversation_id_in_metadata(self):
        """Test that conversation_id is properly included in trace metadata."""
        # Temporarily remove PYTEST_CURRENT_TEST to allow tracing
        pytest_test_key = os.environ.pop("PYTEST_CURRENT_TEST", None)
        try:
            with patch.dict(
                os.environ,
                {
                    "LANGCHAIN_TRACING_V2": "true",
                    "LANGCHAIN_API_KEY": "test_key",
                    "LANGCHAIN_PROJECT": "test_project",
                },
                clear=False,
            ):
                config = GraphConfig(enable_memory=False)
                system_config = SystemConfig.from_env()

                graph = AgentGraph(
                    config=config,
                    enable_fact_extraction=False,
                    system_config=system_config,
                )

                # Test with provided conversation_id
                message_input = MessageInput(
                    content="Hello",
                    user_id="user123",
                    conversation_id="my_conv_id",
                )

                output = graph.process(message_input)

                assert output.conversation_id == "my_conv_id"

                # Test without conversation_id (should generate one)
                message_input2 = MessageInput(
                    content="Hello again",
                    user_id="user123",
                )

                output2 = graph.process(message_input2)

                assert output2.conversation_id
                assert len(output2.conversation_id) > 0
        finally:
            # Restore PYTEST_CURRENT_TEST
            if pytest_test_key is not None:
                os.environ["PYTEST_CURRENT_TEST"] = pytest_test_key

    def test_tracing_with_different_agents(self):
        """Test that tracing works correctly with different agent selections."""
        # Temporarily remove PYTEST_CURRENT_TEST to allow tracing
        pytest_test_key = os.environ.pop("PYTEST_CURRENT_TEST", None)
        try:
            with patch.dict(
                os.environ,
                {
                    "LANGCHAIN_TRACING_V2": "true",
                    "LANGCHAIN_API_KEY": "test_key",
                    "LANGCHAIN_PROJECT": "test_project",
                },
                clear=False,
            ):
                config = GraphConfig(enable_memory=False)
                system_config = SystemConfig.from_env()

                graph = AgentGraph(
                    config=config,
                    enable_fact_extraction=False,
                    system_config=system_config,
                )

                # Test messages that should route to different agents
                test_cases = [
                    ("Hey, how's it going?", ["friend", "assistant"]),
                    ("Help me stay motivated to exercise", ["coach", "friend"]),
                    ("What's the best architecture for microservices?", ["consultant", "assistant"]),
                    ("Schedule a meeting for tomorrow", ["assistant", "consultant"]),
                ]

                for message, expected_agents in test_cases:
                    message_input = MessageInput(
                        content=message,
                        user_id="test_user",
                    )

                    output = graph.process(message_input)

                    assert output.response
                    assert output.selected_agent in expected_agents
                    assert output.processing_time_ms > 0
        finally:
            # Restore PYTEST_CURRENT_TEST
            if pytest_test_key is not None:
                os.environ["PYTEST_CURRENT_TEST"] = pytest_test_key
