"""Unit tests for configuration module."""

import os
from unittest.mock import patch

import pytest

from src.config import AgentConfig, SystemConfig


class TestAgentConfig:
    """Test suite for AgentConfig."""

    def test_agent_config_creation(self) -> None:
        """Test creating an AgentConfig."""
        config = AgentConfig(
            name="test_agent",
            description="Test agent description",
            temperature=0.7,
            model="gpt-4",
            enabled=True,
        )

        assert config.name == "test_agent"
        assert config.description == "Test agent description"
        assert config.temperature == 0.7
        assert config.model == "gpt-4"
        assert config.enabled is True

    def test_agent_config_defaults(self) -> None:
        """Test AgentConfig with default values."""
        config = AgentConfig(
            name="default_agent",
            description="Default description",
        )

        assert config.temperature == 0.5
        assert config.model == "gpt-3.5-turbo"
        assert config.enabled is True

    def test_agent_config_temperature_validation(self) -> None:
        """Test temperature validation in AgentConfig."""
        # Valid temperatures
        AgentConfig(name="test", description="test", temperature=0.0)
        AgentConfig(name="test", description="test", temperature=1.0)
        AgentConfig(name="test", description="test", temperature=2.0)

        # Invalid temperatures should raise validation error
        from pydantic import ValidationError

        with pytest.raises(ValidationError):
            AgentConfig(name="test", description="test", temperature=-0.1)

        with pytest.raises(ValidationError):
            AgentConfig(name="test", description="test", temperature=2.1)


class TestSystemConfig:
    """Test suite for SystemConfig."""

    def test_system_config_creation(self) -> None:
        """Test creating a SystemConfig."""
        config = SystemConfig(
            openai_api_key="test-key",
            default_agent="custom_agent",
            enable_memory=False,
            max_conversation_length=50,
        )

        assert config.openai_api_key == "test-key"
        assert config.default_agent == "custom_agent"
        assert config.enable_memory is False
        assert config.max_conversation_length == 50

    def test_system_config_defaults(self) -> None:
        """Test SystemConfig with default values."""
        config = SystemConfig()

        assert config.default_agent == "assistant"
        assert config.enable_memory is True
        assert config.max_conversation_length == 100
        assert config.debug is False
        assert config.log_level == "INFO"

    def test_system_config_default_agents(self) -> None:
        """Test default agents configuration."""
        config = SystemConfig()

        assert "friend" in config.agents
        assert "coach" in config.agents
        assert "consultant" in config.agents
        assert "assistant" in config.agents

        # Check agent configurations
        friend_config = config.agents["friend"]
        assert friend_config.name == "friend"
        assert friend_config.temperature == 0.7
        assert friend_config.enabled is True

        coach_config = config.agents["coach"]
        assert coach_config.name == "coach"
        assert coach_config.temperature == 0.6

        consultant_config = config.agents["consultant"]
        assert consultant_config.name == "consultant"
        assert consultant_config.temperature == 0.3

        assistant_config = config.agents["assistant"]
        assert assistant_config.name == "assistant"
        assert assistant_config.temperature == 0.3

    def test_get_enabled_agents(self) -> None:
        """Test getting enabled agents."""
        config = SystemConfig()
        enabled_agents = config.get_enabled_agents()

        assert "friend" in enabled_agents
        assert "coach" in enabled_agents
        assert "consultant" in enabled_agents
        assert "assistant" in enabled_agents
        assert len(enabled_agents) == 4

    def test_get_enabled_agents_with_disabled(self) -> None:
        """Test getting enabled agents when some are disabled."""
        config = SystemConfig()
        config.agents["friend"].enabled = False
        config.agents["coach"].enabled = False

        enabled_agents = config.get_enabled_agents()

        assert "friend" not in enabled_agents
        assert "coach" not in enabled_agents
        assert "consultant" in enabled_agents
        assert "assistant" in enabled_agents
        assert len(enabled_agents) == 2

    def test_get_agent_config(self) -> None:
        """Test getting specific agent configuration."""
        config = SystemConfig()

        friend_config = config.get_agent_config("friend")
        assert friend_config is not None
        assert friend_config.name == "friend"

        unknown_config = config.get_agent_config("unknown_agent")
        assert unknown_config is None

    @patch.dict(os.environ, {}, clear=True)
    @patch("src.config.load_dotenv")
    def test_from_env_with_empty_environment(self, mock_load_dotenv) -> None:
        """Test creating config from empty environment."""
        mock_load_dotenv.return_value = None  # Don't load .env file
        config = SystemConfig.from_env()

        assert config.openai_api_key is None
        assert config.default_agent == "assistant"
        assert config.enable_memory is True
        assert config.max_conversation_length == 100
        assert config.debug is False
        assert config.log_level == "INFO"

    @patch.dict(
        os.environ,
        {
            "OPENAI_API_KEY": "env-test-key",
            "OPENAI_BASE_URL": "https://api.custom.com",
            "DEFAULT_AGENT": "custom_default",
            "ENABLE_MEMORY": "false",
            "MAX_CONVERSATION_LENGTH": "200",
            "DEBUG": "true",
            "LOG_LEVEL": "DEBUG",
        },
    )
    def test_from_env_with_environment_variables(self) -> None:
        """Test creating config from environment variables."""
        config = SystemConfig.from_env()

        assert config.openai_api_key == "env-test-key"
        assert config.openai_base_url == "https://api.custom.com"
        assert config.default_agent == "custom_default"
        assert config.enable_memory is False
        assert config.max_conversation_length == 200
        assert config.debug is True
        assert config.log_level == "DEBUG"

    @patch.dict(
        os.environ,
        {
            "ENABLE_MEMORY": "TRUE",
            "DEBUG": "FALSE",
        },
    )
    def test_from_env_case_insensitive_booleans(self) -> None:
        """Test boolean environment variables are case insensitive."""
        config = SystemConfig.from_env()

        assert config.enable_memory is True
        assert config.debug is False

    @patch.dict(
        os.environ,
        {
            "ENABLE_MEMORY": "yes",
            "DEBUG": "no",
        },
    )
    def test_from_env_non_standard_boolean_values(self) -> None:
        """Test non-standard boolean values default to False."""
        config = SystemConfig.from_env()

        assert config.enable_memory is False  # "yes" != "true"
        assert config.debug is False  # "no" != "true"

    def test_config_agents_modification(self) -> None:
        """Test modifying agents configuration."""
        config = SystemConfig()

        # Add a new agent
        config.agents["therapist"] = AgentConfig(
            name="therapist",
            description="Mental health support",
            temperature=0.8,
            enabled=False,
        )

        assert "therapist" in config.agents
        assert config.agents["therapist"].enabled is False

        # Therapist should not be in enabled agents
        enabled_agents = config.get_enabled_agents()
        assert "therapist" not in enabled_agents

        # Enable therapist
        config.agents["therapist"].enabled = True
        enabled_agents = config.get_enabled_agents()
        assert "therapist" in enabled_agents
