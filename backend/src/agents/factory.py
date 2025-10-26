"""Agent factory for creating and managing agent instances."""

import inspect
from typing import Any

from src.config import SystemConfig

from .assistant import AssistantAgent
from .base import AgentNode
from .coach import CoachAgent
from .consultant import ConsultantAgent
from .fact_extractor import FactExtractionAgent
from .friend import FriendAgent


class AgentFactory:
    """Factory for creating and managing agent instances."""

    _agent_registry: dict[str, type[AgentNode]] = {
        "friend": FriendAgent,
        "coach": CoachAgent,
        "consultant": ConsultantAgent,
        "assistant": AssistantAgent,
        "fact_extractor": FactExtractionAgent,
    }

    _model_fields: dict[str, str] = {
        "friend": "friend_model",
        "coach": "coach_model",
        "consultant": "consultant_model",
        "assistant": "assistant_model",
        "fact_extractor": "fact_extractor_model",
    }

    @classmethod
    def create_agent(
        cls,
        agent_type: str,
        config: SystemConfig | None = None,
        llm: Any | None = None,
    ) -> AgentNode:
        """
        Create an agent instance.

        Args:
            agent_type: Type of agent to create
            llm: Optional LLM instance to use

        Returns:
            AgentNode instance

        Raises:
            ValueError: If agent type is not registered
        """
        if agent_type not in cls._agent_registry:
            raise ValueError(f"Unknown agent type: {agent_type}")

        config = config or SystemConfig.from_env()
        agent_class = cls._agent_registry[agent_type]
        model_attr = cls._model_fields.get(agent_type)
        model_value = getattr(config, model_attr, None) if model_attr else None

        signature = inspect.signature(agent_class)
        kwargs: dict[str, Any] = {}
        if llm is not None and "llm" in signature.parameters:
            kwargs["llm"] = llm
        if model_value is not None and "model" in signature.parameters:
            kwargs["model"] = model_value

        try:
            return agent_class(**kwargs)
        except TypeError:
            # Final fallback for unexpected signatures
            return agent_class()

    @classmethod
    def register_agent(cls, agent_type: str, agent_class: type[AgentNode]) -> None:
        """
        Register a new agent type.

        Args:
            agent_type: Name of the agent type
            agent_class: Agent class to register
        """
        cls._agent_registry[agent_type] = agent_class

    @classmethod
    def get_available_agents(cls) -> list[str]:
        """Get list of available agent types."""
        return list(cls._agent_registry.keys())

    @classmethod
    def create_all_agents(
        cls,
        agent_types: list[str] | None = None,
        config: SystemConfig | None = None,
        llm: Any | None = None,
    ) -> dict[str, AgentNode]:
        """
        Create multiple agents.

        Args:
            agent_types: List of agent types to create, or None for all
            llm: Optional LLM instance to use

        Returns:
            Dictionary mapping agent names to instances
        """
        if agent_types is None:
            agent_types = cls.get_available_agents()

        config = config or SystemConfig.from_env()

        agents = {}
        for agent_type in agent_types:
            agents[agent_type] = cls.create_agent(agent_type, config=config, llm=llm)

        return agents
