"""Base classes and interfaces for agent nodes."""

import os
from abc import ABC, abstractmethod
from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field


class AgentResponse(BaseModel):
    """Response from an agent node."""

    content: str = Field(..., description="The agent's response content")
    agent_name: str = Field(..., description="Name of the responding agent")
    metadata: dict[str, Any] = Field(
        default_factory=dict, description="Additional metadata about the response"
    )
    timestamp: datetime = Field(
        default_factory=datetime.now, description="Response timestamp"
    )


class ConversationState(BaseModel):
    """State of a conversation."""

    messages: list[dict[str, str]] = Field(
        default_factory=list, description="Conversation history"
    )
    current_agent: str | None = Field(None, description="Currently active agent")
    context: dict[str, Any] = Field(
        default_factory=dict, description="Conversation context"
    )
    user_id: str | None = Field(None, description="User identifier")
    conversation_id: str | None = Field(None, description="Conversation identifier")


class AgentNode(ABC):
    """Abstract base class for all agent nodes."""

    def __init__(self) -> None:
        """Initialize the agent node."""
        self._name: str = self.__class__.__name__.lower().replace("agent", "")
        self._description: str = "Base agent node"
        self._allow_llm_fallback: bool = self._determine_fallback_policy()

    @staticmethod
    def _determine_fallback_policy() -> bool:
        """Determine whether LLM fallbacks are allowed in this environment."""
        explicit_flag = os.getenv("ALLOW_AGENT_FALLBACKS")
        if explicit_flag is not None:
            return explicit_flag.lower() == "true"

        # Allow fallbacks automatically when connectivity checks are skipped (tests)
        skip_check = os.getenv("SKIP_OPENAI_CONNECTIVITY_CHECK", "false")
        return skip_check.lower() == "true"

    @property
    def allow_llm_fallback(self) -> bool:
        """Whether this agent is permitted to fallback when LLM calls fail."""
        return self._allow_llm_fallback

    @property
    def name(self) -> str:
        """Get the agent's name."""
        return self._name

    @property
    def description(self) -> str:
        """Get the agent's description."""
        return self._description

    @abstractmethod
    def process(
        self, message: str, context: dict[str, Any] | None = None
    ) -> AgentResponse:
        """
        Process a message and return a response.

        Args:
            message: The input message to process
            context: Optional context for the message

        Returns:
            AgentResponse with the agent's response
        """
        pass

    @abstractmethod
    async def aprocess(
        self, message: str, context: dict[str, Any] | None = None
    ) -> AgentResponse:
        """
        Async version of process method.

        Args:
            message: The input message to process
            context: Optional context for the message

        Returns:
            AgentResponse with the agent's response
        """
        pass

    def _format_retrieved_context(self, retrieved_context: dict[str, Any] | None) -> str:
        """
        Convert retrieved context into a compact, agent-friendly summary string.

        Args:
            retrieved_context: Context dictionary from memory systems

        Returns:
            Human-readable summary or an empty string
        """
        if not retrieved_context or not isinstance(retrieved_context, dict):
            return ""

        sections: list[str] = []

        facts = retrieved_context.get("facts")
        if isinstance(facts, list) and facts:
            sortable_facts = [
                fact
                for fact in facts
                if isinstance(fact, dict) and fact.get("value")
            ]
            sortable_facts.sort(
                key=lambda fact: float(fact.get("confidence") or 0.0), reverse=True
            )
            fact_lines: list[str] = []
            for fact in sortable_facts[:5]:
                category = str(fact.get("category", "")).strip()
                key = str(fact.get("key", "")).strip()
                value = str(fact.get("value", "")).strip()
                if not value:
                    continue
                if category and key and category.lower() != key.lower():
                    label = f"{category} - {key}"
                elif key:
                    label = key
                elif category:
                    label = category
                else:
                    label = str(fact.get("type", "fact")).strip() or "fact"
                fact_lines.append(f"- {label}: {value}")

            if fact_lines:
                sections.append("User Facts:\n" + "\n".join(fact_lines))

        def _summarize_messages(
            messages: list[dict[str, Any]] | None, header: str, limit: int = 2
        ) -> None:
            if not messages:
                return
            lines: list[str] = []
            for message in messages[:limit]:
                if not isinstance(message, dict):
                    continue
                role = str(message.get("role", "user")).strip().capitalize()
                content = str(message.get("content", "")).strip()
                if not content:
                    continue
                lines.append(f"- {role}: {content}")
            if lines:
                sections.append(f"{header}:\n" + "\n".join(lines))

        _summarize_messages(
            retrieved_context.get("short_term_messages"),
            "Recent Short-Term Notes",
        )
        _summarize_messages(
            retrieved_context.get("long_term_messages"),
            "Similar Past Moments",
        )

        return "\n\n".join(sections).strip()

    def _get_fact_value(
        self,
        retrieved_context: dict[str, Any] | None,
        key: str,
        *,
        category: str | None = None,
    ) -> str | None:
        """
        Extract the highest-confidence fact value matching a key/category.

        Args:
            retrieved_context: Context dictionary
            key: Fact key/type/category to match (case-insensitive)
            category: Optional category filter

        Returns:
            The fact value if found, otherwise None
        """
        if not retrieved_context or not isinstance(retrieved_context, dict):
            return None

        facts = retrieved_context.get("facts")
        if not isinstance(facts, list):
            return None

        target_key = key.lower()
        target_category = category.lower() if category else None

        best_value: str | None = None
        best_confidence = -1.0

        for fact in facts:
            if not isinstance(fact, dict):
                continue

            fact_value = fact.get("value")
            if not fact_value:
                continue

            fact_category = str(fact.get("category", "")).lower()
            fact_key = str(fact.get("key", "")).lower()
            fact_type = str(fact.get("type", "")).lower()

            matches_category = (
                target_category is None or fact_category == target_category
            )

            matches_key = (
                fact_key == target_key
                or fact_type == target_key
                or fact_category == target_key
            )

            if not matches_category or not matches_key:
                continue

            confidence = float(fact.get("confidence") or 0.0)
            if confidence > best_confidence:
                best_confidence = confidence
                best_value = str(fact_value)

        return best_value or None
