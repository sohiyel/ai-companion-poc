"""Router agent for directing messages to appropriate specialist agents."""

import json
import os
import re
from typing import Any

from pydantic import BaseModel, Field

from .llm_stub import StubLLM
from .message_utils import HumanMessage, SystemMessage

try:  # pragma: no cover - optional dependency
    from langchain_openai import ChatOpenAI  # type: ignore
except Exception:  # pragma: no cover - optional dependency
    ChatOpenAI = None


class RoutingDecision(BaseModel):
    """Decision made by the router."""

    agent: str = Field(..., description="Selected agent to handle the message")
    confidence: float = Field(
        ..., ge=0.0, le=1.0, description="Confidence in the routing decision"
    )
    reasoning: str = Field(..., description="Reasoning behind the decision")
    context_considered: bool = Field(
        default=False, description="Whether context was used in decision"
    )


class RouterAgent:
    """Agent responsible for routing messages to appropriate specialist agents."""

    def __init__(
        self,
        llm: Any | None = None,
        history_length: int = 3,
        model: str | None = None,
        allow_fallback: bool | None = None,
    ) -> None:
        """Initialize the router agent."""
        self._available_agents: list[str] = [
            "friend",
            "coach",
            "consultant",
            "assistant",
        ]
        self._agent_descriptions: dict[str, str] = {
            "friend": "Handles casual conversation, emotional support, and friendly chat",
            "coach": "Provides motivation, goal-setting, and personal development guidance",
            "consultant": "Offers professional advice, analysis, and technical expertise",
            "assistant": "Helps with tasks, organization, scheduling, and practical assistance",
        }
        self._custom_agents: dict[str, str] = {}
        self.history_length = history_length if history_length >= 0 else 0

        self._allow_fallback = self._determine_fallback_policy(allow_fallback)

        # Initialize LLM for routing decisions (can be mocked for tests)
        if llm is not None:
            self.llm = llm
        elif ChatOpenAI is not None:
            selected_model = model or "gpt-4o-mini"
            self.llm = ChatOpenAI(temperature=0, model=selected_model)
        elif self._allow_fallback:
            self.llm = StubLLM(
                '{"agent": "assistant", "confidence": 0.5, "reasoning": "fallback"}'
            )
        else:
            raise RuntimeError(
                "ChatOpenAI dependency is unavailable for RouterAgent and fallbacks are disabled"
            )
        self._system_prompt = self._create_system_prompt()

        if isinstance(self.llm, StubLLM) and not self._allow_fallback:
            raise RuntimeError(
                "RouterAgent initialized with stub LLM while fallbacks are disabled"
            )

    @staticmethod
    def _determine_fallback_policy(explicit: bool | None) -> bool:
        """Determine whether keyword fallbacks are allowed."""
        if explicit is not None:
            return explicit

        explicit_flag = os.getenv("ALLOW_ROUTER_FALLBACK")
        if explicit_flag is not None:
            return explicit_flag.lower() == "true"

        skip_check = os.getenv("SKIP_OPENAI_CONNECTIVITY_CHECK", "false")
        return skip_check.lower() == "true"

    def _build_conversation_context(
        self, message: str, context: dict[str, Any] | None
    ) -> list[str]:
        """Build list of conversation lines to provide to the router LLM."""
        conversation_lines: list[str] = []

        if context and self.history_length > 0:
            history = context.get("conversation_history", []) or []
            if history:
                recent_history = history[-self.history_length :]
                for entry in recent_history:
                    content = (entry.get("content") or "").strip()
                    if not content:
                        continue
                    role = entry.get("role", "user")
                    if role == "assistant":
                        agent_name = entry.get("agent")
                        speaker = agent_name.capitalize() if agent_name else "Assistant"
                    else:
                        speaker = "User"
                    conversation_lines.append(f"{speaker}: {content}")

        trimmed_message = message.strip()
        if trimmed_message:
            conversation_lines.append(f"User: {trimmed_message}")

        return conversation_lines

    def _build_human_prompt(self, conversation_lines: list[str]) -> str:
        """Create prompt text for the LLM call."""
        conversation_text = (
            "\n".join(conversation_lines)
            if conversation_lines
            else "(No prior context)"
        )
        agents_list = ", ".join(self.available_agents)
        return (
            "Conversation context:\n"
            f"{conversation_text}\n\n"
            "Determine which agent should respond next. Output JSON with keys 'agent', "
            "'confidence', and 'reasoning'. The agent must be one of: "
            f"{agents_list}."
        )

    def _create_system_prompt(self) -> str:
        """Create the system prompt for routing."""
        agents_info = "\n".join(
            [
                f"- {name}: {desc}"
                for name, desc in {
                    **self._agent_descriptions,
                    **self._custom_agents,
                }.items()
            ]
        )

        return (
            "You are a routing agent that decides which specialist agent should handle a "
            "user's message. Consider the conversation context that will be provided, "
            "which may include up to the configured number of recent messages."
            "\n\nAvailable agents:\n"
            f"{agents_info}\n\n"
            "Respond with a JSON object containing the keys 'agent', 'confidence', and "
            "'reasoning'. Confidence must be between 0 and 1. The agent value must be one "
            "of the available agents listed above."
        )

    @property
    def available_agents(self) -> list[str]:
        """Get list of available agents."""
        return self._available_agents + list(self._custom_agents.keys())

    def add_agent(self, name: str, description: str) -> None:
        """Add a custom agent to the router."""
        self._custom_agents[name] = description
        self._system_prompt = self._create_system_prompt()

    def _extract_json_from_response(self, content: str) -> dict[str, Any]:
        """
        Extract JSON from LLM response, handling markdown code blocks.

        Args:
            content: Raw response content from LLM

        Returns:
            Parsed JSON dictionary

        Raises:
            json.JSONDecodeError: If JSON parsing fails after extraction
        """
        content = content.strip()

        # Try parsing directly first (most common case)
        if content.startswith("{"):
            try:
                return json.loads(content)
            except json.JSONDecodeError:
                pass  # Continue to code block extraction

        # Handle markdown code blocks with language specifier
        # Matches: ```json\n{...}\n``` or ```JSON\n{...}\n```
        json_block_match = re.search(
            r"```(?:json|JSON)\s*\n(.*?)\n```", content, re.DOTALL
        )
        if json_block_match:
            return json.loads(json_block_match.group(1).strip())

        # Handle generic code blocks
        # Matches: ```\n{...}\n```
        generic_block_match = re.search(r"```\s*\n(.*?)\n```", content, re.DOTALL)
        if generic_block_match:
            extracted = generic_block_match.group(1).strip()
            # Verify it looks like JSON before parsing
            if extracted.startswith("{"):
                return json.loads(extracted)

        # Handle inline code blocks (backticks)
        # Matches: `{...}`
        inline_match = re.search(r"`(\{.*?\})`", content, re.DOTALL)
        if inline_match:
            return json.loads(inline_match.group(1).strip())

        # Last resort: try to find JSON object anywhere in the text
        json_match = re.search(r"\{[^}]*\}", content, re.DOTALL)
        if json_match:
            return json.loads(json_match.group(0))

        # If all else fails, raise error with helpful message
        raise json.JSONDecodeError(
            f"Could not extract JSON from response: {content[:100]}...",
            content,
            0,
        )

    def _analyze_message_patterns(self, message: str) -> dict[str, float]:
        """Analyze message patterns for routing hints."""
        message_lower = message.lower()
        scores = {
            "friend": 0.0,
            "coach": 0.0,
            "consultant": 0.0,
            "assistant": 0.0,
        }

        # Coach patterns (check first for motivation-related keywords)
        coach_patterns = [
            r"\b(motivat|goal|achieve|improve|focus|productiv|habit|fitness|workout|exercise|progress)\b",
            r"\b(help me.*(?:start|begin|improve)|inspire|encourage|push|challenge)\b",
            r"\b(dream|aspiration|potential|growth|develop|journey)\b",
        ]

        # Friend patterns (more casual conversation)
        friend_patterns = [
            r"\b(hi|hey|hello|chat|talk|feel|feeling|lonely|sad|happy|excited)\b",
            r"\b(how are you|how's it going|what's up|how's your day)\b",
            r"\b(movie|music|hobby|fun|joke|story)\b",
            r"\b(love|relationship|friendship|emotion|personal|deep conversation|share|connect)\b",
            r"\b(tell me about|discuss|talk about)\b",
        ]

        # Consultant patterns
        consultant_patterns = [
            r"\b(advice|analyze|strategy|approach|best practice)\b",
            r"\b(business|technical|professional|architecture|system)\b",
            r"\b(evaluate|assess|review|recommend|solution)\b",
        ]

        # Assistant patterns
        assistant_patterns = [
            r"\b(schedule|organize|list|task|remind|email|document)\b",
            r"\b(help me (?:with|create|write|organize|schedule)|assist.*(?:task|work|project)|summarize)\b",
            r"\b(meeting|appointment|todo|plan|calendar)\b",
        ]

        # Calculate scores (check coach patterns first as they're often more specific)
        for pattern in coach_patterns:
            if re.search(pattern, message_lower):
                scores["coach"] += 0.4

        for pattern in consultant_patterns:
            if re.search(pattern, message_lower):
                scores["consultant"] += 0.35

        for pattern in assistant_patterns:
            if re.search(pattern, message_lower):
                scores["assistant"] += 0.35

        for pattern in friend_patterns:
            if re.search(pattern, message_lower):
                scores["friend"] += 0.3

        # Normalize scores
        max_score = max(scores.values()) if max(scores.values()) > 0 else 1.0
        for key in scores:
            scores[key] = min(scores[key] / max_score, 1.0) if max_score > 0 else 0.25

        return scores

    def route(
        self, message: str, context: dict[str, Any] | None = None
    ) -> RoutingDecision:
        """Route the message to the appropriate agent."""
        if not message or not message.strip():
            return RoutingDecision(
                agent="assistant",
                confidence=0.5,
                reasoning="Empty message, defaulting to assistant",
                context_considered=False,
            )

        conversation_lines = self._build_conversation_context(message, context)
        human_prompt = self._build_human_prompt(conversation_lines)
        context_considered = bool(
            context
            and (context.get("conversation_history") or context.get("previous_agent"))
        )

        if isinstance(self.llm, StubLLM):
            agent, confidence, reasoning = self._fallback_routing(message, context)
        else:
            response = None
            try:
                messages = [
                    SystemMessage(content=self._system_prompt),
                    HumanMessage(content=human_prompt),
                ]
                response = self.llm.invoke(messages)

                # Handle empty response
                if not response or not response.content:
                    raise ValueError(f"Empty response from LLM: {response}")

                # Extract JSON from potential markdown code blocks
                result = self._extract_json_from_response(response.content)

                agent = result.get("agent")
                confidence = float(result.get("confidence", 0.7))
                reasoning = result.get(
                    "reasoning", "Selected based on conversation context"
                )

                if agent not in self.available_agents:
                    raise ValueError("Invalid agent returned from LLM")
            except Exception as exc:
                if not self._allow_fallback:
                    print(f"Router error details: {type(exc).__name__}: {exc}")
                    if response and hasattr(response, 'content'):
                        print(f"Response content: {repr(response.content[:200])}")
                    raise RuntimeError(
                        "RouterAgent failed to reach the language model"
                    ) from exc
                agent, confidence, reasoning = self._fallback_routing(message, context)

        return RoutingDecision(
            agent=agent,
            confidence=min(max(confidence, 0.0), 1.0),
            reasoning=reasoning,
            context_considered=context_considered,
        )

    def _fallback_routing(
        self, message: str, context: dict[str, Any] | None
    ) -> tuple[str, float, str]:
        """Fallback routing using keyword heuristics when LLM routing fails."""
        pattern_scores = self._analyze_message_patterns(message)
        agent = max(pattern_scores, key=pattern_scores.get)
        confidence = pattern_scores[agent]
        reasoning = "Fallback routing using keyword heuristics"

        previous_agent = (context or {}).get("previous_agent")
        if previous_agent and previous_agent in self.available_agents:
            agent = previous_agent
            reasoning += f"; continuing with previous agent {previous_agent}"

        if confidence <= 0:
            confidence = 0.5

        return agent, confidence, reasoning

    async def aroute(
        self, message: str, context: dict[str, Any] | None = None
    ) -> RoutingDecision:
        """
        Async version of route method.

        Args:
            message: The user's message
            context: Optional conversation context

        Returns:
            RoutingDecision with the selected agent and confidence
        """
        # For now, just call the sync version
        # In production, this would use async LLM calls
        return self.route(message, context)
