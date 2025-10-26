"""Fact extraction agent for identifying and storing user facts with confidence scores."""

import json
import re
from datetime import UTC, datetime
from typing import Any

from pydantic import BaseModel, Field

from .llm_stub import StubLLM
from .message_utils import HumanMessage, SystemMessage

try:  # pragma: no cover - optional dependency
    from langchain_openai import ChatOpenAI  # type: ignore
except Exception:  # pragma: no cover - optional dependency
    ChatOpenAI = None

from src.agents.base import AgentNode, AgentResponse

try:  # pragma: no cover - optional dependency
    from langsmith.run_helpers import traceable  # type: ignore
except Exception:  # pragma: no cover - optional dependency
    # Fallback decorator if langsmith not available
    def traceable(name=None, run_type=None):  # type: ignore
        def decorator(func):  # type: ignore
            return func

        return decorator


class ExtractedFact(BaseModel):
    """Model for an extracted fact."""

    fact_type: str = Field(
        description="Type: demographics, preferences, personality, or context"
    )
    fact_category: str | None = Field(
        default=None, description="Subcategory within type"
    )
    fact_key: str = Field(description="Key identifier for the fact")
    fact_value: str = Field(description="The actual fact content")
    confidence_score: float = Field(
        ge=0.0, le=1.0, description="Confidence score from 0.0 to 1.0"
    )
    reasoning: str = Field(description="Reasoning for the confidence score")


class FactExtractionResult(BaseModel):
    """Result of fact extraction."""

    facts: list[ExtractedFact] = Field(default_factory=list)
    conversation_context: str = Field(description="Summary of conversation context")


class FactExtractionAgent(AgentNode):
    """
    Agent specialized in extracting facts about users from conversations.

    This agent analyzes conversation messages to identify facts about the user,
    categorizes them, and assigns confidence scores based on the clarity and
    consistency of the information.
    """

    def __init__(self, llm: Any | None = None, model: str | None = None):
        """
        Initialize the fact extraction agent.

        Args:
            llm: Language model to use (defaults to ChatOpenAI)
        """
        super().__init__()
        if llm is not None:
            self.llm = llm
        elif ChatOpenAI is not None:
            self.llm = ChatOpenAI(
                model=model or "gpt-4o-mini",
                temperature=0.1,  # Low temperature for consistent extraction
            )
        elif self.allow_llm_fallback:
            self.llm = StubLLM("{}")
        else:
            raise RuntimeError(
                "ChatOpenAI dependency is unavailable for FactExtractionAgent and fallbacks are disabled"
            )

    @traceable(name="fact_extraction_llm", run_type="llm")
    def _extract_facts_from_message(
        self, message: str, context: dict[str, Any] | None = None
    ) -> FactExtractionResult:
        """
        Extract facts from a single message using LLM.

        Args:
            message: The user message to analyze
            context: Conversation context

        Returns:
            Extracted facts with confidence scores
        """
        # Build conversation history context
        history_context = ""
        if context and "conversation_history" in context:
            history = context["conversation_history"][-5:]  # Last 5 messages
            history_context = "\n".join(
                [f"{msg['role']}: {msg['content']}" for msg in history]
            )

        system_prompt = """You are a fact extraction specialist. Your job is to identify facts about the user from their messages.

Categories of facts to extract:
1. demographics: Age, location, occupation, education, family status
2. preferences: Likes, dislikes, hobbies, interests, favorites
3. personality: Traits, values, beliefs, communication style
4. context: Current situation, goals, challenges, needs

For each fact, provide:
- A clear key (e.g., "favorite_color", "occupation", "personality_trait_organized")
- The fact value
- A confidence score (0.0 to 1.0) based on:
  * 0.8-1.0: Explicitly stated facts
  * 0.5-0.8: Strongly implied facts
  * 0.3-0.5: Inferred with some uncertainty
  * 0.1-0.3: Weakly inferred

Output JSON format:
{
    "facts": [
        {
            "fact_type": "preferences",
            "fact_category": "food",
            "fact_key": "favorite_cuisine",
            "fact_value": "Italian",
            "confidence_score": 0.9,
            "reasoning": "User explicitly stated they love Italian food"
        }
    ],
    "conversation_context": "Brief summary of the conversation"
}

Only extract facts that are about the USER, not about other topics or people.
Be conservative with confidence scores - only use high confidence for clear statements."""

        user_prompt = f"""Analyze this message and extract facts about the user:

Current message: {message}

Previous conversation context:
{history_context if history_context else "No previous context"}

Extract all identifiable facts about the user."""

        try:
            messages = [
                SystemMessage(content=system_prompt),
                HumanMessage(content=user_prompt),
            ]

            response = self.llm.invoke(messages)

            # Parse the response
            content = response.content.strip()

            # Extract JSON from the response
            json_match = re.search(r"\{.*\}", content, re.DOTALL)
            if json_match:
                json_str = json_match.group()
                result = json.loads(json_str)

                # Validate and create ExtractedFact objects
                facts = []
                for fact_data in result.get("facts", []):
                    try:
                        fact = ExtractedFact(**fact_data)
                        facts.append(fact)
                    except Exception as e:
                        print(f"Failed to parse fact: {e}")

                return FactExtractionResult(
                    facts=facts,
                    conversation_context=result.get(
                        "conversation_context", "No context"
                    ),
                )

        except Exception as e:
            if not self.allow_llm_fallback:
                raise RuntimeError(
                    "FactExtractionAgent failed to reach the language model"
                ) from e
            print(f"Fact extraction failed: {e}")

        # Return empty result on failure
        return FactExtractionResult(facts=[], conversation_context="")

    def _apply_heuristic_extraction(self, message: str) -> list[ExtractedFact]:
        """
        Apply heuristic rules for common fact patterns.

        Args:
            message: The message to analyze

        Returns:
            List of extracted facts from heuristics
        """
        facts = []
        message_lower = message.lower()

        # Age patterns
        age_pattern = r"i(?:'m| am) (\d{1,3})(?: years old)?"
        age_match = re.search(age_pattern, message_lower)
        if age_match:
            facts.append(
                ExtractedFact(
                    fact_type="demographics",
                    fact_key="age",
                    fact_value=age_match.group(1),
                    confidence_score=0.9,
                    reasoning="Explicitly stated age",
                )
            )

        # Location patterns
        location_patterns = [
            r"i live in ([a-zA-Z\s]+)",
            r"i'm from ([a-zA-Z\s]+)",
            r"based in ([a-zA-Z\s]+)",
        ]
        for pattern in location_patterns:
            match = re.search(pattern, message_lower)
            if match:
                facts.append(
                    ExtractedFact(
                        fact_type="demographics",
                        fact_key="location",
                        fact_value=match.group(1).strip().title(),
                        confidence_score=0.85,
                        reasoning="Stated location",
                    )
                )
                break

        # Preference patterns
        like_patterns = [
            r"i (?:really )?(?:love|like|enjoy) ([a-zA-Z\s]+)",
            r"my favorite (?:thing|hobby|activity) is ([a-zA-Z\s]+)",
        ]
        for pattern in like_patterns:
            matches = re.finditer(pattern, message_lower)
            for match in matches:
                facts.append(
                    ExtractedFact(
                        fact_type="preferences",
                        fact_key=f"likes_{match.group(1).replace(' ', '_')}",
                        fact_value=match.group(1).strip(),
                        confidence_score=0.7,
                        reasoning="Expressed preference",
                    )
                )

        return facts

    @traceable(name="fact_extractor_process", run_type="chain")
    def process(
        self, message: str, context: dict[str, Any] | None = None
    ) -> AgentResponse:
        """
        Process a message to extract facts.

        Args:
            message: The user message to process
            context: Additional context including conversation history

        Returns:
            AgentResponse with extracted facts in metadata
        """
        # Extract facts using LLM
        extraction_result = self._extract_facts_from_message(message, context)

        # Apply heuristic extraction as backup
        heuristic_facts = self._apply_heuristic_extraction(message)

        # Merge facts (prefer LLM facts over heuristics for overlapping signals)
        llm_keys = {f.fact_key for f in extraction_result.facts}
        llm_types = {f.fact_type for f in extraction_result.facts}
        for h_fact in heuristic_facts:
            if h_fact.fact_key in llm_keys:
                continue

            # Avoid adding preference heuristics when LLM already supplied preferences
            if h_fact.fact_type == "preferences" and "preferences" in llm_types:
                continue

            # Allow age as an additional demographic fact, but skip other demographic heuristics
            if (
                h_fact.fact_type == "demographics"
                and h_fact.fact_key != "age"
                and "demographics" in llm_types
            ):
                continue

            extraction_result.facts.append(h_fact)

        # Prepare response
        num_facts = len(extraction_result.facts)

        if num_facts > 0:
            fact_summary = f"Extracted {num_facts} fact(s) from the conversation:\n"
            for fact in extraction_result.facts:
                fact_summary += (
                    f"- {fact.fact_type}/{fact.fact_key}: {fact.fact_value} "
                    f"(confidence: {fact.confidence_score:.2f})\n"
                )
        else:
            fact_summary = "No new facts were extracted from this message."

        return AgentResponse(
            content=fact_summary,
            agent_name="fact_extractor",
            metadata={
                "facts": [fact.model_dump() for fact in extraction_result.facts],
                "fact_count": num_facts,
                "conversation_context": extraction_result.conversation_context,
                "extraction_method": "llm_with_heuristics",
            },
            timestamp=datetime.now(UTC),
        )

    @traceable(name="fact_extractor_aprocess", run_type="chain")
    async def aprocess(
        self, message: str, context: dict[str, Any] | None = None
    ) -> AgentResponse:
        """
        Async version of process.

        Args:
            message: The user message to process
            context: Additional context

        Returns:
            AgentResponse with extracted facts
        """
        # For now, use sync version
        # In production, would use async LLM calls
        return self.process(message, context)

    def get_fallback_response(self) -> str:
        """
        Get a fallback response for testing.

        Returns:
            Fallback message
        """
        return "Fact extraction is currently analyzing conversation patterns."
