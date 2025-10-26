"""Fact updater agent for validating and updating existing facts based on new information."""

import json
import logging
import re
from datetime import UTC, datetime
from typing import Any

from pydantic import BaseModel, Field

from .llm_stub import StubLLM
from .message_utils import HumanMessage, SystemMessage

logger = logging.getLogger(__name__)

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


class FactUpdateAction(BaseModel):
    """Action to take for a fact update."""

    action: str = Field(
        description="Action type: 'update', 'deprecate', 'flag_conflict', 'no_action', or 'merge'"
    )
    existing_fact_key: str = Field(description="Key of the existing fact")
    new_fact_key: str | None = Field(
        default=None, description="Key of the new fact (if applicable)"
    )
    updated_value: str | None = Field(
        default=None, description="Updated fact value (if action is 'update' or 'merge')"
    )
    confidence_adjustment: float = Field(
        default=0.0,
        description="Adjustment to confidence score (-1.0 to 1.0)",
    )
    reasoning: str = Field(description="Reasoning for the action")


class FactUpdateResult(BaseModel):
    """Result of fact update analysis."""

    actions: list[FactUpdateAction] = Field(default_factory=list)
    analysis_summary: str = Field(description="Summary of the analysis")


class FactUpdaterAgent(AgentNode):
    """
    Agent specialized in validating and updating existing facts.

    This agent compares newly extracted facts with existing retrieved facts to:
    - Detect contradictions and conflicts
    - Identify updates to existing information
    - Flag outdated or invalid facts
    - Suggest fact merging when appropriate
    """

    def __init__(self, llm: Any | None = None, model: str | None = None):
        """
        Initialize the fact updater agent.

        Args:
            llm: Language model to use (defaults to ChatOpenAI)
            model: Model name to use for the LLM
        """
        super().__init__()
        if llm is not None:
            self.llm = llm
        elif ChatOpenAI is not None:
            self.llm = ChatOpenAI(
                model=model or "gpt-4o-mini",
                temperature=0.1,  # Low temperature for consistent analysis
            )
        elif self.allow_llm_fallback:
            self.llm = StubLLM('{"actions": [], "analysis_summary": "Stub response"}')
        else:
            raise RuntimeError(
                "ChatOpenAI dependency is unavailable for FactUpdaterAgent and fallbacks are disabled"
            )

    @traceable(name="fact_updater_llm", run_type="llm")
    def _analyze_fact_updates(
        self,
        extracted_facts: list[dict[str, Any]],
        retrieved_facts: list[dict[str, Any]],
        context: dict[str, Any] | None = None,
    ) -> FactUpdateResult:
        """
        Analyze extracted facts against retrieved facts to determine updates.

        Args:
            extracted_facts: Newly extracted facts from current conversation
            retrieved_facts: Existing facts retrieved from database
            context: Additional context

        Returns:
            FactUpdateResult with recommended actions
        """
        if not retrieved_facts:
            return FactUpdateResult(
                actions=[],
                analysis_summary="No existing facts to check - skipping update analysis",
            )

        # Build context
        context_info = ""
        if context and "conversation_history" in context:
            history = context["conversation_history"][-3:]  # Last 3 messages
            context_info = "\n".join(
                [f"{msg['role']}: {msg['content']}" for msg in history]
            )

        system_prompt = """You are a fact validation specialist. Your job is to compare newly extracted facts with existing facts to determine if updates are needed.

For each pair of related facts (same fact_type and similar fact_key), determine:

1. **Contradiction**: New fact directly contradicts existing fact
   - Action: 'deprecate' the old fact (mark it as outdated)
   - Example: Old: "age: 25", New: "age: 26" → deprecate old, keep new

2. **Update**: New fact provides updated information
   - Action: 'update' the existing fact with new value
   - Example: Old: "location: New York", New: "location: Los Angeles" → update

3. **Refinement**: New fact adds details or refines existing fact
   - Action: 'merge' - combine both facts
   - Example: Old: "occupation: engineer", New: "occupation: software engineer" → merge

4. **Conflict**: Facts seem contradictory but unclear which is correct
   - Action: 'flag_conflict' for manual review
   - Adjust confidence down on both facts

5. **No Action**: Facts are compatible or unrelated
   - Action: 'no_action'

Output JSON format:
{
    "actions": [
        {
            "action": "update|deprecate|flag_conflict|no_action|merge",
            "existing_fact_key": "key_of_existing_fact",
            "new_fact_key": "key_of_new_fact",
            "updated_value": "new value if updating/merging",
            "confidence_adjustment": 0.1,  // -1.0 to 1.0
            "reasoning": "Why this action was chosen"
        }
    ],
    "analysis_summary": "Brief summary of findings"
}

Important:
- Be conservative - only flag clear contradictions
- Consider temporal context (age can increase, location can change)
- Prefer 'update' over 'deprecate' when information has naturally evolved
- Use 'merge' when new fact provides complementary details
"""

        # Build the prompt based on whether we have extracted facts
        if extracted_facts:
            facts_section = f"""**Newly Extracted Facts (from current conversation):**
{json.dumps(extracted_facts, indent=2)}

Compare the newly extracted facts with existing facts and recommend actions."""
        else:
            facts_section = """**Newly Extracted Facts (from current conversation):**
None - No new facts were extracted from the message.

However, check if the user's message contradicts any existing facts even without explicit fact extraction.
For example, if the user says "I'm full of dopamine" and there's an existing fact about "dopamine_deficit",
that's a contradiction that should be flagged or deprecated."""

        user_prompt = f"""Analyze existing facts against the current message:

**Existing Facts (from database):**
{json.dumps(retrieved_facts, indent=2)}

{facts_section}

**Conversation Context:**
{context_info if context_info else "No additional context"}

Analyze and recommend actions for fact updates."""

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

                # Validate and create FactUpdateAction objects
                actions = []
                for action_data in result.get("actions", []):
                    try:
                        action = FactUpdateAction(**action_data)
                        actions.append(action)
                    except Exception as e:
                        logger.warning(f"Failed to parse action: {e}", exc_info=True)

                return FactUpdateResult(
                    actions=actions,
                    analysis_summary=result.get("analysis_summary", "No summary"),
                )

        except Exception as e:
            if not self.allow_llm_fallback:
                raise RuntimeError(
                    "FactUpdaterAgent failed to reach the language model"
                ) from e
            logger.error(f"Fact update analysis failed: {e}", exc_info=True)

        # Return empty result on failure
        return FactUpdateResult(actions=[], analysis_summary="Analysis failed")

    @traceable(name="fact_updater_process", run_type="chain")
    def process(
        self, message: str, context: dict[str, Any] | None = None
    ) -> AgentResponse:
        """
        Process fact updates by comparing extracted and retrieved facts.

        Args:
            message: The user message (not directly used, but required by interface)
            context: Context containing 'extracted_facts' and 'retrieved_facts'

        Returns:
            AgentResponse with update actions in metadata
        """
        context = context or {}
        extracted_facts = context.get("extracted_facts", [])
        retrieved_facts = context.get("retrieved_facts", [])

        # Analyze facts for updates
        update_result = self._analyze_fact_updates(
            extracted_facts, retrieved_facts, context
        )

        # Prepare response
        num_actions = len(update_result.actions)

        if num_actions > 0:
            action_summary = f"Recommended {num_actions} fact update action(s):\n"
            for action in update_result.actions:
                action_summary += (
                    f"- {action.action.upper()}: {action.existing_fact_key} "
                    f"({action.reasoning})\n"
                )
        else:
            action_summary = "No fact updates needed - all facts are consistent."

        return AgentResponse(
            content=action_summary,
            agent_name="fact_updater",
            metadata={
                "actions": [action.model_dump() for action in update_result.actions],
                "action_count": num_actions,
                "analysis_summary": update_result.analysis_summary,
                "extracted_facts_count": len(extracted_facts),
                "retrieved_facts_count": len(retrieved_facts),
            },
            timestamp=datetime.now(UTC),
        )

    @traceable(name="fact_updater_aprocess", run_type="chain")
    async def aprocess(
        self, message: str, context: dict[str, Any] | None = None
    ) -> AgentResponse:
        """
        Async version of process.

        Args:
            message: The user message
            context: Additional context

        Returns:
            AgentResponse with update actions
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
        return "Fact validation is currently analyzing for updates."
