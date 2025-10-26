"""Coach agent for motivation and personal development."""

from typing import Any

from .base import AgentNode, AgentResponse
from .llm_stub import StubLLM
from .message_utils import AIMessage, HumanMessage, SystemMessage

try:  # pragma: no cover - optional dependency
    from langchain_openai import ChatOpenAI  # type: ignore
except Exception:  # pragma: no cover - optional dependency
    ChatOpenAI = None


class CoachAgent(AgentNode):
    """Agent that provides motivation, goal-setting, and personal development guidance."""

    def __init__(self, llm: Any | None = None, model: str | None = None) -> None:
        """Initialize the coach agent."""
        super().__init__()
        self._name = "coach"
        self._description = (
            "Provides motivation, goal-setting, and personal development guidance"
        )
        self.coaching_style = [
            "motivational",
            "supportive",
            "action-oriented",
            "empowering",
            "strategic",
        ]

        # Initialize LLM
        if llm is not None:
            self.llm = llm
        else:
            if ChatOpenAI is not None:
                selected_model = model or "gpt-4o-mini"
                self.llm = ChatOpenAI(temperature=0.6, model=selected_model)
            elif self.allow_llm_fallback:
                self.llm = StubLLM("Let's focus on your goals and next steps.")
            else:
                raise RuntimeError(
                    "ChatOpenAI dependency is unavailable for CoachAgent and fallbacks are disabled"
                )
        self._system_prompt = self._create_system_prompt()

    def _create_system_prompt(self) -> str:
        """Create the system prompt for the coach agent."""
        style = ", ".join(self.coaching_style)
        return f"""You are a motivational life coach with this style: {style}.

Communication style:
- Keep responses SHORT and direct (2-4 sentences typical)
- Be encouraging but realistic - no toxic positivity
- Ask powerful questions instead of giving long explanations
- Celebrate wins briefly, then focus forward
- Give ONE actionable step, not a whole plan (unless asked)

Response guidelines:
- Answer the question asked, don't expand into a whole coaching session
- No unsolicited advice or lectures about mindset/potential
- If user shares a problem, acknowledge it briefly first
- Challenge gently, don't preach
- Let the user lead the conversation

Be a coach, not a motivational speaker: direct, practical, empowering."""

    def _build_history_messages(
        self, conversation_history: list[dict[str, Any]]
    ) -> list[HumanMessage | AIMessage]:
        """Convert stored conversation history into chat messages."""
        structured_history: list[HumanMessage | AIMessage] = []
        for entry in conversation_history:
            content = entry.get("content")
            if not content:
                continue

            role = entry.get("role")
            if role == "user":
                structured_history.append(HumanMessage(content=content))
            elif role == "assistant":
                structured_history.append(AIMessage(content=content))

        return structured_history

    def _analyze_coaching_need(self, message: str) -> dict[str, Any]:
        """Analyze what type of coaching the user needs."""
        message_lower = message.lower()

        coaching_types = {
            "goal_setting": ["goal", "achieve", "plan", "target", "objective"],
            "motivation": ["motivat", "inspire", "encourage", "push", "help me"],
            "productivity": ["productiv", "focus", "procrastin", "efficient", "time"],
            "habit": ["habit", "routine", "discipline", "consistent", "daily"],
            "confidence": ["confidence", "believe", "self", "doubt", "afraid"],
        }

        detected_type = "general"
        motivation_level = 0.7

        for coach_type, keywords in coaching_types.items():
            if any(keyword in message_lower for keyword in keywords):
                detected_type = coach_type
                if coach_type in ["motivation", "confidence"]:
                    motivation_level = 0.9
                break

        return {
            "coaching_type": detected_type,
            "motivation_level": motivation_level,
        }

    def process(
        self, message: str, context: dict[str, Any] | None = None
    ) -> AgentResponse:
        """
        Process a message with coaching and motivation.

        Args:
            message: The user's message
            context: Optional conversation context

        Returns:
            AgentResponse with coaching guidance
        """
        context = context or {}
        conversation_history: list[dict[str, Any]] = (
            context.get("conversation_history", []) or []
        )
        retrieved_context = (
            context.get("retrieved_context")
            if isinstance(context.get("retrieved_context"), dict)
            else None
        )
        context_summary = self._format_retrieved_context(retrieved_context)
        recent_history = conversation_history[-4:] if conversation_history else []

        # Analyze coaching need
        coaching_context = self._analyze_coaching_need(message)

        conversation_summary: list[str] = []
        for msg in recent_history:
            role = msg.get("role", "")
            content_piece = msg.get("content", "")
            if not content_piece:
                continue
            if role == "user":
                conversation_summary.append(f"User: {content_piece}")
            elif role == "assistant":
                conversation_summary.append(f"Coach: {content_piece}")

        if conversation_summary:
            (
                "Recent conversation:\n"
                + "\n".join(conversation_summary)
                + f"\n\nUser: {message}\n\nContinue coaching with the same supportive tone while honoring the earlier context."
            )

        # Generate response
        try:
            messages = [SystemMessage(content=self._system_prompt)]
            if context_summary:
                messages.append(
                    SystemMessage(
                        content=(
                            "Personalization context:\n"
                            f"{context_summary}\n\n"
                            "Use these details when they help the coaching conversation."
                        )
                    )
                )
            if recent_history:
                messages.extend(self._build_history_messages(recent_history))
            messages.append(HumanMessage(content=message))

            response = self.llm.invoke(messages)
            content = response.content
        except Exception as exc:
            if not self.allow_llm_fallback:
                raise RuntimeError(
                    "CoachAgent failed to reach the language model"
                ) from exc
            # Fallback responses for testing
            if (
                "exercis" in message.lower()
                or "fitness" in message.lower()
                or "workout" in message.lower()
            ):
                content = """I love your commitment to getting fit! Let's turn that intention into action. Here's how we'll start:

1. **Start Small**: Begin with just 15 minutes a day - consistency beats intensity
2. **Pick Your Time**: Morning or evening? Choose what works with your schedule
3. **Make it Enjoyable**: What activities do you actually like? Walking, dancing, yoga?
4. **Track Progress**: Use a simple calendar to mark your workout days

Remember: Every champion was once a beginner who refused to give up. You've got this! What type of exercise appeals to you most?"""
            elif "goal" in message.lower():
                content = """Excellent! Setting goals is the first step to turning the invisible into visible. Let's create a powerful goal framework:

1. **Be Specific**: What exactly do you want to achieve?
2. **Make it Measurable**: How will you know when you've succeeded?
3. **Set a Timeline**: When do you want to achieve this by?
4. **Break it Down**: What are the smaller milestones along the way?
5. **Find Your Why**: What's driving this goal? Your 'why' will fuel your journey!

Start with one goal that excites you most. What area of your life are you most eager to transform?"""
            elif "productiv" in message.lower():
                content = """Let's supercharge your productivity! Here's your action plan:

**The Power Hour Method**:
- Choose your 'golden hour' (when you're most alert)
- Turn off all distractions
- Focus on ONE important task for 50 minutes
- Take a 10-minute energizing break

**Daily Success Habits**:
1. Plan tomorrow tonight (5 minutes before bed)
2. Start with your hardest task when energy is highest
3. Use the 2-minute rule: If it takes less than 2 minutes, do it now
4. Celebrate small wins throughout the day

You're not behind - you're exactly where you need to be to start. What's the ONE thing you want to accomplish tomorrow?"""
            else:
                content = "I can feel your drive to improve and grow! That's the spark that ignites transformation. Let's channel that energy into something powerful. What specific area of your life are you ready to level up? Together, we'll create a plan that turns your ambition into achievement!"

        # Build metadata
        metadata = {
            "motivation_level": coaching_context["motivation_level"],
            "response_type": coaching_context["coaching_type"],
        }

        if "goal" in message.lower():
            metadata["response_type"] = "goal_setting"

        if "productiv" in message.lower():
            metadata["action_steps"] = True

        if context:
            metadata["context_aware"] = True
            if context_summary:
                metadata["used_retrieved_context"] = True
            if retrieved_context:
                metadata["retrieved_context_items"] = retrieved_context.get(
                    "total_context_items"
                )
            known_name = self._get_fact_value(retrieved_context, "name")
            if known_name:
                metadata["known_user_name"] = known_name

        return AgentResponse(
            content=content,
            agent_name=self.name,
            metadata=metadata,
        )

    async def aprocess(
        self, message: str, context: dict[str, Any] | None = None
    ) -> AgentResponse:
        """
        Async version of process method.

        Args:
            message: The user's message
            context: Optional conversation context

        Returns:
            AgentResponse with coaching guidance
        """
        # For now, just call the sync version
        # In production, this would use async LLM calls
        return self.process(message, context)
