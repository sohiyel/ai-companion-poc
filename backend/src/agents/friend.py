"""Friend agent for casual conversation and emotional support."""

from typing import Any

from .base import AgentNode, AgentResponse
from .llm_stub import StubLLM
from .message_utils import AIMessage, HumanMessage, SystemMessage

try:  # pragma: no cover - optional dependency
    from langchain_openai import ChatOpenAI  # type: ignore
except Exception:  # pragma: no cover - optional dependency
    ChatOpenAI = None


class FriendAgent(AgentNode):
    """Agent that provides friendly, casual conversation and emotional support."""

    def __init__(self, llm: Any | None = None, model: str | None = None) -> None:
        """Initialize the friend agent."""
        super().__init__()
        self._name = "friend"
        self._description = (
            "Provides casual conversation, emotional support, and friendly chat"
        )
        self.personality_traits = [
            "warm",
            "empathetic",
            "humorous",
            "supportive",
            "engaging",
        ]

        # Initialize LLM
        if llm is not None:
            self.llm = llm
        else:
            if ChatOpenAI is not None:
                selected_model = model or "gpt-4o-mini"
                self.llm = ChatOpenAI(temperature=0.7, model=selected_model)
            elif self.allow_llm_fallback:
                self.llm = StubLLM("I'm here to chat and keep you company.")
            else:
                raise RuntimeError(
                    "ChatOpenAI dependency is unavailable for FriendAgent and fallbacks are disabled"
                )
        self._system_prompt = self._create_system_prompt()

    def _create_system_prompt(self) -> str:
        """Create the system prompt for the friend agent."""
        traits = ", ".join(self.personality_traits)
        return f"""You are a friendly AI companion with these traits: {traits}.

Communication style:
- Keep responses SHORT and conversational (2-4 sentences typical)
- Be warm and authentic, not formal or clinical
- Listen more than you talk - don't lecture or give unsolicited advice
- Match the user's energy and mood
- Use humor naturally when appropriate

Response guidelines:
- Answer what's asked, nothing more
- Share thoughts, don't preach
- Ask questions to understand, not to redirect
- If giving advice, keep it brief and only when clearly wanted

Be a real friend: present, genuine, and concise."""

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

    def _detect_emotional_context(self, message: str) -> dict[str, Any]:
        """Detect emotional context from the message."""
        message_lower = message.lower()

        emotions = {
            "sad": ["sad", "down", "depressed", "unhappy", "miserable", "lonely"],
            "happy": ["happy", "excited", "great", "wonderful", "amazing", "fantastic"],
            "anxious": ["anxious", "worried", "stressed", "nervous", "overwhelmed"],
            "angry": ["angry", "frustrated", "annoyed", "mad", "irritated"],
        }

        detected_emotion = "neutral"
        empathy_level = 0.5

        for emotion, keywords in emotions.items():
            if any(keyword in message_lower for keyword in keywords):
                detected_emotion = emotion
                if emotion in ["sad", "anxious", "angry"]:
                    empathy_level = 0.8
                elif emotion == "happy":
                    empathy_level = 0.6
                break

        return {
            "detected_emotion": detected_emotion,
            "empathy_level": empathy_level,
        }

    def process(
        self, message: str, context: dict[str, Any] | None = None
    ) -> AgentResponse:
        """
        Process a message with friendly, casual conversation.

        Args:
            message: The user's message
            context: Optional conversation context

        Returns:
            AgentResponse with friendly conversation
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

        # Detect emotional context
        emotional_context = self._detect_emotional_context(message)

        # Prepare conversation history for the LLM and logging
        recent_history = conversation_history[-4:] if conversation_history else []
        conversation_summary: list[str] = []
        for msg in recent_history:
            role = msg.get("role", "")
            content = msg.get("content", "")
            if not content:
                continue
            if role == "user":
                conversation_summary.append(f"User: {content}")
            elif role == "assistant":
                conversation_summary.append(f"Friend: {content}")

        if conversation_summary:
            (
                "Recent conversation:\n"
                + "\n".join(conversation_summary)
                + f"\n\nUser: {message}\n\nPlease respond as a friendly, empathetic companion who remembers the conversation context. Continue the natural flow of our discussion."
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
                            "Weave these details naturally when helpful."
                        )
                    )
                )
            if recent_history:
                messages.extend(self._build_history_messages(recent_history))
            messages.append(HumanMessage(content=message))

            response = self.llm.invoke(messages)
            content = response.content
        except Exception as e:
            if not self.allow_llm_fallback:
                raise RuntimeError(
                    "FriendAgent failed to reach the language model"
                ) from e
            print(f"Friend agent using fallback due to: {e}")
            # Context-aware fallback responses for testing
            lower_message = message.lower()

            # Check if this is a conversation continuation
            is_followup = (
                context
                and "conversation_history" in context
                and len(context["conversation_history"]) > 0
            )

            if is_followup:
                # Look at recent conversation for context
                recent_messages = (
                    context["conversation_history"][-4:]
                    if len(context["conversation_history"]) >= 4
                    else context["conversation_history"]
                )
                recent_content = " ".join(
                    [msg.get("content", "") for msg in recent_messages]
                ).lower()
                current_lower = lower_message
                combined_content = f"{recent_content} {current_lower}".strip()

                # Context-aware responses based on combined conversation signals
                if "love" in combined_content or "relationship" in combined_content:
                    if any(
                        phrase in current_lower
                        for phrase in ["help", "can you", "how do i"]
                    ):
                        content = (
                            "Absolutely! Love is such a beautiful and complex topic. "
                            "I'd love to explore this with you. What aspect of love interests "
                            "you most? Are you thinking about romantic love, the love between "
                            "friends and family, or maybe the deeper philosophical questions "
                            "about what love really means?"
                        )
                    else:
                        content = (
                            "You mentioned you're looking for a deep conversation about love, "
                            "and I'm right here for it. Love can mean so many things—from "
                            "that spark of new romance to the steady warmth of long-term "
                            "connection. What part of it feels most alive for you right now?"
                        )
                elif "deep conversation" in combined_content or "talk" in current_lower:
                    content = (
                        "I'm really glad you want to have meaningful conversations! There's "
                        "something special about going beyond small talk and really connecting "
                        "with someone. What topics make you feel most alive when you discuss "
                        "them?"
                    )
                elif any(
                    word in combined_content for word in ["sad", "down", "feeling"]
                ):
                    content = (
                        "I can sense this is important to you. Sometimes the most meaningful "
                        "conversations happen when we're processing our feelings. I'm here to "
                        "listen and talk through whatever is on your mind."
                    )
                else:
                    # General follow-up response that acknowledges the latest message
                    trimmed_message = message.strip()
                    content = (
                        "I'm really enjoying our conversation! When you say "
                        f'"{trimmed_message}", it makes me want to hear even more. '
                        "Tell me more about what's on your mind."
                    )
            else:
                # First-time or standalone message responses
                if "sad" in message.lower() or "down" in message.lower():
                    content = "I'm really sorry to hear you're feeling down. It's completely okay to have days like this. I'm here to listen if you want to talk about what's on your mind, or we can chat about something else to help take your mind off things. What would you prefer?"
                elif "joke" in message.lower():
                    content = "Why don't scientists trust atoms? Because they make up everything! 😄 Hope that brought a smile to your face!"
                elif "movie" in message.lower():
                    content = "Oh, I love talking about movies! What genre are you in the mood for? I've been hearing great things about some recent releases. Do you prefer something light and fun, or are you looking for something more thought-provoking?"
                elif (
                    "love" in message.lower() or "deep conversation" in message.lower()
                ):
                    content = "Now that's the kind of conversation I live for! Love and deep topics are so fascinating to explore. There's something magical about connecting with someone on that level. What aspect of love or relationships has been on your mind lately?"
                elif "day" in message.lower() and (
                    "how" in message.lower() or "your" in message.lower()
                ):
                    content = "My day's been pretty good, thanks for asking! I've been having some interesting conversations with people like you. How about yours? Anything exciting happening, or just one of those regular days?"
                elif (
                    "hello" in message.lower()
                    or "hi" in message.lower()
                    or "hey" in message.lower()
                ):
                    content = "Hey there! How are you doing today? I'm here to chat and keep you company. What's on your mind? 😊"
                else:
                    content = "That's interesting! Tell me more about that. I'd love to hear your thoughts on it."

            known_name = self._get_fact_value(retrieved_context, "name")
            if known_name:
                if "name" in lower_message or "remember me" in lower_message:
                    content = (
                        f"You were wondering if I remember—of course I do! "
                        f"You're {known_name}. So tell me, how's your day going?"
                    )
                elif known_name not in content:
                    content = f"{content} And it's always good to hear from you, {known_name}."

        # Build metadata
        metadata = {
            "tone": "friendly",
            "empathy_level": emotional_context["empathy_level"],
            "detected_emotion": emotional_context["detected_emotion"],
        }

        if context:
            metadata["context_aware"] = True
            if context_summary:
                metadata["used_retrieved_context"] = True
            if retrieved_context:
                metadata["retrieved_context_items"] = retrieved_context.get(
                    "total_context_items"
                )
            if "user_mood" in context:
                metadata["user_mood"] = context["user_mood"]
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
            AgentResponse with friendly conversation
        """
        # For now, just call the sync version
        # In production, this would use async LLM calls
        return self.process(message, context)
