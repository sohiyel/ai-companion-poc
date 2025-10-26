"""Service for automatically generating conversation titles."""

from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage


class TitleGeneratorService:
    """
    Service for generating concise conversation titles.

    Uses an LLM to generate descriptive titles based on the first message
    exchange in a conversation.
    """

    def __init__(self, model_name: str = "gpt-4o-mini"):
        """
        Initialize the title generator service.

        Args:
            model_name: OpenAI model to use for title generation
        """
        self.llm = ChatOpenAI(
            model=model_name,
            temperature=0.3,  # Low temperature for consistent, focused titles
            max_tokens=50,  # Keep titles short
        )
        self._system_prompt = """You are a title generator. Generate a short, descriptive title (3-6 words) for a conversation based on the user's first message and the assistant's response.

Rules:
- Be concise and descriptive
- Capture the main topic or intent
- Use title case
- No quotes or special formatting
- Maximum 6 words
- Focus on the core subject matter

Examples:
User: "I'm feeling anxious about my job interview tomorrow"
Assistant: "That's understandable..."
Title: Job Interview Anxiety Support

User: "Can you help me debug this Python code?"
Assistant: "Sure! Let me take a look..."
Title: Python Code Debugging Help

User: "What's the best way to learn Spanish?"
Assistant: "Great question! There are several effective..."
Title: Learning Spanish Strategies"""

    async def generate_title(self, user_message: str, assistant_response: str) -> str:
        """
        Generate a conversation title based on the first exchange.

        Args:
            user_message: The user's first message
            assistant_response: The assistant's first response

        Returns:
            Generated title (3-6 words, title case)
        """
        try:
            messages = [
                SystemMessage(content=self._system_prompt),
                HumanMessage(
                    content=f"User: {user_message}\nAssistant: {assistant_response}\n\nGenerate a title:"
                ),
            ]

            response = await self.llm.ainvoke(messages)
            title = response.content.strip()

            # Clean up the title
            title = title.strip('"\'')  # Remove quotes if present
            title = " ".join(title.split())  # Normalize whitespace

            # Ensure reasonable length (fallback to truncation)
            if len(title) > 60:
                title = title[:57] + "..."

            return title or "New Conversation"

        except Exception as e:
            print(f"Failed to generate title: {e}")
            # Fallback: use first few words of user message
            return self._fallback_title(user_message)

    def _fallback_title(self, user_message: str) -> str:
        """
        Generate a fallback title from the user's message.

        Args:
            user_message: The user's first message

        Returns:
            Simple title based on message content
        """
        # Take first 40 characters and clean up
        title = user_message[:40].strip()

        # If we cut mid-word, remove the partial word
        if len(user_message) > 40:
            last_space = title.rfind(" ")
            if last_space > 20:  # Ensure we keep a reasonable amount
                title = title[:last_space]
            title += "..."

        return title or "New Conversation"
