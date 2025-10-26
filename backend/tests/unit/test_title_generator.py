"""Unit tests for TitleGeneratorService."""

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from src.services.title_generator import TitleGeneratorService


class TestTitleGeneratorService:
    """Test suite for TitleGeneratorService."""

    @pytest.fixture
    def title_generator(self):
        """Create a title generator service."""
        with patch("src.services.title_generator.ChatOpenAI") as mock_llm:
            service = TitleGeneratorService(model_name="gpt-4o-mini")
            return service

    @pytest.mark.asyncio
    async def test_generate_title_success(self, title_generator):
        """Test successful title generation."""
        # Mock LLM response
        mock_response = MagicMock()
        mock_response.content = "Job Interview Preparation Tips"
        title_generator.llm.ainvoke = AsyncMock(return_value=mock_response)

        user_message = "Can you help me prepare for a job interview?"
        assistant_response = "Of course! I'd be happy to help you prepare."

        title = await title_generator.generate_title(user_message, assistant_response)

        assert title == "Job Interview Preparation Tips"
        title_generator.llm.ainvoke.assert_called_once()

    @pytest.mark.asyncio
    async def test_generate_title_with_quotes(self, title_generator):
        """Test title generation when LLM returns quoted title."""
        # Mock LLM response with quotes
        mock_response = MagicMock()
        mock_response.content = '"Python Code Debugging"'
        title_generator.llm.ainvoke = AsyncMock(return_value=mock_response)

        user_message = "Help me debug this Python code"
        assistant_response = "Sure, let me take a look"

        title = await title_generator.generate_title(user_message, assistant_response)

        # Quotes should be stripped
        assert title == "Python Code Debugging"

    @pytest.mark.asyncio
    async def test_generate_title_with_extra_whitespace(self, title_generator):
        """Test title generation normalizes whitespace."""
        # Mock LLM response with extra whitespace
        mock_response = MagicMock()
        mock_response.content = "  Spanish  Learning   Strategies  "
        title_generator.llm.ainvoke = AsyncMock(return_value=mock_response)

        user_message = "Best way to learn Spanish?"
        assistant_response = "There are several effective methods..."

        title = await title_generator.generate_title(user_message, assistant_response)

        # Whitespace should be normalized
        assert title == "Spanish Learning Strategies"

    @pytest.mark.asyncio
    async def test_generate_title_too_long(self, title_generator):
        """Test title generation truncates very long titles."""
        # Mock LLM response with very long title
        mock_response = MagicMock()
        long_title = "This Is An Extremely Long Title That Exceeds The Maximum Length And Should Be Truncated"
        mock_response.content = long_title
        title_generator.llm.ainvoke = AsyncMock(return_value=mock_response)

        user_message = "Tell me about machine learning"
        assistant_response = "Machine learning is a vast field..."

        title = await title_generator.generate_title(user_message, assistant_response)

        # Title should be truncated to 60 chars
        assert len(title) <= 60
        assert title.endswith("...")

    @pytest.mark.asyncio
    async def test_generate_title_empty_response(self, title_generator):
        """Test title generation with empty LLM response."""
        # Mock LLM response that's empty
        mock_response = MagicMock()
        mock_response.content = "   "
        title_generator.llm.ainvoke = AsyncMock(return_value=mock_response)

        user_message = "Hello"
        assistant_response = "Hi there!"

        title = await title_generator.generate_title(user_message, assistant_response)

        # Should fallback to default
        assert title == "New Conversation"

    @pytest.mark.asyncio
    async def test_generate_title_llm_error_uses_fallback(self, title_generator):
        """Test that LLM errors trigger fallback to user message."""
        # Mock LLM to raise an error
        title_generator.llm.ainvoke = AsyncMock(side_effect=Exception("API Error"))

        user_message = "Can you help me with my homework assignment?"
        assistant_response = "Sure, what do you need help with?"

        title = await title_generator.generate_title(user_message, assistant_response)

        # Should use fallback based on user message
        assert len(title) > 0
        assert len(title) <= 43  # 40 chars + "..."
        assert "homework" in title.lower()

    def test_fallback_title_short_message(self, title_generator):
        """Test fallback title generation with short message."""
        user_message = "Hello there"
        title = title_generator._fallback_title(user_message)

        assert title == "Hello there"

    def test_fallback_title_long_message(self, title_generator):
        """Test fallback title generation with long message."""
        user_message = "This is a very long message that exceeds the 40 character limit and should be truncated properly"
        title = title_generator._fallback_title(user_message)

        # Should be truncated to around 40 chars
        assert len(title) <= 43  # 40 + "..."
        assert title.endswith("...")
        # Should not cut mid-word if possible
        assert not title[-4].isalnum() or title == "This is a very long message that..."

    def test_fallback_title_exactly_40_chars(self, title_generator):
        """Test fallback title with message exactly 40 characters."""
        user_message = "A" * 40
        title = title_generator._fallback_title(user_message)

        assert title == "A" * 40

    def test_fallback_title_41_chars_no_space(self, title_generator):
        """Test fallback title with 41 characters and no spaces."""
        user_message = "A" * 41
        title = title_generator._fallback_title(user_message)

        # Should truncate to 40 + "..."
        assert title == "A" * 40 + "..."

    def test_fallback_title_with_space_at_end(self, title_generator):
        """Test fallback title with space near truncation point."""
        # 35 chars + space + more text = should truncate at space
        user_message = "This is a message with some text and more information"
        title = title_generator._fallback_title(user_message)

        assert title.endswith("...")
        assert len(title) <= 43
        # Should cut at word boundary
        assert not title[-4].isalnum() or title == "This is a message with some text and..."

    def test_fallback_title_empty_message(self, title_generator):
        """Test fallback title with empty message."""
        user_message = ""
        title = title_generator._fallback_title(user_message)

        assert title == "New Conversation"

    def test_fallback_title_whitespace_only(self, title_generator):
        """Test fallback title with whitespace-only message."""
        user_message = "   "
        title = title_generator._fallback_title(user_message)

        assert title == "New Conversation"

    @pytest.mark.asyncio
    async def test_system_prompt_format(self, title_generator):
        """Test that system prompt is correctly formatted."""
        # Verify system prompt exists and has expected content
        assert title_generator._system_prompt
        assert "title generator" in title_generator._system_prompt.lower()
        assert "3-6 words" in title_generator._system_prompt
        assert "Examples:" in title_generator._system_prompt

    @pytest.mark.asyncio
    async def test_generate_title_message_format(self, title_generator):
        """Test that messages are formatted correctly for LLM."""
        mock_response = MagicMock()
        mock_response.content = "Test Title"

        # Capture the messages passed to LLM
        called_messages = None

        async def capture_invoke(messages):
            nonlocal called_messages
            called_messages = messages
            return mock_response

        title_generator.llm.ainvoke = capture_invoke

        user_message = "Test user message"
        assistant_response = "Test assistant response"

        await title_generator.generate_title(user_message, assistant_response)

        # Verify message structure
        assert called_messages is not None
        assert len(called_messages) == 2
        assert "User: Test user message" in called_messages[1].content
        assert "Assistant: Test assistant response" in called_messages[1].content

    def test_init_with_custom_model(self):
        """Test initialization with custom model name."""
        with patch("src.services.title_generator.ChatOpenAI") as mock_llm:
            service = TitleGeneratorService(model_name="gpt-4")

            # Verify ChatOpenAI was called with correct model
            mock_llm.assert_called_once()
            call_kwargs = mock_llm.call_args.kwargs
            assert call_kwargs["model"] == "gpt-4"
            assert call_kwargs["temperature"] == 0.3
            assert call_kwargs["max_tokens"] == 50
