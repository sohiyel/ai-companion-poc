"""Unit tests for RouterAgent JSON parsing edge cases."""

import json

import pytest

from src.agents.router import RouterAgent


class TestRouterJsonParsing:
    """Test suite for RouterAgent JSON extraction from various response formats."""

    @pytest.fixture
    def router(self) -> RouterAgent:
        """Create a router agent for testing."""
        return RouterAgent(allow_fallback=True)

    def test_extract_plain_json(self, router: RouterAgent):
        """Test extraction of plain JSON without code blocks."""
        content = '{"agent": "friend", "confidence": 0.9, "reasoning": "casual chat"}'
        result = router._extract_json_from_response(content)

        assert result["agent"] == "friend"
        assert result["confidence"] == 0.9
        assert result["reasoning"] == "casual chat"

    def test_extract_json_with_json_code_block(self, router: RouterAgent):
        """Test extraction from markdown ```json code block."""
        content = '''```json
{
    "agent": "coach",
    "confidence": 0.85,
    "reasoning": "motivation request"
}
```'''
        result = router._extract_json_from_response(content)

        assert result["agent"] == "coach"
        assert result["confidence"] == 0.85
        assert result["reasoning"] == "motivation request"

    def test_extract_json_with_uppercase_json_block(self, router: RouterAgent):
        """Test extraction from ```JSON code block (uppercase)."""
        content = '''```JSON
{"agent": "consultant", "confidence": 0.95, "reasoning": "technical advice"}
```'''
        result = router._extract_json_from_response(content)

        assert result["agent"] == "consultant"
        assert result["confidence"] == 0.95

    def test_extract_json_with_generic_code_block(self, router: RouterAgent):
        """Test extraction from generic ``` code block."""
        content = '''```
{"agent": "assistant", "confidence": 0.8, "reasoning": "task help"}
```'''
        result = router._extract_json_from_response(content)

        assert result["agent"] == "assistant"
        assert result["confidence"] == 0.8

    def test_extract_json_with_text_before_and_after(self, router: RouterAgent):
        """Test extraction when JSON is surrounded by explanatory text."""
        content = '''Here is my routing decision:
```json
{"agent": "friend", "confidence": 0.9, "reasoning": "friendly greeting"}
```
This should route to the friend agent.'''
        result = router._extract_json_from_response(content)

        assert result["agent"] == "friend"
        assert result["confidence"] == 0.9

    def test_extract_json_with_nested_code_blocks(self, router: RouterAgent):
        """Test extraction when response contains nested or multiple code blocks."""
        # Should extract the first valid JSON code block
        content = '''Let me explain:
```
This is not JSON
```

Here's the actual response:
```json
{"agent": "coach", "confidence": 0.75, "reasoning": "goal setting"}
```'''
        result = router._extract_json_from_response(content)

        assert result["agent"] == "coach"
        assert result["confidence"] == 0.75

    def test_extract_json_with_inline_backticks(self, router: RouterAgent):
        """Test extraction from inline code `{...}`."""
        content = 'The routing decision is `{"agent": "assistant", "confidence": 0.7, "reasoning": "task"}`'
        result = router._extract_json_from_response(content)

        assert result["agent"] == "assistant"
        assert result["confidence"] == 0.7

    def test_extract_json_with_extra_whitespace(self, router: RouterAgent):
        """Test extraction handles extra whitespace gracefully."""
        content = '''

        ```json

        {
            "agent": "consultant",
            "confidence": 0.88,
            "reasoning": "technical question"
        }

        ```

        '''
        result = router._extract_json_from_response(content)

        assert result["agent"] == "consultant"
        assert result["confidence"] == 0.88

    def test_extract_json_with_trailing_comma(self, router: RouterAgent):
        """Test that trailing commas cause JSONDecodeError (as they should)."""
        content = '''```json
{
    "agent": "friend",
    "confidence": 0.9,
    "reasoning": "test",
}
```'''
        with pytest.raises(json.JSONDecodeError):
            router._extract_json_from_response(content)

    def test_extract_json_no_valid_json(self, router: RouterAgent):
        """Test error handling when no valid JSON is found."""
        content = "This response contains no JSON at all."
        with pytest.raises(json.JSONDecodeError):
            router._extract_json_from_response(content)

    def test_extract_json_malformed_json(self, router: RouterAgent):
        """Test error handling for malformed JSON."""
        content = '{"agent": "friend", "confidence": 0.9, "reasoning": incomplete'
        with pytest.raises(json.JSONDecodeError):
            router._extract_json_from_response(content)

    def test_extract_json_empty_code_block(self, router: RouterAgent):
        """Test handling of empty code block."""
        content = "```json\n```"
        with pytest.raises(json.JSONDecodeError):
            router._extract_json_from_response(content)

    def test_extract_json_multiline_no_newlines(self, router: RouterAgent):
        """Test extraction when JSON is on a single line in code block."""
        content = '```json\n{"agent": "friend", "confidence": 0.9, "reasoning": "test"}\n```'
        result = router._extract_json_from_response(content)

        assert result["agent"] == "friend"
        assert result["confidence"] == 0.9

    def test_extract_json_with_escaped_characters(self, router: RouterAgent):
        """Test extraction with escaped characters in JSON strings."""
        content = '''```json
{
    "agent": "consultant",
    "confidence": 0.9,
    "reasoning": "User asked about \\"microservices\\""
}
```'''
        result = router._extract_json_from_response(content)

        assert result["agent"] == "consultant"
        assert 'microservices' in result["reasoning"]

    def test_extract_json_with_unicode(self, router: RouterAgent):
        """Test extraction with unicode characters."""
        content = '''```json
{
    "agent": "friend",
    "confidence": 0.9,
    "reasoning": "User wants to chat 😊"
}
```'''
        result = router._extract_json_from_response(content)

        assert result["agent"] == "friend"
        assert "😊" in result["reasoning"]

    def test_extract_json_last_resort_regex(self, router: RouterAgent):
        """Test last resort regex extraction when JSON is embedded in text."""
        content = 'My decision: {"agent": "assistant", "confidence": 0.8, "reasoning": "help"} is final.'
        result = router._extract_json_from_response(content)

        assert result["agent"] == "assistant"
        assert result["confidence"] == 0.8

    def test_extract_json_whitespace_only(self, router: RouterAgent):
        """Test handling of whitespace-only response."""
        content = "   \n\n   \t  "
        with pytest.raises(json.JSONDecodeError):
            router._extract_json_from_response(content)

    def test_extract_json_code_block_no_closing(self, router: RouterAgent):
        """Test handling when code block is not properly closed."""
        content = '''```json
{"agent": "friend", "confidence": 0.9, "reasoning": "test"}
'''
        # Should still extract via last resort regex
        result = router._extract_json_from_response(content)
        assert result["agent"] == "friend"
