"""Tests for the simple StubLLM utility."""

from src.agents.llm_stub import StubLLM


def test_stub_llm_default_response() -> None:
    """StubLLM should return its default stub response when none supplied."""
    stub = StubLLM()
    result = stub.invoke([])
    assert result.content == "Stub response"


def test_stub_llm_custom_response() -> None:
    """StubLLM should echo the custom response when provided."""
    stub = StubLLM("hello world")
    result = stub.invoke([{"content": "ignored"}])
    assert result.content == "hello world"
