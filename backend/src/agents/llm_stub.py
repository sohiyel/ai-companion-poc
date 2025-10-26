"""Utility helpers for optional LLM dependencies."""

from collections.abc import Iterable
from typing import Any


class StubLLM:
    """Minimal LLM stub that returns a static response."""

    def __init__(self, response: str | None = None) -> None:
        self._response = response or "Stub response"

    def invoke(self, messages: Iterable[Any]) -> Any:
        return type("StubResponse", (), {"content": self._response})()


__all__ = ["StubLLM"]
