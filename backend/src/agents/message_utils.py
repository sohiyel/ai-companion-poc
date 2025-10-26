"""Utility module providing message classes with optional LangChain dependencies."""

from dataclasses import dataclass

try:  # pragma: no cover - only executed when LangChain is installed
    from langchain_core.messages import HumanMessage as _HumanMessage  # type: ignore
    from langchain_core.messages import SystemMessage as _SystemMessage  # type: ignore
except Exception:  # Fallback for test environments without LangChain

    @dataclass
    class _BaseMessage:
        content: str

    @dataclass
    class _HumanMessage(_BaseMessage):
        pass

    @dataclass
    class _SystemMessage(_BaseMessage):
        pass


try:  # pragma: no cover - only executed when LangChain is installed
    from langchain.schema import AIMessage as _AIMessage  # type: ignore
except Exception:  # Fallback for test environments without LangChain

    @dataclass
    class _AIMessage:
        content: str


HumanMessage = _HumanMessage
SystemMessage = _SystemMessage
AIMessage = _AIMessage

__all__ = ["HumanMessage", "SystemMessage", "AIMessage"]
