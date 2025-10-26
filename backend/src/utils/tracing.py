"""Utilities for LangSmith tracing metadata and configuration."""

from typing import Any


def create_trace_metadata(
    user_id: str,
    conversation_id: str,
    **additional_fields: Any,
) -> dict[str, Any]:
    """
    Create standardized metadata for LangSmith traces.

    This ensures consistent metadata across all traces in the system,
    making it easier to filter and correlate traces in LangSmith.

    Args:
        user_id: User identifier
        conversation_id: Conversation identifier
        **additional_fields: Additional metadata fields to include

    Returns:
        Dictionary of metadata for tracing

    Example:
        >>> metadata = create_trace_metadata(
        ...     user_id="user123",
        ...     conversation_id="conv456",
        ...     message_length=42,
        ...     routing_confidence=0.95
        ... )
        >>> metadata["user_id"]
        'user123'
    """
    metadata = {
        "user_id": user_id,
        "conversation_id": conversation_id,
    }

    # Add additional fields
    metadata.update(additional_fields)

    return metadata


def create_trace_tags(
    user_id: str,
    conversation_id: str,
    additional_tags: list[str] | None = None,
) -> list[str]:
    """
    Create standardized tags for LangSmith traces.

    Tags help organize and filter traces in LangSmith UI.

    Args:
        user_id: User identifier
        conversation_id: Conversation identifier
        additional_tags: Additional tags to include

    Returns:
        List of tags for tracing

    Example:
        >>> tags = create_trace_tags(
        ...     user_id="user123",
        ...     conversation_id="conv456",
        ...     additional_tags=["agent-graph", "production"]
        ... )
        >>> "user:user123" in tags
        True
    """
    tags = [
        f"user:{user_id}",
        f"conv:{conversation_id[:8]}",  # Shortened for readability
    ]

    if additional_tags:
        tags.extend(additional_tags)

    return tags
