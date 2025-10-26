"""Database models for fact extraction, storage, and memory system."""

from datetime import UTC, datetime

from pgvector.sqlalchemy import Vector
from sqlalchemy import (
    JSON,
    Boolean,
    Column,
    DateTime,
    Enum,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import DeclarativeBase, relationship
import enum


class Base(DeclarativeBase):
    """Base class for all database models."""

    pass


def utcnow() -> datetime:
    """Return current UTC time as timezone-aware datetime."""
    return datetime.now(UTC)


class ConflictStatus(enum.Enum):
    """Status of conflict detection for a fact."""

    NONE = "none"  # No conflict detected
    POTENTIAL = "potential"  # Potential conflict identified
    RESOLVED = "resolved"  # Conflict was resolved


class UserFact(Base):
    """Model for storing extracted user facts with confidence scores."""

    __tablename__ = "user_facts"

    id = Column(Integer, primary_key=True, autoincrement=True)
    user_id = Column(String(255), nullable=False, index=True)
    fact_type = Column(
        String(100), nullable=False
    )  # demographics, preferences, personality, context
    fact_category = Column(String(100), nullable=True)  # subcategory within type
    fact_key = Column(
        String(255), nullable=False
    )  # e.g., "favorite_color", "age", "location"
    fact_value = Column(Text, nullable=False)  # The actual fact content
    confidence_score = Column(Float, nullable=False, default=0.5)  # 0.0 to 1.0
    extraction_count = Column(
        Integer, default=1
    )  # Number of times this fact was extracted
    last_extracted = Column(DateTime(timezone=True), default=utcnow, nullable=False)
    last_updated = Column(
        DateTime(timezone=True), default=utcnow, onupdate=utcnow, nullable=False
    )
    created_at = Column(DateTime(timezone=True), default=utcnow, nullable=False)

    # Semantic search
    embedding = Column(Vector(1536), nullable=True)  # Embedding for semantic search

    # Metadata
    source_conversation_id = Column(
        String(255), nullable=True
    )  # Which conversation extracted this
    extraction_context = Column(
        Text, nullable=True
    )  # Additional context about extraction

    # Fact deprecation and conflict tracking
    is_deprecated = Column(Boolean, default=False, nullable=False)
    deprecated_at = Column(DateTime(timezone=True), nullable=True)
    superseded_by_fact_id = Column(Integer, ForeignKey("user_facts.id"), nullable=True)
    conflict_status = Column(
        Enum(ConflictStatus), default=ConflictStatus.NONE, nullable=False
    )

    # Relationships
    history = relationship(
        "FactHistory", back_populates="fact", cascade="all, delete-orphan"
    )
    superseded_by = relationship(
        "UserFact", remote_side="UserFact.id", foreign_keys=[superseded_by_fact_id]
    )

    # Indexes for performance
    __table_args__ = (
        UniqueConstraint("user_id", "fact_type", "fact_key", name="_user_fact_unique"),
        Index("idx_user_facts_user_type", "user_id", "fact_type"),
        Index("idx_user_facts_confidence", "confidence_score"),
        Index("idx_user_facts_updated", "last_updated"),
        Index("idx_user_facts_deprecated", "is_deprecated"),
        Index("idx_user_facts_conflict", "conflict_status"),
    )

    def __repr__(self) -> str:
        return (
            f"<UserFact(user_id={self.user_id}, type={self.fact_type}, "
            f"key={self.fact_key}, confidence={self.confidence_score:.2f})>"
        )

    def apply_decay(
        self, decay_factor: float = 0.95, days_elapsed: float | None = None
    ) -> float:
        """
        Apply time-based confidence decay to the fact.

        Args:
            decay_factor: Factor to apply for decay (0.0 to 1.0)
            days_elapsed: Number of days since last update (auto-calculated if None)

        Returns:
            New confidence score after decay
        """
        if days_elapsed is None:
            time_diff = utcnow() - self.last_updated
            days_elapsed = time_diff.total_seconds() / 86400  # Convert to days

        # Apply exponential decay
        self.confidence_score = self.confidence_score * (decay_factor**days_elapsed)

        # Ensure minimum threshold
        if self.confidence_score < 0.1:
            self.confidence_score = 0.1

        return self.confidence_score

    def update_confidence(
        self, new_observation_confidence: float, weight: float = 0.3
    ) -> float:
        """
        Update confidence based on new observation.

        Args:
            new_observation_confidence: Confidence of the new observation (0.0 to 1.0)
            weight: Weight given to new observation vs. existing confidence

        Returns:
            Updated confidence score
        """
        # Weighted average with more weight on recent observations
        self.confidence_score = (
            1 - weight
        ) * self.confidence_score + weight * new_observation_confidence

        # Increment extraction count
        if self.extraction_count is None:
            self.extraction_count = 0
        self.extraction_count += 1

        # Update timestamps
        self.last_extracted = utcnow()

        return self.confidence_score

    def deprecate(self, superseded_by_fact_id: int | None = None) -> None:
        """
        Mark this fact as deprecated.

        Args:
            superseded_by_fact_id: ID of the fact that supersedes this one (if applicable)
        """
        self.is_deprecated = True
        self.deprecated_at = utcnow()
        self.superseded_by_fact_id = superseded_by_fact_id
        self.confidence_score = 0.0  # Zero out confidence for deprecated facts


class FactHistory(Base):
    """Model for tracking fact confidence changes over time."""

    __tablename__ = "fact_history"

    id = Column(Integer, primary_key=True, autoincrement=True)
    fact_id = Column(Integer, ForeignKey("user_facts.id"), nullable=False)
    confidence_before = Column(Float, nullable=False)
    confidence_after = Column(Float, nullable=False)
    change_reason = Column(
        String(100), nullable=False
    )  # 'new_observation', 'decay', 'contradiction', 'reinforcement'
    change_details = Column(Text, nullable=True)
    conversation_id = Column(String(255), nullable=True)
    timestamp = Column(DateTime(timezone=True), default=utcnow, nullable=False)

    # Relationships
    fact = relationship("UserFact", back_populates="history")

    # Indexes
    __table_args__ = (
        Index("idx_fact_history_fact", "fact_id"),
        Index("idx_fact_history_timestamp", "timestamp"),
    )

    def __repr__(self) -> str:
        return (
            f"<FactHistory(fact_id={self.fact_id}, "
            f"change={self.confidence_before:.2f}->{self.confidence_after:.2f}, "
            f"reason={self.change_reason})>"
        )


class Conversation(Base):
    """Model for storing conversation metadata."""

    __tablename__ = "conversations"

    id = Column(String(255), primary_key=True)  # UUID from frontend
    user_id = Column(String(255), nullable=False, index=True)
    title = Column(String(500), nullable=True)  # User-defined or auto-generated title
    created_at = Column(DateTime(timezone=True), default=utcnow, nullable=False)
    last_message_at = Column(
        DateTime(timezone=True), default=utcnow, onupdate=utcnow, nullable=False
    )
    message_count = Column(Integer, default=0, nullable=False)
    extra_data = Column("metadata", JSON, nullable=True)  # Additional conversation metadata

    # Relationships
    messages = relationship(
        "ConversationMessage",
        back_populates="conversation",
        cascade="all, delete-orphan",
        order_by="ConversationMessage.timestamp",
    )

    # Indexes for performance
    __table_args__ = (
        Index("idx_conversations_user_id", "user_id"),
        Index("idx_conversations_last_message", "user_id", "last_message_at"),
    )

    def __repr__(self) -> str:
        return (
            f"<Conversation(id={self.id}, user_id={self.user_id}, "
            f"title={self.title}, messages={self.message_count})>"
        )


class ConversationMessage(Base):
    """Model for storing conversation messages with embeddings for semantic search."""

    __tablename__ = "conversation_messages"

    id = Column(Integer, primary_key=True, autoincrement=True)
    conversation_id = Column(
        String(255), ForeignKey("conversations.id"), nullable=False, index=True
    )
    role = Column(String(50), nullable=False)  # 'user' or 'assistant'
    content = Column(Text, nullable=False)
    embedding = Column(Vector(1536), nullable=True)  # text-embedding-3-small dimension
    timestamp = Column(DateTime(timezone=True), default=utcnow, nullable=False)

    # Agent metadata (for assistant messages)
    agent_name = Column(String(100), nullable=True)
    routing_confidence = Column(Float, nullable=True)

    # Additional metadata
    extra_data = Column("metadata", JSON, nullable=True)

    # Relationships
    conversation = relationship("Conversation", back_populates="messages")

    # Indexes for performance and vector search
    __table_args__ = (
        Index("idx_messages_conversation_id", "conversation_id"),
        Index("idx_messages_timestamp", "timestamp"),
        Index("idx_messages_role", "role"),
        # Vector similarity index will be created in migration
    )

    def __repr__(self) -> str:
        content_preview = (
            self.content[:50] + "..." if len(self.content) > 50 else self.content
        )
        return (
            f"<ConversationMessage(id={self.id}, conversation_id={self.conversation_id}, "
            f"role={self.role}, content='{content_preview}')>"
        )
