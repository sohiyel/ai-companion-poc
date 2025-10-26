"""Configuration management for the AI Companion system."""

import os

from dotenv import load_dotenv
from pydantic import BaseModel, Field


class AgentConfig(BaseModel):
    """Configuration for individual agents."""

    name: str = Field(..., description="Agent name")
    description: str = Field(..., description="Agent description")
    temperature: float = Field(
        default=0.5, ge=0.0, le=2.0, description="LLM temperature"
    )
    model: str = Field(default="gpt-3.5-turbo", description="LLM model to use")
    enabled: bool = Field(default=True, description="Whether agent is enabled")


class Settings(BaseModel):
    """Application settings with defaults for all configuration."""

    # OpenAI Configuration
    openai_api_key: str | None = Field(None, description="OpenAI API key")
    openai_base_url: str | None = Field(None, description="OpenAI base URL")

    # Database Configuration
    database_url: str | None = Field(None, description="Database connection URL")
    db_echo: bool = Field(default=False, description="Echo SQL queries")

    # Graph Configuration
    default_agent: str = Field(default="assistant", description="Default agent")
    enable_memory: bool = Field(default=True, description="Enable conversation memory")
    max_conversation_length: int = Field(
        default=100, description="Max conversation length"
    )

    # Fact Extraction Configuration
    fact_extraction_enabled: bool = Field(
        default=True, description="Enable fact extraction"
    )
    confidence_decay_factor: float = Field(
        default=0.95, ge=0.0, le=1.0, description="Daily confidence decay factor"
    )

    # System Settings
    debug: bool = Field(default=False, description="Enable debug mode")
    log_level: str = Field(default="INFO", description="Logging level")

    @classmethod
    def from_env(cls) -> "Settings":
        """Create configuration from environment variables."""
        load_dotenv()

        return cls(
            openai_api_key=os.getenv("OPENAI_API_KEY"),
            openai_base_url=os.getenv("OPENAI_BASE_URL"),
            database_url=os.getenv("DATABASE_URL"),
            db_echo=os.getenv("DB_ECHO", "false").lower() == "true",
            default_agent=os.getenv("DEFAULT_AGENT", "assistant"),
            enable_memory=os.getenv("ENABLE_MEMORY", "true").lower() == "true",
            max_conversation_length=int(os.getenv("MAX_CONVERSATION_LENGTH", "100")),
            fact_extraction_enabled=os.getenv("FACT_EXTRACTION_ENABLED", "true").lower()
            == "true",
            confidence_decay_factor=float(os.getenv("CONFIDENCE_DECAY_FACTOR", "0.95")),
            debug=os.getenv("DEBUG", "false").lower() == "true",
            log_level=os.getenv("LOG_LEVEL", "INFO"),
        )


class SystemConfig(BaseModel):
    """Main system configuration."""

    # OpenAI Configuration
    openai_api_key: str | None = Field(None, description="OpenAI API key")
    openai_base_url: str | None = Field(None, description="OpenAI base URL")

    # LangSmith Configuration
    langsmith_tracing_enabled: bool = Field(
        default=False, description="Enable LangSmith tracing"
    )
    langsmith_api_key: str | None = Field(None, description="LangSmith API key")
    langsmith_project: str = Field(
        default="ai-companion", description="LangSmith project name"
    )
    langsmith_endpoint: str | None = Field(None, description="LangSmith API endpoint")

    # Database Configuration
    database_url: str | None = Field(None, description="Database connection URL")
    db_echo: bool = Field(default=False, description="Echo SQL queries")

    # Graph Configuration
    default_agent: str = Field(default="assistant", description="Default agent")
    enable_memory: bool = Field(default=True, description="Enable conversation memory")
    max_conversation_length: int = Field(
        default=100, description="Max conversation length"
    )

    # Fact Extraction Configuration
    fact_extraction_enabled: bool = Field(
        default=True, description="Enable fact extraction"
    )
    confidence_decay_factor: float = Field(
        default=0.95, ge=0.0, le=1.0, description="Daily confidence decay factor"
    )

    # Memory System Configuration
    short_term_memory_size: int = Field(
        default=10, ge=1, le=100, description="Number of recent messages in short-term memory"
    )
    long_term_memory_k: int = Field(
        default=5, ge=1, le=50, description="Number of relevant messages to retrieve from long-term memory"
    )
    embedding_model: str = Field(
        default="text-embedding-3-small", description="OpenAI embedding model for semantic search"
    )
    enable_semantic_search: bool = Field(
        default=True, description="Enable semantic search in long-term memory"
    )
    context_retrieval_enabled: bool = Field(
        default=True, description="Enable context retrieval agent"
    )
    min_fact_confidence: float = Field(
        default=0.3, ge=0.0, le=1.0, description="Minimum confidence for including facts in context"
    )
    max_facts_in_context: int = Field(
        default=10, ge=1, le=50, description="Maximum number of facts to include in context"
    )
    min_semantic_similarity: float = Field(
        default=0.5, ge=0.0, le=1.0, description="Minimum similarity score for long-term memory retrieval"
    )
    enable_embedding_cache: bool = Field(
        default=True, description="Enable caching for embeddings to reduce API costs"
    )

    # Agent Model Configuration
    friend_model: str = Field(
        default="gpt-4o-mini", description="LLM model for friend agent"
    )
    coach_model: str = Field(
        default="gpt-4o-mini", description="LLM model for coach agent"
    )
    consultant_model: str = Field(
        default="gpt-4o-mini", description="LLM model for consultant agent"
    )
    assistant_model: str = Field(
        default="gpt-4o-mini", description="LLM model for assistant agent"
    )
    router_model: str = Field(
        default="gpt-4o-mini", description="LLM model for router agent"
    )
    fact_extractor_model: str = Field(
        default="gpt-4o-mini", description="LLM model for fact extractor"
    )

    # Agent Configuration
    agents: dict[str, AgentConfig] = Field(
        default_factory=lambda: {
            "friend": AgentConfig(
                name="friend",
                description="Casual conversation and emotional support",
                temperature=0.7,
            ),
            "coach": AgentConfig(
                name="coach",
                description="Motivation and personal development",
                temperature=0.6,
            ),
            "consultant": AgentConfig(
                name="consultant",
                description="Professional advice and technical expertise",
                temperature=0.3,
            ),
            "assistant": AgentConfig(
                name="assistant",
                description="Task-oriented help and practical assistance",
                temperature=0.3,
            ),
        }
    )

    # System Settings
    debug: bool = Field(default=False, description="Enable debug mode")
    log_level: str = Field(default="INFO", description="Logging level")

    @classmethod
    def from_env(cls) -> "SystemConfig":
        """Create configuration from environment variables."""
        # Load from project root .env file
        import pathlib

        root_env = pathlib.Path(__file__).parent.parent.parent / ".env"
        load_dotenv(root_env)

        tracing_env_flag = os.getenv("LANGCHAIN_TRACING_V2", "false").lower() == "true"
        suppress_tracing = (
            os.getenv("PYTEST_CURRENT_TEST") is not None
            or os.getenv("DISABLE_LANGSMITH_TRACING", "false").lower() == "true"
            or os.getenv("LANGCHAIN_TRACING_V2", "false").lower() == "false"
        )

        if suppress_tracing and tracing_env_flag:
            # Ensure downstream libraries don't auto-enable tracing during tests
            os.environ["LANGCHAIN_TRACING_V2"] = "false"

        return cls(
            openai_api_key=os.getenv("OPENAI_API_KEY"),
            openai_base_url=os.getenv("OPENAI_BASE_URL"),
            langsmith_tracing_enabled=tracing_env_flag and not suppress_tracing,
            langsmith_api_key=os.getenv("LANGCHAIN_API_KEY"),
            langsmith_project=os.getenv("LANGCHAIN_PROJECT", "ai-companion"),
            langsmith_endpoint=os.getenv("LANGCHAIN_ENDPOINT"),
            database_url=os.getenv("DATABASE_URL"),
            db_echo=os.getenv("DB_ECHO", "false").lower() == "true",
            default_agent=os.getenv("DEFAULT_AGENT", "assistant"),
            enable_memory=os.getenv("ENABLE_MEMORY", "true").lower() == "true",
            max_conversation_length=int(os.getenv("MAX_CONVERSATION_LENGTH", "100")),
            fact_extraction_enabled=os.getenv("FACT_EXTRACTION_ENABLED", "true").lower()
            == "true",
            confidence_decay_factor=float(os.getenv("CONFIDENCE_DECAY_FACTOR", "0.95")),
            # Memory system config
            short_term_memory_size=int(os.getenv("SHORT_TERM_MEMORY_SIZE", "10")),
            long_term_memory_k=int(os.getenv("LONG_TERM_MEMORY_K", "5")),
            embedding_model=os.getenv("EMBEDDING_MODEL", "text-embedding-3-small"),
            enable_semantic_search=os.getenv("ENABLE_SEMANTIC_SEARCH", "true").lower()
            == "true",
            context_retrieval_enabled=os.getenv("CONTEXT_RETRIEVAL_ENABLED", "true").lower()
            == "true",
            min_fact_confidence=float(os.getenv("MIN_FACT_CONFIDENCE", "0.3")),
            max_facts_in_context=int(os.getenv("MAX_FACTS_IN_CONTEXT", "10")),
            min_semantic_similarity=float(os.getenv("MIN_SEMANTIC_SIMILARITY", "0.5")),
            enable_embedding_cache=os.getenv("ENABLE_EMBEDDING_CACHE", "true").lower()
            == "true",
            # Agent models
            friend_model=os.getenv("FRIEND_MODEL", "gpt-4o-mini"),
            coach_model=os.getenv("COACH_MODEL", "gpt-4o-mini"),
            consultant_model=os.getenv("CONSULTANT_MODEL", "gpt-4o-mini"),
            assistant_model=os.getenv("ASSISTANT_MODEL", "gpt-4o-mini"),
            router_model=os.getenv("ROUTER_MODEL", "gpt-4o-mini"),
            fact_extractor_model=os.getenv("FACT_EXTRACTOR_MODEL", "gpt-4o-mini"),
            debug=os.getenv("DEBUG", "false").lower() == "true",
            log_level=os.getenv("LOG_LEVEL", "INFO"),
        )

    def get_enabled_agents(self) -> list[str]:
        """Get list of enabled agent names."""
        return [name for name, config in self.agents.items() if config.enabled]

    def get_agent_config(self, agent_name: str) -> AgentConfig | None:
        """Get configuration for a specific agent."""
        return self.agents.get(agent_name)


# Global configuration instance
config = SystemConfig.from_env()
