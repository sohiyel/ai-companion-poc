"""LangGraph workflow implementation for agent orchestration."""

import asyncio
import logging
import os
import time
import uuid
from typing import Any, TypedDict

from langgraph.graph import END, StateGraph
from langsmith import Client as LangSmithClient
from langsmith.run_helpers import traceable
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)

from src.agents import (
    AgentNode,
    AgentResponse,
    ConversationState,
    RouterAgent,
)
from src.agents.context_retriever import ContextRetrieverAgent
from src.agents.factory import AgentFactory
from src.agents.llm_stub import StubLLM
from src.config import SystemConfig
from src.db.database import DatabaseManager
from src.services.embedding_service import EmbeddingService
from src.services.fact_processor import FactProcessorService
from src.services.long_term_memory import LongTermMemoryService
from src.services.short_term_memory import ShortTermMemoryService
from src.services.title_generator import TitleGeneratorService
from src.utils.tracing import create_trace_metadata, create_trace_tags


class GraphConfig(BaseModel):
    """Configuration for the agent graph."""

    available_agents: list[str] = Field(
        default_factory=lambda: ["friend", "coach", "consultant", "assistant"],
        description="List of available agents",
    )
    default_agent: str = Field(
        default="assistant", description="Default agent for ambiguous messages"
    )
    enable_memory: bool = Field(default=False, description="Enable conversation memory")
    max_conversation_length: int = Field(
        default=100, description="Maximum conversation length"
    )
    routing_history_length: int = Field(
        default=3,
        ge=0,
        description="How many recent conversation messages to provide to the router",
    )


class MessageInput(BaseModel):
    """Input message to the graph."""

    content: str = Field(..., description="Message content")
    user_id: str = Field(..., description="User identifier")
    conversation_id: str | None = Field(
        None, description="Conversation identifier for context"
    )
    context: dict[str, Any] | None = Field(None, description="Additional context")


class GraphOutput(BaseModel):
    """Output from the graph processing."""

    response: str = Field(..., description="Agent's response")
    selected_agent: str = Field(..., description="Which agent handled the message")
    routing_confidence: float = Field(..., description="Confidence in routing decision")
    conversation_id: str = Field(..., description="Conversation identifier")
    conversation_history: list[dict[str, str]] = Field(
        default_factory=list, description="Conversation history"
    )
    processing_time_ms: float = Field(
        ..., description="Processing time in milliseconds"
    )
    metadata: dict[str, Any] = Field(
        default_factory=dict, description="Additional metadata"
    )


class GraphState(TypedDict):
    """State definition for the LangGraph workflow."""

    message: str
    user_id: str
    conversation_id: str
    context: dict[str, Any]
    routing_decision: dict[str, Any] | None
    agent_response: dict[str, Any] | None
    conversation_history: list[dict[str, str]]
    selected_agent: str | None
    processing_start: float
    retrieved_context: dict[str, Any] | None  # Context from memory systems


class AgentGraph:
    """Main graph orchestrating the agent workflow."""

    def __init__(
        self,
        config: GraphConfig | None = None,
        enable_fact_extraction: bool = True,
        system_config: SystemConfig | None = None,
    ) -> None:
        """Initialize the agent graph."""
        self.config = config or GraphConfig()
        if self.config.default_agent not in self.config.available_agents:
            if self.config.available_agents:
                self.config.default_agent = self.config.available_agents[0]

        self.system_config = system_config or SystemConfig.from_env()

        # Initialize LangSmith tracing if enabled
        self._setup_langsmith_tracing()

        self.router = RouterAgent(
            history_length=self.config.routing_history_length,
            model=self.system_config.router_model,
        )
        self.agents: dict[str, AgentNode] = {}
        self.conversations: dict[str, ConversationState] = {}
        self.metrics: dict[str, Any] = {
            "total_messages_processed": 0,
            "agent_usage": {},
            "total_processing_time_ms": 0,
            "routing_accuracy": 0.0,
        }

        # Initialize memory services first (needed by fact processor)
        self.embedding_service: EmbeddingService | None = None
        self.long_term_memory: LongTermMemoryService | None = None
        self.short_term_memory: ShortTermMemoryService | None = None
        self.context_retriever: ContextRetrieverAgent | None = None
        self.title_generator: TitleGeneratorService | None = None

        # Initialize fact processor (will be enhanced with embeddings if available)
        self.enable_fact_extraction = enable_fact_extraction
        self.fact_processor: FactProcessorService | None = None

        if self.system_config.enable_semantic_search:
            try:
                # Initialize database manager
                db_manager = DatabaseManager()

                # Initialize embedding service
                self.embedding_service = EmbeddingService(
                    model=self.system_config.embedding_model,
                    enable_cache=self.system_config.enable_embedding_cache,
                )

                # Initialize fact processor with embedding service
                if enable_fact_extraction:
                    try:
                        self.fact_processor = FactProcessorService(
                            database_manager=db_manager,
                            fact_extractor_model=self.system_config.fact_extractor_model,
                            embedding_service=self.embedding_service,
                            generate_embeddings=True,
                        )
                    except Exception as e:
                        print(f"Failed to initialize fact processor: {e}")
                        self.fact_processor = None

                # Initialize long-term memory service
                self.long_term_memory = LongTermMemoryService(
                    database_manager=db_manager,
                    embedding_service=self.embedding_service,
                )

                # Initialize short-term memory service
                if self.system_config.database_url:
                    self.short_term_memory = ShortTermMemoryService(
                        database_url=self.system_config.database_url,
                        memory_size=self.system_config.short_term_memory_size,
                    )

                # Initialize context retriever agent
                if self.system_config.context_retrieval_enabled:
                    self.context_retriever = ContextRetrieverAgent(
                        fact_processor=self.fact_processor,
                        short_term_memory=self.short_term_memory,
                        long_term_memory=self.long_term_memory,
                        long_term_memory_k=self.system_config.long_term_memory_k,
                        min_fact_confidence=self.system_config.min_fact_confidence,
                        min_semantic_similarity=self.system_config.min_semantic_similarity,
                        max_facts=self.system_config.max_facts_in_context,
                    )

                # Initialize title generator
                self.title_generator = TitleGeneratorService()

                print("✓ Memory system initialized")

            except Exception as e:
                print(f"Failed to initialize memory system: {e}")
                self.embedding_service = None
                self.long_term_memory = None
                self.short_term_memory = None
                self.context_retriever = None

        # Fallback: Initialize fact processor without embeddings if semantic search disabled
        elif enable_fact_extraction and not self.fact_processor:
            try:
                db_manager = DatabaseManager()
                self.fact_processor = FactProcessorService(
                    database_manager=db_manager,
                    fact_extractor_model=self.system_config.fact_extractor_model,
                    embedding_service=None,
                    generate_embeddings=False,
                )
            except Exception as e:
                print(f"Failed to initialize fact processor: {e}")
                self.fact_processor = None

        # Ensure short-term memory checkpointer is ready before compiling the graph
        self._setup_short_term_memory()

        # Initialize agents
        self._initialize_agents()

        # Verify LLM connectivity (skip when using stubs)
        self._verify_llm_connections()

        # Build the graph
        self.graph = self._build_graph()

    def _setup_langsmith_tracing(self) -> None:
        """Set up LangSmith tracing based on configuration."""
        if self.system_config.langsmith_tracing_enabled:
            # Set environment variables for LangChain tracing
            os.environ["LANGCHAIN_TRACING_V2"] = "true"

            if self.system_config.langsmith_api_key:
                os.environ["LANGCHAIN_API_KEY"] = self.system_config.langsmith_api_key

            if self.system_config.langsmith_project:
                os.environ["LANGCHAIN_PROJECT"] = self.system_config.langsmith_project

            if self.system_config.langsmith_endpoint:
                os.environ["LANGCHAIN_ENDPOINT"] = self.system_config.langsmith_endpoint

            # Initialize LangSmith client for custom metadata
            try:
                self.langsmith_client = LangSmithClient()
                print(
                    f"✓ LangSmith tracing enabled for project: {self.system_config.langsmith_project}"
                )
            except Exception as e:
                print(f"⚠ Warning: Failed to initialize LangSmith client: {e}")
                self.langsmith_client = None
        else:
            os.environ["LANGCHAIN_TRACING_V2"] = "false"
            self.langsmith_client = None

    def _initialize_agents(self) -> None:
        """Initialize all available agents."""
        # Use factory to create all agents
        self.agents = AgentFactory.create_all_agents(
            self.config.available_agents, config=self.system_config
        )

    def _setup_short_term_memory(self) -> None:
        """Ensure the short-term memory checkpointer tables exist."""
        if not self.short_term_memory:
            return

        try:
            self.short_term_memory.setup()
        except Exception as exc:
            print(f"Failed to setup short-term memory: {exc}")
            self.short_term_memory = None

    def _build_graph(self):
        """Build the LangGraph workflow."""
        # Create state graph
        workflow = StateGraph(GraphState)

        # Add nodes
        workflow.add_node("router", self._route_message)

        # Add context retrieval node if enabled
        if self.context_retriever:
            workflow.add_node("retrieve_context", self._retrieve_context)

        workflow.add_node("friend", self._process_with_friend)
        workflow.add_node("coach", self._process_with_coach)
        workflow.add_node("consultant", self._process_with_consultant)
        workflow.add_node("assistant", self._process_with_assistant)
        workflow.add_node("finalize", self._finalize_response)

        # Set entry point
        workflow.set_entry_point("router")

        # Add edges based on whether context retrieval is enabled
        if self.context_retriever:
            # Router -> Context Retrieval
            workflow.add_edge("router", "retrieve_context")

            # Context Retrieval -> Agent (conditional)
            workflow.add_conditional_edges(
                "retrieve_context",
                self._select_agent,
                {
                    "friend": "friend",
                    "coach": "coach",
                    "consultant": "consultant",
                    "assistant": "assistant",
                },
            )
        else:
            # Router -> Agent directly (conditional)
            workflow.add_conditional_edges(
                "router",
                self._select_agent,
                {
                    "friend": "friend",
                    "coach": "coach",
                    "consultant": "consultant",
                    "assistant": "assistant",
                },
            )

        # Add edges from agents to finalize
        for agent_name in self.config.available_agents:
            if agent_name in ["friend", "coach", "consultant", "assistant"]:
                workflow.add_edge(agent_name, "finalize")

        # Add edge from finalize to END
        workflow.add_edge("finalize", END)

        # Compile the graph with short-term memory checkpointer when available
        checkpointer = None
        if self.short_term_memory:
            try:
                checkpointer = self.short_term_memory.get_checkpointer()
            except Exception as exc:
                print(f"Failed to attach short-term memory checkpointer: {exc}")
                checkpointer = None

        if checkpointer:
            return workflow.compile(checkpointer=checkpointer)
        return workflow.compile()

    def _route_message(self, state: GraphState) -> GraphState:
        """Route the message to the appropriate agent."""
        # Build context for routing
        context = state.get("context", {})
        if state.get("conversation_history"):
            context["conversation_history"] = state["conversation_history"]

        # Get routing decision
        routing_decision = self.router.route(state["message"], context)

        # Update state
        state["routing_decision"] = {
            "agent": routing_decision.agent,
            "confidence": routing_decision.confidence,
            "reasoning": routing_decision.reasoning,
        }
        state["selected_agent"] = routing_decision.agent

        return state

    def _select_agent(self, state: GraphState) -> str:
        """Select which agent to route to based on routing decision."""
        if state.get("routing_decision"):
            return state["routing_decision"]["agent"]
        fallback = self.config.default_agent
        if (
            fallback not in self.config.available_agents
            and self.config.available_agents
        ):
            fallback = self.config.available_agents[0]
        return fallback

    def _retrieve_context(self, state: GraphState) -> GraphState:
        """Retrieve context from memory systems (facts, short-term, long-term)."""
        if not self.context_retriever:
            state["retrieved_context"] = None
            return state

        # Build context for retrieval
        retrieval_context = {
            "user_id": state["user_id"],
            "conversation_id": state["conversation_id"],
        }

        # Run context retrieval
        # We need to handle both cases: running inside and outside an event loop
        try:
            import asyncio
            import concurrent.futures

            try:
                # Check if we're in a running event loop
                loop = asyncio.get_running_loop()

                # We're in an async context - run in a thread pool with a new event loop
                with concurrent.futures.ThreadPoolExecutor() as executor:
                    future = executor.submit(
                        asyncio.run,
                        self.context_retriever.aprocess(
                            state["message"], retrieval_context
                        ),
                    )
                    retrieval_response = future.result()

            except RuntimeError:
                # No event loop running - create one
                retrieval_response = asyncio.run(
                    self.context_retriever.aprocess(state["message"], retrieval_context)
                )

            # Store retrieved context in state
            state["retrieved_context"] = retrieval_response.metadata.get(
                "retrieved_context", {}
            )

        except Exception as e:
            print(f"Failed to retrieve context: {e}")
            import traceback

            traceback.print_exc()
            state["retrieved_context"] = None

        return state

    def _verify_llm_connections(self) -> None:
        """Ensure required LLMs are reachable; raise if not."""
        if os.getenv("SKIP_OPENAI_CONNECTIVITY_CHECK", "false").lower() == "true":
            return

        llms: list[tuple[str, Any]] = []
        if hasattr(self.router, "llm"):
            llms.append(("router", self.router.llm))

        for name, agent in self.agents.items():
            llm = getattr(agent, "llm", None)
            if llm:
                llms.append((name, llm))

        checked: set[int] = set()
        for name, llm in llms:
            if llm is None or isinstance(llm, StubLLM):
                continue
            identifier = id(llm)
            if identifier in checked:
                continue
            checked.add(identifier)
            try:
                # Disable tracing for connectivity check by using tracing_v2_enabled=False
                from langchain_core.tracers.context import tracing_v2_enabled

                with tracing_v2_enabled(False):
                    llm.invoke("Ping")
            except Exception as exc:
                raise RuntimeError(
                    f"Failed to connect to OpenAI for '{name}' agent: {exc}"
                ) from exc

    def _process_with_friend(self, state: GraphState) -> GraphState:
        """Process message with friend agent."""
        agent = self.agents["friend"]
        # Combine context with conversation history and retrieved context
        context = state.get("context", {}).copy()
        context["conversation_history"] = state.get("conversation_history", [])
        if state.get("retrieved_context"):
            context["retrieved_context"] = state["retrieved_context"]
        response = agent.process(state["message"], context)
        state["agent_response"] = self._response_to_dict(response)
        return state

    def _process_with_coach(self, state: GraphState) -> GraphState:
        """Process message with coach agent."""
        agent = self.agents["coach"]
        # Combine context with conversation history and retrieved context
        context = state.get("context", {}).copy()
        context["conversation_history"] = state.get("conversation_history", [])
        if state.get("retrieved_context"):
            context["retrieved_context"] = state["retrieved_context"]
        response = agent.process(state["message"], context)
        state["agent_response"] = self._response_to_dict(response)
        return state

    def _process_with_consultant(self, state: GraphState) -> GraphState:
        """Process message with consultant agent."""
        agent = self.agents["consultant"]
        # Combine context with conversation history and retrieved context
        context = state.get("context", {}).copy()
        context["conversation_history"] = state.get("conversation_history", [])
        if state.get("retrieved_context"):
            context["retrieved_context"] = state["retrieved_context"]
        response = agent.process(state["message"], context)
        state["agent_response"] = self._response_to_dict(response)
        return state

    def _process_with_assistant(self, state: GraphState) -> GraphState:
        """Process message with assistant agent."""
        agent = self.agents["assistant"]
        # Combine context with conversation history and retrieved context
        context = state.get("context", {}).copy()
        context["conversation_history"] = state.get("conversation_history", [])
        if state.get("retrieved_context"):
            context["retrieved_context"] = state["retrieved_context"]
        response = agent.process(state["message"], context)
        state["agent_response"] = self._response_to_dict(response)
        return state

    def _finalize_response(self, state: GraphState) -> GraphState:
        """Finalize the response and update conversation state."""
        # Update conversation history
        # Remove oldest messages if we're approaching the limit (accounting for 2 new messages)
        while (
            len(state["conversation_history"])
            >= self.config.max_conversation_length - 1
        ):
            state["conversation_history"] = state["conversation_history"][
                2:
            ]  # Remove 2 messages at a time

        state["conversation_history"].append(
            {
                "role": "user",
                "content": state["message"],
            }
        )
        state["conversation_history"].append(
            {
                "role": "assistant",
                "content": state["agent_response"]["content"],
                "agent": state["selected_agent"],
            }
        )

        # Store conversation state if memory is enabled
        if self.config.enable_memory:
            self._update_conversation_state(state)

        # Update metrics
        self._update_metrics(state)

        # Queue fact extraction asynchronously if enabled
        if self.enable_fact_extraction and self.fact_processor:
            self._schedule_fact_extraction(state)

        # Store messages in long-term memory asynchronously if enabled
        if self.long_term_memory:
            self._schedule_long_term_memory_storage(state)

        return state

    async def _queue_fact_extraction(self, state: GraphState) -> None:
        """Queue fact extraction task asynchronously."""
        try:
            # Extract retrieved facts from context if available
            # This avoids duplicate fact retrieval and ensures consistency
            retrieved_facts = []
            if state.get("retrieved_context"):
                retrieved_context = state["retrieved_context"]
                if isinstance(retrieved_context, dict) and "facts" in retrieved_context:
                    # Convert context facts to the format expected by fact updater
                    # Validate that each fact has required fields
                    for fact in retrieved_context["facts"]:
                        if not isinstance(fact, dict):
                            logger.warning(f"Skipping invalid fact (not a dict): {fact}")
                            continue

                        required_fields = ["type", "category", "key", "value"]
                        if not all(field in fact for field in required_fields):
                            logger.warning(f"Skipping fact with missing required fields: {fact}")
                            continue

                        retrieved_facts.append({
                            "id": fact.get("id"),
                            "type": fact["type"],
                            "category": fact["category"],
                            "key": fact["key"],
                            "value": fact["value"],
                            "confidence": fact.get("confidence", 0.5),
                        })

            await self.fact_processor.queue_extraction(
                user_id=state["user_id"],
                conversation_id=state["conversation_id"],
                message=state["message"],
                context={
                    "conversation_history": state["conversation_history"],
                    "selected_agent": state["selected_agent"],
                    "parent_trace_id": state.get("trace_id"),  # Link to parent trace
                    "retrieved_facts": retrieved_facts,  # Pass pre-retrieved facts
                },
            )
        except Exception as e:
            logger.error(f"Failed to queue fact extraction: {e}", exc_info=True)

    async def _store_in_long_term_memory(self, state: GraphState) -> None:
        """Store user message and assistant response in long-term memory."""
        if not self.long_term_memory:
            return

        try:
            conversation_id = state["conversation_id"]
            user_id = state["user_id"]

            # Check if conversation exists, create if not
            conversation = await self.long_term_memory.get_conversation(conversation_id)
            is_new_conversation = conversation is None

            if is_new_conversation:
                await self.long_term_memory.create_conversation(
                    user_id=user_id,
                    conversation_id=conversation_id,
                )

            # Store user message
            await self.long_term_memory.add_message(
                conversation_id=conversation_id,
                role="user",
                content=state["message"],
                generate_embedding=True,
            )

            # Store assistant response
            await self.long_term_memory.add_message(
                conversation_id=conversation_id,
                role="assistant",
                content=state["agent_response"]["content"],
                agent_name=state["selected_agent"],
                routing_confidence=state.get("routing_decision", {}).get("confidence"),
                generate_embedding=True,
            )

            # Generate title after first message exchange
            if is_new_conversation and self.title_generator:
                try:
                    title = await self.title_generator.generate_title(
                        user_message=state["message"],
                        assistant_response=state["agent_response"]["content"],
                    )
                    await self.long_term_memory.update_conversation_title(
                        conversation_id=conversation_id,
                        title=title,
                    )
                    print(f"Generated conversation title: '{title}'")
                except Exception as e:
                    print(f"Failed to generate conversation title: {e}")

        except Exception as e:
            print(f"Failed to store in long-term memory: {e}")

    def _schedule_long_term_memory_storage(self, state: GraphState) -> None:
        """Schedule long-term memory storage without crashing when no loop is running."""
        if not self.long_term_memory:
            return

        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            loop = None

        if loop and loop.is_running():
            loop.create_task(self._store_in_long_term_memory(state))
        else:
            print("Long-term memory storage skipped: no running event loop available.")

    def _response_to_dict(self, response: AgentResponse) -> dict[str, Any]:
        """Convert AgentResponse to dictionary."""
        return {
            "content": response.content,
            "agent_name": response.agent_name,
            "metadata": response.metadata,
            "timestamp": response.timestamp.isoformat(),
        }

    def _update_conversation_state(self, state: GraphState) -> None:
        """Update the stored conversation state."""
        conv_key = f"{state['user_id']}:{state['conversation_id']}"
        self.conversations[conv_key] = ConversationState(
            messages=state["conversation_history"],
            current_agent=state["selected_agent"],
            context=state.get("context", {}),
            user_id=state["user_id"],
            conversation_id=state["conversation_id"],
        )

    def _update_metrics(self, state: GraphState) -> None:
        """Update graph metrics."""
        self.metrics["total_messages_processed"] += 1

        # Update agent usage
        agent = state["selected_agent"]
        if agent not in self.metrics["agent_usage"]:
            self.metrics["agent_usage"][agent] = 0
        self.metrics["agent_usage"][agent] += 1

        # Update processing time
        processing_time = (time.time() - state["processing_start"]) * 1000
        self.metrics["total_processing_time_ms"] += processing_time

        # Calculate average processing time
        self.metrics["average_processing_time_ms"] = (
            self.metrics["total_processing_time_ms"]
            / self.metrics["total_messages_processed"]
        )

        # Update routing accuracy (simplified - in production would track actual accuracy)
        if state.get("routing_decision"):
            confidence = state["routing_decision"]["confidence"]
            prev_accuracy = self.metrics["routing_accuracy"]
            n = self.metrics["total_messages_processed"]
            self.metrics["routing_accuracy"] = (
                prev_accuracy * (n - 1) + confidence
            ) / n

    def _schedule_fact_extraction(self, state: GraphState) -> None:
        """Schedule fact extraction without crashing when no loop is running."""
        if not self.fact_processor:
            return

        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            loop = None

        if loop and loop.is_running():
            loop.create_task(self._queue_fact_extraction(state))
        else:
            print("Fact extraction queue skipped: no running event loop available.")

    def _load_conversation_history_from_db(
        self, conversation_id: str
    ) -> list[dict[str, str]]:
        """
        Load conversation history from long-term memory database.

        Args:
            conversation_id: Conversation identifier

        Returns:
            List of message dictionaries with role and content
        """
        if not self.long_term_memory:
            return []

        try:
            import asyncio
            import concurrent.futures

            # Load messages handling event loop properly
            try:
                # Check if we're in a running event loop
                loop = asyncio.get_running_loop()

                # Run in thread pool with new event loop
                with concurrent.futures.ThreadPoolExecutor() as executor:
                    future = executor.submit(
                        asyncio.run,
                        self.long_term_memory.get_conversation_messages(
                            conversation_id
                        ),
                    )
                    messages = future.result()

            except RuntimeError:
                # No event loop running
                messages = asyncio.run(
                    self.long_term_memory.get_conversation_messages(conversation_id)
                )

            # Convert to conversation history format
            conversation_history = []
            for msg in messages:
                history_msg = {
                    "role": msg.role,
                    "content": msg.content,
                }
                # Add agent name if it's an assistant message
                if msg.role == "assistant" and msg.agent_name:
                    history_msg["agent"] = msg.agent_name

                conversation_history.append(history_msg)

            print(
                f"Loaded {len(conversation_history)} messages from database for conversation {conversation_id}"
            )
            return conversation_history

        except Exception as e:
            print(f"Failed to load conversation history from database: {e}")
            import traceback

            traceback.print_exc()
            return []

    @traceable(name="agent_graph_process", run_type="chain")
    def process(self, message_input: MessageInput) -> GraphOutput:
        """
        Process a message through the graph.

        Args:
            message_input: Input message with metadata

        Returns:
            GraphOutput with response and metadata
        """
        start_time = time.time()

        # Generate conversation ID if not provided
        conversation_id = message_input.conversation_id or str(uuid.uuid4())

        # Get conversation history from memory or database
        conv_key = f"{message_input.user_id}:{conversation_id}"
        conversation_history = []

        # First check in-memory cache
        if conv_key in self.conversations:
            conversation_history = self.conversations[conv_key].messages
        # If not in cache but conversation_id was provided, load from database
        elif message_input.conversation_id and self.long_term_memory:
            conversation_history = self._load_conversation_history_from_db(
                conversation_id
            )

        # Prepare initial state
        initial_state: GraphState = {
            "message": message_input.content,
            "user_id": message_input.user_id,
            "conversation_id": conversation_id,
            "context": message_input.context or {},
            "routing_decision": None,
            "agent_response": None,
            "conversation_history": conversation_history,
            "selected_agent": None,
            "processing_start": start_time,
            "retrieved_context": None,
        }

        # Prepare metadata for LangSmith tracing using centralized utility
        run_metadata = create_trace_metadata(
            user_id=message_input.user_id,
            conversation_id=conversation_id,
            message_length=len(message_input.content),
            has_context=bool(message_input.context),
        )

        # Include thread identifier for checkpointing
        invoke_config: dict[str, Any] = {
            "configurable": {"thread_id": conversation_id},
        }

        # Run the graph with metadata
        if self.langsmith_client:
            # Add tags for better organization in LangSmith
            run_tags = create_trace_tags(
                user_id=message_input.user_id,
                conversation_id=conversation_id,
                additional_tags=["agent-graph"],
            )
            invoke_config["metadata"] = run_metadata
            invoke_config["tags"] = run_tags
            final_state = self.graph.invoke(
                initial_state,
                config=invoke_config,
            )
        else:
            final_state = self.graph.invoke(initial_state, config=invoke_config)

        # Calculate processing time
        processing_time_ms = (time.time() - start_time) * 1000

        # Build output
        metadata = {
            "routing_reasoning": final_state["routing_decision"]["reasoning"],
            "agent_metadata": final_state["agent_response"]["metadata"],
        }

        # Include retrieved context if available
        if final_state.get("retrieved_context"):
            metadata["retrieved_context"] = final_state["retrieved_context"]

        output = GraphOutput(
            response=final_state["agent_response"]["content"],
            selected_agent=final_state["selected_agent"],
            routing_confidence=final_state["routing_decision"]["confidence"],
            conversation_id=conversation_id,
            conversation_history=final_state["conversation_history"],
            processing_time_ms=processing_time_ms,
            metadata=metadata,
        )

        # Add additional metadata to LangSmith trace if enabled
        if self.langsmith_client:
            run_metadata.update(
                {
                    "selected_agent": final_state["selected_agent"],
                    "routing_confidence": final_state["routing_decision"]["confidence"],
                    "processing_time_ms": processing_time_ms,
                }
            )

        return output

    async def aprocess(self, message_input: MessageInput) -> GraphOutput:
        """
        Async process a message through the graph.

        Args:
            message_input: Input message with metadata

        Returns:
            GraphOutput with response and metadata
        """
        # Start fact processor if not already running
        if self.fact_processor and not self.fact_processor.is_running:
            await self.fact_processor.start()

        # For now, use sync version for main processing
        # In production, would use async graph execution
        return self.process(message_input)

    def get_conversation_state(
        self, user_id: str, conversation_id: str
    ) -> ConversationState | None:
        """Get the conversation state for a user."""
        conv_key = f"{user_id}:{conversation_id}"
        return self.conversations.get(conv_key)

    def add_agent(self, name: str, description: str) -> None:
        """Add a new agent to the graph."""
        # Add to router
        self.router.add_agent(name, description)

        # Add to config
        if name not in self.config.available_agents:
            self.config.available_agents.append(name)

        # Create a generic agent for now (in production, would load specific implementation)
        self.agents[name] = AgentFactory.create_agent(
            "assistant"
        )  # Using Assistant as template

        # Rebuild the graph to include new agent
        # Note: In production, we'd need a more sophisticated approach
        # to dynamically add nodes to the compiled graph

    def get_metrics(self) -> dict[str, Any]:
        """Get graph metrics."""
        metrics = self.metrics.copy()

        # Add fact processor metrics if available
        if self.fact_processor:
            metrics["fact_processor"] = self.fact_processor.get_stats()

        return metrics

    async def shutdown(self) -> None:
        """Gracefully shutdown the graph and its services."""
        if self.fact_processor:
            await self.fact_processor.stop()
        if self.short_term_memory:
            self.short_term_memory.close()
