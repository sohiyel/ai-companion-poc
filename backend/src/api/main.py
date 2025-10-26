"""FastAPI application for AI Companion backend."""

import os
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from src.db.database import cleanup_database, get_database_manager, init_database
from src.graph.workflow import AgentGraph, GraphConfig, GraphOutput, MessageInput
from src.services.fact_processor import FactProcessorService

# Global instances
agent_graph: AgentGraph | None = None
fact_processor: FactProcessorService | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Manage application lifecycle."""
    global agent_graph, fact_processor

    # Startup
    print("Starting AI Companion backend...")

    # Initialize database
    if os.getenv("FACT_EXTRACTION_ENABLED", "true").lower() == "true":
        try:
            await init_database()
            print("Database initialized")
        except Exception as e:
            print(f"Failed to initialize database: {e}")

    # Initialize agent graph
    config = GraphConfig()
    enable_facts = os.getenv("FACT_EXTRACTION_ENABLED", "true").lower() == "true"
    agent_graph = AgentGraph(config=config, enable_fact_extraction=enable_facts)
    print("Agent graph initialized")

    # Start fact processor if enabled
    if enable_facts and agent_graph.fact_processor:
        fact_processor = agent_graph.fact_processor
        await fact_processor.start()
        print("Fact processor started")

    yield

    # Shutdown
    print("Shutting down AI Companion backend...")

    # Stop fact processor
    if fact_processor:
        await fact_processor.stop()

    # Cleanup database
    await cleanup_database()

    print("Shutdown complete")


# Create FastAPI app
app = FastAPI(
    title="AI Companion Backend",
    description="Multi-agent system for personalized AI interactions",
    version="0.1.0",
    lifespan=lifespan,
)

# Configure CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure appropriately for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# Request/Response models
class ChatRequest(BaseModel):
    """Chat request model."""

    message: str
    user_id: str
    conversation_id: str | None = None
    context: dict[str, Any] | None = None


class HealthResponse(BaseModel):
    """Health check response."""

    status: str
    version: str
    services: dict[str, str]


class MetricsResponse(BaseModel):
    """Metrics response."""

    metrics: dict[str, Any]


class UserFactsResponse(BaseModel):
    """User facts response."""

    user_id: str
    facts: list[dict[str, Any]]
    count: int


# API Endpoints
@app.get("/")
async def root():
    """Root endpoint."""
    return {
        "message": "AI Companion Backend API",
        "version": "0.1.0",
        "docs": "/docs",
    }


@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint."""
    services = {"graph": "healthy"}

    # Check database
    try:
        db_manager = get_database_manager()
        if await db_manager.test_connection():
            services["database"] = "healthy"
        else:
            services["database"] = "unhealthy"
    except Exception:
        services["database"] = "disabled"

    # Check fact processor
    if fact_processor and fact_processor.is_running:
        services["fact_processor"] = "healthy"
    else:
        services["fact_processor"] = "disabled"

    return HealthResponse(
        status="healthy",
        version="0.1.0",
        services=services,
    )


@app.post("/chat", response_model=GraphOutput)
async def chat(request: ChatRequest):
    """
    Process a chat message through the agent graph.

    Args:
        request: Chat request with message and metadata

    Returns:
        Agent response with routing information
    """
    if not agent_graph:
        raise HTTPException(status_code=503, detail="Agent graph not initialized")

    try:
        # Create message input
        message_input = MessageInput(
            content=request.message,
            user_id=request.user_id,
            conversation_id=request.conversation_id,
            context=request.context,
        )

        # Process message
        response = await agent_graph.aprocess(message_input)

        return response

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Processing error: {str(e)}") from e


@app.get("/metrics", response_model=MetricsResponse)
async def get_metrics():
    """Get system metrics."""
    if not agent_graph:
        raise HTTPException(status_code=503, detail="Agent graph not initialized")

    metrics = agent_graph.get_metrics()

    return MetricsResponse(metrics=metrics)


@app.get("/users/{user_id}/facts", response_model=UserFactsResponse)
async def get_user_facts(user_id: str, min_confidence: float = 0.3):
    """
    Get extracted facts for a user.

    Args:
        user_id: User identifier
        min_confidence: Minimum confidence threshold

    Returns:
        List of user facts
    """
    if not fact_processor:
        raise HTTPException(status_code=503, detail="Fact processor not available")

    try:
        facts = await fact_processor.get_user_facts(user_id, min_confidence)

        # Convert to dict format
        facts_data = [
            {
                "type": fact.fact_type,
                "category": fact.fact_category,
                "key": fact.fact_key,
                "value": fact.fact_value,
                "confidence": fact.confidence_score,
                "last_updated": fact.last_updated.isoformat(),
                "extraction_count": fact.extraction_count,
            }
            for fact in facts
        ]

        return UserFactsResponse(
            user_id=user_id,
            facts=facts_data,
            count=len(facts_data),
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error retrieving facts: {str(e)}") from e


@app.get("/users/{user_id}/conversations")
async def get_user_conversations(user_id: str, limit: int = 50, offset: int = 0):
    """
    Get all conversations for a user.

    Args:
        user_id: User identifier
        limit: Maximum number of conversations to return
        offset: Offset for pagination

    Returns:
        List of conversations
    """
    if not agent_graph or not agent_graph.long_term_memory:
        raise HTTPException(status_code=503, detail="Long-term memory not available")

    try:
        conversations = await agent_graph.long_term_memory.get_user_conversations(
            user_id, limit=limit, offset=offset
        )

        return {
            "user_id": user_id,
            "conversations": [
                {
                    "id": conv.id,
                    "title": conv.title,
                    "created_at": conv.created_at.isoformat(),
                    "last_message_at": conv.last_message_at.isoformat(),
                    "message_count": conv.message_count,
                }
                for conv in conversations
            ],
            "count": len(conversations),
        }

    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"Error retrieving conversations: {str(e)}"
        ) from e


@app.get("/conversations/{conversation_id}")
async def get_conversation(conversation_id: str):
    """
    Get conversation details.

    Args:
        conversation_id: Conversation identifier

    Returns:
        Conversation details
    """
    if not agent_graph or not agent_graph.long_term_memory:
        raise HTTPException(status_code=503, detail="Long-term memory not available")

    try:
        conversation = await agent_graph.long_term_memory.get_conversation(
            conversation_id
        )

        if not conversation:
            raise HTTPException(status_code=404, detail="Conversation not found")

        return {
            "id": conversation.id,
            "user_id": conversation.user_id,
            "title": conversation.title,
            "created_at": conversation.created_at.isoformat(),
            "last_message_at": conversation.last_message_at.isoformat(),
            "message_count": conversation.message_count,
            "metadata": conversation.extra_data,
        }

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"Error retrieving conversation: {str(e)}"
        ) from e


@app.get("/conversations/{conversation_id}/messages")
async def get_conversation_messages(
    conversation_id: str, limit: int = 100, offset: int = 0
):
    """
    Get messages for a conversation.

    Args:
        conversation_id: Conversation identifier
        limit: Maximum number of messages to return
        offset: Offset for pagination

    Returns:
        List of messages
    """
    if not agent_graph or not agent_graph.long_term_memory:
        raise HTTPException(status_code=503, detail="Long-term memory not available")

    try:
        messages = await agent_graph.long_term_memory.get_conversation_messages(
            conversation_id, limit=limit, offset=offset
        )

        return {
            "conversation_id": conversation_id,
            "messages": [
                {
                    "id": msg.id,
                    "role": msg.role,
                    "content": msg.content,
                    "timestamp": msg.timestamp.isoformat(),
                    "agent_name": msg.agent_name,
                    "routing_confidence": msg.routing_confidence,
                }
                for msg in messages
            ],
            "count": len(messages),
        }

    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"Error retrieving messages: {str(e)}"
        ) from e


@app.post("/conversations/{conversation_id}/title")
async def update_conversation_title(conversation_id: str, title: str):
    """
    Update conversation title.

    Args:
        conversation_id: Conversation identifier
        title: New title

    Returns:
        Updated conversation
    """
    if not agent_graph or not agent_graph.long_term_memory:
        raise HTTPException(status_code=503, detail="Long-term memory not available")

    try:
        conversation = await agent_graph.long_term_memory.update_conversation_title(
            conversation_id, title
        )

        return {
            "id": conversation.id,
            "title": conversation.title,
            "updated": True,
        }

    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e)) from e
    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"Error updating title: {str(e)}"
        ) from e


@app.delete("/conversations/{conversation_id}")
async def delete_conversation(conversation_id: str):
    """
    Delete a conversation and all its messages.

    Args:
        conversation_id: Conversation identifier

    Returns:
        Deletion status
    """
    if not agent_graph or not agent_graph.long_term_memory:
        raise HTTPException(status_code=503, detail="Long-term memory not available")

    try:
        deleted = await agent_graph.long_term_memory.delete_conversation(
            conversation_id
        )

        if not deleted:
            raise HTTPException(status_code=404, detail="Conversation not found")

        return {"conversation_id": conversation_id, "deleted": True}

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"Error deleting conversation: {str(e)}"
        ) from e


@app.post("/admin/decay")
async def trigger_confidence_decay():
    """
    Manually trigger confidence decay for all facts.
    Admin endpoint - should be protected in production.
    """
    if not fact_processor:
        raise HTTPException(status_code=503, detail="Fact processor not available")

    try:
        await fact_processor.apply_global_decay()
        return {"status": "success", "message": "Confidence decay applied"}

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error applying decay: {str(e)}") from e


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "src.api.main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
    )
