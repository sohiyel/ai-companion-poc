"""
Demonstration of LangSmith integration with AI Companion.

This script shows how to enable LangSmith tracing to monitor your LangGraph
workflows in real-time.

Prerequisites:
1. Sign up for LangSmith at https://smith.langchain.com/
2. Get your API key from Settings > API Keys
3. Set the environment variables in your .env file

To run this demo:
    python backend/examples/langsmith_demo.py
"""

import os
import sys
from pathlib import Path

# Add backend/src to path
backend_path = Path(__file__).parent.parent / "src"
sys.path.insert(0, str(backend_path))

from dotenv import load_dotenv

from config import SystemConfig
from graph import AgentGraph, GraphConfig, MessageInput


def main():
    """Run the LangSmith demo."""
    # Load environment variables
    load_dotenv()

    # Check if LangSmith is configured
    langsmith_enabled = os.getenv("LANGCHAIN_TRACING_V2", "").lower() == "true"
    langsmith_api_key = os.getenv("LANGCHAIN_API_KEY")
    langsmith_project = os.getenv("LANGCHAIN_PROJECT", "ai-companion")

    print("=" * 60)
    print("AI Companion - LangSmith Integration Demo")
    print("=" * 60)
    print()

    if not langsmith_enabled:
        print("⚠️  LangSmith tracing is DISABLED")
        print()
        print("To enable LangSmith tracing:")
        print("1. Add to your .env file:")
        print("   LANGCHAIN_TRACING_V2=true")
        print("   LANGCHAIN_API_KEY=your_langsmith_api_key")
        print("   LANGCHAIN_PROJECT=ai-companion")
        print()
        print("2. Get your API key from: https://smith.langchain.com/")
        print()
        print("Continuing with tracing disabled...")
        print()
    else:
        if not langsmith_api_key:
            print("❌ Error: LANGCHAIN_API_KEY not set!")
            print("Get your API key from: https://smith.langchain.com/")
            return

        print("✅ LangSmith tracing is ENABLED")
        print(f"📊 Project: {langsmith_project}")
        print(f"🔗 View traces at: https://smith.langchain.com/o/default/projects/p/{langsmith_project}")
        print()

    # Create system configuration
    system_config = SystemConfig.from_env()

    # Create graph configuration
    graph_config = GraphConfig(
        enable_memory=True,
        max_conversation_length=50,
    )

    # Initialize the agent graph
    print("Initializing Agent Graph...")
    try:
        agent_graph = AgentGraph(
            config=graph_config,
            enable_fact_extraction=False,  # Disable for demo
            system_config=system_config,
        )
        print("✓ Agent Graph initialized successfully")
        print()
    except Exception as e:
        print(f"❌ Failed to initialize Agent Graph: {e}")
        return

    # Demo messages to show different routing scenarios
    demo_messages = [
        {
            "content": "Hey there! How's it going?",
            "description": "Casual greeting (should route to Friend)",
        },
        {
            "content": "I need help staying motivated to exercise regularly",
            "description": "Motivation request (should route to Coach)",
        },
        {
            "content": "What's the best way to implement a distributed cache?",
            "description": "Technical question (should route to Consultant)",
        },
        {
            "content": "Help me organize my tasks for tomorrow",
            "description": "Practical task (should route to Assistant)",
        },
    ]

    user_id = "demo_user"
    conversation_id = None

    # Process each message
    for i, msg_data in enumerate(demo_messages, 1):
        print(f"Message {i}: {msg_data['description']}")
        print(f"User: {msg_data['content']}")
        print()

        # Create message input
        message_input = MessageInput(
            content=msg_data["content"],
            user_id=user_id,
            conversation_id=conversation_id,
        )

        # Process through the graph
        try:
            output = agent_graph.process(message_input)

            # Use the same conversation ID for follow-ups
            if conversation_id is None:
                conversation_id = output.conversation_id

            # Display results
            print(f"  Agent Selected: {output.selected_agent.upper()}")
            print(f"  Routing Confidence: {output.routing_confidence:.1%}")
            print(f"  Processing Time: {output.processing_time_ms:.2f}ms")
            print(f"  Response: {output.response[:150]}...")
            print()

            if langsmith_enabled:
                print(f"  ✓ Trace logged to LangSmith project '{langsmith_project}'")
                print()

        except Exception as e:
            print(f"  ❌ Error: {e}")
            print()

        print("-" * 60)
        print()

    # Display session metrics
    print("=" * 60)
    print("Session Metrics")
    print("=" * 60)
    metrics = agent_graph.get_metrics()
    print(f"Total Messages: {metrics['total_messages_processed']}")
    print(f"Average Processing Time: {metrics.get('average_processing_time_ms', 0):.2f}ms")
    print(f"Average Routing Confidence: {metrics['routing_accuracy']:.1%}")
    print()
    print("Agent Usage:")
    for agent, count in metrics["agent_usage"].items():
        print(f"  {agent}: {count} messages")
    print()

    if langsmith_enabled:
        print("=" * 60)
        print("View Your Traces in LangSmith")
        print("=" * 60)
        print("🔗 https://smith.langchain.com/")
        print()
        print("In LangSmith, you can:")
        print("  • View detailed execution traces for each message")
        print("  • See routing decisions and confidence scores")
        print("  • Monitor LLM calls and token usage")
        print("  • Analyze performance metrics")
        print("  • Debug errors and edge cases")
        print("  • Track costs across agents")
        print()


if __name__ == "__main__":
    main()
