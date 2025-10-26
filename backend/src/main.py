"""Main entry point for the AI Companion agent system."""

import os

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

from src.graph import AgentGraph, GraphConfig, MessageInput


def create_mock_llm() -> ChatOpenAI:
    """Create a mock LLM for testing without API keys."""
    # This creates an LLM that won't actually call OpenAI
    # In production, you'd use a real API key
    os.environ["OPENAI_API_KEY"] = "sk-mock-key-for-testing"
    return ChatOpenAI(temperature=0.5, model="gpt-3.5-turbo")


def main() -> None:
    """Main function to demonstrate the agent graph system."""
    # Load environment variables
    load_dotenv()

    # Set mock API key if not present (for demo purposes)
    if not os.getenv("OPENAI_API_KEY"):
        os.environ["OPENAI_API_KEY"] = "sk-mock-key-for-testing"
        print("⚠️  Using mock API key for demonstration")

    # Create graph configuration
    config = GraphConfig(
        available_agents=["friend", "coach", "consultant", "assistant"],
        default_agent="assistant",
        enable_memory=True,
        max_conversation_length=50,
    )

    # Initialize the agent graph
    print("Initializing AI Companion Agent Graph...")
    agent_graph = AgentGraph(config=config)

    # Demo messages to show routing
    demo_messages = [
        "Hey, how's your day going?",  # Should route to friend
        "I need motivation to start my fitness journey",  # Should route to coach
        "What's the best architecture for a microservices system?",  # Should route to consultant
        "Help me create a shopping list for dinner",  # Should route to assistant
    ]

    user_id = "demo_user"
    conversation_id = None

    print("\n" + "=" * 60)
    print("AI Companion Multi-Agent System Demo")
    print("=" * 60)

    for message in demo_messages:
        print(f"\n📨 User: {message}")

        # Create message input
        message_input = MessageInput(
            content=message,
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
            print(f"🤖 Agent: {output.selected_agent.upper()}")
            print(f"   Confidence: {output.routing_confidence:.2%}")
            print(f"   Processing Time: {output.processing_time_ms:.2f}ms")
            print(f"\n💬 Response: {output.response[:200]}...")

        except Exception as e:
            print(f"❌ Error processing message: {e}")
            print("   (This is expected if OpenAI API key is not configured)")

    # Display metrics
    print("\n" + "=" * 60)
    print("Session Metrics")
    print("=" * 60)
    metrics = agent_graph.get_metrics()
    print(f"Total Messages Processed: {metrics['total_messages_processed']}")
    print(
        f"Average Processing Time: {metrics.get('average_processing_time_ms', 0):.2f}ms"
    )
    print(f"Routing Accuracy: {metrics['routing_accuracy']:.2%}")
    print("\nAgent Usage:")
    for agent, count in metrics["agent_usage"].items():
        print(f"  - {agent}: {count} messages")


def interactive_mode() -> None:
    """Run the agent graph in interactive mode."""
    # Load environment variables
    load_dotenv()

    # Check for API key
    if not os.getenv("OPENAI_API_KEY"):
        print("⚠️  No OpenAI API key found. Using mock responses.")
        print("   Set OPENAI_API_KEY environment variable for full functionality.")
        print()

    # Create graph
    config = GraphConfig(enable_memory=True)
    agent_graph = AgentGraph(config=config)

    print("=" * 60)
    print("AI Companion - Interactive Mode")
    print("=" * 60)
    print("Type 'quit' to exit, 'metrics' to see stats")
    print()

    user_id = "interactive_user"
    conversation_id = None

    while True:
        try:
            # Get user input
            user_input = input("You: ").strip()

            if user_input.lower() == "quit":
                print("Goodbye! 👋")
                break

            if user_input.lower() == "metrics":
                metrics = agent_graph.get_metrics()
                print("\nMetrics:")
                print(f"  Messages: {metrics['total_messages_processed']}")
                print(f"  Agent Usage: {metrics['agent_usage']}")
                print()
                continue

            if not user_input:
                continue

            # Process message
            message_input = MessageInput(
                content=user_input,
                user_id=user_id,
                conversation_id=conversation_id,
            )

            output = agent_graph.process(message_input)

            if conversation_id is None:
                conversation_id = output.conversation_id

            # Display response
            print(f"\n{output.selected_agent.upper()}: {output.response}\n")

        except KeyboardInterrupt:
            print("\nGoodbye! 👋")
            break
        except Exception as e:
            print(f"Error: {e}\n")


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1 and sys.argv[1] == "interactive":
        interactive_mode()
    else:
        main()
