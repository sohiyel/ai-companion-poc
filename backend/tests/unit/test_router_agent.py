"""Unit tests for RouterAgent."""

import pytest

from src.agents.router import RouterAgent, RoutingDecision


class TestRouterAgent:
    """Test suite for RouterAgent."""

    def test_router_agent_initialization(self, router_agent: RouterAgent) -> None:
        """Test RouterAgent initializes correctly."""
        assert router_agent is not None
        assert hasattr(router_agent, "route")
        assert hasattr(router_agent, "available_agents")

    def test_route_to_friend_agent(self, router_agent: RouterAgent) -> None:
        """Test routing to friend agent for casual conversation."""
        messages = [
            "Hey, how's your day going?",
            "I'm feeling a bit lonely today",
            "Want to chat about movies?",
            "I had such a funny experience today!",
        ]

        for message in messages:
            decision = router_agent.route(message)
            assert isinstance(decision, RoutingDecision)
            assert decision.agent == "friend"
            assert decision.confidence >= 0.0
            assert decision.confidence <= 1.0
            assert decision.reasoning is not None

    def test_route_to_coach_agent(self, router_agent: RouterAgent) -> None:
        """Test routing to coach agent for motivational requests."""
        messages = [
            "I need motivation to start exercising",
            "Help me set some goals for this year",
            "I'm struggling to stay focused on my project",
            "How can I improve my productivity?",
        ]

        coach_routes = 0
        for message in messages:
            decision = router_agent.route(message)
            assert isinstance(decision, RoutingDecision)
            if decision.agent == "coach":
                coach_routes += 1
            assert decision.confidence >= 0.0
            assert decision.confidence <= 1.0

        # At least some messages should route to coach
        assert (
            coach_routes >= 1
        ), f"Expected at least 1 coach routing, got {coach_routes}"

    def test_route_to_consultant_agent(self, router_agent: RouterAgent) -> None:
        """Test routing to consultant agent for professional advice."""
        messages = [
            "What's the best approach for system architecture?",
            "Can you analyze this business strategy?",
            "I need advice on project management",
            "What are the best practices for code review?",
        ]

        for message in messages:
            decision = router_agent.route(message)
            assert isinstance(decision, RoutingDecision)
            assert decision.agent == "consultant"
            assert decision.confidence >= 0.0
            assert decision.confidence <= 1.0

    def test_route_to_assistant_agent(self, router_agent: RouterAgent) -> None:
        """Test routing to assistant agent for task-oriented requests."""
        messages = [
            "Can you help me write an email?",
            "I need to organize my schedule",
            "Help me create a shopping list",
            "Can you summarize this document?",
        ]

        for message in messages:
            decision = router_agent.route(message)
            assert isinstance(decision, RoutingDecision)
            assert decision.agent == "assistant"
            assert decision.confidence >= 0.0
            assert decision.confidence <= 1.0

    def test_default_routing_for_ambiguous_messages(
        self, router_agent: RouterAgent
    ) -> None:
        """Test default routing for ambiguous messages."""
        messages = [
            "",
            "Hello",
            "Yes",
            "OK",
        ]

        for message in messages:
            decision = router_agent.route(message)
            assert isinstance(decision, RoutingDecision)
            assert decision.agent in router_agent.available_agents
            assert decision.confidence >= 0.0
            assert decision.confidence <= 1.0

    def test_routing_with_context(self, router_agent: RouterAgent) -> None:
        """Test routing with conversation context."""
        context = {
            "previous_agent": "coach",
            "conversation_history": [
                {"role": "user", "content": "I want to improve myself"},
                {"role": "assistant", "content": "Great! Let's set some goals."},
            ],
        }

        message = "What should I focus on first?"
        decision = router_agent.route(message, context=context)

        assert isinstance(decision, RoutingDecision)
        assert decision.agent in router_agent.available_agents
        assert decision.context_considered is True

    def test_available_agents_property(self, router_agent: RouterAgent) -> None:
        """Test available_agents property returns correct agents."""
        agents = router_agent.available_agents
        assert isinstance(agents, list)
        assert "friend" in agents
        assert "coach" in agents
        assert "consultant" in agents
        assert "assistant" in agents
        assert len(agents) >= 4

    def test_add_custom_agent(self, router_agent: RouterAgent) -> None:
        """Test adding a custom agent to the router."""
        router_agent.add_agent("therapist", description="Mental health support")
        assert "therapist" in router_agent.available_agents

    @pytest.mark.parametrize(
        "message,expected_agents",
        [
            ("I'm feeling sad", ["friend"]),
            ("Help me achieve my dreams", ["coach", "friend"]),  # Could go either way
            ("Review my business plan", ["consultant"]),
            ("Schedule a meeting for me", ["assistant"]),
        ],
    )
    def test_parametrized_routing(
        self, router_agent: RouterAgent, message: str, expected_agents: list[str]
    ) -> None:
        """Test routing with parametrized inputs."""
        decision = router_agent.route(message)
        assert (
            decision.agent in expected_agents
        ), f"Expected {expected_agents}, got {decision.agent}"

    async def test_async_route(self, router_agent: RouterAgent) -> None:
        """Test async routing capability."""
        message = "I need help with my project"
        decision = await router_agent.aroute(message)
        assert isinstance(decision, RoutingDecision)
        assert decision.agent in router_agent.available_agents

    def test_progress_message_routes_to_coach(self, router_agent: RouterAgent) -> None:
        """Messages about making progress should go to the coach agent."""
        router_agent.llm.invoke.side_effect = Exception("LLM unavailable for testing")

        decision = router_agent.route("I want to make progress in life")

        assert decision.agent == "coach"
        assert decision.confidence >= 0.0
