"""Unit tests for the FactUpdaterAgent."""

import pytest
from src.agents.fact_updater import (
    FactUpdateAction,
    FactUpdateResult,
    FactUpdaterAgent,
)
from src.agents.llm_stub import StubLLM


@pytest.fixture
def fact_updater_agent():
    """Create a fact updater agent with stub LLM for testing."""
    stub_response = """
    {
        "actions": [
            {
                "action": "update",
                "existing_fact_key": "age",
                "new_fact_key": "age",
                "updated_value": "26",
                "confidence_adjustment": 0.0,
                "reasoning": "Age naturally increased by one year"
            }
        ],
        "analysis_summary": "Found one fact update"
    }
    """
    llm = StubLLM(stub_response)
    return FactUpdaterAgent(llm=llm)


class TestFactUpdaterAgent:
    """Test suite for FactUpdaterAgent."""

    def test_fact_updater_initialization(self, fact_updater_agent):
        """Test FactUpdaterAgent initializes correctly."""
        assert fact_updater_agent is not None
        assert fact_updater_agent.llm is not None

    def test_process_with_no_facts(self, fact_updater_agent):
        """Test processing with no facts."""
        context = {"extracted_facts": [], "retrieved_facts": []}

        response = fact_updater_agent.process("test message", context)

        assert response.agent_name == "fact_updater"
        assert response.metadata["action_count"] == 0
        assert "consistent" in response.content.lower()

    def test_process_with_fact_update(self, fact_updater_agent):
        """Test processing with fact update action."""
        extracted_facts = [
            {
                "fact_type": "demographics",
                "fact_key": "age",
                "fact_value": "26",
                "confidence_score": 0.9,
            }
        ]
        retrieved_facts = [
            {
                "id": 1,
                "type": "demographics",
                "key": "age",
                "value": "25",
                "confidence": 0.8,
            }
        ]
        context = {"extracted_facts": extracted_facts, "retrieved_facts": retrieved_facts}

        response = fact_updater_agent.process("I'm 26 now", context)

        assert response.agent_name == "fact_updater"
        assert response.metadata["action_count"] > 0
        assert len(response.metadata["actions"]) > 0
        assert response.metadata["extracted_facts_count"] == 1
        assert response.metadata["retrieved_facts_count"] == 1

    def test_analyze_fact_updates_with_contradiction(self):
        """Test analyzing contradictory facts."""
        stub_response = """
        {
            "actions": [
                {
                    "action": "deprecate",
                    "existing_fact_key": "location",
                    "new_fact_key": "location",
                    "updated_value": null,
                    "confidence_adjustment": -0.5,
                    "reasoning": "User moved from New York to San Francisco"
                }
            ],
            "analysis_summary": "Location changed - deprecating old fact"
        }
        """
        agent = FactUpdaterAgent(llm=StubLLM(stub_response))

        extracted_facts = [
            {
                "fact_type": "demographics",
                "fact_key": "location",
                "fact_value": "San Francisco",
                "confidence_score": 0.9,
            }
        ]
        retrieved_facts = [
            {
                "id": 1,
                "type": "demographics",
                "key": "location",
                "value": "New York",
                "confidence": 0.8,
            }
        ]

        result = agent._analyze_fact_updates(extracted_facts, retrieved_facts, {})

        assert len(result.actions) > 0
        assert result.actions[0].action == "deprecate"
        assert "location" in result.actions[0].existing_fact_key

    def test_analyze_fact_updates_with_merge(self):
        """Test analyzing facts that should be merged."""
        stub_response = """
        {
            "actions": [
                {
                    "action": "merge",
                    "existing_fact_key": "occupation",
                    "new_fact_key": "occupation",
                    "updated_value": "Senior Software Engineer",
                    "confidence_adjustment": 0.1,
                    "reasoning": "New fact provides more specific details"
                }
            ],
            "analysis_summary": "Merged occupation details"
        }
        """
        agent = FactUpdaterAgent(llm=StubLLM(stub_response))

        extracted_facts = [
            {
                "fact_type": "demographics",
                "fact_key": "occupation",
                "fact_value": "Senior Software Engineer",
                "confidence_score": 0.85,
            }
        ]
        retrieved_facts = [
            {
                "id": 1,
                "type": "demographics",
                "key": "occupation",
                "value": "Software Engineer",
                "confidence": 0.8,
            }
        ]

        result = agent._analyze_fact_updates(extracted_facts, retrieved_facts, {})

        assert len(result.actions) > 0
        assert result.actions[0].action == "merge"
        assert result.actions[0].updated_value == "Senior Software Engineer"

    def test_analyze_fact_updates_with_conflict(self):
        """Test analyzing facts with conflicts."""
        stub_response = """
        {
            "actions": [
                {
                    "action": "flag_conflict",
                    "existing_fact_key": "favorite_color",
                    "new_fact_key": "favorite_color",
                    "updated_value": null,
                    "confidence_adjustment": -0.3,
                    "reasoning": "Contradictory preferences detected"
                }
            ],
            "analysis_summary": "Flagged conflict in color preference"
        }
        """
        agent = FactUpdaterAgent(llm=StubLLM(stub_response))

        extracted_facts = [
            {
                "fact_type": "preferences",
                "fact_key": "favorite_color",
                "fact_value": "red",
                "confidence_score": 0.7,
            }
        ]
        retrieved_facts = [
            {
                "id": 1,
                "type": "preferences",
                "key": "favorite_color",
                "value": "blue",
                "confidence": 0.7,
            }
        ]

        result = agent._analyze_fact_updates(extracted_facts, retrieved_facts, {})

        assert len(result.actions) > 0
        assert result.actions[0].action == "flag_conflict"
        assert result.actions[0].confidence_adjustment < 0

    def test_analyze_fact_updates_with_no_action_needed(self):
        """Test analyzing compatible facts that need no action."""
        stub_response = """
        {
            "actions": [],
            "analysis_summary": "All facts are compatible - no updates needed"
        }
        """
        agent = FactUpdaterAgent(llm=StubLLM(stub_response))

        extracted_facts = [
            {
                "fact_type": "preferences",
                "fact_key": "hobby",
                "fact_value": "reading",
                "confidence_score": 0.8,
            }
        ]
        retrieved_facts = [
            {
                "id": 1,
                "type": "preferences",
                "key": "favorite_food",
                "value": "pizza",
                "confidence": 0.8,
            }
        ]

        result = agent._analyze_fact_updates(extracted_facts, retrieved_facts, {})

        assert len(result.actions) == 0
        assert "compatible" in result.analysis_summary.lower()

    @pytest.mark.asyncio
    async def test_aprocess(self, fact_updater_agent):
        """Test async processing."""
        extracted_facts = [
            {
                "fact_type": "demographics",
                "fact_key": "age",
                "fact_value": "26",
                "confidence_score": 0.9,
            }
        ]
        retrieved_facts = [
            {
                "id": 1,
                "type": "demographics",
                "key": "age",
                "value": "25",
                "confidence": 0.8,
            }
        ]
        context = {"extracted_facts": extracted_facts, "retrieved_facts": retrieved_facts}

        response = await fact_updater_agent.aprocess("I'm 26 now", context)

        assert response.agent_name == "fact_updater"
        assert response.metadata["action_count"] > 0

    def test_get_fallback_response(self, fact_updater_agent):
        """Test fallback response."""
        fallback = fact_updater_agent.get_fallback_response()
        assert isinstance(fallback, str)
        assert len(fallback) > 0


class TestFactUpdateAction:
    """Test FactUpdateAction model."""

    def test_fact_update_action_creation(self):
        """Test creating a FactUpdateAction."""
        action = FactUpdateAction(
            action="update",
            existing_fact_key="age",
            new_fact_key="age",
            updated_value="30",
            confidence_adjustment=0.1,
            reasoning="Age updated",
        )

        assert action.action == "update"
        assert action.existing_fact_key == "age"
        assert action.updated_value == "30"
        assert action.confidence_adjustment == 0.1

    def test_fact_update_action_with_optional_fields(self):
        """Test FactUpdateAction with optional fields."""
        action = FactUpdateAction(
            action="deprecate",
            existing_fact_key="old_fact",
            reasoning="No longer valid",
        )

        assert action.action == "deprecate"
        assert action.existing_fact_key == "old_fact"
        assert action.new_fact_key is None
        assert action.updated_value is None
        assert action.confidence_adjustment == 0.0


class TestFactUpdateResult:
    """Test FactUpdateResult model."""

    def test_fact_update_result_creation(self):
        """Test creating a FactUpdateResult."""
        actions = [
            FactUpdateAction(
                action="update",
                existing_fact_key="age",
                new_fact_key="age",
                updated_value="30",
                confidence_adjustment=0.1,
                reasoning="Updated age",
            )
        ]

        result = FactUpdateResult(
            actions=actions, analysis_summary="Found 1 update"
        )

        assert len(result.actions) == 1
        assert result.analysis_summary == "Found 1 update"

    def test_fact_update_result_empty(self):
        """Test empty FactUpdateResult."""
        result = FactUpdateResult(actions=[], analysis_summary="No updates")

        assert len(result.actions) == 0
        assert result.analysis_summary == "No updates"
