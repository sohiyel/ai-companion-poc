"""Agent modules for AI Companion."""

from .assistant import AssistantAgent
from .base import AgentNode, AgentResponse, ConversationState
from .coach import CoachAgent
from .consultant import ConsultantAgent
from .fact_extractor import FactExtractionAgent
from .fact_updater import FactUpdaterAgent
from .factory import AgentFactory
from .friend import FriendAgent
from .router import RouterAgent, RoutingDecision

__all__ = [
    "AgentNode",
    "AgentResponse",
    "ConversationState",
    "RouterAgent",
    "RoutingDecision",
    "FriendAgent",
    "CoachAgent",
    "ConsultantAgent",
    "AssistantAgent",
    "FactExtractionAgent",
    "FactUpdaterAgent",
    "AgentFactory",
]
