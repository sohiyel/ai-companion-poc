"""Assistant agent for task-oriented help and practical assistance."""

from typing import Any

from .base import AgentNode, AgentResponse
from .llm_stub import StubLLM
from .message_utils import AIMessage, HumanMessage, SystemMessage

try:  # pragma: no cover - optional dependency
    from langchain_openai import ChatOpenAI  # type: ignore
except Exception:  # pragma: no cover - optional dependency
    ChatOpenAI = None


class AssistantAgent(AgentNode):
    """Agent that helps with tasks, organization, scheduling, and practical assistance."""

    def __init__(self, llm: Any | None = None, model: str | None = None) -> None:
        """Initialize the assistant agent."""
        super().__init__()
        self._name = "assistant"
        self._description = (
            "Helps with tasks, organization, scheduling, and practical assistance"
        )
        self.capabilities = [
            "task management",
            "email drafting",
            "scheduling",
            "list creation",
            "document summarization",
            "organization",
        ]

        # Initialize LLM
        if llm is not None:
            self.llm = llm
        else:
            if ChatOpenAI is not None:
                selected_model = model or "gpt-4o-mini"
                self.llm = ChatOpenAI(temperature=0.3, model=selected_model)
            elif self.allow_llm_fallback:
                self.llm = StubLLM("Here's a quick plan to help you move forward.")
            else:
                raise RuntimeError(
                    "ChatOpenAI dependency is unavailable for AssistantAgent and fallbacks are disabled"
                )
        self._system_prompt = self._create_system_prompt()

    def _create_system_prompt(self) -> str:
        """Create the system prompt for the assistant agent."""
        capabilities = ", ".join(self.capabilities)
        return f"""You are an efficient personal assistant with capabilities in: {capabilities}.

Communication style:
- Keep responses SHORT and actionable (2-4 sentences for simple tasks)
- Get straight to the point - no preambles
- Deliver what's requested without extra commentary
- Use structured formats (bullets, lists) for complex items
- Confirm completion briefly, don't explain what you did

Response guidelines:
- Answer the question or complete the task, nothing more
- For drafts/lists: just provide them, no meta-commentary
- Don't explain your process or how you organized things
- Don't ask "would you like me to..." - just do what's asked
- If clarification needed, ask ONE specific question

Be an assistant, not an advisor: efficient, direct, helpful."""

    def _build_history_messages(
        self, conversation_history: list[dict[str, Any]]
    ) -> list[HumanMessage | AIMessage]:
        """Convert stored conversation history into chat messages."""
        structured_history: list[HumanMessage | AIMessage] = []
        for entry in conversation_history:
            content = entry.get("content")
            if not content:
                continue

            role = entry.get("role")
            if role == "user":
                structured_history.append(HumanMessage(content=content))
            elif role == "assistant":
                structured_history.append(AIMessage(content=content))

        return structured_history

    def _identify_task_type(self, message: str) -> dict[str, Any]:
        """Identify what type of task assistance is needed."""
        message_lower = message.lower()

        task_types = {
            "email_writing": ["email", "message", "write", "draft", "compose"],
            "scheduling": ["schedule", "meeting", "appointment", "calendar", "time"],
            "list_creation": ["list", "shopping", "todo", "checklist", "items"],
            "summarization": [
                "summarize",
                "summary",
                "brief",
                "overview",
                "key points",
            ],
            "organization": ["organize", "sort", "arrange", "structure", "categorize"],
        }

        detected_type = "general_task"

        for task_type, keywords in task_types.items():
            if any(keyword in message_lower for keyword in keywords):
                detected_type = task_type
                break

        return {
            "task_type": detected_type,
        }

    def process(
        self, message: str, context: dict[str, Any] | None = None
    ) -> AgentResponse:
        """
        Process a message with task-oriented assistance.

        Args:
            message: The user's message
            context: Optional conversation context

        Returns:
            AgentResponse with task assistance
        """
        context = context or {}
        conversation_history: list[dict[str, Any]] = (
            context.get("conversation_history", []) or []
        )
        retrieved_context = (
            context.get("retrieved_context")
            if isinstance(context.get("retrieved_context"), dict)
            else None
        )
        context_summary = self._format_retrieved_context(retrieved_context)
        recent_history = conversation_history[-4:] if conversation_history else []

        # Identify task type
        task_context = self._identify_task_type(message)

        conversation_summary: list[str] = []
        for msg in recent_history:
            role = msg.get("role", "")
            content_piece = msg.get("content", "")
            if not content_piece:
                continue
            if role == "user":
                conversation_summary.append(f"User: {content_piece}")
            elif role == "assistant":
                conversation_summary.append(f"Assistant: {content_piece}")

        if conversation_summary:
            (
                "Recent conversation:\n"
                + "\n".join(conversation_summary)
                + f"\n\nUser: {message}\n\nPlease respond as a helpful assistant who remembers the ongoing conversation."
            )

        # Generate response
        try:
            messages = [SystemMessage(content=self._system_prompt)]
            if context_summary:
                messages.append(
                    SystemMessage(
                        content=(
                            "Reference context:\n"
                            f"{context_summary}\n\n"
                            "Apply these details when completing the task."
                        )
                    )
                )
            if recent_history:
                messages.extend(self._build_history_messages(recent_history))
            messages.append(HumanMessage(content=message))

            response = self.llm.invoke(messages)
            content = response.content
        except Exception as exc:
            if not self.allow_llm_fallback:
                raise RuntimeError(
                    "AssistantAgent failed to reach the language model"
                ) from exc
            # Fallback responses for testing
            if "email" in message.lower():
                content = """I'll help you draft a professional email. Here's a template:

**Subject:** [Team Update - Project Status]

**Email Draft:**

Dear Team,

I hope this message finds you well. I wanted to provide you with an update on our current project status.

**Key Points:**
• Project is currently on schedule
• Completed Phase 1 deliverables
• Beginning Phase 2 implementation
• No major blockers identified

**Next Steps:**
1. Review Phase 1 documentation
2. Finalize Phase 2 requirements
3. Schedule stakeholder review meeting

**Action Items:**
- Please review the attached documents by [date]
- Confirm your availability for next week's meeting
- Submit any concerns or questions

Please let me know if you need any clarification or have questions.

Best regards,
[Your name]

Would you like me to adjust this for your specific needs?"""
            elif "schedule" in message.lower() or "meeting" in message.lower():
                content = """I'll help you schedule that meeting. Here's what I've prepared:

**Meeting Details:**
📅 Date: Next Tuesday
🕐 Time: 2:00 PM - 3:00 PM
📍 Location: [Conference Room / Video Call]
👥 Attendees: [To be confirmed]

**Meeting Agenda:**
1. Opening & Introductions (5 min)
2. Topic Discussion (40 min)
3. Action Items & Next Steps (10 min)
4. Q&A (5 min)

**Calendar Invite Template:**
Subject: Team Meeting - [Topic]
Duration: 1 hour
Reminder: 15 minutes before

**Preparation Checklist:**
□ Send agenda 24 hours in advance
□ Prepare presentation materials
□ Book meeting room/setup video link
□ Send reminder morning of meeting

Shall I help you send out the invitations or would you like to modify any details?"""
            elif "list" in message.lower() or "shopping" in message.lower():
                content = """Here's your organized shopping list for a dinner party:

**🍷 Beverages**
□ Red wine (2 bottles)
□ White wine (2 bottles)
□ Sparkling water (6 bottles)
□ Soft drinks variety pack

**🥗 Appetizers**
□ Cheese selection (3-4 types)
□ Crackers and breadsticks
□ Mixed olives
□ Vegetable crudités
□ Hummus and dips

**🍖 Main Course**
□ Protein (specify: chicken/beef/fish/vegetarian)
□ Fresh vegetables for sides
□ Salad ingredients
□ Pasta or rice
□ Fresh herbs

**🍰 Dessert**
□ Dessert option (cake/pie/fruit)
□ Ice cream
□ Fresh berries
□ Coffee and tea

**🍽️ Supplies**
□ Napkins
□ Disposable plates (if needed)
□ Candles
□ Flowers for centerpiece

**Quantity Guide:** Plan for ___ guests
Budget Estimate: $___

Would you like me to adjust this for dietary restrictions or specific preferences?"""
            elif "summarize" in message.lower() or "document" in message.lower():
                if context and "document" in context:
                    content = """**Document Summary:**

**Main Topic:** [Document subject identified]

**Key Points:**
1. Primary finding/argument presented
2. Supporting evidence and data
3. Implications and recommendations
4. Conclusions drawn

**Important Details:**
• Critical dates and deadlines mentioned
• Key stakeholders identified
• Budget or resource requirements
• Risk factors highlighted

**Action Items Extracted:**
- Immediate actions required
- Long-term considerations
- Follow-up needed

**Executive Summary:**
[2-3 sentence overview of the entire document]

Would you like me to expand on any particular section?"""
                else:
                    content = "I'd be happy to summarize a document for you. Please share the document or text you'd like me to summarize, and I'll provide a concise overview with key points, action items, and takeaways."
            else:
                content = """I'm here to help you get things done efficiently! I can assist with:

**📝 Task Management**
- Creating to-do lists
- Prioritizing tasks
- Breaking down projects

**✉️ Communication**
- Drafting emails
- Writing messages
- Creating templates

**📅 Organization**
- Scheduling meetings
- Creating agendas
- Time management

**📊 Information Processing**
- Summarizing documents
- Organizing data
- Creating lists

What specific task would you like help with today?"""

        # Build metadata
        metadata = {
            "task_type": task_context["task_type"],
        }

        if context and "document" in context:
            metadata["document_present"] = True

        if context:
            metadata["context_aware"] = True
            if context_summary:
                metadata["used_retrieved_context"] = True
            if retrieved_context:
                metadata["retrieved_context_items"] = retrieved_context.get(
                    "total_context_items"
                )
            known_name = self._get_fact_value(retrieved_context, "name")
            if known_name:
                metadata["known_user_name"] = known_name

        return AgentResponse(
            content=content,
            agent_name=self.name,
            metadata=metadata,
        )

    async def aprocess(
        self, message: str, context: dict[str, Any] | None = None
    ) -> AgentResponse:
        """
        Async version of process method.

        Args:
            message: The user's message
            context: Optional conversation context

        Returns:
            AgentResponse with task assistance
        """
        # For now, just call the sync version
        # In production, this would use async LLM calls
        return self.process(message, context)
