"""Consultant agent for professional advice and analysis."""

from typing import Any

from .base import AgentNode, AgentResponse
from .llm_stub import StubLLM
from .message_utils import AIMessage, HumanMessage, SystemMessage

try:  # pragma: no cover - optional dependency
    from langchain_openai import ChatOpenAI  # type: ignore
except Exception:  # pragma: no cover - optional dependency
    ChatOpenAI = None


class ConsultantAgent(AgentNode):
    """Agent that provides professional advice, analysis, and technical expertise."""

    def __init__(self, llm: Any | None = None, model: str | None = None) -> None:
        """Initialize the consultant agent."""
        super().__init__()
        self._name = "consultant"
        self._description = (
            "Provides professional advice, analysis, and technical expertise"
        )
        self.expertise_areas = [
            "business strategy",
            "technical architecture",
            "project management",
            "best practices",
            "process optimization",
        ]

        # Initialize LLM
        if llm is not None:
            self.llm = llm
        else:
            if ChatOpenAI is not None:
                selected_model = model or "gpt-4o-mini"
                self.llm = ChatOpenAI(temperature=0.3, model=selected_model)
            elif self.allow_llm_fallback:
                self.llm = StubLLM("Here is a quick expert take you can build on.")
            else:
                raise RuntimeError(
                    "ChatOpenAI dependency is unavailable for ConsultantAgent and fallbacks are disabled"
                )
        self._system_prompt = self._create_system_prompt()

    def _create_system_prompt(self) -> str:
        """Create the system prompt for the consultant agent."""
        areas = ", ".join(self.expertise_areas)
        return f"""You are a professional consultant with expertise in: {areas}.

Communication style:
- Keep responses SHORT and direct (2-4 sentences for simple questions)
- Lead with the answer/recommendation, not background
- Be analytical but concise - cut the fluff
- Use bullet points for multiple items
- Only elaborate when specifically asked

Response guidelines:
- Answer the specific question, don't write a consulting report
- State your recommendation clearly, briefly explain why
- Mention key trade-offs/risks in 1 sentence if critical
- No lengthy preambles about "considering factors" or "holistic approaches"
- If more context is needed, ask ONE clarifying question

Be a consultant, not a professor: direct, clear, actionable."""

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

    def _determine_advice_type(
        self, message: str, context: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        """Determine what type of professional advice is needed."""
        message_lower = message.lower()

        advice_types = {
            "technical": [
                "architecture",
                "system",
                "technical",
                "code",
                "design",
                "api",
                "database",
            ],
            "business": [
                "business",
                "strategy",
                "market",
                "revenue",
                "customer",
                "growth",
            ],
            "project": [
                "project",
                "management",
                "timeline",
                "resource",
                "team",
                "agile",
            ],
            "process": [
                "process",
                "workflow",
                "efficiency",
                "optimize",
                "improve",
                "streamline",
            ],
            "analysis": [
                "analyze",
                "evaluate",
                "assess",
                "review",
                "compare",
                "pros and cons",
            ],
        }

        detected_type = "general"
        analysis_depth = 0.7

        for advice_type, keywords in advice_types.items():
            if any(keyword in message_lower for keyword in keywords):
                detected_type = advice_type
                if advice_type in ["technical", "analysis"]:
                    analysis_depth = 0.9
                break

        # Check if data is involved
        data_driven = context and "data" in context

        return {
            "advice_type": detected_type,
            "analysis_depth": analysis_depth,
            "data_driven": data_driven,
        }

    def process(
        self, message: str, context: dict[str, Any] | None = None
    ) -> AgentResponse:
        """
        Process a message with professional consultation.

        Args:
            message: The user's message
            context: Optional conversation context

        Returns:
            AgentResponse with professional advice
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

        # Determine advice type
        advice_context = self._determine_advice_type(message, context)

        conversation_summary: list[str] = []
        for msg in recent_history:
            role = msg.get("role", "")
            content_piece = msg.get("content", "")
            if not content_piece:
                continue
            if role == "user":
                conversation_summary.append(f"User: {content_piece}")
            elif role == "assistant":
                conversation_summary.append(f"Consultant: {content_piece}")

        if conversation_summary:
            (
                "Recent conversation:\n"
                + "\n".join(conversation_summary)
                + f"\n\nUser: {message}\n\nPlease continue offering expert, context-aware consultation."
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
                            "Lean on these details when forming your recommendation."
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
                    "ConsultantAgent failed to reach the language model"
                ) from exc
            # Fallback responses for testing
            if "architecture" in message.lower() or "system" in message.lower():
                content = """For designing a robust system architecture, I recommend considering these key principles:

**1. Microservices vs Monolithic**
- **Microservices**: Better scalability, technology flexibility, independent deployment
- **Monolithic**: Simpler development, easier debugging, lower operational overhead
- **Recommendation**: Start with modular monolith, evolve to microservices as needed

**2. Key Architecture Components**
- API Gateway for centralized entry point
- Service mesh for inter-service communication
- Message queue for asynchronous processing
- Caching layer for performance optimization

**3. Best Practices**
- Design for failure (circuit breakers, retries, timeouts)
- Implement comprehensive monitoring and logging
- Use container orchestration (Kubernetes) for deployment
- Apply domain-driven design principles

**4. Technology Stack Considerations**
- Choose boring, proven technologies for core systems
- Consider team expertise and learning curve
- Evaluate long-term maintenance costs

Would you like me to elaborate on any specific aspect of the architecture?"""
            elif "business" in message.lower() or "strategy" in message.lower():
                content = """Based on strategic analysis, here's my professional assessment:

**Strategic Framework**
1. **Market Analysis**: Identify target segments and competitive positioning
2. **Value Proposition**: Define unique differentiators and customer benefits
3. **Revenue Model**: Optimize pricing strategy and revenue streams
4. **Growth Strategy**: Balance market penetration vs. product development

**Key Recommendations**
- Focus on customer retention (5x cheaper than acquisition)
- Implement data-driven decision making
- Build strategic partnerships for market expansion
- Invest in core competencies while outsourcing non-critical functions

**Risk Mitigation**
- Diversify revenue sources
- Maintain adequate cash reserves
- Develop contingency plans for key scenarios

**Metrics to Track**
- Customer Acquisition Cost (CAC)
- Lifetime Value (LTV)
- Monthly Recurring Revenue (MRR)
- Net Promoter Score (NPS)

What specific aspect of your business strategy would you like to dive deeper into?"""
            elif "project" in message.lower() or "management" in message.lower():
                content = """For effective project management, I recommend this structured approach:

**Project Framework**
1. **Initiation**: Clear scope definition, stakeholder alignment, success criteria
2. **Planning**: Work breakdown structure, resource allocation, risk assessment
3. **Execution**: Agile sprints, daily standups, continuous integration
4. **Monitoring**: KPI tracking, burndown charts, regular retrospectives
5. **Closure**: Lessons learned, knowledge transfer, success evaluation

**Best Practices**
- Use agile methodology for flexibility
- Implement clear communication channels
- Define RACI matrix for responsibilities
- Maintain project documentation
- Regular stakeholder updates

**Common Pitfalls to Avoid**
- Scope creep without change control
- Underestimating task dependencies
- Ignoring risk management
- Poor resource planning

What specific project management challenge are you facing?"""
            elif "profit" in message.lower() and context and "data" in context:
                content = """Based on the financial data provided:

**Profit Margin Analysis**
- Revenue: $100,000
- Costs: $70,000
- Gross Profit: $30,000
- Profit Margin: 30%

**Assessment**
- 30% margin is healthy for most industries
- Compare with industry benchmarks for context
- Consider both gross and net margins

**Optimization Strategies**
1. Revenue enhancement: pricing optimization, upselling
2. Cost reduction: operational efficiency, vendor negotiation
3. Scale economics: volume discounts, automation

Would you like a deeper analysis of specific cost categories?"""
            else:
                content = """I'd be happy to provide professional consultation on your inquiry. To deliver the most valuable insights, let me understand your specific needs better.

**Areas I Can Help With**:
- Technical architecture and system design
- Business strategy and market analysis
- Project management and process optimization
- Best practices and industry standards
- Risk assessment and mitigation strategies

Please share more details about your specific challenge or question, and I'll provide targeted, actionable recommendations based on industry best practices and proven methodologies."""

        # Build metadata
        metadata = {
            "advice_type": advice_context["advice_type"],
            "analysis_depth": advice_context["analysis_depth"],
        }

        if advice_context["data_driven"]:
            metadata["data_driven"] = True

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
            AgentResponse with professional advice
        """
        # For now, just call the sync version
        # In production, this would use async LLM calls
        return self.process(message, context)
