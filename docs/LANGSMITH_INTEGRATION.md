# LangSmith Integration Guide

This guide explains how to set up and use LangSmith to monitor your AI Companion LangGraph workflows.

## What is LangSmith?

LangSmith is a platform for debugging, testing, evaluating, and monitoring LLM applications. It provides:

- **Tracing**: Detailed execution traces of your LangGraph workflows
- **Monitoring**: Real-time monitoring of LLM calls, latency, and errors
- **Analytics**: Insights into agent routing, confidence scores, and performance
- **Debugging**: Step-by-step execution details for troubleshooting
- **Cost Tracking**: Token usage and cost analysis across different agents

## Setup

### 1. Get a LangSmith API Key

1. Sign up for a free account at [https://smith.langchain.com/](https://smith.langchain.com/)
2. Navigate to **Settings > API Keys**
3. Create a new API key and copy it

### 2. Configure Environment Variables

Add the following to your `backend/.env` file:

```bash
# LangSmith Configuration
LANGCHAIN_TRACING_V2=true
LANGCHAIN_API_KEY=your_langsmith_api_key_here
LANGCHAIN_PROJECT=ai-companion
LANGCHAIN_ENDPOINT=https://api.smith.langchain.com
```

**Environment Variables Explained:**

- `LANGCHAIN_TRACING_V2`: Enable/disable tracing (`true` or `false`)
- `LANGCHAIN_API_KEY`: Your LangSmith API key
- `LANGCHAIN_PROJECT`: Project name in LangSmith (helps organize traces)
- `LANGCHAIN_ENDPOINT`: LangSmith API endpoint (optional, defaults shown above)

### 3. Verify Installation

The `langsmith` package is already included in `requirements.txt`. If you need to install it manually:

```bash
pip install langsmith>=0.1.0
```

## Usage

### Basic Usage

Once configured, LangSmith tracing is automatically enabled for all agent graph operations. No code changes required!

```python
from src.graph import AgentGraph, MessageInput
from src.config import SystemConfig

# Create the graph (LangSmith tracing is automatically enabled)
system_config = SystemConfig.from_env()
graph = AgentGraph(system_config=system_config)

# Process a message - traces will appear in LangSmith
message = MessageInput(
    content="Hello, how are you?",
    user_id="user_123",
)
output = graph.process(message)
```

### Run the Demo

Try the included demo to see LangSmith in action:

```bash
python backend/examples/langsmith_demo.py
```

This will:
1. Process several demo messages through different agents
2. Show routing decisions and confidence scores
3. Log all traces to your LangSmith project
4. Provide a link to view traces in the LangSmith dashboard

## What Gets Traced?

The integration automatically tracks:

### Graph-level Information
- Complete workflow execution from routing to response
- Processing time for entire request
- Conversation context and history

### Routing Decisions
- Which agent was selected
- Routing confidence score
- Reasoning behind the routing decision

### Agent Processing
- Individual agent LLM calls
- Prompts sent to each agent
- Responses from each agent
- Agent-specific metadata

### Metadata Tags
Each trace is tagged with:
- `agent-graph`: All graph executions
- `user:<user_id>`: User identifier
- `conv:<conversation_id>`: Conversation identifier (first 8 chars)

### Custom Metadata
- `user_id`: User identifier
- `conversation_id`: Full conversation ID
- `message_length`: Length of user message
- `has_context`: Whether additional context was provided
- `selected_agent`: Which agent handled the message
- `routing_confidence`: Confidence in routing decision
- `processing_time_ms`: Total processing time

## Viewing Traces in LangSmith

### Access Your Dashboard

1. Go to [https://smith.langchain.com/](https://smith.langchain.com/)
2. Select your project (e.g., "ai-companion")
3. View traces in real-time

### Trace Details

Click on any trace to see:

1. **Overview**: High-level execution summary
2. **Timeline**: Step-by-step execution flow
3. **Inputs/Outputs**: All inputs and outputs at each step
4. **Metadata**: Custom metadata and tags
5. **Performance**: Latency breakdown
6. **Costs**: Token usage and estimated costs

### Filtering Traces

Use filters to find specific traces:

- **By User**: Filter by user ID using tags (e.g., `user:user_123`)
- **By Conversation**: Filter by conversation ID (e.g., `conv:a1b2c3d4`)
- **By Agent**: Filter by selected agent in metadata
- **By Date**: Time-based filtering
- **By Status**: Success, error, or pending

## Performance Considerations

### Trace Overhead

LangSmith adds minimal overhead:
- Traces are sent asynchronously
- Typically adds 5-20ms to request latency
- No impact on application reliability (failures are graceful)

### Data Privacy

Be aware that traces include:
- User messages and agent responses
- Conversation history
- User IDs and conversation IDs

If handling sensitive data:
1. Use environment-based filtering (e.g., disable in production)
2. Sanitize data before tracing
3. Review LangSmith's data retention policies

## Troubleshooting

### Tracing Not Working

**Check environment variables:**
```bash
echo $LANGCHAIN_TRACING_V2  # Should be "true"
echo $LANGCHAIN_API_KEY     # Should be your API key
```

**Verify in logs:**
Look for this message on startup:
```
✓ LangSmith tracing enabled for project: ai-companion
```

If you see a warning instead:
```
⚠ Warning: Failed to initialize LangSmith client: [error]
```

Check your API key and network connectivity.

### Traces Not Appearing

1. **Check your project name**: Ensure `LANGCHAIN_PROJECT` matches your project in LangSmith
2. **API key permissions**: Verify your API key has write permissions
3. **Network issues**: Ensure you can reach `https://api.smith.langchain.com`
4. **Caching**: Traces may take a few seconds to appear - refresh the dashboard

### Performance Issues

If LangSmith is causing slowdowns:

1. **Disable in development:**
   ```bash
   LANGCHAIN_TRACING_V2=false
   ```

2. **Use selective tracing**: Only enable for specific environments
   ```python
   # In production only
   if os.getenv("ENVIRONMENT") == "production":
       os.environ["LANGCHAIN_TRACING_V2"] = "true"
   ```

### Tests Creating LangSmith Traces

**IMPORTANT:** Tests automatically disable LangSmith tracing to avoid:
- Polluting production monitoring data with test traces
- Incurring unnecessary LangSmith API costs
- Slowing down test execution with network calls
- Exposing test data outside your environment

This is configured in `backend/tests/conftest.py`:

```python
@pytest.fixture(autouse=True)
def setup_environment():
    # Disable LangSmith tracing during tests
    original_langchain_tracing = os.environ.get("LANGCHAIN_TRACING_V2")
    os.environ["LANGCHAIN_TRACING_V2"] = "false"

    yield

    # Restore original setting after test
    if original_langchain_tracing is not None:
        os.environ["LANGCHAIN_TRACING_V2"] = original_langchain_tracing
```

All tests run with `LANGCHAIN_TRACING_V2=false` by default. This ensures clean monitoring data and faster test execution.

## Advanced Usage

### Custom Run Names

Add custom run names for better organization:

```python
from langsmith.run_helpers import traceable

@traceable(name="custom_operation", run_type="chain")
def my_custom_function():
    # Your code here
    pass
```

### Adding Custom Metadata

The graph automatically includes rich metadata. To add more:

```python
# In your custom code
from langsmith import Client

client = Client()
# Add custom feedback or annotations after processing
```

### Evaluations and Datasets

LangSmith also supports:
- Creating test datasets
- Running evaluations
- A/B testing different prompts
- Comparing agent performance

See the [LangSmith documentation](https://docs.smith.langchain.com/) for details.

## Best Practices

1. **Use descriptive project names**: Helps organize traces (e.g., `ai-companion-dev`, `ai-companion-prod`)

2. **Tag strategically**: Use tags to filter and find traces quickly

3. **Monitor regularly**: Set up dashboards to track key metrics

4. **Set up alerts**: Configure alerts for errors or performance degradation

5. **Review traces**: Regularly review traces to identify optimization opportunities

6. **Clean up old projects**: Archive or delete old projects to stay organized

## Cost Considerations

LangSmith pricing:
- **Free tier**: 5,000 traces/month
- **Paid plans**: Start at $39/month for 50,000 traces

For high-volume applications:
- Use sampling to trace a subset of requests
- Disable tracing in non-critical environments
- Set up trace filtering rules

## Additional Resources

- [LangSmith Documentation](https://docs.smith.langchain.com/)
- [LangSmith GitHub](https://github.com/langchain-ai/langsmith-sdk)
- [LangChain Tracing Guide](https://python.langchain.com/docs/langsmith/walkthrough)
- [LangGraph + LangSmith Tutorial](https://langchain-ai.github.io/langgraph/tutorials/observability/)

## Support

If you encounter issues:
1. Check the [LangSmith Status Page](https://status.smith.langchain.com/)
2. Review the [LangSmith Discord](https://discord.gg/langchain)
3. File an issue in the [LangSmith SDK repo](https://github.com/langchain-ai/langsmith-sdk/issues)
