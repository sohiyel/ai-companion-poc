# Quick LangSmith Setup

LangSmith integration has been successfully added to the AI Companion project! 🎉

## What Was Added

### 1. Dependencies
- Added `langsmith==0.4.32` to [backend/requirements.txt](backend/requirements.txt)

### 2. Configuration
- Added LangSmith environment variables to [backend/.env.example](backend/.env.example)
- Updated [backend/src/config.py](backend/src/config.py) with LangSmith configuration fields
- Configuration is automatically loaded from environment variables

### 3. Integration Code
- [backend/src/graph/workflow.py](backend/src/graph/workflow.py) now includes:
  - Automatic LangSmith client initialization
  - Tracing decorator on `process()` method
  - Custom metadata and tags for each trace
  - User ID, conversation ID, and agent routing information

### 4. Documentation
- Comprehensive guide: [docs/LANGSMITH_INTEGRATION.md](docs/LANGSMITH_INTEGRATION.md)
- Demo script: [backend/examples/langsmith_demo.py](backend/examples/langsmith_demo.py)
- Updated [README.md](README.md) with LangSmith information

## Quick Start

### 1. Get LangSmith API Key
1. Sign up at https://smith.langchain.com/
2. Go to Settings > API Keys
3. Create and copy your API key

### 2. PostgreSQL Port Migration (IMPORTANT)

⚠️ **Breaking Change**: This release changes the PostgreSQL port from **5432** to **5423**.

**Why?** Port 5432 conflicts with other projects. Port 5423 allows parallel development.

**Migration Options:**

**Option A - Use New Port (Recommended)**
1. Stop existing containers: `docker-compose down`
2. Update your `.env` file: `DB_PORT=5423`
3. Restart: `docker-compose up -d`
4. Your existing data will be preserved in the volume

**Option B - Keep Using Port 5432**
1. Edit `docker-compose.yml` and `.env.example`
2. Change all `5423` back to `5432`
3. Update `DATABASE_URL` in `.env` to use `:5432`

**Verify Connection:**
```bash
psql -h localhost -p 5423 -U aicompanion -d ai_companion_db
```

### 3. Configure Environment
Add to your `.env`:

```bash
# Database (note the new port 5423)
DATABASE_URL=postgresql+asyncpg://aicompanion:aicompanion_secret@localhost:5423/ai_companion_db

# LangSmith
LANGCHAIN_TRACING_V2=true
LANGCHAIN_API_KEY=your_langsmith_api_key_here
LANGCHAIN_PROJECT=ai-companion
```

### 4. Run the Demo
```bash
python backend/examples/langsmith_demo.py
```

### 5. View Traces
Visit https://smith.langchain.com/ and select your project to see traces!

## What Gets Monitored

### Main Conversation Processing (`agent_graph_process`)
✅ **Router decisions** - Which agent was selected and why
✅ **Routing confidence** - Confidence scores for routing decisions
✅ **Agent LLM calls** - All prompts and responses from each agent
✅ **Processing time** - Latency for each step
✅ **Conversation context** - Full conversation history
✅ **User metadata** - User IDs, conversation IDs
✅ **Errors** - Any errors during processing

### Fact Extraction (Separate Traces)
✅ **Fact processor tasks** (`fact_processor_task`) - Background fact extraction
✅ **Fact extraction LLM calls** (`fact_extraction_llm`) - No more "ChatOpenAI" generic names!
✅ **Fact storage operations** (`fact_storage`) - Database operations
✅ **Linked metadata** - All fact traces include `conversation_id` and `user_id` for correlation

## Features

- **Zero code changes required** - Just set environment variables!
- **Automatic tagging** - Each trace is tagged with user and conversation info
- **Rich metadata** - Routing decisions, confidence, timing all captured
- **Proper trace naming** - Fact extraction shows as `fact_extraction_llm`, not generic "ChatOpenAI"
- **Separate trace hierarchy** - Fact extraction runs in separate traces for better organization
- **No connectivity check pollution** - LLM "Ping" checks don't create traces in LangSmith
- **Graceful degradation** - If LangSmith fails, system continues normally
- **Minimal overhead** - Async tracing adds ~5-20ms

## Testing

All existing tests still pass:
```bash
SKIP_OPENAI_CONNECTIVITY_CHECK=true LANGCHAIN_TRACING_V2=false python -m pytest tests/integration/test_agent_graph.py -v
```

## Disable Tracing

To disable tracing anytime:
```bash
LANGCHAIN_TRACING_V2=false
```

Or remove the environment variable entirely.

## Trace Architecture

### Why Separate Traces for Fact Extraction?

Fact extraction runs **asynchronously in separate traces** rather than nested within the main conversation trace. This design choice provides several benefits:

**Advantages:**
- ✅ **Faster responses** - Fact extraction doesn't block the user response
- ✅ **Independent monitoring** - Can track fact extraction performance separately
- ✅ **Better scalability** - Fact extraction can be optimized/scaled independently
- ✅ **Cleaner organization** - Filter by trace name to see only what you need
- ✅ **Easier debugging** - Issues in fact extraction don't clutter conversation traces

**Linking traces:**
- Both trace types include `conversation_id` and `user_id` in metadata
- Filter by these fields to see all related traces for a conversation
- Use LangSmith's filtering: `metadata.conversation_id == "abc123"`

## Full Documentation

See [docs/LANGSMITH_INTEGRATION.md](docs/LANGSMITH_INTEGRATION.md) for:
- Advanced configuration
- Troubleshooting guide
- Best practices
- Cost considerations
- Custom metadata examples

## Support

- LangSmith Docs: https://docs.smith.langchain.com/
- LangSmith Status: https://status.smith.langchain.com/
- Discord: https://discord.gg/langchain
