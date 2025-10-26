# Memory System Architecture

## Overview

The AI Companion's memory system is a comprehensive fact management system that extracts, validates, updates, and retrieves user information from conversations. It maintains temporal consistency, detects conflicts, and provides intelligent context retrieval for personalized interactions.

## System Components

### 1. Fact Extraction Pipeline

#### FactExtractionAgent
**Location**: `backend/src/agents/fact_extractor.py`

**Purpose**: Extract structured facts from unstructured conversation messages

**Key Features**:
- LLM-powered fact identification
- Heuristic pattern matching (fallback)
- Categorization into 4 types: demographics, preferences, personality, context
- Confidence scoring (0.0-1.0)
- Reasoning capture for auditability

**Output Example**:
```python
ExtractedFact(
    fact_type="demographics",
    fact_category="age",
    fact_key="age",
    fact_value="26",
    confidence_score=0.9,
    reasoning="User explicitly stated their age"
)
```

### 2. Fact Validation & Update Pipeline

#### FactUpdaterAgent
**Location**: `backend/src/agents/fact_updater.py`

**Purpose**: Validate newly extracted facts against existing facts and recommend updates

**Key Features**:
- Comparative analysis of extracted vs. retrieved facts
- Intelligent conflict detection
- Temporal context awareness (age can increase, locations can change)
- Conservative approach to avoid false positives
- Detailed reasoning for each action

**Action Types**:
1. **UPDATE**: Natural changes (age increment, status change)
2. **DEPRECATE**: Outdated information (old location after move)
3. **MERGE**: Complementary details (job title refinement)
4. **FLAG_CONFLICT**: Contradictory information (conflicting preferences)
5. **NO_ACTION**: Compatible facts

**Decision Logic**:
```
IF new_fact contradicts existing_fact AND temporal_change_likely:
    ACTION = UPDATE
ELIF new_fact contradicts existing_fact AND new_context_detected:
    ACTION = DEPRECATE
ELIF new_fact adds_detail_to existing_fact:
    ACTION = MERGE
ELIF new_fact conflicts_with existing_fact AND unclear_which_correct:
    ACTION = FLAG_CONFLICT
ELSE:
    ACTION = NO_ACTION
```

### 3. Fact Processing Service

#### FactProcessorService
**Location**: `backend/src/services/fact_processor.py`

**Purpose**: Orchestrate asynchronous fact extraction, validation, and storage

**Architecture**:
```
┌─────────────────────────────────────────────────────────┐
│                   FactProcessorService                   │
├─────────────────────────────────────────────────────────┤
│                                                          │
│  ┌────────────────┐      ┌────────────────┐            │
│  │  Processing    │      │   Background   │            │
│  │     Queue      │─────▶│     Worker     │            │
│  └────────────────┘      └────────┬───────┘            │
│                                    │                     │
│                    ┌───────────────┴───────────────┐    │
│                    │                               │    │
│           ┌────────▼────────┐          ┌──────────▼────┐│
│           │ FactExtractor   │          │ FactUpdater   ││
│           │     Agent       │          │     Agent     ││
│           └────────┬────────┘          └──────┬────────┘│
│                    │                           │         │
│                    └───────────┬───────────────┘         │
│                                │                         │
│                        ┌───────▼────────┐               │
│                        │  Apply Actions │               │
│                        │   & Store      │               │
│                        └───────┬────────┘               │
│                                │                         │
│                        ┌───────▼────────┐               │
│                        │   Database     │               │
│                        │  (UserFacts)   │               │
│                        └────────────────┘               │
└─────────────────────────────────────────────────────────┘
```

**Key Methods**:
- `queue_extraction()`: Add message to processing queue
- `_process_task()`: Extract facts and run updater
- `_apply_update_actions()`: Execute recommended updates
- `_deprecate_fact()`: Mark fact as deprecated
- `_update_fact_value()`: Change fact value
- `_flag_fact_conflict()`: Mark conflicting facts
- `_merge_facts()`: Combine complementary information

**Statistics Tracked**:
- `facts_processed`: Total facts extracted
- `facts_stored`: New facts added
- `facts_updated`: Existing facts modified
- `facts_deprecated`: Facts marked outdated
- `conflicts_flagged`: Conflicts detected
- `processing_errors`: Errors encountered

### 4. Database Schema

#### UserFact Model
**Location**: `backend/src/db/models.py`

**Core Fields**:
```python
class UserFact:
    id: int                          # Primary key
    user_id: str                     # User identifier
    fact_type: str                   # Category
    fact_category: str | None        # Subcategory
    fact_key: str                    # Fact identifier
    fact_value: str                  # Fact content
    confidence_score: float          # 0.0 to 1.0
    extraction_count: int            # Times extracted
    last_extracted: datetime         # Last extraction time
    last_updated: datetime           # Last modification
    created_at: datetime             # Creation time

    # Semantic search
    embedding: Vector(1536) | None   # Fact embedding

    # Metadata
    source_conversation_id: str      # Origin conversation
    extraction_context: str          # Extraction details

    # Fact lifecycle (NEW)
    is_deprecated: bool              # Deprecation flag
    deprecated_at: datetime | None   # Deprecation time
    superseded_by_fact_id: int | None # Replacement fact
    conflict_status: ConflictStatus  # Conflict state
```

**Indexes**:
- Composite: `(user_id, fact_type, fact_key)` - UNIQUE
- Single: `user_id`, `fact_type`, `confidence_score`, `last_updated`
- NEW: `is_deprecated`, `conflict_status`

#### FactHistory Model
**Purpose**: Audit trail for all fact changes

**Fields**:
```python
class FactHistory:
    id: int                      # Primary key
    fact_id: int                 # FK to UserFact
    confidence_before: float     # Previous confidence
    confidence_after: float      # New confidence
    change_reason: str           # Reason code
    change_details: str          # Detailed explanation
    conversation_id: str | None  # Triggering conversation
    timestamp: datetime          # Change time
```

**Change Reasons**:
- `initial_extraction`: First time extracted
- `new_observation`: Re-extracted, confidence updated
- `decay`: Time-based confidence decay
- `value_update`: Fact value changed (NEW)
- `deprecation`: Fact marked deprecated (NEW)
- `conflict_flagged`: Conflict detected (NEW)
- `merge`: Facts merged (NEW)

#### ConflictStatus Enum (NEW)
```python
class ConflictStatus(Enum):
    NONE = "none"           # No conflict
    POTENTIAL = "potential" # Conflict detected
    RESOLVED = "resolved"   # Conflict resolved
```

### 5. Context Retrieval

#### ContextRetrieverAgent
**Location**: `backend/src/agents/context_retriever.py`

**Purpose**: Retrieve relevant context from memory systems for agent responses

**Data Sources**:
1. **Facts** (from UserFact table)
   - Semantic search using embeddings
   - Keyword matching fallback
   - Filters deprecated facts

2. **Short-term Memory** (recent conversation)
   - Last N messages from current conversation
   - Checkpointed via LangGraph

3. **Long-term Memory** (past conversations)
   - Semantic search across all conversations
   - Excludes current conversation
   - Returns top-k most relevant

**Retrieved Context Structure**:
```python
{
    "facts": [
        {
            "type": "demographics",
            "key": "age",
            "value": "26",
            "confidence": 0.9,
            "relevance": 0.85,  # Semantic similarity
            "source": "fact_extraction"
        }
    ],
    "short_term_messages": [...],
    "long_term_messages": [...]
}
```

## Data Flow

### Complete Fact Lifecycle

```
┌─────────────────────────────────────────────────────────────┐
│ 1. USER MESSAGE                                             │
│    "I just turned 26 and moved to San Francisco"           │
└────────────────────────┬────────────────────────────────────┘
                         │
                         ▼
┌─────────────────────────────────────────────────────────────┐
│ 2. AGENT PROCESSING                                         │
│    Selected agent responds to user                          │
└────────────────────────┬────────────────────────────────────┘
                         │
                         ▼
┌─────────────────────────────────────────────────────────────┐
│ 3. FACT EXTRACTION (Background)                             │
│    FactExtractionAgent analyzes message                     │
│    Extracted:                                               │
│    - age=26 (conf: 0.9)                                     │
│    - location=San Francisco (conf: 0.85)                    │
└────────────────────────┬────────────────────────────────────┘
                         │
                         ▼
┌─────────────────────────────────────────────────────────────┐
│ 4. FACT RETRIEVAL                                           │
│    Retrieve existing facts for comparison                   │
│    Found:                                                   │
│    - age=25 (conf: 0.85)                                    │
│    - location=New York (conf: 0.90)                         │
└────────────────────────┬────────────────────────────────────┘
                         │
                         ▼
┌─────────────────────────────────────────────────────────────┐
│ 5. FACT VALIDATION (FactUpdaterAgent)                      │
│    Compare extracted vs. retrieved                          │
│    Decisions:                                               │
│    - age: UPDATE (25→26, natural increase)                  │
│    - location: DEPRECATE old + STORE new (user moved)       │
└────────────────────────┬────────────────────────────────────┘
                         │
                         ▼
┌─────────────────────────────────────────────────────────────┐
│ 6. APPLY ACTIONS                                            │
│    - Update age fact value to 26                            │
│    - Mark location=New York as deprecated                   │
│    - Store location=San Francisco                           │
│    - Regenerate embeddings for changed facts                │
│    - Record changes in FactHistory                          │
└────────────────────────┬────────────────────────────────────┘
                         │
                         ▼
┌─────────────────────────────────────────────────────────────┐
│ 7. DATABASE STATE                                           │
│    UserFacts:                                               │
│    - age=26 (conf: 0.9, updated)                            │
│    - location=New York (deprecated=true, conf=0.0)          │
│    - location=San Francisco (conf: 0.85, new)               │
│                                                             │
│    FactHistory:                                             │
│    - age: value_update (25→26)                              │
│    - location (old): deprecation                            │
│    - location (new): initial_extraction                     │
└─────────────────────────────────────────────────────────────┘
```

## Confidence Management

### Confidence Decay
**Formula**: `new_confidence = old_confidence × (decay_factor ^ days_elapsed)`

**Default decay factor**: 0.95 (5% daily decay)

**Example**:
```
Initial: confidence = 0.9
After 10 days: 0.9 × (0.95^10) = 0.54
After 30 days: 0.9 × (0.95^30) = 0.19
```

**Minimum threshold**: 0.1 (facts never drop below this)

### Confidence Updates

**New Observation**:
```python
new_confidence = (1 - weight) × old_confidence + weight × observation_confidence
# Default weight: 0.3 (30% new, 70% old)
```

**Conflict Flagging**:
```python
new_confidence = max(0.1, old_confidence × 0.7)
# Reduce by 30% when conflict detected
```

**Merge Operation**:
```python
new_confidence = min(1.0, old_confidence + 0.1)
# Boost by 0.1 when facts merged
```

## Performance Considerations

### Async Processing
- Fact extraction never blocks conversation response
- Background worker processes queue
- Configurable queue size (default: 100)
- Graceful degradation on queue full

### Database Optimization
- Async SQLAlchemy for concurrent operations
- Indexed queries for fast retrieval
- Batch processing when possible
- Connection pooling

### Embedding Generation
- Cached when values unchanged
- Batch generation for multiple facts
- Optional (can be disabled)

### Memory Usage
- Queue size limits prevent unbounded growth
- Expired facts cleaned periodically
- Embeddings stored efficiently with pgvector

## Configuration

### Environment Variables
```env
# Fact extraction
FACT_EXTRACTION_ENABLED=true
CONFIDENCE_DECAY_FACTOR=0.95

# Fact updating
ENABLE_FACT_UPDATING=true
FACT_UPDATER_MODEL=gpt-4o-mini

# Semantic search
ENABLE_SEMANTIC_SEARCH=true
EMBEDDING_MODEL=text-embedding-3-small
MIN_FACT_CONFIDENCE=0.3
MIN_SEMANTIC_SIMILARITY=0.5

# Performance
FACT_PROCESSOR_QUEUE_SIZE=100
EMBEDDING_CACHE_ENABLED=true
```

### Service Configuration
```python
fact_processor = FactProcessorService(
    database_manager=db_manager,
    confidence_decay_factor=0.95,
    max_queue_size=100,
    fact_extractor_model="gpt-4o-mini",
    embedding_service=embedding_service,
    generate_embeddings=True,
    enable_fact_updating=True,  # Enable fact updater
)
```

## Testing

### Unit Tests
- **test_fact_updater.py**: 13 tests covering all action types
- **test_fact_extractor.py**: Extraction logic
- **test_fact_processor.py**: Service orchestration

### Integration Tests
- **test_fact_update_workflow.py**: 7 tests for complete workflows
- Tests for deprecation, updates, merges, conflicts
- Database integration tests

### Test Coverage
- FactUpdaterAgent: 82%
- Overall memory system: 27% (with room for improvement)

## Migration Guide

### Database Migration
**File**: `backend/alembic/versions/0002_add_fact_deprecation_and_conflict_tracking.py`

**Changes**:
1. Add `is_deprecated`, `deprecated_at`, `superseded_by_fact_id`, `conflict_status` to UserFact
2. Create ConflictStatus enum
3. Add foreign key for fact supersession
4. Add indexes for new fields

**Run migration**:
```bash
cd backend
alembic upgrade head
```

**Rollback if needed**:
```bash
alembic downgrade -1
```

## Monitoring & Debugging

### Service Stats
```python
stats = fact_processor.get_stats()
# Returns:
{
    "facts_processed": 150,
    "facts_stored": 120,
    "facts_updated": 20,
    "facts_deprecated": 5,
    "conflicts_flagged": 3,
    "processing_errors": 2,
    "embeddings_generated": 145,
    "queue_size": 3,
    "is_running": True
}
```

### Audit Trail
Query FactHistory to see all changes:
```python
history = await session.execute(
    select(FactHistory)
    .where(FactHistory.fact_id == fact_id)
    .order_by(FactHistory.timestamp.desc())
)
```

### Conflict Review
Find all facts with conflicts:
```python
conflicted_facts = await session.execute(
    select(UserFact)
    .where(UserFact.conflict_status == ConflictStatus.POTENTIAL)
)
```

## Future Enhancements

1. **Automatic Conflict Resolution**: Use additional context to resolve flagged conflicts
2. **Fact Verification**: Cross-reference facts with external sources
3. **Temporal Fact Chains**: Track how facts evolve over time
4. **Confidence Boosting**: Increase confidence for frequently confirmed facts
5. **Fact Relationships**: Model dependencies between facts
6. **User-initiated Corrections**: Allow users to manually correct facts
7. **Fact Summarization**: Generate natural language summaries of user profiles
8. **Privacy Controls**: User-configurable fact retention and deletion

## Best Practices

1. **Conservative Updates**: Only update when confident to avoid data corruption
2. **Maintain Audit Trail**: Always record changes in FactHistory
3. **Handle Errors Gracefully**: Log errors but don't fail the entire pipeline
4. **Monitor Queue Size**: Alert if queue consistently full
5. **Review Conflicts**: Periodically review flagged conflicts
6. **Test Temporal Logic**: Ensure age increments, location changes work correctly
7. **Validate Embeddings**: Verify semantic search returns relevant results
8. **Backup Before Migration**: Always backup database before schema changes

## Troubleshooting

### Common Issues

**Issue**: Facts not updating
- Check `enable_fact_updating=True`
- Verify FactUpdaterAgent initialized
- Check logs for errors in `_apply_update_actions`

**Issue**: Queue filling up
- Increase `max_queue_size`
- Check for slow database operations
- Review error logs for stuck tasks

**Issue**: Incorrect conflict detection
- Review LLM prompts in FactUpdaterAgent
- Check conversation context being passed
- Verify temporal logic (age can increase)

**Issue**: Missing embeddings
- Verify `generate_embeddings=True`
- Check embedding service initialized
- Review embedding generation logs

## References

- [Fact Extraction Documentation](../README_FACT_EXTRACTION.md)
- [Backend Architecture](../backend/README.md)
- [Database Models](../backend/src/db/models.py)
- [FactUpdaterAgent Source](../backend/src/agents/fact_updater.py)
- [FactProcessorService Source](../backend/src/services/fact_processor.py)
