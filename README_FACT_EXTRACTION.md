# Fact Extraction & Updating Feature

## Overview

The fact extraction and updating system provides intelligent agents that asynchronously extract, validate, and update facts about users from conversations. Facts are assigned confidence scores that decay over time and are automatically updated when new or contradictory information is detected.

## Architecture

### Components

1. **FactExtractionAgent** (`backend/src/agents/fact_extractor.py`)
   - Analyzes messages to extract facts
   - Uses LLM + heuristics for extraction
   - Categorizes facts (demographics, preferences, personality, context)
   - Assigns confidence scores (0.0-1.0)

2. **FactUpdaterAgent** (`backend/src/agents/fact_updater.py`) ✨ NEW
   - Validates newly extracted facts against existing facts
   - Detects contradictions, updates, and conflicts
   - Recommends actions: update, deprecate, merge, flag_conflict, no_action
   - Provides reasoning for each recommended action
   - Considers temporal context (e.g., age can increase)

3. **FactProcessorService** (`backend/src/services/fact_processor.py`)
   - Async background processing queue
   - Non-blocking fact extraction and updating
   - Database persistence
   - Confidence decay management
   - Applies update actions (deprecate, update, merge, flag conflicts)
   - Regenerates embeddings when values change

4. **Database Models** (`backend/src/db/models.py`)
   - `UserFact`: Stores extracted facts with confidence
     - NEW: `is_deprecated`, `deprecated_at`, `superseded_by_fact_id`
     - NEW: `conflict_status` (NONE, POTENTIAL, RESOLVED)
   - `FactHistory`: Tracks confidence changes and updates over time
   - `ConflictStatus`: Enum for tracking conflict state

5. **API Endpoints** (`backend/src/api/main.py`)
   - `POST /chat`: Triggers async fact extraction and updating
   - `GET /users/{user_id}/facts`: Retrieve user facts
   - `POST /admin/decay`: Manual confidence decay

## Setup

### Prerequisites

- Docker and Docker Compose
- Python 3.11+
- PostgreSQL (via Docker)

### Installation

1. **Start PostgreSQL:**
   ```bash
   docker-compose up -d postgres
   ```

2. **Install dependencies:**
   ```bash
   source venv/bin/activate
   pip install -e backend/
   ```

3. **Run migrations:**
   ```bash
   cd backend
   alembic upgrade head
   ```

4. **Start the backend:**
   ```bash
   docker-compose up backend
   # OR for development:
   python -m uvicorn backend.src.api.main:app --reload
   ```

## Configuration

Create a `.env` file based on `.env.example`:

```env
# Required
OPENAI_API_KEY=your_key_here
DATABASE_URL=postgresql+asyncpg://aicompanion:aicompanion_secret@localhost:5432/ai_companion_db

# Optional
FACT_EXTRACTION_ENABLED=true
CONFIDENCE_DECAY_FACTOR=0.95
```

## How It Works

### Fact Extraction & Update Flow

1. User sends message through chat endpoint
2. Message processed by selected agent
3. Fact extraction queued asynchronously
4. **Extraction Phase**: Facts extracted using LLM + heuristics
5. **Validation Phase**: FactUpdaterAgent compares new facts with existing facts
6. **Update Phase**: Apply recommended actions (update/deprecate/merge/flag)
7. Facts stored/updated in database with full audit trail
8. Confidence scores managed over time

### Fact Update Actions

The FactUpdaterAgent can recommend five types of actions:

1. **update**: Change fact value when information has naturally changed
   - Example: User's age increases from 25 to 26

2. **deprecate**: Mark old fact as outdated when superseded by new information
   - Example: User moved from "New York" to "San Francisco"
   - Old fact is marked `is_deprecated=true` and confidence set to 0

3. **merge**: Combine complementary information from old and new facts
   - Example: "Engineer" becomes "Senior Software Engineer"
   - Confidence slightly increased to reflect additional detail

4. **flag_conflict**: Mark contradictory facts for review
   - Example: User says favorite color is "blue" then later says "red"
   - Both facts flagged with `conflict_status=POTENTIAL`
   - Confidence reduced on both facts

5. **no_action**: Facts are compatible, no update needed
   - Example: Different fact types that don't conflict

### Confidence Scoring

- **0.8-1.0**: Explicitly stated facts
- **0.5-0.8**: Strongly implied facts
- **0.3-0.5**: Inferred with uncertainty
- **0.1-0.3**: Weakly inferred

### Confidence Updates

1. **New Observation**: Weighted average with existing confidence
2. **Time Decay**: `new_confidence = old_confidence * (decay_factor ^ days_elapsed)`
3. **Minimum Threshold**: Confidence never drops below 0.1

## API Usage

### Send Chat Message
```bash
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{
    "message": "I am 30 years old and live in San Francisco",
    "user_id": "user123",
    "conversation_id": "conv456"
  }'
```

### Get User Facts
```bash
curl http://localhost:8000/users/user123/facts?min_confidence=0.5
```

### Response Example
```json
{
  "user_id": "user123",
  "facts": [
    {
      "type": "demographics",
      "category": null,
      "key": "age",
      "value": "30",
      "confidence": 0.9,
      "last_updated": "2024-01-01T12:00:00",
      "extraction_count": 1
    },
    {
      "type": "demographics",
      "category": "location",
      "key": "city",
      "value": "San Francisco",
      "confidence": 0.85,
      "last_updated": "2024-01-01T12:00:00",
      "extraction_count": 1
    }
  ],
  "count": 2
}
```

## Testing

Run tests:
```bash
cd backend
pytest tests/test_fact_extractor.py -v
pytest tests/test_fact_processor.py -v
```

## Database Schema

### UserFact Table
- `id`: Primary key
- `user_id`: User identifier
- `fact_type`: Category (demographics/preferences/personality/context)
- `fact_key`: Specific fact identifier
- `fact_value`: The actual fact
- `confidence_score`: 0.0 to 1.0
- `extraction_count`: Times extracted
- `last_updated`: Last modification time
- **`is_deprecated`**: Boolean flag for deprecated facts ✨ NEW
- **`deprecated_at`**: Timestamp when deprecated ✨ NEW
- **`superseded_by_fact_id`**: FK to replacement fact ✨ NEW
- **`conflict_status`**: Enum (NONE/POTENTIAL/RESOLVED) ✨ NEW

### FactHistory Table
- `id`: Primary key
- `fact_id`: Reference to UserFact
- `confidence_before`: Previous confidence
- `confidence_after`: New confidence
- `change_reason`: Why it changed (includes new reasons: deprecation, value_update, conflict_flagged, merge)
- `change_details`: Detailed explanation of change
- `conversation_id`: Which conversation triggered the change
- `timestamp`: When it changed

## Monitoring

Check service health:
```bash
curl http://localhost:8000/health
```

Get metrics:
```bash
curl http://localhost:8000/metrics
```

## Docker Deployment

Full stack deployment:
```bash
docker-compose up -d
```

This starts:
- PostgreSQL database
- Backend API with fact extraction
- Automatic migrations
- Health checks

## Development Notes

- Facts are extracted and updated asynchronously to avoid blocking conversations
- Fact updating runs in parallel with extraction for optimal performance
- Database uses async SQLAlchemy for performance
- Confidence decay runs automatically
- Queue size limited to prevent memory issues
- All extraction and updating happens in background workers
- Full audit trail maintained in FactHistory for all changes
- Fact updater can be disabled via `enable_fact_updating=False` parameter

## Example Update Scenarios

### Scenario 1: Age Update
```
Initial: age=25 (confidence: 0.85)
New message: "I just turned 26"
Action: UPDATE
Result: age=26 (confidence: 0.85)
History: "value_update: age naturally increased"
```

### Scenario 2: Location Change
```
Initial: location=New York (confidence: 0.90)
New message: "I moved to San Francisco last month"
Action: DEPRECATE old + STORE new
Result:
  - location=New York (deprecated=true, confidence=0.0)
  - location=San Francisco (confidence=0.90)
History: "deprecation: User moved to new city"
```

### Scenario 3: Job Title Refinement
```
Initial: occupation=Engineer (confidence: 0.80)
New message: "I'm a Senior Software Engineer"
Action: MERGE
Result: occupation=Senior Software Engineer (confidence: 0.90)
History: "merge: More specific job title provided"
```

### Scenario 4: Conflicting Preferences
```
Initial: favorite_color=blue (confidence: 0.75)
New message: "My favorite color is red"
Action: FLAG_CONFLICT
Result:
  - favorite_color=blue (conflict_status=POTENTIAL, confidence=0.52)
  - favorite_color=red (stored separately)
History: "conflict_flagged: Contradictory preferences detected"
```