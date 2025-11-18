# API Design Documentation

## Table of Contents
1. [Query System APIs](#query-system-apis)
2. [Topic Modeling APIs](#topic-modeling-apis)
3. [Knowledge Gaps APIs](#knowledge-gaps-apis)
4. [Fine-tuning Pipeline APIs](#fine-tuning-pipeline-apis)

---

## Query System APIs

### 1. Submit Question API

**Endpoint**: `POST /api/submit/`

**Purpose**: Submit a new question to the system and get an AI-generated answer

**Request Body**:
```json
{
  "question": "What is the capital of France?",
  "model_name": "finetuned_model_v1" // optional
}
```

**Response** (200 OK):
```json
{
  "id": 123,
  "question": "What is the capital of France?",
  "answer": "The capital of France is Paris.",
  "confidence_score": 0.95,
  "relevance_score": 0.92,
  "gap_type": null,
  "missing_topic": null,
  "created_at": "2025-10-28T10:30:00Z"
}
```

**Response** (Low Confidence - Knowledge Gap Detected):
```json
{
  "id": 124,
  "question": "What is quantum entanglement?",
  "answer": "Quantum entanglement is a phenomenon...",
  "confidence_score": 0.45,
  "relevance_score": 0.60,
  "gap_type": "low_confidence",
  "missing_topic": "Quantum Physics",
  "created_at": "2025-10-28T10:31:00Z"
}
```

**Error Response** (500):
```json
{
  "error": "Failed to generate answer: Model not loaded"
}
```

---

### 2. Get Queries API

**Endpoint**: `GET /api/queries/`

**Purpose**: Retrieve recent queries with pagination

**Query Parameters**:
- `limit` (optional, default: 10) - Number of queries to return

**Request Example**:
```
GET /api/queries/?limit=5
```

**Response** (200 OK):
```json
[
  {
    "id": 125,
    "question": "Who invented Basketball?",
    "answer": "Basketball was invented by James Naismith...",
    "confidence_score": 0.88,
    "relevance_score": 0.90,
    "gap_type": null,
    "missing_topic": null,
    "created_at": "2025-10-28T10:35:00Z"
  },
  {
    "id": 124,
    "question": "What is quantum entanglement?",
    "answer": "Quantum entanglement is a phenomenon...",
    "confidence_score": 0.45,
    "relevance_score": 0.60,
    "gap_type": "low_confidence",
    "missing_topic": "Quantum Physics",
    "created_at": "2025-10-28T10:31:00Z"
  }
]
```

---

### 3. Get Available Models API

**Endpoint**: `GET /api/available-models/`

**Purpose**: List all available fine-tuned models

**Request Example**:
```
GET /api/available-models/
```

**Response** (200 OK):
```json
{
  "models": [
    {
      "name": "finetuned_model_v1",
      "path": "/path/to/model_v1",
      "created_at": "2025-10-20T08:00:00Z"
    },
    {
      "name": "finetuned_model_v2",
      "path": "/path/to/model_v2",
      "created_at": "2025-10-25T14:30:00Z"
    }
  ]
}
```

---

### 4. Get Model Status API

**Endpoint**: `GET /api/model-status/`

**Purpose**: Get information about the currently loaded model

**Request Example**:
```
GET /api/model-status/
```

**Response** (200 OK):
```json
{
  "current_model": "finetuned_model_v2",
  "status": "loaded",
  "loaded_at": "2025-10-28T09:00:00Z"
}
```

**Response** (No Model Loaded):
```json
{
  "current_model": null,
  "status": "not_loaded"
}
```

---

## Topic Modeling APIs

### 5. Get Question Topics API

**Endpoint**: `GET /api/question-topics/`

**Purpose**: Get all active topics with their metadata, ranked by number of questions

**Request Example**:
```
GET /api/question-topics/
```

**Response** (200 OK):
```json
{
  "topics": [
    {
      "id": 984,
      "name": "Quantum Physics",
      "description": "Knowledge gap identified in 15 questions",
      "domain": "Science",
      "subdomain": "Modern Physics",
      "priority": "high",
      "query_count": 15,
      "confidence_score": 0.42,
      "keywords": ["quantum", "entanglement", "superposition"],
      "suggested_documents": ["Quantum Physics Textbook", "Research Papers on Quantum Mechanics"],
      "missing_knowledge": "Advanced quantum mechanics concepts",
      "matched_documents": [
        {
          "id": 45,
          "title": "Introduction to Quantum Mechanics",
          "relevance_score": 0.85,
          "reasoning": "Contains foundational quantum physics concepts"
        }
      ],
      "created_at": "2025-10-28T08:00:00Z",
      "is_selected_for_training": false
    },
    {
      "id": 985,
      "name": "Medieval History",
      "description": "Knowledge gap identified in 8 questions",
      "domain": "History",
      "subdomain": "European History",
      "priority": "medium",
      "query_count": 8,
      "confidence_score": 0.50,
      "keywords": ["medieval", "feudalism", "crusades"],
      "suggested_documents": ["Medieval History Books", "Primary Sources"],
      "missing_knowledge": "Details about medieval European society",
      "matched_documents": [],
      "created_at": "2025-10-28T08:05:00Z",
      "is_selected_for_training": true
    }
  ],
  "total_topics": 25,
  "total_queries_with_gaps": 150
}
```

**Error Response** (500):
```json
{
  "error": "Failed to fetch topics: Database connection error"
}
```

---

### 6. Analyze Question Topics API

**Endpoint**: `POST /api/analyze-question-topics/`

**Purpose**: Refresh/regenerate all topics by analyzing queries with knowledge gaps

**Request Body**: (empty or optional filters)
```json
{}
```

**Response** (200 OK):
```json
{
  "status": "success",
  "topics": [
    {
      "id": 990,
      "topic_id": 0,
      "name": "Quantum Physics",
      "label": "Quantum Physics",
      "domain": "Science",
      "subdomain": "Modern Physics",
      "keywords": [],
      "size": 15,
      "query_count": 15,
      "priority": "high",
      "suggested_documents": [],
      "description": "15 questions with avg confidence 0.42",
      "matched_documents": [
        {
          "id": 45,
          "title": "Introduction to Quantum Mechanics",
          "relevance_score": 0.85,
          "reasoning": "Contains foundational quantum physics concepts"
        }
      ],
      "sample_questions": [
        "What is quantum entanglement?",
        "Explain wave-particle duality",
        "What is Schrödinger's equation?"
      ]
    }
  ],
  "meta": {
    "questions_analyzed": 150,
    "topics_discovered": 25,
    "high_priority_topics": 8,
    "medium_priority_topics": 12,
    "low_priority_topics": 5
  }
}
```

**Response** (No Gaps Found):
```json
{
  "status": "success",
  "topics": [],
  "meta": {
    "questions_analyzed": 0,
    "topics_discovered": 0,
    "high_priority_topics": 0,
    "medium_priority_topics": 0,
    "low_priority_topics": 0
  }
}
```

**Error Response** (500):
```json
{
  "error": "Topic analysis failed: Gemini API error"
}
```

---

### 7. Get Topic Detail API

**Endpoint**: `GET /api/topics/<int:topic_id>/`

**Purpose**: Get detailed information about a specific topic including all associated questions

**Request Example**:
```
GET /api/topics/984/
```

**Response** (200 OK):
```json
{
  "status": "success",
  "topic": {
    "id": 984,
    "name": "Quantum Physics",
    "description": "Knowledge gap identified in 15 questions",
    "domain": "Science",
    "subdomain": "Modern Physics",
    "priority": "high",
    "query_count": 15,
    "keywords": ["quantum", "entanglement", "superposition"],
    "suggested_documents": ["Quantum Physics Textbook", "Research Papers"],
    "matched_documents": [
      {
        "id": 45,
        "title": "Introduction to Quantum Mechanics",
        "relevance_score": 0.85,
        "reasoning": "Contains foundational quantum physics concepts"
      }
    ],
    "missing_knowledge": "Advanced quantum mechanics concepts"
  },
  "questions": [
    {
      "id": 124,
      "question": "What is quantum entanglement?",
      "answer": "Quantum entanglement is a phenomenon...",
      "confidence_score": 0.45,
      "relevance_score": 0.60,
      "gap_type": "low_confidence",
      "created_at": "2025-10-28T10:31:00Z",
      "assignment_confidence": 0.55
    },
    {
      "id": 130,
      "question": "Explain wave-particle duality",
      "answer": "Wave-particle duality refers to...",
      "confidence_score": 0.40,
      "relevance_score": 0.58,
      "gap_type": "low_confidence",
      "created_at": "2025-10-28T11:00:00Z",
      "assignment_confidence": 0.60
    }
  ],
  "total_questions": 15
}
```

**Error Response** (404):
```json
{
  "error": "Topic not found"
}
```

**Error Response** (500):
```json
{
  "error": "Database query failed"
}
```

---

### 8. Select Topic for Training API

**Endpoint**: `POST /api/topics/<int:topic_id>/select-for-training/`

**Purpose**: Mark a topic as selected for fine-tuning

**Request Example**:
```
POST /api/topics/984/select-for-training/
```

**Request Body**: (empty)
```json
{}
```

**Response** (200 OK):
```json
{
  "status": "success",
  "message": "Topic 'Quantum Physics' selected for fine-tuning",
  "topic_id": 984
}
```

**Error Response** (404):
```json
{
  "error": "Topic not found"
}
```

**Error Response** (500):
```json
{
  "error": "Failed to update topic: Database error"
}
```

---

## Knowledge Gaps APIs

### 9. Get Knowledge Gaps Topics API

**Endpoint**: `GET /api/knowledge-gaps-topics/`

**Purpose**: Get aggregated knowledge gaps grouped by topic/gap type

**Request Example**:
```
GET /api/knowledge-gaps-topics/
```

**Response** (200 OK):
```json
{
  "gaps": [
    {
      "gap_type": "low_confidence",
      "topic": "Quantum Physics",
      "count": 15,
      "avg_confidence": 0.42,
      "avg_relevance": 0.58,
      "sample_questions": [
        "What is quantum entanglement?",
        "Explain wave-particle duality"
      ]
    },
    {
      "gap_type": "low_confidence",
      "topic": "Medieval History",
      "count": 8,
      "avg_confidence": 0.50,
      "avg_relevance": 0.65,
      "sample_questions": [
        "What was the feudal system?",
        "When did the Crusades occur?"
      ]
    }
  ],
  "total_gaps": 150,
  "unique_topics": 25
}
```

---

## Fine-tuning Pipeline APIs

### 10. Start Pipeline API

**Endpoint**: `POST /finetuning-pipeline/start/`

**Purpose**: Create a new fine-tuning pipeline instance

**Request Body**: (empty or optional configuration)
```json
{
  "description": "Pipeline for Q1 2025 knowledge gaps"
}
```

**Response** (302 Redirect):
```
Redirects to: /finetuning-pipeline/?pipeline_id=27
```

---

### 11. Execute Pipeline Step API

**Endpoint**: `POST /finetuning-pipeline/<int:pipeline_id>/execute/<step_name>/`

**Available Steps**:
- `analyze_knowledge_gaps`
- `retrieve_documents`
- `generate_qa_pairs`
- `prepare_training_data`
- `finetune_model`
- `validate_model`

#### Step 1: Analyze Knowledge Gaps

**Request Example**:
```
POST /finetuning-pipeline/27/execute/analyze_knowledge_gaps/
```

**Request Body**: (empty)
```json
{}
```

**Response** (302 Redirect):
```
Redirects to: /finetuning-pipeline/?pipeline_id=27&executing=analyze_knowledge_gaps
```

**Background Processing**: Analyzes all queries with knowledge gaps, consolidates with Gemini API

---

#### Step 2: Retrieve Documents

**Request Example**:
```
POST /finetuning-pipeline/27/execute/retrieve_documents/
```

**Request Body**: (empty)
```json
{}
```

**Response** (302 Redirect):
```
Redirects to: /finetuning-pipeline/?pipeline_id=27&executing=retrieve_documents
```

**Background Processing**: Fetches relevant documents from knowledge base for identified gaps

---

#### Step 3: Generate Q&A Pairs

**Request Example**:
```
POST /finetuning-pipeline/27/execute/generate_qa_pairs/
```

**Request Body**: (empty)
```json
{}
```

**Response** (302 Redirect):
```
Redirects to: /finetuning-pipeline/?pipeline_id=27&executing=generate_qa_pairs
```

**Background Processing**: Generates synthetic Q&A pairs from retrieved documents using LLM

---

#### Step 4: Prepare Training Data

**Request Example**:
```
POST /finetuning-pipeline/27/execute/prepare_training_data/
```

**Request Body**: (empty)
```json
{}
```

**Response** (302 Redirect):
```
Redirects to: /finetuning-pipeline/?pipeline_id=27&executing=prepare_training_data
```

**Background Processing**: Formats Q&A pairs into training data format (JSONL, etc.)

---

#### Step 5: Fine-tune Model

**Request Example**:
```
POST /finetuning-pipeline/27/execute/finetune_model/
```

**Request Body**: (empty)
```json
{}
```

**Response** (302 Redirect):
```
Redirects to: /finetuning-pipeline/?pipeline_id=27&executing=finetune_model
```

**Background Processing**: Trains the model using prepared data (long-running process)

---

#### Step 6: Validate Model

**Request Example**:
```
POST /finetuning-pipeline/27/execute/validate_model/
```

**Request Body**: (empty)
```json
{}
```

**Response** (302 Redirect):
```
Redirects to: /finetuning-pipeline/?pipeline_id=27&executing=validate_model
```

**Background Processing**: Tests model performance on validation set

---

### 12. Get Pipeline Status API

**Endpoint**: `GET /finetuning-pipeline/api/<int:pipeline_id>/status/`

**Purpose**: Get real-time status of pipeline execution

**Request Example**:
```
GET /finetuning-pipeline/api/27/status/
```

**Response** (200 OK - In Progress):
```json
{
  "pipeline_id": 27,
  "status": "in_progress",
  "current_step": "generate_qa_pairs",
  "steps": {
    "analyze_knowledge_gaps": {
      "status": "completed",
      "started_at": "2025-10-28T10:00:00Z",
      "completed_at": "2025-10-28T10:05:00Z",
      "result": {
        "gaps_identified": 25,
        "queries_analyzed": 150
      }
    },
    "retrieve_documents": {
      "status": "completed",
      "started_at": "2025-10-28T10:06:00Z",
      "completed_at": "2025-10-28T10:15:00Z",
      "result": {
        "documents_retrieved": 45
      }
    },
    "generate_qa_pairs": {
      "status": "in_progress",
      "started_at": "2025-10-28T10:16:00Z",
      "progress": "65%",
      "pairs_generated": 130
    },
    "prepare_training_data": {
      "status": "pending"
    },
    "finetune_model": {
      "status": "pending"
    },
    "validate_model": {
      "status": "pending"
    }
  },
  "retrieved_documents": [
    {
      "id": 45,
      "title": "Introduction to Quantum Mechanics",
      "relevance_score": 0.85,
      "gap_topic": "Quantum Physics"
    },
    {
      "id": 52,
      "title": "Medieval European History",
      "relevance_score": 0.78,
      "gap_topic": "Medieval History"
    }
  ],
  "generated_qa_pairs": [
    {
      "question": "What is quantum superposition?",
      "answer": "Quantum superposition is a fundamental principle...",
      "source_document": "Introduction to Quantum Mechanics",
      "confidence": 0.92
    },
    {
      "question": "Explain the feudal system in medieval Europe",
      "answer": "The feudal system was a hierarchical structure...",
      "source_document": "Medieval European History",
      "confidence": 0.88
    }
  ],
  "training_data_stats": {
    "total_pairs": 200,
    "training_set_size": 160,
    "validation_set_size": 40
  }
}
```

**Response** (200 OK - Completed):
```json
{
  "pipeline_id": 27,
  "status": "completed",
  "current_step": null,
  "steps": {
    "analyze_knowledge_gaps": {
      "status": "completed",
      "started_at": "2025-10-28T10:00:00Z",
      "completed_at": "2025-10-28T10:05:00Z",
      "result": {
        "gaps_identified": 25,
        "queries_analyzed": 150
      }
    },
    "retrieve_documents": {
      "status": "completed",
      "started_at": "2025-10-28T10:06:00Z",
      "completed_at": "2025-10-28T10:15:00Z",
      "result": {
        "documents_retrieved": 45
      }
    },
    "generate_qa_pairs": {
      "status": "completed",
      "started_at": "2025-10-28T10:16:00Z",
      "completed_at": "2025-10-28T10:45:00Z",
      "result": {
        "pairs_generated": 200
      }
    },
    "prepare_training_data": {
      "status": "completed",
      "started_at": "2025-10-28T10:46:00Z",
      "completed_at": "2025-10-28T10:50:00Z",
      "result": {
        "training_file": "/path/to/training_data.jsonl",
        "total_pairs": 200
      }
    },
    "finetune_model": {
      "status": "completed",
      "started_at": "2025-10-28T10:51:00Z",
      "completed_at": "2025-10-28T14:30:00Z",
      "result": {
        "model_path": "/path/to/finetuned_model_v3",
        "training_loss": 0.23,
        "epochs": 3
      }
    },
    "validate_model": {
      "status": "completed",
      "started_at": "2025-10-28T14:31:00Z",
      "completed_at": "2025-10-28T14:45:00Z",
      "result": {
        "validation_accuracy": 0.92,
        "validation_loss": 0.18,
        "perplexity": 12.5
      }
    }
  },
  "completed_at": "2025-10-28T14:45:00Z"
}
```

**Error Response** (404):
```json
{
  "error": "Pipeline not found"
}
```

**Error Response** (500):
```json
{
  "error": "Failed to fetch pipeline status: Database error"
}
```

---

## Common HTTP Status Codes

- **200 OK**: Request successful
- **201 Created**: Resource created successfully
- **302 Found**: Redirect to another URL
- **400 Bad Request**: Invalid request parameters
- **404 Not Found**: Resource not found
- **500 Internal Server Error**: Server-side error

---

## Authentication

Currently, the APIs do not require authentication. For production deployment, consider adding:
- JWT tokens
- API keys
- OAuth 2.0

---

## Rate Limiting

Currently, no rate limiting is implemented. For production:
- Consider implementing rate limiting per IP/user
- Suggested limits: 100 requests per minute for query APIs, 10 requests per minute for pipeline execution

---

## CORS Policy

The APIs are configured to accept requests from:
- `localhost:8000` (development)
- Configure appropriate CORS headers for production deployment

---

## Webhooks / Real-time Updates

For long-running operations (pipeline execution), the system uses:
- Polling via the status API (`GET /finetuning-pipeline/api/<id>/status/`)
- Frontend polls every 5 seconds during execution
- Consider implementing WebSockets for real-time updates in production
