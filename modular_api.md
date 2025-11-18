# Modular Fine-tuning Pipeline API Design

## Overview

This document describes the atomic, independent API design for each component of the fine-tuning pipeline. Each API can be executed independently as long as the required inputs are provided, without requiring a sequential pipeline execution.

---

## Table of Contents

1. [Knowledge Gap Analysis API](#1-knowledge-gap-analysis-api)
2. [Document Retrieval API](#2-document-retrieval-api)
3. [Q&A Generation API](#3-qa-generation-api)
4. [Training Data Preparation API](#4-training-data-preparation-api)
5. [Model Fine-tuning API](#5-model-fine-tuning-api)
6. [Model Validation API](#6-model-validation-api)
7. [Complete Workflow Examples](#complete-workflow-examples)

---

## 1. Knowledge Gap Analysis API

### Endpoint
```
POST /api/pipeline/analyze-knowledge-gaps/
```

### Purpose
Analyzes queries in the system to identify knowledge gaps and prioritize domains that need improvement.

### Input

**Request Body**:
```json
{
  "config": {
    "query_limit": 100,
    "min_confidence_threshold": 0.5,
    "gap_types": ["low_confidence", "missing_topic", "incomplete_answer"],
    "include_recent_only": true,
    "days_lookback": 30
  },
  "filters": {
    "domain": "Science",
    "confidence_range": {
      "min": 0.0,
      "max": 0.5
    }
  }
}
```

**Parameters**:
- `config.query_limit` (int, optional): Maximum number of queries to analyze (default: 100)
- `config.min_confidence_threshold` (float, optional): Minimum confidence score to consider as a gap (default: 0.5)
- `config.gap_types` (array, optional): Types of gaps to identify
- `config.include_recent_only` (bool, optional): Only analyze recent queries
- `config.days_lookback` (int, optional): How many days to look back
- `filters.domain` (string, optional): Filter by specific domain
- `filters.confidence_range` (object, optional): Filter by confidence score range

### Output

**Success Response (200 OK)**:
```json
{
  "status": "success",
  "analysis_id": "gap_analysis_20250128_103045",
  "timestamp": "2025-01-28T10:30:45Z",
  "summary": {
    "total_queries_analyzed": 150,
    "queries_with_gaps": 87,
    "unique_gap_domains": 12,
    "avg_confidence_score": 0.42,
    "avg_relevance_score": 0.58
  },
  "top_domain": {
    "name": "Quantum Physics",
    "category": "Science",
    "subcategory": "Modern Physics",
    "priority": "high",
    "severity_score": 0.78,
    "affected_queries_count": 25,
    "avg_confidence": 0.38,
    "reasoning": "Critical knowledge gap affecting 25 queries with very low confidence scores. This domain requires immediate attention."
  },
  "all_gaps": [
    {
      "domain": "Quantum Physics",
      "category": "Science",
      "query_count": 25,
      "avg_confidence": 0.38,
      "priority": "high",
      "severity_score": 0.78,
      "sample_questions": [
        "What is quantum entanglement?",
        "Explain wave-particle duality",
        "What is Schrödinger's equation?"
      ]
    },
    {
      "domain": "Medieval History",
      "category": "History",
      "query_count": 15,
      "avg_confidence": 0.45,
      "priority": "medium",
      "severity_score": 0.55,
      "sample_questions": [
        "What was the feudal system?",
        "When did the Crusades occur?"
      ]
    }
  ],
  "recommendations": {
    "immediate_action_domains": ["Quantum Physics", "Organic Chemistry"],
    "document_types_needed": [
      "Quantum Physics Textbooks",
      "Research Papers on Quantum Mechanics",
      "Educational Videos"
    ],
    "estimated_training_data_needed": 200
  }
}
```

**No Gaps Found (200 OK)**:
```json
{
  "status": "no_gaps",
  "analysis_id": "gap_analysis_20250128_103045",
  "timestamp": "2025-01-28T10:30:45Z",
  "summary": {
    "total_queries_analyzed": 50,
    "queries_with_gaps": 0,
    "avg_confidence_score": 0.92
  },
  "message": "No significant knowledge gaps found in the analyzed queries"
}
```

**Error Response (500)**:
```json
{
  "status": "error",
  "error_code": "GEMINI_API_FAILURE",
  "message": "Failed to consolidate topics using Gemini API",
  "details": "API quota exceeded. Please try again later.",
  "fallback_used": true,
  "partial_results": {
    "queries_analyzed": 150,
    "basic_gap_count": 87
  }
}
```

---

## 2. Document Retrieval API

### Endpoint
```
POST /api/pipeline/retrieve-documents/
```

### Purpose
Finds and retrieves relevant documents from the knowledge base for a specified knowledge gap or topic.

### Input

**Request Body**:
```json
{
  "target_domain": "Quantum Physics",
  "context": {
    "category": "Science",
    "subcategory": "Modern Physics",
    "keywords": ["quantum", "entanglement", "superposition", "wave-particle"],
    "sample_questions": [
      "What is quantum entanglement?",
      "Explain wave-particle duality"
    ]
  },
  "retrieval_config": {
    "max_documents": 5,
    "min_relevance_score": 0.6,
    "use_semantic_search": true,
    "document_types": ["pdf", "txt", "md"],
    "knowledge_base_path": "/path/to/knowledge_base/documents"
  },
  "ranking_strategy": "hybrid"
}
```

**Parameters**:
- `target_domain` (string, required): The domain/topic to search for
- `context.category` (string, optional): Broader category
- `context.subcategory` (string, optional): Specific subcategory
- `context.keywords` (array, optional): Keywords for better matching
- `context.sample_questions` (array, optional): Sample questions for context
- `retrieval_config.max_documents` (int, optional): Maximum documents to return (default: 5)
- `retrieval_config.min_relevance_score` (float, optional): Minimum relevance threshold (default: 0.6)
- `retrieval_config.use_semantic_search` (bool, optional): Use embedding-based search (default: true)
- `retrieval_config.document_types` (array, optional): File types to search
- `retrieval_config.knowledge_base_path` (string, optional): Path to knowledge base
- `ranking_strategy` (string, optional): "semantic", "keyword", or "hybrid" (default: "hybrid")

### Output

**Success Response (200 OK)**:
```json
{
  "status": "success",
  "retrieval_id": "doc_retrieval_20250128_104530",
  "timestamp": "2025-01-28T10:45:30Z",
  "target_domain": "Quantum Physics",
  "summary": {
    "total_documents_scanned": 145,
    "documents_found": 3,
    "best_match_score": 0.89,
    "search_method": "hybrid",
    "processing_time_ms": 2341
  },
  "selected_document": {
    "id": "doc_45",
    "file_name": "quantum_mechanics_introduction.pdf",
    "file_path": "/knowledge_base/documents/quantum_mechanics_introduction.pdf",
    "file_size_bytes": 2456789,
    "page_count": 245,
    "relevance_score": 0.89,
    "matching_strategy": "semantic_embedding",
    "content_preview": "Quantum mechanics is a fundamental theory in physics that provides a description of the physical properties of nature at the scale of atoms and subatomic particles...",
    "full_content": "... [complete document text] ...",
    "metadata": {
      "author": "Dr. Jane Smith",
      "publication_year": 2023,
      "topics": ["Quantum Physics", "Wave-Particle Duality", "Quantum Entanglement"],
      "difficulty_level": "undergraduate",
      "language": "en"
    },
    "extracted_sections": [
      {
        "title": "Chapter 3: Quantum Entanglement",
        "page_range": "45-67",
        "relevance_score": 0.95,
        "word_count": 5678
      },
      {
        "title": "Chapter 5: Wave-Particle Duality",
        "page_range": "89-112",
        "relevance_score": 0.87,
        "word_count": 4523
      }
    ],
    "keyword_matches": {
      "quantum": 234,
      "entanglement": 67,
      "superposition": 45,
      "wave-particle": 23
    }
  },
  "alternative_documents": [
    {
      "id": "doc_52",
      "file_name": "quantum_physics_fundamentals.pdf",
      "relevance_score": 0.76,
      "file_path": "/knowledge_base/documents/quantum_physics_fundamentals.pdf",
      "content_preview": "This textbook covers fundamental concepts...",
      "metadata": {
        "author": "Prof. John Doe",
        "publication_year": 2022,
        "topics": ["Quantum Physics", "Quantum Mechanics"]
      }
    },
    {
      "id": "doc_78",
      "file_name": "modern_physics_overview.pdf",
      "relevance_score": 0.68,
      "file_path": "/knowledge_base/documents/modern_physics_overview.pdf",
      "content_preview": "Modern physics encompasses quantum mechanics...",
      "metadata": {
        "author": "Dr. Emily Wilson",
        "publication_year": 2021,
        "topics": ["Modern Physics", "Quantum Theory"]
      }
    }
  ],
  "search_analytics": {
    "semantic_similarity_scores": [0.89, 0.76, 0.68],
    "keyword_match_scores": [0.92, 0.71, 0.65],
    "hybrid_scores": [0.89, 0.76, 0.68],
    "avg_processing_time_per_doc_ms": 16.1
  }
}
```

**No Documents Found (200 OK)**:
```json
{
  "status": "no_documents",
  "retrieval_id": "doc_retrieval_20250128_104530",
  "timestamp": "2025-01-28T10:45:30Z",
  "target_domain": "Quantum Physics",
  "summary": {
    "total_documents_scanned": 145,
    "documents_found": 0,
    "search_method": "hybrid"
  },
  "message": "No documents found matching the specified criteria",
  "suggestions": [
    "Try broadening the search criteria",
    "Lower the min_relevance_score threshold",
    "Add more general keywords",
    "Upload relevant documents to the knowledge base"
  ]
}
```

**Error Response (500)**:
```json
{
  "status": "error",
  "error_code": "EMBEDDING_MODEL_FAILURE",
  "message": "Failed to load sentence embedding model",
  "details": "Model 'all-MiniLM-L6-v2' could not be loaded from HuggingFace",
  "fallback_used": true,
  "fallback_method": "keyword_matching"
}
```

---

## 3. Q&A Generation API

### Endpoint
```
POST /api/pipeline/generate-qa-pairs/
```

### Purpose
Generates question-answer pairs from provided document content using an LLM (Gemini).

### Input

**Request Body**:
```json
{
  "document": {
    "id": "doc_45",
    "file_name": "quantum_mechanics_introduction.pdf",
    "content": "Quantum mechanics is a fundamental theory in physics... [full document text]",
    "sections": [
      {
        "title": "Chapter 3: Quantum Entanglement",
        "content": "Quantum entanglement is a phenomenon...",
        "page_range": "45-67"
      }
    ]
  },
  "target_topic": "Quantum Physics",
  "generation_config": {
    "num_pairs_per_section": 10,
    "total_pairs_target": 50,
    "difficulty_levels": ["beginner", "intermediate", "advanced"],
    "question_types": ["factual", "conceptual", "application", "analysis"],
    "max_question_length": 200,
    "max_answer_length": 500,
    "temperature": 0.7,
    "use_sections": true
  },
  "quality_filters": {
    "min_answer_length": 50,
    "max_answer_length": 1000,
    "require_complete_sentences": true,
    "filter_ambiguous_questions": true
  },
  "llm_config": {
    "model": "gemini-2.0-flash-exp",
    "api_key": "your_api_key_here",
    "max_retries": 3,
    "timeout_seconds": 120
  }
}
```

**Parameters**:
- `document.id` (string, optional): Document identifier
- `document.file_name` (string, required): Name of source document
- `document.content` (string, required): Full document text content
- `document.sections` (array, optional): Document sections for targeted generation
- `target_topic` (string, required): Topic/domain for context
- `generation_config.num_pairs_per_section` (int, optional): Pairs per section (default: 10)
- `generation_config.total_pairs_target` (int, optional): Total target pairs (default: 50)
- `generation_config.difficulty_levels` (array, optional): Difficulty distribution
- `generation_config.question_types` (array, optional): Types of questions to generate
- `generation_config.temperature` (float, optional): LLM creativity (default: 0.7)
- `quality_filters` (object, optional): Filters for output quality
- `llm_config.model` (string, optional): LLM model to use

### Output

**Success Response (200 OK)**:
```json
{
  "status": "success",
  "generation_id": "qa_gen_20250128_110215",
  "timestamp": "2025-01-28T11:02:15Z",
  "summary": {
    "total_pairs_generated": 52,
    "pairs_after_filtering": 48,
    "source_document": "quantum_mechanics_introduction.pdf",
    "target_topic": "Quantum Physics",
    "generation_time_seconds": 45.3,
    "llm_calls_made": 6,
    "avg_question_length": 87,
    "avg_answer_length": 234
  },
  "qa_pairs": [
    {
      "id": "qa_1",
      "question": "What is quantum entanglement and how does it differ from classical correlations?",
      "answer": "Quantum entanglement is a phenomenon where two or more particles become correlated in such a way that the quantum state of one particle cannot be described independently of the others, even when separated by large distances. Unlike classical correlations, entangled particles exhibit correlations that cannot be explained by local hidden variables, as demonstrated by violations of Bell's inequalities.",
      "difficulty": "intermediate",
      "question_type": "conceptual",
      "source_section": "Chapter 3: Quantum Entanglement",
      "source_page": "45-67",
      "confidence_score": 0.92,
      "metadata": {
        "question_length": 89,
        "answer_length": 312,
        "keywords": ["quantum entanglement", "correlations", "Bell's inequalities"],
        "related_concepts": ["superposition", "measurement", "non-locality"]
      }
    },
    {
      "id": "qa_2",
      "question": "Explain the wave-particle duality principle in quantum mechanics.",
      "answer": "Wave-particle duality is a fundamental concept stating that every particle or quantum entity exhibits both wave-like and particle-like properties. This was demonstrated through experiments like the double-slit experiment, where electrons show interference patterns (wave behavior) when not observed, but behave as particles when measured.",
      "difficulty": "beginner",
      "question_type": "factual",
      "source_section": "Chapter 5: Wave-Particle Duality",
      "source_page": "89-112",
      "confidence_score": 0.95,
      "metadata": {
        "question_length": 67,
        "answer_length": 278,
        "keywords": ["wave-particle duality", "double-slit", "interference"],
        "related_concepts": ["complementarity", "measurement problem"]
      }
    },
    {
      "id": "qa_3",
      "question": "If you have two entangled electrons with opposite spins, what happens when you measure the spin of one?",
      "answer": "When you measure the spin of one entangled electron, its quantum state collapses to a definite value (either up or down). Due to the entanglement, the other electron's spin immediately becomes determined to be opposite to the first, regardless of the distance between them. This instantaneous correlation is what Einstein called 'spooky action at a distance,' though no information travels faster than light.",
      "difficulty": "advanced",
      "question_type": "application",
      "source_section": "Chapter 3: Quantum Entanglement",
      "source_page": "52",
      "confidence_score": 0.88,
      "metadata": {
        "question_length": 104,
        "answer_length": 398,
        "keywords": ["entangled electrons", "spin measurement", "collapse"],
        "related_concepts": ["measurement", "EPR paradox", "non-locality"]
      }
    }
  ],
  "filtered_out_pairs": [
    {
      "question": "What is quantum?",
      "answer": "Quantum refers to...",
      "reason": "Question too vague and answer too short"
    }
  ],
  "generation_statistics": {
    "by_difficulty": {
      "beginner": 16,
      "intermediate": 20,
      "advanced": 12
    },
    "by_question_type": {
      "factual": 18,
      "conceptual": 15,
      "application": 10,
      "analysis": 5
    },
    "quality_metrics": {
      "avg_confidence": 0.91,
      "coherence_score": 0.88,
      "relevance_to_topic": 0.94
    }
  },
  "storage": {
    "file_path": "/generated_qa_pairs/qa_quantum_physics_20250128.json",
    "format": "json",
    "size_bytes": 45678
  }
}
```

**Error Response (500)**:
```json
{
  "status": "error",
  "error_code": "LLM_GENERATION_FAILURE",
  "message": "Failed to generate Q&A pairs using Gemini",
  "details": "API rate limit exceeded after 3 retries",
  "partial_results": {
    "pairs_generated_before_failure": 15,
    "last_successful_section": "Chapter 3: Quantum Entanglement"
  },
  "suggestion": "Try again with a smaller document or lower num_pairs_per_section"
}
```

---

## 4. Training Data Preparation API

### Endpoint
```
POST /api/pipeline/prepare-training-data/
```

### Purpose
Formats Q&A pairs into training data suitable for model fine-tuning (JSONL, instruction format, etc.).

### Input

**Request Body**:
```json
{
  "qa_pairs": [
    {
      "question": "What is quantum entanglement?",
      "answer": "Quantum entanglement is a phenomenon...",
      "metadata": {
        "difficulty": "intermediate",
        "source": "quantum_mechanics.pdf"
      }
    }
  ],
  "format_config": {
    "output_format": "alpaca",
    "instruction_template": "### Instruction:\n{question}\n\n### Response:\n{answer}",
    "add_system_prompt": true,
    "system_prompt": "You are an expert in quantum physics. Answer the following question accurately and concisely.",
    "shuffle_data": true,
    "add_metadata": true
  },
  "split_config": {
    "train_ratio": 0.8,
    "validation_ratio": 0.1,
    "test_ratio": 0.1,
    "stratify_by": "difficulty",
    "random_seed": 42
  },
  "augmentation": {
    "enabled": false,
    "techniques": ["paraphrase", "synonym_replacement"],
    "augmentation_factor": 1.5
  },
  "output_config": {
    "output_dir": "/training_data/quantum_physics",
    "file_prefix": "quantum_physics_training",
    "save_metadata": true,
    "create_readme": true
  }
}
```

**Parameters**:
- `qa_pairs` (array, required): List of Q&A pairs to format
- `format_config.output_format` (string, optional): "alpaca", "sharegpt", "jsonl", "csv" (default: "alpaca")
- `format_config.instruction_template` (string, optional): Template for formatting
- `format_config.add_system_prompt` (bool, optional): Include system prompt (default: true)
- `format_config.shuffle_data` (bool, optional): Shuffle before splitting (default: true)
- `split_config.train_ratio` (float, optional): Training set ratio (default: 0.8)
- `split_config.validation_ratio` (float, optional): Validation set ratio (default: 0.1)
- `split_config.test_ratio` (float, optional): Test set ratio (default: 0.1)
- `split_config.stratify_by` (string, optional): Field to stratify splits
- `augmentation.enabled` (bool, optional): Enable data augmentation (default: false)
- `output_config.output_dir` (string, required): Directory for output files

### Output

**Success Response (200 OK)**:
```json
{
  "status": "success",
  "preparation_id": "prep_20250128_112530",
  "timestamp": "2025-01-28T11:25:30Z",
  "summary": {
    "total_input_pairs": 48,
    "pairs_after_augmentation": 48,
    "train_samples": 38,
    "validation_samples": 5,
    "test_samples": 5,
    "output_format": "alpaca",
    "processing_time_seconds": 2.3
  },
  "output_files": {
    "train": {
      "path": "/training_data/quantum_physics/quantum_physics_training_train.jsonl",
      "size_bytes": 125678,
      "sample_count": 38,
      "format": "jsonl",
      "md5_hash": "5d41402abc4b2a76b9719d911017c592"
    },
    "validation": {
      "path": "/training_data/quantum_physics/quantum_physics_training_validation.jsonl",
      "size_bytes": 15234,
      "sample_count": 5,
      "format": "jsonl",
      "md5_hash": "098f6bcd4621d373cade4e832627b4f6"
    },
    "test": {
      "path": "/training_data/quantum_physics/quantum_physics_training_test.jsonl",
      "size_bytes": 16890,
      "sample_count": 5,
      "format": "jsonl",
      "md5_hash": "5621d373cade4e832627b4f6098f6bcd"
    },
    "metadata": {
      "path": "/training_data/quantum_physics/quantum_physics_training_metadata.json",
      "size_bytes": 4567
    },
    "readme": {
      "path": "/training_data/quantum_physics/README.md",
      "size_bytes": 2341
    }
  },
  "data_statistics": {
    "train_set": {
      "avg_question_length": 87,
      "avg_answer_length": 234,
      "difficulty_distribution": {
        "beginner": 12,
        "intermediate": 16,
        "advanced": 10
      }
    },
    "validation_set": {
      "avg_question_length": 92,
      "avg_answer_length": 241,
      "difficulty_distribution": {
        "beginner": 2,
        "intermediate": 2,
        "advanced": 1
      }
    },
    "test_set": {
      "avg_question_length": 85,
      "avg_answer_length": 228,
      "difficulty_distribution": {
        "beginner": 2,
        "intermediate": 2,
        "advanced": 1
      }
    }
  },
  "sample_formatted_data": [
    {
      "instruction": "What is quantum entanglement?",
      "input": "",
      "output": "Quantum entanglement is a phenomenon where two or more particles become correlated...",
      "metadata": {
        "difficulty": "intermediate",
        "source": "quantum_mechanics.pdf"
      }
    }
  ],
  "validation_checks": {
    "all_files_created": true,
    "split_ratios_correct": true,
    "no_data_leakage": true,
    "format_valid": true
  }
}
```

**Error Response (400)**:
```json
{
  "status": "error",
  "error_code": "INVALID_SPLIT_RATIOS",
  "message": "Split ratios must sum to 1.0",
  "details": "train_ratio (0.8) + validation_ratio (0.1) + test_ratio (0.2) = 1.1"
}
```

---

## 5. Model Fine-tuning API

### Endpoint
```
POST /api/pipeline/finetune-model/
```

### Purpose
Fine-tunes a language model using prepared training data with LoRA (Low-Rank Adaptation).

### Input

**Request Body**:
```json
{
  "model_config": {
    "base_model": "microsoft/phi-2",
    "model_type": "causal_lm",
    "use_flash_attention": false,
    "load_in_8bit": false,
    "device": "mps"
  },
  "training_data": {
    "train_file": "/training_data/quantum_physics/quantum_physics_training_train.jsonl",
    "validation_file": "/training_data/quantum_physics/quantum_physics_training_validation.jsonl",
    "data_format": "alpaca",
    "max_samples": null
  },
  "lora_config": {
    "enabled": true,
    "r": 16,
    "lora_alpha": 32,
    "lora_dropout": 0.05,
    "target_modules": ["q_proj", "v_proj", "k_proj", "o_proj"],
    "bias": "none",
    "task_type": "CAUSAL_LM"
  },
  "training_arguments": {
    "output_dir": "/finetuned_models/phi2_quantum_physics",
    "num_train_epochs": 3,
    "per_device_train_batch_size": 2,
    "per_device_eval_batch_size": 2,
    "gradient_accumulation_steps": 4,
    "learning_rate": 2e-4,
    "lr_scheduler_type": "cosine",
    "warmup_ratio": 0.1,
    "weight_decay": 0.01,
    "max_grad_norm": 1.0,
    "logging_steps": 10,
    "eval_steps": 50,
    "save_steps": 100,
    "save_total_limit": 3,
    "fp16": false,
    "bf16": false,
    "gradient_checkpointing": true,
    "optim": "adamw_torch",
    "max_seq_length": 2048
  },
  "callbacks": {
    "early_stopping": {
      "enabled": true,
      "patience": 3,
      "threshold": 0.01
    },
    "wandb_logging": {
      "enabled": false,
      "project": "quantum-physics-finetuning",
      "run_name": "phi2-lora-v1"
    }
  },
  "execution_config": {
    "use_async": true,
    "send_progress_updates": true,
    "progress_callback_url": "https://your-server.com/api/training-progress"
  }
}
```

**Parameters**:
- `model_config.base_model` (string, required): HuggingFace model identifier
- `model_config.device` (string, optional): "cuda", "mps", or "cpu" (auto-detected)
- `training_data.train_file` (string, required): Path to training data file
- `training_data.validation_file` (string, optional): Path to validation data
- `lora_config.r` (int, optional): LoRA rank (default: 16)
- `lora_config.lora_alpha` (int, optional): LoRA alpha parameter (default: 32)
- `lora_config.target_modules` (array, optional): Modules to apply LoRA
- `training_arguments.num_train_epochs` (int, optional): Number of epochs (default: 3)
- `training_arguments.learning_rate` (float, optional): Learning rate (default: 2e-4)
- `training_arguments.per_device_train_batch_size` (int, optional): Batch size (default: 2)
- `callbacks.early_stopping.enabled` (bool, optional): Enable early stopping
- `execution_config.use_async` (bool, optional): Run training asynchronously (default: true)

### Output

**Training Started Response (202 Accepted)**:
```json
{
  "status": "training_started",
  "training_job_id": "train_job_20250128_120045",
  "timestamp": "2025-01-28T12:00:45Z",
  "message": "Model fine-tuning has been initiated",
  "config_summary": {
    "base_model": "microsoft/phi-2",
    "training_samples": 38,
    "validation_samples": 5,
    "num_epochs": 3,
    "lora_rank": 16,
    "output_dir": "/finetuned_models/phi2_quantum_physics"
  },
  "estimated_completion": {
    "time_minutes": 120,
    "eta": "2025-01-28T14:00:45Z"
  },
  "monitoring": {
    "status_url": "/api/pipeline/finetune-model/train_job_20250128_120045/status",
    "logs_url": "/api/pipeline/finetune-model/train_job_20250128_120045/logs",
    "cancel_url": "/api/pipeline/finetune-model/train_job_20250128_120045/cancel"
  }
}
```

**Training Completed Response (via polling or webhook)**:
```json
{
  "status": "success",
  "training_job_id": "train_job_20250128_120045",
  "timestamp": "2025-01-28T13:45:30Z",
  "duration_seconds": 6285,
  "model_output": {
    "model_path": "/finetuned_models/phi2_quantum_physics/final_model",
    "adapter_path": "/finetuned_models/phi2_quantum_physics/adapter_model",
    "tokenizer_path": "/finetuned_models/phi2_quantum_physics/tokenizer",
    "model_size_mb": 1234.5,
    "adapter_size_mb": 45.2
  },
  "training_metrics": {
    "final_train_loss": 0.234,
    "final_eval_loss": 0.289,
    "best_eval_loss": 0.276,
    "epochs_completed": 3,
    "total_steps": 450,
    "training_samples_seen": 114,
    "best_checkpoint": "checkpoint-300"
  },
  "performance_metrics": {
    "train_runtime_seconds": 6285.34,
    "train_samples_per_second": 0.018,
    "train_steps_per_second": 0.072,
    "peak_memory_mb": 8192.5,
    "avg_gpu_utilization": 0.78
  },
  "training_history": [
    {
      "epoch": 1,
      "step": 150,
      "train_loss": 0.567,
      "eval_loss": 0.432,
      "learning_rate": 1.8e-4,
      "timestamp": "2025-01-28T12:35:00Z"
    },
    {
      "epoch": 2,
      "step": 300,
      "train_loss": 0.345,
      "eval_loss": 0.321,
      "learning_rate": 1.2e-4,
      "timestamp": "2025-01-28T13:10:00Z"
    },
    {
      "epoch": 3,
      "step": 450,
      "train_loss": 0.234,
      "eval_loss": 0.289,
      "learning_rate": 3.5e-5,
      "timestamp": "2025-01-28T13:45:00Z"
    }
  ],
  "lora_config_used": {
    "r": 16,
    "lora_alpha": 32,
    "lora_dropout": 0.05,
    "target_modules": ["q_proj", "v_proj", "k_proj", "o_proj"],
    "trainable_params": 1245184,
    "all_params": 2780000000,
    "trainable_percentage": 0.045
  },
  "checkpoints_saved": [
    {
      "checkpoint": "checkpoint-100",
      "step": 100,
      "eval_loss": 0.398,
      "path": "/finetuned_models/phi2_quantum_physics/checkpoint-100"
    },
    {
      "checkpoint": "checkpoint-200",
      "step": 200,
      "eval_loss": 0.334,
      "path": "/finetuned_models/phi2_quantum_physics/checkpoint-200"
    },
    {
      "checkpoint": "checkpoint-300",
      "step": 300,
      "eval_loss": 0.276,
      "path": "/finetuned_models/phi2_quantum_physics/checkpoint-300"
    }
  ],
  "model_card": {
    "base_model": "microsoft/phi-2",
    "finetuned_on": "Quantum Physics Q&A Dataset",
    "training_date": "2025-01-28",
    "training_samples": 38,
    "license": "MIT",
    "use_cases": ["Question Answering", "Educational Content"],
    "limitations": "Specialized in quantum physics topics only"
  }
}
```

**Training Failed Response (500)**:
```json
{
  "status": "error",
  "training_job_id": "train_job_20250128_120045",
  "error_code": "OUT_OF_MEMORY",
  "message": "Training failed due to insufficient GPU memory",
  "details": "CUDA out of memory. Tried to allocate 4.5GB but only 2.1GB available",
  "failure_step": 234,
  "failure_epoch": 2,
  "partial_results": {
    "completed_steps": 234,
    "last_train_loss": 0.345,
    "last_eval_loss": 0.321,
    "checkpoints_saved": ["checkpoint-100", "checkpoint-200"]
  },
  "suggestions": [
    "Reduce per_device_train_batch_size from 2 to 1",
    "Increase gradient_accumulation_steps from 4 to 8",
    "Enable gradient_checkpointing",
    "Try load_in_8bit quantization",
    "Use a smaller base model"
  ]
}
```

---

## 6. Model Validation API

### Endpoint
```
POST /api/pipeline/validate-model/
```

### Purpose
Validates a fine-tuned model's performance on test data and provides quality metrics.

### Input

**Request Body**:
```json
{
  "model_config": {
    "model_path": "/finetuned_models/phi2_quantum_physics/final_model",
    "adapter_path": "/finetuned_models/phi2_quantum_physics/adapter_model",
    "tokenizer_path": "/finetuned_models/phi2_quantum_physics/tokenizer",
    "is_lora_model": true,
    "base_model": "microsoft/phi-2"
  },
  "validation_data": {
    "test_file": "/training_data/quantum_physics/quantum_physics_training_test.jsonl",
    "data_format": "alpaca",
    "max_samples": null
  },
  "evaluation_config": {
    "metrics": ["perplexity", "bleu", "rouge", "exact_match", "semantic_similarity"],
    "generate_predictions": true,
    "generation_params": {
      "max_new_tokens": 512,
      "temperature": 0.7,
      "top_p": 0.9,
      "do_sample": true
    },
    "compare_with_base_model": true,
    "batch_size": 4
  },
  "quality_checks": {
    "check_hallucination": true,
    "check_coherence": true,
    "check_relevance": true,
    "min_acceptable_score": 0.7
  },
  "output_config": {
    "save_predictions": true,
    "output_dir": "/validation_results/phi2_quantum_physics",
    "generate_report": true
  }
}
```

**Parameters**:
- `model_config.model_path` (string, required): Path to fine-tuned model
- `model_config.is_lora_model` (bool, optional): Whether model uses LoRA adapters
- `validation_data.test_file` (string, required): Path to test data
- `evaluation_config.metrics` (array, optional): Metrics to compute
- `evaluation_config.generate_predictions` (bool, optional): Generate predictions (default: true)
- `evaluation_config.compare_with_base_model` (bool, optional): Compare with base model
- `quality_checks.check_hallucination` (bool, optional): Check for hallucinations
- `output_config.generate_report` (bool, optional): Generate validation report

### Output

**Success Response (200 OK)**:
```json
{
  "status": "success",
  "validation_id": "validation_20250128_140230",
  "timestamp": "2025-01-28T14:02:30Z",
  "model_info": {
    "model_path": "/finetuned_models/phi2_quantum_physics/final_model",
    "base_model": "microsoft/phi-2",
    "is_lora": true,
    "adapter_params": 1245184
  },
  "test_set_info": {
    "total_samples": 5,
    "avg_question_length": 85,
    "avg_reference_answer_length": 228
  },
  "overall_metrics": {
    "perplexity": 12.34,
    "bleu_score": 0.456,
    "rouge_1": 0.567,
    "rouge_2": 0.432,
    "rouge_l": 0.523,
    "exact_match": 0.20,
    "semantic_similarity": 0.812,
    "coherence_score": 0.879,
    "relevance_score": 0.891,
    "hallucination_rate": 0.05
  },
  "base_model_comparison": {
    "perplexity_improvement": 34.2,
    "bleu_improvement": 0.156,
    "semantic_similarity_improvement": 0.212,
    "overall_improvement": "+28.5%"
  },
  "detailed_predictions": [
    {
      "sample_id": 1,
      "question": "What is quantum entanglement?",
      "reference_answer": "Quantum entanglement is a phenomenon where two or more particles...",
      "predicted_answer": "Quantum entanglement is a phenomenon in quantum mechanics where particles become correlated...",
      "metrics": {
        "bleu": 0.523,
        "rouge_1": 0.678,
        "semantic_similarity": 0.892,
        "exact_match": false,
        "coherence": 0.91,
        "relevance": 0.95,
        "hallucination_detected": false
      },
      "generation_time_ms": 342
    },
    {
      "sample_id": 2,
      "question": "Explain wave-particle duality",
      "reference_answer": "Wave-particle duality is a fundamental concept...",
      "predicted_answer": "Wave-particle duality is one of the central principles of quantum mechanics...",
      "metrics": {
        "bleu": 0.445,
        "rouge_1": 0.589,
        "semantic_similarity": 0.845,
        "exact_match": false,
        "coherence": 0.88,
        "relevance": 0.92,
        "hallucination_detected": false
      },
      "generation_time_ms": 298
    }
  ],
  "quality_assessment": {
    "passed_quality_checks": true,
    "min_score_achieved": 0.812,
    "min_threshold": 0.7,
    "issues_found": [],
    "strengths": [
      "High semantic similarity scores",
      "Low hallucination rate",
      "Good coherence across all samples"
    ],
    "recommendations": [
      "Model performs well on conceptual questions",
      "Consider adding more training data for factual questions to improve exact match rate"
    ]
  },
  "performance_stats": {
    "total_inference_time_seconds": 4.2,
    "avg_inference_time_ms": 840,
    "tokens_generated": 1234,
    "tokens_per_second": 293.8
  },
  "output_files": {
    "predictions_file": "/validation_results/phi2_quantum_physics/predictions.json",
    "metrics_file": "/validation_results/phi2_quantum_physics/metrics.json",
    "report_file": "/validation_results/phi2_quantum_physics/validation_report.html"
  }
}
```

**Validation Failed Response (200 OK with warnings)**:
```json
{
  "status": "completed_with_warnings",
  "validation_id": "validation_20250128_140230",
  "overall_metrics": {
    "perplexity": 45.67,
    "bleu_score": 0.234,
    "semantic_similarity": 0.623
  },
  "quality_assessment": {
    "passed_quality_checks": false,
    "min_score_achieved": 0.623,
    "min_threshold": 0.7,
    "issues_found": [
      "Semantic similarity below threshold (0.623 < 0.7)",
      "High hallucination rate detected (15%)",
      "Low BLEU score indicating poor word-level matching"
    ],
    "recommendations": [
      "Consider retraining with more epochs",
      "Increase training data quality and quantity",
      "Adjust LoRA rank or learning rate",
      "Review and clean training data for hallucination sources"
    ]
  }
}
```

**Error Response (500)**:
```json
{
  "status": "error",
  "error_code": "MODEL_LOAD_FAILURE",
  "message": "Failed to load fine-tuned model",
  "details": "Adapter configuration file not found at specified path",
  "model_path": "/finetuned_models/phi2_quantum_physics/final_model"
}
```

---

## Complete Workflow Examples

### Example 1: Full Pipeline Execution (Sequential)

```bash
# Step 1: Analyze Knowledge Gaps
curl -X POST http://localhost:8000/api/pipeline/analyze-knowledge-gaps/ \
  -H "Content-Type: application/json" \
  -d '{
    "config": {
      "query_limit": 100,
      "min_confidence_threshold": 0.5
    }
  }'

# Response:
# {
#   "status": "success",
#   "analysis_id": "gap_analysis_20250128_103045",
#   "top_domain": {
#     "name": "Quantum Physics",
#     "priority": "high"
#   }
# }

# Step 2: Retrieve Documents (using output from Step 1)
curl -X POST http://localhost:8000/api/pipeline/retrieve-documents/ \
  -H "Content-Type: application/json" \
  -d '{
    "target_domain": "Quantum Physics",
    "retrieval_config": {
      "max_documents": 5,
      "use_semantic_search": true
    }
  }'

# Response:
# {
#   "status": "success",
#   "retrieval_id": "doc_retrieval_20250128_104530",
#   "selected_document": {
#     "id": "doc_45",
#     "file_name": "quantum_mechanics_introduction.pdf",
#     "full_content": "..."
#   }
# }

# Step 3: Generate Q&A Pairs (using output from Step 2)
curl -X POST http://localhost:8000/api/pipeline/generate-qa-pairs/ \
  -H "Content-Type: application/json" \
  -d '{
    "document": {
      "id": "doc_45",
      "file_name": "quantum_mechanics_introduction.pdf",
      "content": "..."
    },
    "target_topic": "Quantum Physics",
    "generation_config": {
      "total_pairs_target": 50
    }
  }'

# Response:
# {
#   "status": "success",
#   "generation_id": "qa_gen_20250128_110215",
#   "summary": {
#     "total_pairs_generated": 52,
#     "pairs_after_filtering": 48
#   },
#   "qa_pairs": [...]
# }

# Step 4: Prepare Training Data (using output from Step 3)
curl -X POST http://localhost:8000/api/pipeline/prepare-training-data/ \
  -H "Content-Type: application/json" \
  -d '{
    "qa_pairs": [...],
    "format_config": {
      "output_format": "alpaca"
    },
    "split_config": {
      "train_ratio": 0.8
    },
    "output_config": {
      "output_dir": "/training_data/quantum_physics"
    }
  }'

# Response:
# {
#   "status": "success",
#   "preparation_id": "prep_20250128_112530",
#   "output_files": {
#     "train": {
#       "path": "/training_data/quantum_physics/quantum_physics_training_train.jsonl"
#     }
#   }
# }

# Step 5: Fine-tune Model (using output from Step 4)
curl -X POST http://localhost:8000/api/pipeline/finetune-model/ \
  -H "Content-Type: application/json" \
  -d '{
    "model_config": {
      "base_model": "microsoft/phi-2"
    },
    "training_data": {
      "train_file": "/training_data/quantum_physics/quantum_physics_training_train.jsonl"
    },
    "training_arguments": {
      "num_train_epochs": 3
    }
  }'

# Response (immediate):
# {
#   "status": "training_started",
#   "training_job_id": "train_job_20250128_120045",
#   "monitoring": {
#     "status_url": "/api/pipeline/finetune-model/train_job_20250128_120045/status"
#   }
# }

# Step 6: Validate Model (after training completes)
curl -X POST http://localhost:8000/api/pipeline/validate-model/ \
  -H "Content-Type: application/json" \
  -d '{
    "model_config": {
      "model_path": "/finetuned_models/phi2_quantum_physics/final_model"
    },
    "validation_data": {
      "test_file": "/training_data/quantum_physics/quantum_physics_training_test.jsonl"
    }
  }'

# Response:
# {
#   "status": "success",
#   "validation_id": "validation_20250128_140230",
#   "overall_metrics": {
#     "perplexity": 12.34,
#     "semantic_similarity": 0.812
#   },
#   "quality_assessment": {
#     "passed_quality_checks": true
#   }
# }
```

### Example 2: Independent Step Execution

```bash
# Execute only Q&A Generation with external document
curl -X POST http://localhost:8000/api/pipeline/generate-qa-pairs/ \
  -H "Content-Type: application/json" \
  -d '{
    "document": {
      "file_name": "my_custom_document.pdf",
      "content": "This is the full text content of my document..."
    },
    "target_topic": "Machine Learning",
    "generation_config": {
      "total_pairs_target": 100,
      "difficulty_levels": ["intermediate", "advanced"]
    }
  }'

# Execute only model validation with external model
curl -X POST http://localhost:8000/api/pipeline/validate-model/ \
  -H "Content-Type: application/json" \
  -d '{
    "model_config": {
      "model_path": "/my_models/custom_model",
      "is_lora_model": false
    },
    "validation_data": {
      "test_file": "/my_data/test_set.jsonl"
    },
    "evaluation_config": {
      "metrics": ["perplexity", "semantic_similarity"]
    }
  }'
```

---

## API Design Principles

1. **Atomicity**: Each API can be called independently with minimal dependencies
2. **Flexibility**: Rich configuration options for each component
3. **Observability**: Detailed outputs with metrics, logs, and intermediate results
4. **Async Support**: Long-running operations (training) support async execution
5. **Error Handling**: Comprehensive error responses with actionable suggestions
6. **Idempotency**: Where possible, APIs are idempotent (can be safely retried)
7. **Validation**: Input validation with clear error messages
8. **Monitoring**: Status URLs for tracking long-running operations

---

## Rate Limits and Quotas

- **Knowledge Gap Analysis**: 10 requests/minute
- **Document Retrieval**: 20 requests/minute
- **Q&A Generation**: 5 requests/minute (LLM-dependent)
- **Training Data Preparation**: 20 requests/minute
- **Model Fine-tuning**: 2 concurrent jobs per user
- **Model Validation**: 10 requests/minute

---

## Authentication

All APIs require authentication via:
- **API Key**: Include `X-API-Key` header
- **JWT Token**: Include `Authorization: Bearer <token>` header

Example:
```bash
curl -X POST http://localhost:8000/api/pipeline/analyze-knowledge-gaps/ \
  -H "X-API-Key: your_api_key_here" \
  -H "Content-Type: application/json" \
  -d '{...}'
```

---

## Webhook Support

For long-running operations (fine-tuning), you can provide a webhook URL to receive completion notifications:

```json
{
  "execution_config": {
    "webhook_url": "https://your-server.com/webhooks/training-complete",
    "webhook_events": ["training_started", "training_completed", "training_failed"]
  }
}
```

Webhook payload:
```json
{
  "event": "training_completed",
  "training_job_id": "train_job_20250128_120045",
  "status": "success",
  "timestamp": "2025-01-28T13:45:30Z",
  "data": {
    "model_path": "/finetuned_models/phi2_quantum_physics/final_model",
    "final_train_loss": 0.234
  }
}
```
