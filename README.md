# Self-Learning LLM System

## What This Project Does (For Everyone)

Imagine you have a smart assistant that answers your questions. At first, it knows a lot, but not everything. When you ask it questions it doesn't know well, it gets confused or gives uncertain answers.

**This project makes that assistant smarter over time - automatically!**

Here's how it works in simple terms:

### The Problem We're Solving

Traditional AI assistants have a fixed knowledge base. When they encounter questions outside their training:
- They give low-confidence answers
- They might make up information (hallucinate)
- They can't improve themselves without human intervention

### Our Solution: A Self-Improving AI System

Our system creates a **continuous learning loop** that makes the AI smarter with every question:

```
1. You ask a question
   ↓
2. AI answers (but notices if it's unsure)
   ↓
3. System identifies what knowledge is missing
   ↓
4. System finds relevant documents automatically
   ↓
5. System creates training questions from those documents
   ↓
6. System retrains the AI with new knowledge
   ↓
7. AI now knows the answer for next time!
```

### Real-World Example

**Day 1:**
- **You:** "What is quantum entanglement?"
- **AI:** "Quantum entanglement is... um... particles that are connected somehow." *(Confidence: 45%)*
- **System:** *"Hmm, the AI doesn't know quantum physics well. Let me find some textbooks..."*

**Behind the Scenes:**
- System finds a quantum physics textbook
- Generates 50 practice questions from it
- Retrains the AI overnight

**Day 2:**
- **You:** "What is quantum entanglement?"
- **AI:** "Quantum entanglement is a phenomenon where two particles become correlated such that the quantum state of one cannot be described independently of the other..." *(Confidence: 92%)*

### Key Features

#### 📊 Knowledge Gap Detection
The system automatically identifies what the AI doesn't know by:
- Tracking confidence scores on every answer
- Analyzing patterns in uncertain responses
- Grouping similar knowledge gaps together

#### 🔍 Smart Document Discovery
When a gap is found, the system:
- Searches through your knowledge base (PDFs, documents)
- Uses AI to find the most relevant materials
- Ranks them by how well they fill the knowledge gap

#### ❓ Automatic Training Data Generation
Instead of manually creating questions:
- The system reads the relevant documents
- Uses advanced AI (Google Gemini) to generate practice questions
- Creates hundreds of high-quality Q&A pairs automatically

#### 🧠 Automated Fine-Tuning
The system retrains itself using:
- LoRA (Low-Rank Adaptation) - an efficient training method
- Only the new knowledge that was missing
- Preserves existing knowledge while adding new capabilities

#### 📈 Continuous Improvement
- Every question teaches the system what it needs to learn
- No manual intervention required
- Gets smarter with every interaction

### Who Benefits?

**Students & Educators**
- AI tutor that improves as you study
- Adapts to your curriculum automatically
- Never says "I don't know" twice

**Businesses**
- Customer support AI that learns from every ticket
- Stays up-to-date with new products/policies
- Reduces need for constant manual updates

**Researchers**
- AI assistant that learns your field
- Adapts to new papers and discoveries
- Maintains expertise in specialized domains

**Healthcare Professionals**
- Medical AI that updates with new research
- Learns institution-specific protocols
- Improves diagnostic accuracy over time

### What Makes This Special?

#### Traditional AI Systems:
- Fixed knowledge after training
- Require expensive retraining by experts
- Can't adapt to new information
- Need manual updates

#### Our System:
- ✅ Learns continuously from usage
- ✅ Self-identifies knowledge gaps
- ✅ Finds and learns from new information automatically
- ✅ No expert intervention needed
- ✅ Cost-efficient (uses LoRA instead of full retraining)

---

## How to Use the System

### Basic Usage (Web Interface)

#### 1. Ask Questions
Go to `http://localhost:8000/` and ask any question:
- The AI will answer to the best of its ability
- It tracks its confidence in every answer
- Low-confidence answers are marked for learning

#### 2. View Knowledge Gaps
Visit `http://localhost:8000/topics/`:
- See what topics the AI is struggling with
- Gaps are automatically organized by subject
- Ranked by severity (how many questions it affects)

#### 3. Start Learning
Click "Refresh Topics" to trigger analysis:
- System groups similar knowledge gaps
- Identifies priority areas for improvement
- Shows what documents are needed

#### 4. Run Fine-Tuning Pipeline
Visit `http://localhost:8000/finetuning-pipeline/`:
- Click "Start New Pipeline"
- Follow the step-by-step process:
  - **Analyze Knowledge Gaps** - Find what's missing
  - **Retrieve Documents** - Get relevant materials
  - **Generate Q&A Pairs** - Create training data
  - **Fine-tune Model** - Retrain the AI

#### 5. See Improvements
- Ask the same questions again
- Compare confidence scores
- Watch the AI get smarter!

### Dashboard Features

**Main Dashboard** (`/dashboard/`)
- Recent questions and answers
- Confidence score trends
- Knowledge gap statistics
- Model performance metrics

**Topics Page** (`/topics/`)
- All identified knowledge gaps
- Organized by domain (Science, History, etc.)
- View questions for each topic
- Select topics for training

**Knowledge Gaps** (`/knowledge-gaps/`)
- Detailed gap analysis
- Sample questions showing the problem
- Recommended learning materials

**Fine-Tuning Pipeline** (`/finetuning-pipeline/`)
- Step-by-step training wizard
- Real-time progress tracking
- Training metrics and logs
- Model validation results

---

## System Architecture (Simple View)

```
┌─────────────────────────────────────────────────────────────┐
│                        USER INTERFACE                        │
│  (Ask questions, view knowledge gaps, trigger learning)      │
└─────────────────────┬───────────────────────────────────────┘
                      │
                      ↓
┌─────────────────────────────────────────────────────────────┐
│                    QUERY SYSTEM                              │
│  • Receives questions                                        │
│  • Generates answers using current AI model                  │
│  • Evaluates confidence and relevance                        │
│  • Identifies knowledge gaps                                 │
└─────────────────────┬───────────────────────────────────────┘
                      │
                      ↓
┌─────────────────────────────────────────────────────────────┐
│                  TOPIC MODELING                              │
│  • Groups similar knowledge gaps                             │
│  • Prioritizes learning needs                                │
│  • Creates learning objectives                               │
└─────────────────────┬───────────────────────────────────────┘
                      │
                      ↓
┌─────────────────────────────────────────────────────────────┐
│              FINE-TUNING PIPELINE                            │
│                                                              │
│  Step 1: Knowledge Gap Analysis                             │
│    → Analyzes all uncertain answers                         │
│    → Identifies top priority domain                         │
│                                                              │
│  Step 2: Document Retrieval                                 │
│    → Searches knowledge base                                │
│    → Finds relevant materials                               │
│                                                              │
│  Step 3: Q&A Generation                                     │
│    → Reads documents                                        │
│    → Creates practice questions                             │
│                                                              │
│  Step 4: Model Training                                     │
│    → Retrains AI on new knowledge                           │
│    → Uses LoRA for efficiency                               │
│                                                              │
│  Step 5: Validation                                         │
│    → Tests improved model                                   │
│    → Verifies knowledge learned                             │
└─────────────────────┬───────────────────────────────────────┘
                      │
                      ↓
┌─────────────────────────────────────────────────────────────┐
│                  IMPROVED AI MODEL                           │
│  (Now knows more, answers with higher confidence)            │
└─────────────────────────────────────────────────────────────┘
```

---

## Example Scenarios

### Scenario 1: Medical AI Learning New Procedures

**Initial State:**
- Hospital implements new diabetes management protocol
- AI doesn't know the new guidelines

**Learning Process:**
1. Doctors ask questions about new protocol → AI gives uncertain answers
2. System identifies "Diabetes Management Protocol 2025" as knowledge gap
3. System finds the protocol PDF in knowledge base
4. Generates 100 Q&A pairs from protocol document
5. Retrains AI overnight
6. Next day: AI confidently answers protocol questions

**Result:** AI stays current with hospital policies automatically

### Scenario 2: Educational AI Adapting to Curriculum

**Initial State:**
- School adds new quantum physics unit
- AI's physics knowledge is general, not curriculum-specific

**Learning Process:**
1. Students ask homework questions → AI struggles
2. System groups quantum physics questions
3. Finds uploaded textbook chapter on quantum mechanics
4. Generates study questions matching textbook content
5. Retrains to align with curriculum
6. AI becomes perfect study companion

**Result:** AI adapts to specific course materials

### Scenario 3: Customer Support AI Learning Products

**Initial State:**
- Company launches new product feature
- Support AI doesn't know about it yet

**Learning Process:**
1. Customers ask about new feature → AI can't help
2. System detects knowledge gap in product features
3. Retrieves product documentation and release notes
4. Creates Q&A pairs from documentation
5. Retrains support AI
6. AI handles customer questions confidently

**Result:** Zero-delay support for new features

---

## Benefits Summary

### For Organizations
- **Reduced Training Costs**: AI learns automatically, no need for expensive manual retraining
- **Always Up-to-Date**: Adapts to new information without downtime
- **Scalable Knowledge**: Grows expertise as usage increases
- **Quality Assurance**: Tracks what it knows and doesn't know

### For Users
- **Better Answers**: Continuously improving accuracy
- **Transparent Uncertainty**: See confidence scores on answers
- **Personalized Learning**: AI adapts to your specific domain
- **No Repeated Mistakes**: Never gives the same wrong answer twice

### For Developers
- **Modular Design**: Each component works independently
- **API-First**: All features available via REST APIs
- **Extensible**: Easy to add new data sources or models
- **Observable**: Detailed logging and metrics at every step

---

## Getting Started

### Quick Start

1. **Install Dependencies**
```bash
pip install -r requirements.txt
```

2. **Set Up Configuration**
```bash
# Create .env file with your API keys
GEMINI_API_KEY=your_gemini_api_key_here
```

3. **Run Migrations**
```bash
python manage.py migrate
```

4. **Start the Server**
```bash
python manage.py runserver
```

5. **Visit the Application**
```
http://localhost:8000/
```

6. **Ask Your First Question!**

### Adding Your Knowledge Base

1. Create a folder: `knowledge_base/documents/`
2. Add PDF or text documents
3. System will automatically index them
4. Documents become available for learning

### Running Your First Learning Cycle

1. Ask 10-20 questions on a specific topic
2. Go to `/topics/` and click "Refresh Topics"
3. Go to `/finetuning-pipeline/` and click "Start New Pipeline"
4. Follow the steps in order
5. Wait for training to complete (may take 1-2 hours)
6. Ask the same questions again and see the improvement!

---

## Frequently Asked Questions

### How long does training take?
Typically 1-2 hours for small datasets (50-100 Q&A pairs), up to 4-6 hours for larger ones.

### Do I need a GPU?
Recommended but not required. System works on CPU, MPS (Mac), or CUDA (NVIDIA GPU).

### How much does it cost?
- Open-source system: Free
- API costs: ~$0.50-2.00 per training cycle (for Gemini API to generate questions)
- Compute: Free if you have your own hardware

### What models are supported?
- Phi-2 (Microsoft)
- GPT-2 variants
- LLaMA models
- Any HuggingFace causal language model

### Can I use my own documents?
Yes! Just add PDFs or text files to `knowledge_base/documents/`

### How do I know if it's working?
Check confidence scores before and after training. Good learning shows 30-50% improvement.

### Is my data private?
Yes! Everything runs locally except the Gemini API calls for Q&A generation. You can swap Gemini for a local model if needed.

---

# For Developers

## Technical Architecture

### Technology Stack

**Backend Framework**
- **Django 4.2.7**: Web framework and ORM
- **Django REST Framework**: API layer
- **Python 3.10+**: Core language

**AI/ML Stack**
- **Transformers 4.36+**: Model loading and inference
- **PEFT (Parameter-Efficient Fine-Tuning)**: LoRA implementation
- **TRL (Transformer Reinforcement Learning)**: SFT trainer
- **Sentence Transformers**: Document embedding and similarity
- **Google Generative AI**: Q&A pair generation

**Database**
- **SQLite**: Default (development)
- **PostgreSQL**: Recommended for production

**Frontend**
- **Vanilla JavaScript**: Interactive dashboards
- **Chart.js**: Visualizations
- **Bootstrap 5**: UI components

### System Components

#### 1. Query System (`query_system/`)

Handles user questions and identifies knowledge gaps.

**Key Models:**
- `Query`: Stores questions, answers, and metadata
- `TopicCluster`: Aggregated knowledge gaps
- `QueryTopicAssignment`: Many-to-many relationship between queries and topics

**Key Files:**
- `views.py:submit_question()`: Handles question submission and answer generation
- `gemini_evaluator.py`: Evaluates answer quality and identifies gaps
- `views.py:analyze_question_topics()`: Aggregates knowledge gaps into topics

**Knowledge Gap Detection Algorithm:**
```python
# Pseudo-code
def identify_gap(query_response):
    confidence = evaluate_confidence(query_response)
    relevance = evaluate_relevance(query_response)

    if confidence < 0.5 or relevance < 0.6:
        gap_type = classify_gap(confidence, relevance)
        missing_topic = extract_topic(query_response)

        return KnowledgeGap(
            query=query,
            gap_type=gap_type,
            missing_topic=missing_topic,
            confidence_score=confidence
        )
```

#### 2. Topic Modeling (`knowledge_base/topic_aggregator.py`)

Groups similar knowledge gaps and prioritizes learning.

**Algorithm:**
```python
class TopicAggregator:
    def aggregate_by_missing_topic(self, queries):
        # Group queries by missing_topic field
        topic_groups = defaultdict(list)

        for query in queries:
            topic = query.missing_topic
            topic_groups[topic].append(query)

        # Create topic clusters
        topics = []
        for topic_name, queries in topic_groups.items():
            topics.append({
                'name': topic_name,
                'query_count': len(queries),
                'avg_confidence': mean([q.confidence_score for q in queries]),
                'query_ids': [q.id for q in queries],
                'sample_questions': [q.question for q in queries[:3]]
            })

        # Enrich with Gemini (domain, priority, etc.)
        enriched_topics = gemini.enrich_topics(topics)

        return enriched_topics
```

**Gemini Enhancement:**
- Categorizes topics into domains (Science, History, etc.)
- Assigns priority levels (critical, high, medium, low)
- Suggests relevant document types
- Identifies knowledge relationships

#### 3. Fine-Tuning Pipeline (`finetuning_pipeline/`)

Multi-agent system for autonomous learning.

**Architecture Pattern:** Agent-based workflow
- Each step is an independent agent
- Agents communicate via shared state
- Asynchronous execution with Django threads

**Agent Implementations:**

##### Knowledge Gap Agent (`agents/knowledge_gap_agent.py`)
```python
class KnowledgeGapAgent:
    async def analyze_gaps(self, state):
        # 1. Fetch queries with gaps
        gap_queries = await self._fetch_gap_queries()

        # 2. Aggregate by topic
        topic_analysis = self._aggregate_missing_topics(gap_queries)

        # 3. Use Gemini to consolidate and prioritize
        consolidated = await self._gemini_consolidate_topics(topic_analysis)

        # 4. Calculate severity metrics
        result = self._calculate_gap_metrics(consolidated, gap_queries)

        return result
```

**Output:**
```python
{
    "status": "success",
    "top_domain": "Quantum Physics",
    "gap_severity": 0.78,
    "affected_queries": 25,
    "top_missing_topic": "Quantum Entanglement",
    "reasoning": "Critical knowledge gap affecting 25 queries..."
}
```

##### Document Retrieval Agent (`agents/document_retrieval_agent.py`)
```python
class DocumentRetrievalAgent:
    async def find_relevant_documents(self, state):
        missing_topic = state['knowledge_gap_analysis']['top_domain']

        # 1. Scan knowledge base
        all_documents = await self._scan_documents()

        # 2. Compute semantic similarity
        topic_embedding = self.embedding_model.encode(missing_topic)
        doc_embeddings = [self.embedding_model.encode(doc['content'])
                         for doc in all_documents]

        similarities = cosine_similarity([topic_embedding], doc_embeddings)[0]

        # 3. Rank and select best document
        best_idx = np.argmax(similarities)
        selected_doc = all_documents[best_idx]

        return {
            "status": "success",
            "selected_document": selected_doc,
            "relevance_score": float(similarities[best_idx])
        }
```

**Semantic Search:**
- Uses `sentence-transformers/all-MiniLM-L6-v2`
- Embeds both query and documents
- Computes cosine similarity
- Falls back to keyword matching if embedding fails

##### Q&A Generation Agent (`agents/qa_generation_agent.py`)
```python
class QAGenerationAgent:
    async def generate_qa_pairs(self, state):
        document = state['document_retrieval']['selected_document']
        topic = state['knowledge_gap_analysis']['top_missing_topic']

        # 1. Split document into chunks
        chunks = self._chunk_document(document['content'], chunk_size=2000)

        # 2. Generate Q&A pairs for each chunk
        all_pairs = []
        for chunk in chunks:
            prompt = self._create_generation_prompt(chunk, topic)
            response = await self.gemini_client.generate(prompt)
            pairs = self._parse_qa_pairs(response)
            all_pairs.extend(pairs)

        # 3. Filter quality
        filtered_pairs = self._filter_quality(all_pairs)

        return {
            "status": "success",
            "qa_pairs": filtered_pairs,
            "total_pairs_generated": len(filtered_pairs)
        }
```

**Gemini Prompt Template:**
```python
prompt = f"""
You are an expert educator creating practice questions.

Topic: {topic}
Document Content:
{document_chunk}

Generate 10 high-quality question-answer pairs that:
1. Test understanding of key concepts
2. Are clearly worded and unambiguous
3. Have comprehensive, accurate answers
4. Range from basic to advanced difficulty

Format each pair as:
Q: [question]
A: [detailed answer]

---
[Your Q&A pairs here]
"""
```

##### Fine-Tuning Agent (`agents/finetuning_agent.py`)
```python
class FinetuningAgent:
    async def finetune_model(self, state):
        qa_pairs = state['qa_generation']['qa_pairs']
        base_model = state['target_model']

        # 1. Load base model and tokenizer
        model = AutoModelForCausalLM.from_pretrained(base_model)
        tokenizer = AutoTokenizer.from_pretrained(base_model)

        # 2. Prepare LoRA configuration
        lora_config = LoraConfig(
            r=16,                    # Rank
            lora_alpha=32,           # Scaling factor
            target_modules=["q_proj", "v_proj", "k_proj", "o_proj"],
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM"
        )

        # 3. Apply LoRA to model
        model = get_peft_model(model, lora_config)

        # 4. Prepare dataset
        dataset = self._prepare_dataset(qa_pairs)

        # 5. Configure training
        training_args = TrainingArguments(
            output_dir="./finetuned_models/",
            num_train_epochs=3,
            per_device_train_batch_size=2,
            gradient_accumulation_steps=4,
            learning_rate=2e-4,
            lr_scheduler_type="cosine",
            warmup_ratio=0.1,
            logging_steps=10,
            save_steps=100,
            eval_steps=50,
            fp16=False,  # Use bf16 for better stability
            gradient_checkpointing=True
        )

        # 6. Initialize trainer
        trainer = SFTTrainer(
            model=model,
            args=training_args,
            train_dataset=dataset,
            tokenizer=tokenizer,
            max_seq_length=2048
        )

        # 7. Train
        trainer.train()

        # 8. Save model
        model.save_pretrained("./finetuned_models/final_model")

        return {
            "status": "success",
            "model_path": "./finetuned_models/final_model",
            "training_metrics": trainer.state.log_history
        }
```

**LoRA (Low-Rank Adaptation) Explained:**
- Instead of updating all model weights (billions of parameters)
- Adds small trainable matrices to attention layers
- Typically ~0.5-1% of original model parameters
- 10-100x faster than full fine-tuning
- 10-100x less memory required
- Equivalent performance for domain adaptation

**Training Configuration Rationale:**
```python
# Batch size = 2, Gradient accumulation = 4
# Effective batch size = 2 * 4 = 8

# Learning rate = 2e-4
# - Higher than pre-training (1e-5 to 5e-5)
# - But safe for LoRA (only updates small matrices)
# - Allows quick adaptation to new knowledge

# Cosine LR schedule
# - Gradually decreases learning rate
# - Prevents catastrophic forgetting
# - Smooth convergence

# Gradient checkpointing
# - Trades compute for memory
# - Enables larger batch sizes
# - Essential for consumer hardware
```

#### 4. API Layer (`api_design.md`, `modular_api.md`)

RESTful APIs for all functionality.

**Key Endpoints:**

1. **Query Submission**: `POST /api/submit/`
   - Input: Question text
   - Output: Answer + confidence + gap analysis

2. **Topic Analysis**: `POST /api/analyze-question-topics/`
   - Input: None (analyzes all gaps)
   - Output: Aggregated topics with priorities

3. **Topic Detail**: `GET /api/topics/<id>/`
   - Input: Topic ID
   - Output: All questions for topic

4. **Pipeline Steps**: `POST /api/pipeline/{step}/`
   - Modular, independent execution
   - Each step takes explicit inputs
   - No hidden state dependencies

**API Design Principles:**
- Atomic operations (each API is self-contained)
- Explicit inputs (no implicit dependencies)
- Idempotent where possible
- Comprehensive error responses
- Async support for long operations

### Database Schema

```sql
-- Core query tracking
CREATE TABLE query_system_query (
    id INTEGER PRIMARY KEY,
    question TEXT NOT NULL,
    answer TEXT,
    confidence_score REAL,
    relevance_score REAL,
    gap_type VARCHAR(50),
    missing_topic VARCHAR(200),
    created_at TIMESTAMP,
    is_topic_processed BOOLEAN DEFAULT FALSE
);

-- Topic clusters (aggregated gaps)
CREATE TABLE query_system_topiccluster (
    id INTEGER PRIMARY KEY,
    name VARCHAR(255),
    description TEXT,
    cluster_id INTEGER,
    confidence_score REAL,
    query_count INTEGER DEFAULT 0,
    domain VARCHAR(200),
    subdomain VARCHAR(200),
    priority VARCHAR(20),  -- critical, high, medium, low
    suggested_documents JSON,
    missing_knowledge TEXT,
    is_active BOOLEAN DEFAULT TRUE,
    is_selected_for_training BOOLEAN DEFAULT FALSE,
    created_at TIMESTAMP
);

-- Many-to-many: queries ↔ topics
CREATE TABLE query_system_querytopicassignment (
    id INTEGER PRIMARY KEY,
    query_id INTEGER REFERENCES query_system_query(id),
    topic_id INTEGER REFERENCES query_system_topiccluster(id),
    assignment_confidence REAL,
    created_at TIMESTAMP,
    UNIQUE(query_id, topic_id)
);

-- Document relevance to topics
CREATE TABLE knowledge_base_topicdocumentrelevance (
    id INTEGER PRIMARY KEY,
    topic_id INTEGER REFERENCES query_system_topiccluster(id),
    document_id INTEGER REFERENCES knowledge_base_processeddocument(id),
    relevance_score REAL,
    reasoning TEXT,
    calculation_method VARCHAR(50)
);

-- Pipeline execution tracking
CREATE TABLE finetuning_pipeline_pipelinerun (
    id INTEGER PRIMARY KEY,
    target_model VARCHAR(255),
    finetuning_method VARCHAR(50),
    status VARCHAR(20),  -- pending, running, completed, failed
    current_step VARCHAR(50),
    knowledge_gap_analysis JSON,
    document_retrieval JSON,
    qa_generation JSON,
    finetuning_results JSON,
    created_at TIMESTAMP,
    updated_at TIMESTAMP
);

-- Fine-tuning jobs
CREATE TABLE finetuning_pipeline_finetuningjob (
    id INTEGER PRIMARY KEY,
    pipeline_run_id INTEGER REFERENCES finetuning_pipeline_pipelinerun(id),
    training_data_path TEXT,
    model_output_path TEXT,
    lora_rank INTEGER,
    lora_alpha INTEGER,
    learning_rate REAL,
    num_epochs INTEGER,
    final_loss REAL,
    training_logs JSON,
    created_at TIMESTAMP
);
```

### Configuration

**settings.py: ML Models Configuration**
```python
ML_MODELS = {
    'SENTENCE_TRANSFORMER': {
        'model_name': 'sentence-transformers/all-MiniLM-L6-v2',
        'cache_dir': BASE_DIR / 'model_cache',
    },
    'BASE_MODELS': {
        'PHI_2': 'microsoft/phi-2',
        'GPT2_MEDIUM': 'gpt2-medium',
        'LLAMA': 'meta-llama/Llama-2-7b-hf',
    },
    'FINETUNED_MODELS_DIR': BASE_DIR / 'finetuned_models',
}

GEMINI_API_KEY = os.environ.get('GEMINI_API_KEY')
```

**Environment Variables:**
```bash
# .env file
GEMINI_API_KEY=your_key_here
DEBUG=True
SECRET_KEY=your_secret_key
DATABASE_URL=postgresql://user:pass@localhost/dbname  # Optional
```

### Performance Considerations

**Memory Management:**
- Models loaded on-demand
- Aggressive garbage collection after training
- Gradient checkpointing for large models
- 8-bit quantization optional (CUDA only)

**Optimization Techniques:**
```python
# LoRA reduces trainable params from ~2.7B to ~1.2M
trainable_params = 1_245_184
all_params = 2_780_000_000
percentage = (trainable_params / all_params) * 100  # ~0.045%

# Training time comparison (50 Q&A pairs, 3 epochs)
full_finetuning = "24 hours + 40GB VRAM"
lora_finetuning = "2 hours + 8GB VRAM"
```

**Scaling Strategies:**
- Async pipeline execution (Django threads)
- Batch processing for Q&A generation
- Document chunking for large files
- Database indexing on frequently queried fields

### Testing

**Unit Tests:**
```bash
python manage.py test query_system
python manage.py test finetuning_pipeline
python manage.py test knowledge_base
```

**Integration Tests:**
```python
# Example: Test full learning cycle
def test_complete_learning_cycle():
    # 1. Submit low-confidence question
    response = client.post('/api/submit/', {
        'question': 'What is quantum entanglement?'
    })
    assert response.data['confidence_score'] < 0.5

    # 2. Trigger gap analysis
    gaps = client.post('/api/analyze-question-topics/')
    assert 'Quantum Physics' in [t['name'] for t in gaps.data['topics']]

    # 3. Run pipeline (mocked for speed)
    pipeline = run_pipeline_with_mocked_training()
    assert pipeline['status'] == 'success'

    # 4. Re-ask question
    response2 = client.post('/api/submit/', {
        'question': 'What is quantum entanglement?'
    })
    assert response2.data['confidence_score'] > 0.8
```

### Deployment

**Production Checklist:**
- [ ] Set `DEBUG=False`
- [ ] Use PostgreSQL instead of SQLite
- [ ] Configure static file serving (nginx/whitenoise)
- [ ] Set up Redis for caching
- [ ] Use Celery for background tasks (instead of threads)
- [ ] Enable HTTPS
- [ ] Set up monitoring (Sentry, Prometheus)
- [ ] Configure log aggregation
- [ ] Set up model versioning
- [ ] Implement rate limiting

**Docker Deployment:**
```dockerfile
FROM python:3.10-slim

WORKDIR /app

# Install dependencies
COPY requirements.txt .
RUN pip install -r requirements.txt

# Copy application
COPY . .

# Run migrations
RUN python manage.py migrate

# Expose port
EXPOSE 8000

# Start server
CMD ["gunicorn", "self_finetuning_llm.wsgi:application", "--bind", "0.0.0.0:8000"]
```

**docker-compose.yml:**
```yaml
version: '3.8'

services:
  db:
    image: postgres:15
    environment:
      POSTGRES_DB: self_learning_llm
      POSTGRES_USER: llm_user
      POSTGRES_PASSWORD: secure_password
    volumes:
      - postgres_data:/var/lib/postgresql/data

  web:
    build: .
    command: gunicorn self_finetuning_llm.wsgi:application --bind 0.0.0.0:8000
    volumes:
      - .:/app
      - model_cache:/app/model_cache
      - finetuned_models:/app/finetuned_models
    ports:
      - "8000:8000"
    depends_on:
      - db
    environment:
      DATABASE_URL: postgresql://llm_user:secure_password@db:5432/self_learning_llm
      GEMINI_API_KEY: ${GEMINI_API_KEY}

  celery:
    build: .
    command: celery -A self_finetuning_llm worker -l info
    volumes:
      - .:/app
    depends_on:
      - db
      - redis

  redis:
    image: redis:7-alpine

volumes:
  postgres_data:
  model_cache:
  finetuned_models:
```

### Monitoring and Observability

**Key Metrics to Track:**
```python
# Application metrics
- Questions per day
- Average confidence score
- Knowledge gaps identified per week
- Training cycles completed
- Model improvement rate

# Performance metrics
- API response times
- Model inference latency
- Training duration
- Memory usage
- GPU utilization

# Quality metrics
- Confidence score distribution
- Gap detection accuracy
- Training data quality scores
- Model validation metrics
```

**Logging Configuration:**
```python
LOGGING = {
    'version': 1,
    'disable_existing_loggers': False,
    'handlers': {
        'file': {
            'class': 'logging.FileHandler',
            'filename': 'logs/self_learning_llm.log',
        },
        'console': {
            'class': 'logging.StreamHandler',
        },
    },
    'loggers': {
        'query_system': {
            'handlers': ['file', 'console'],
            'level': 'INFO',
        },
        'finetuning_pipeline': {
            'handlers': ['file', 'console'],
            'level': 'INFO',
        },
    },
}
```

### Extending the System

#### Adding New Models

```python
# settings.py
ML_MODELS['BASE_MODELS']['CUSTOM_MODEL'] = 'your-org/your-model'

# Load in views.py
model = AutoModelForCausalLM.from_pretrained(
    settings.ML_MODELS['BASE_MODELS']['CUSTOM_MODEL']
)
```

#### Adding New Document Types

```python
# knowledge_base/document_processor.py
class CustomDocumentProcessor:
    def process(self, file_path):
        # Extract text from custom format
        text = your_extraction_logic(file_path)
        return {
            'content': text,
            'metadata': {...}
        }

# Register processor
DOCUMENT_PROCESSORS = {
    '.pdf': PDFProcessor,
    '.txt': TextProcessor,
    '.custom': CustomDocumentProcessor,  # Add new type
}
```

#### Adding New Evaluation Metrics

```python
# query_system/evaluators.py
class CustomEvaluator:
    def evaluate(self, question, answer):
        # Your custom logic
        score = compute_score(question, answer)

        return {
            'custom_metric': score,
            'is_gap': score < threshold
        }

# Register evaluator
EVALUATORS = [
    GeminiEvaluator,
    CustomEvaluator,
]
```

### Troubleshooting

**Common Issues:**

1. **Out of Memory During Training**
   - Reduce `per_device_train_batch_size`
   - Increase `gradient_accumulation_steps`
   - Enable `gradient_checkpointing`
   - Use smaller model or LoRA rank

2. **Gemini API Rate Limits**
   - Add retry logic with exponential backoff
   - Reduce Q&A generation batch size
   - Cache generated Q&A pairs

3. **Low Model Improvement**
   - Check training data quality
   - Increase number of Q&A pairs
   - Adjust learning rate
   - Train for more epochs

4. **Slow Inference**
   - Use model quantization
   - Implement caching
   - Reduce `max_new_tokens`
   - Use GPU/MPS acceleration

### Contributing

**Code Style:**
- Follow PEP 8
- Use type hints where possible
- Write docstrings for all functions
- Add unit tests for new features

**Pull Request Process:**
1. Fork the repository
2. Create feature branch
3. Make changes with tests
4. Update documentation
5. Submit PR with clear description

### License

MIT License - See LICENSE file for details

### Citation

If you use this system in research, please cite:
```bibtex
@software{self_learning_llm,
  title={Self-Learning LLM System},
  author={Your Name},
  year={2025},
  url={https://github.com/yourusername/self-learning-llm}
}
```

### Contact

- Issues: GitHub Issues
- Email: your.email@example.com
- Documentation: [Link to docs]

---

## Research Context

This system implements concepts from several research areas:

**Continual Learning**
- Prevents catastrophic forgetting
- Incremental knowledge acquisition
- Adaptive learning rates

**Meta-Learning**
- Learning to identify knowledge gaps
- Automatic curriculum generation
- Self-improvement loops

**Parameter-Efficient Fine-Tuning (PEFT)**
- LoRA (Hu et al., 2021)
- Adapter layers
- Prefix tuning alternatives

**Active Learning**
- Uncertainty-based sampling
- Query strategy optimization
- Human-in-the-loop variants

**Knowledge Distillation**
- Using large models (Gemini) to teach smaller models
- Synthetic data generation
- Teacher-student architectures

### Future Research Directions

- Multi-modal knowledge gaps (images, tables)
- Federated learning for privacy
- Reinforcement learning from human feedback (RLHF)
- Automatic hyperparameter tuning
- Cross-domain knowledge transfer
- Adversarial robustness testing

---

**Built with ❤️ for making AI more accessible and adaptive**
