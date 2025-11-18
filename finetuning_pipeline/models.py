from django.db import models
from django.contrib.auth.models import User
import json


class PipelineRun(models.Model):
    """Tracks a complete pipeline execution"""
    
    STATUS_CHOICES = [
        ('pending', 'Pending'),
        ('running', 'Running'),
        ('completed', 'Completed'),
        ('failed', 'Failed'),
        ('cancelled', 'Cancelled'),
    ]
    
    FINETUNING_METHODS = [
        ('lora', 'LoRA (Low-Rank Adaptation)'),
        ('full', 'Full Fine-tuning'),
    ]
    
    # Basic info
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)
    user = models.ForeignKey(User, on_delete=models.CASCADE, null=True, blank=True)
    status = models.CharField(max_length=20, choices=STATUS_CHOICES, default='pending')
    
    # Configuration
    target_model = models.CharField(max_length=50, help_text="Model to fine-tune (e.g., BIO_GPT)")
    finetuning_method = models.CharField(max_length=20, choices=FINETUNING_METHODS, default='lora')
    
    # Results from each step
    knowledge_gap_analysis = models.JSONField(default=dict, blank=True)
    document_retrieval = models.JSONField(default=dict, blank=True)
    qa_generation = models.JSONField(default=dict, blank=True)
    finetuning_results = models.JSONField(default=dict, blank=True)
    
    # Progress tracking
    current_step = models.CharField(max_length=50, default='pending')
    progress_percentage = models.FloatField(default=0.0)
    error_message = models.TextField(blank=True)
    
    # Execution times
    total_duration = models.FloatField(null=True, blank=True, help_text="Total execution time in seconds")
    step_durations = models.JSONField(default=dict, blank=True, help_text="Duration of each step")
    
    def __str__(self):
        return f"Pipeline Run {self.id} - {self.status} ({self.target_model})"
    
    @property
    def is_running(self):
        return self.status == 'running'
    
    @property
    def is_completed(self):
        return self.status == 'completed'
    
    def get_step_result(self, step_name):
        """Get results from a specific step"""
        return getattr(self, step_name, {})


class GeneratedQAPair(models.Model):
    """Store Q&A pairs generated during pipeline execution"""
    
    pipeline_run = models.ForeignKey(PipelineRun, on_delete=models.CASCADE, related_name='qa_pairs')
    question = models.TextField()
    answer = models.TextField()
    source_document = models.CharField(max_length=500, help_text="Path to source document")
    source_chunk = models.TextField(help_text="Text chunk used for generation")
    
    # Quality metrics
    quality_score = models.FloatField(default=0.0)
    relevance_score = models.FloatField(default=0.0)
    
    # Validation
    is_validated = models.BooleanField(default=False)
    is_approved = models.BooleanField(default=False)
    validation_notes = models.TextField(blank=True)
    
    created_at = models.DateTimeField(auto_now_add=True)
    
    def __str__(self):
        return f"Q&A Pair {self.id} - Pipeline {self.pipeline_run.id}"


class FinetuningJob(models.Model):
    """Track fine-tuning job details"""
    
    pipeline_run = models.OneToOneField(PipelineRun, on_delete=models.CASCADE, related_name='finetuning_job')
    
    # Training configuration
    training_data_path = models.CharField(max_length=500)
    model_output_path = models.CharField(max_length=500)
    
    # LoRA specific settings
    lora_rank = models.IntegerField(default=16)
    lora_alpha = models.IntegerField(default=32)
    lora_dropout = models.FloatField(default=0.1)
    
    # Training hyperparameters
    learning_rate = models.FloatField(default=2e-4)
    num_epochs = models.IntegerField(default=3)
    batch_size = models.IntegerField(default=4)
    gradient_accumulation_steps = models.IntegerField(default=4)
    
    # Results
    final_loss = models.FloatField(null=True, blank=True)
    best_loss = models.FloatField(null=True, blank=True)
    training_logs = models.JSONField(default=list, blank=True)
    
    # Evaluation metrics
    evaluation_results = models.JSONField(default=dict, blank=True)
    
    def __str__(self):
        return f"Fine-tuning Job - Pipeline {self.pipeline_run.id}"


class DocumentAnalysis(models.Model):
    """Store analysis of documents in knowledge base"""
    
    file_path = models.CharField(max_length=500, unique=True)
    file_name = models.CharField(max_length=255)
    file_type = models.CharField(max_length=50)  # pdf, docx, txt
    file_size = models.BigIntegerField()  # in bytes
    
    # Content analysis
    page_count = models.IntegerField(null=True, blank=True)
    word_count = models.IntegerField(null=True, blank=True)
    content_summary = models.TextField(blank=True)
    
    # Domain classification
    predicted_domain = models.CharField(max_length=100, blank=True)
    domain_confidence = models.FloatField(default=0.0)
    
    # Embedding for similarity search
    content_embedding = models.JSONField(default=list, blank=True)
    
    # Metadata
    last_modified = models.DateTimeField()
    analyzed_at = models.DateTimeField(auto_now_add=True)
    
    def __str__(self):
        return f"Document: {self.file_name}"