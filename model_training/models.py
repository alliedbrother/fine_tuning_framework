from django.db import models
from django.contrib.auth.models import User
import json


class ModelVersion(models.Model):
    """Track different versions of the fine-tuned model"""
    
    STATUS_CHOICES = [
        ('training', 'Training'),
        ('completed', 'Completed'),
        ('failed', 'Failed'),
        ('active', 'Active'),
        ('retired', 'Retired'),
    ]
    
    # Version information
    version_name = models.CharField(max_length=100, unique=True)
    base_model = models.CharField(max_length=200, help_text="Base model used for fine-tuning")
    description = models.TextField(blank=True)
    
    # Status
    status = models.CharField(max_length=20, choices=STATUS_CHOICES, default='training')
    is_active = models.BooleanField(default=False, help_text="Currently deployed model")
    
    # Training metadata
    training_started_at = models.DateTimeField(null=True, blank=True)
    training_completed_at = models.DateTimeField(null=True, blank=True)
    training_duration = models.FloatField(null=True, blank=True, help_text="Training time in hours")
    
    # Model files
    model_path = models.CharField(max_length=500, blank=True, help_text="Path to saved model")
    config_path = models.CharField(max_length=500, blank=True, help_text="Path to model config")
    
    # Performance metrics
    training_loss = models.FloatField(null=True, blank=True)
    validation_loss = models.FloatField(null=True, blank=True)
    perplexity = models.FloatField(null=True, blank=True)
    
    # Hardware used
    hardware_config = models.JSONField(default=dict, blank=True, help_text="Hardware configuration used")
    
    # Timestamps
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)
    
    class Meta:
        ordering = ['-created_at']
        
    def __str__(self):
        return f"Model {self.version_name} ({self.status})"
    
    def save(self, *args, **kwargs):
        # Ensure only one active model at a time
        if self.is_active:
            ModelVersion.objects.filter(is_active=True).update(is_active=False)
        super().save(*args, **kwargs)


class TrainingJob(models.Model):
    """Track individual training jobs"""
    
    STATUS_CHOICES = [
        ('queued', 'Queued'),
        ('running', 'Running'),
        ('completed', 'Completed'),
        ('failed', 'Failed'),
        ('cancelled', 'Cancelled'),
    ]
    
    # Job information
    job_name = models.CharField(max_length=200)
    model_version = models.ForeignKey(ModelVersion, on_delete=models.CASCADE, related_name='training_jobs')
    started_by = models.ForeignKey(User, on_delete=models.SET_NULL, null=True, blank=True)
    
    # Training configuration
    training_config = models.JSONField(default=dict, help_text="Training hyperparameters and settings")
    dataset_size = models.PositiveIntegerField(help_text="Number of training examples")
    
    # Topics being trained on
    topics = models.ManyToManyField('query_system.TopicCluster', blank=True)
    
    # Status and progress
    status = models.CharField(max_length=20, choices=STATUS_CHOICES, default='queued')
    progress_percentage = models.FloatField(default=0.0)
    current_epoch = models.PositiveIntegerField(default=0)
    total_epochs = models.PositiveIntegerField(default=1)
    
    # Logs and errors
    training_logs = models.TextField(blank=True)
    error_message = models.TextField(blank=True)
    
    # Timestamps
    created_at = models.DateTimeField(auto_now_add=True)
    started_at = models.DateTimeField(null=True, blank=True)
    completed_at = models.DateTimeField(null=True, blank=True)
    
    class Meta:
        ordering = ['-created_at']
        
    def __str__(self):
        return f"Training Job: {self.job_name} ({self.status})"
    
    @property
    def duration(self):
        if self.started_at and self.completed_at:
            return (self.completed_at - self.started_at).total_seconds() / 3600  # hours
        return None


class TrainingMetric(models.Model):
    """Store training metrics over time"""
    
    training_job = models.ForeignKey(TrainingJob, on_delete=models.CASCADE, related_name='metrics')
    
    # Metric information
    epoch = models.PositiveIntegerField()
    step = models.PositiveIntegerField()
    
    # Loss metrics
    training_loss = models.FloatField(null=True, blank=True)
    validation_loss = models.FloatField(null=True, blank=True)
    
    # Performance metrics
    learning_rate = models.FloatField(null=True, blank=True)
    gradient_norm = models.FloatField(null=True, blank=True)
    
    # Time
    timestamp = models.DateTimeField(auto_now_add=True)
    
    class Meta:
        ordering = ['training_job', 'epoch', 'step']
        unique_together = ['training_job', 'epoch', 'step']
        
    def __str__(self):
        return f"Metrics for {self.training_job.job_name} - Epoch {self.epoch}, Step {self.step}"


class ModelEvaluation(models.Model):
    """Store evaluation results for model versions"""
    
    model_version = models.ForeignKey(ModelVersion, on_delete=models.CASCADE, related_name='evaluations')
    
    # Evaluation configuration
    evaluation_dataset = models.CharField(max_length=200, help_text="Dataset used for evaluation")
    evaluation_config = models.JSONField(default=dict, help_text="Evaluation parameters")
    
    # Performance metrics
    accuracy = models.FloatField(null=True, blank=True)
    f1_score = models.FloatField(null=True, blank=True)
    rouge_1 = models.FloatField(null=True, blank=True)
    rouge_2 = models.FloatField(null=True, blank=True)
    rouge_l = models.FloatField(null=True, blank=True)
    bleu_score = models.FloatField(null=True, blank=True)
    
    # Query-specific metrics
    failed_query_improvement = models.FloatField(null=True, blank=True, help_text="Improvement on previously failed queries")
    confidence_improvement = models.FloatField(null=True, blank=True, help_text="Average confidence improvement")
    
    # Evaluation details
    total_queries_tested = models.PositiveIntegerField(default=0)
    queries_improved = models.PositiveIntegerField(default=0)
    queries_degraded = models.PositiveIntegerField(default=0)
    
    # Metadata
    evaluated_at = models.DateTimeField(auto_now_add=True)
    evaluation_duration = models.FloatField(null=True, blank=True, help_text="Evaluation time in minutes")
    
    class Meta:
        ordering = ['-evaluated_at']
        
    def __str__(self):
        return f"Evaluation for {self.model_version.version_name}"
    
    @property
    def improvement_rate(self):
        if self.total_queries_tested > 0:
            return self.queries_improved / self.total_queries_tested
        return 0.0


class FineTuningDataset(models.Model):
    """Store information about datasets used for fine-tuning"""
    
    # Dataset information
    name = models.CharField(max_length=200)
    description = models.TextField(blank=True)
    
    # Source information
    source_topics = models.ManyToManyField('query_system.TopicCluster')
    qa_pairs = models.ManyToManyField('knowledge_base.SyntheticQAPair')
    
    # Dataset statistics
    total_samples = models.PositiveIntegerField(default=0)
    train_samples = models.PositiveIntegerField(default=0)
    validation_samples = models.PositiveIntegerField(default=0)
    test_samples = models.PositiveIntegerField(default=0)
    
    # File paths
    train_file_path = models.CharField(max_length=500, blank=True)
    validation_file_path = models.CharField(max_length=500, blank=True)
    test_file_path = models.CharField(max_length=500, blank=True)
    
    # Metadata
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)
    
    class Meta:
        ordering = ['-created_at']
        
    def __str__(self):
        return f"Dataset: {self.name} ({self.total_samples} samples)"