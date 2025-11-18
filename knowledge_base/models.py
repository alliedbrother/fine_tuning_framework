from django.db import models
from django.core.validators import FileExtensionValidator
import os


class Document(models.Model):
    """Model to store uploaded PDF documents"""
    
    STATUS_CHOICES = [
        ('uploaded', 'Uploaded'),
        ('processing', 'Processing'),
        ('processed', 'Processed'),
        ('failed', 'Failed'),
    ]
    
    # File information
    title = models.CharField(max_length=255)
    file = models.FileField(
        upload_to='documents/',
        validators=[FileExtensionValidator(allowed_extensions=['pdf'])]
    )
    file_size = models.PositiveIntegerField(help_text="File size in bytes")
    
    # Processing status
    status = models.CharField(max_length=20, choices=STATUS_CHOICES, default='uploaded')
    processing_error = models.TextField(blank=True)
    
    # Metadata
    uploaded_at = models.DateTimeField(auto_now_add=True)
    processed_at = models.DateTimeField(null=True, blank=True)
    
    # Content statistics
    total_pages = models.PositiveIntegerField(null=True, blank=True)
    total_chunks = models.PositiveIntegerField(null=True, blank=True)
    
    class Meta:
        ordering = ['-uploaded_at']
        
    def __str__(self):
        return self.title
    
    @property
    def filename(self):
        return os.path.basename(self.file.name)


class DocumentChunk(models.Model):
    """Model to store text chunks extracted from documents"""
    
    document = models.ForeignKey(Document, on_delete=models.CASCADE, related_name='chunks')
    
    # Content
    text_content = models.TextField(help_text="Extracted text content")
    chunk_index = models.PositiveIntegerField(help_text="Order of chunk in document")
    
    # Location information
    page_number = models.PositiveIntegerField(null=True, blank=True)
    start_char = models.PositiveIntegerField(null=True, blank=True)
    end_char = models.PositiveIntegerField(null=True, blank=True)
    
    # Processing metadata
    chunk_size = models.PositiveIntegerField(help_text="Number of characters in chunk")
    created_at = models.DateTimeField(auto_now_add=True)
    
    class Meta:
        ordering = ['document', 'chunk_index']
        unique_together = ['document', 'chunk_index']
        
    def __str__(self):
        return f"{self.document.title} - Chunk {self.chunk_index}"


class ChunkEmbedding(models.Model):
    """Store embeddings for document chunks"""
    
    chunk = models.OneToOneField(DocumentChunk, on_delete=models.CASCADE, related_name='embedding')
    embedding_vector = models.JSONField(help_text="Vector embedding of the chunk")
    embedding_model = models.CharField(max_length=100, help_text="Model used for embedding")
    created_at = models.DateTimeField(auto_now_add=True)
    
    def __str__(self):
        return f"Embedding for {self.chunk}"


class SyntheticQAPair(models.Model):
    """Store synthetic Q&A pairs generated from document chunks"""
    
    STATUS_CHOICES = [
        ('generated', 'Generated'),
        ('pending_review', 'Pending Review'),
        ('approved', 'Approved'),
        ('rejected', 'Rejected'),
        ('needs_revision', 'Needs Revision'),
    ]
    
    # Source information
    source_chunk = models.ForeignKey(DocumentChunk, on_delete=models.CASCADE, related_name='qa_pairs')
    topic_cluster = models.ForeignKey('query_system.TopicCluster', on_delete=models.SET_NULL, null=True, blank=True)
    
    # Q&A content
    question = models.TextField(help_text="Generated question")
    answer = models.TextField(help_text="Generated answer")
    context = models.TextField(blank=True, help_text="Additional context if needed")
    
    # Generation metadata
    generation_model = models.CharField(max_length=100, help_text="Model used for generation")
    generation_prompt = models.TextField(blank=True, help_text="Prompt used for generation")
    generation_confidence = models.FloatField(null=True, blank=True)
    
    # Review status
    status = models.CharField(max_length=20, choices=STATUS_CHOICES, default='generated')
    reviewer_notes = models.TextField(blank=True)
    reviewed_at = models.DateTimeField(null=True, blank=True)
    
    # Quality scores
    relevance_score = models.FloatField(null=True, blank=True, help_text="Relevance to source content")
    clarity_score = models.FloatField(null=True, blank=True, help_text="Clarity of question and answer")
    difficulty_score = models.FloatField(null=True, blank=True, help_text="Difficulty level (1-5)")
    
    # Timestamps
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)
    
    class Meta:
        ordering = ['-created_at']
        
    def __str__(self):
        return f"QA Pair {self.id}: {self.question[:50]}..."
    
    @property
    def is_approved(self):
        return self.status == 'approved'


class TopicDocumentRelevance(models.Model):
    """Track relevance of documents to specific topics"""

    topic = models.ForeignKey('query_system.TopicCluster', on_delete=models.CASCADE, related_name='document_relevances')
    document = models.ForeignKey(Document, on_delete=models.CASCADE)
    relevance_score = models.FloatField(help_text="Relevance score (0-1)")
    reasoning = models.TextField(blank=True, help_text="Explanation of why this document is relevant")

    # Metadata
    calculated_at = models.DateTimeField(auto_now_add=True)
    calculation_method = models.CharField(max_length=100, help_text="Method used to calculate relevance", default='gemini_semantic')

    class Meta:
        unique_together = ['topic', 'document']
        ordering = ['-relevance_score']

    def __str__(self):
        return f"{self.topic.name} -> {self.document.title} ({self.relevance_score:.2f})"


class TopicModelingRun(models.Model):
    """Track each topic modeling run for incremental analysis"""

    RUN_TYPE_CHOICES = [
        ('full_bertopic', 'Full BERTopic Analysis'),
        ('gemini_semantic', 'Gemini Semantic Clustering'),
        ('incremental', 'Incremental Assignment'),
        ('evolution', 'Topic Evolution (Merge/Split/Retire)'),
    ]

    # Run metadata
    run_type = models.CharField(max_length=30, choices=RUN_TYPE_CHOICES, help_text="Type of topic modeling run")
    started_at = models.DateTimeField(auto_now_add=True)
    completed_at = models.DateTimeField(null=True, blank=True)
    duration_seconds = models.FloatField(null=True, blank=True, help_text="Time taken for the run")

    # Processing statistics
    questions_processed = models.IntegerField(default=0, help_text="Number of questions processed")
    questions_assigned = models.IntegerField(default=0, help_text="Questions assigned to existing topics")
    questions_unassigned = models.IntegerField(default=0, help_text="Questions that couldn't be assigned")
    new_topics_created = models.IntegerField(default=0, help_text="New topics discovered")
    topics_merged = models.IntegerField(default=0, help_text="Topics that were merged")
    topics_split = models.IntegerField(default=0, help_text="Topics that were split")
    topics_retired = models.IntegerField(default=0, help_text="Topics marked as inactive")

    # Results
    total_active_topics = models.IntegerField(default=0, help_text="Total active topics after run")
    status = models.CharField(
        max_length=20,
        choices=[('running', 'Running'), ('completed', 'Completed'), ('failed', 'Failed')],
        default='running'
    )
    error_message = models.TextField(blank=True, help_text="Error details if run failed")

    # Configuration
    similarity_threshold = models.FloatField(default=0.75, help_text="Threshold used for topic assignment")
    min_topic_size = models.IntegerField(default=3, help_text="Minimum questions for a topic")

    class Meta:
        ordering = ['-started_at']

    def __str__(self):
        return f"{self.run_type} run at {self.started_at.strftime('%Y-%m-%d %H:%M')}"

    def mark_completed(self):
        """Mark the run as completed and calculate duration"""
        from django.utils import timezone
        self.completed_at = timezone.now()
        if self.started_at:
            self.duration_seconds = (self.completed_at - self.started_at).total_seconds()
        self.status = 'completed'
        self.save()

    def mark_failed(self, error_msg):
        """Mark the run as failed with error message"""
        from django.utils import timezone
        self.completed_at = timezone.now()
        if self.started_at:
            self.duration_seconds = (self.completed_at - self.started_at).total_seconds()
        self.status = 'failed'
        self.error_message = error_msg
        self.save()