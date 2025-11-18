from django.db import models
from django.contrib.auth.models import User
import json


class Query(models.Model):
    """Model to store user queries and system responses"""
    
    STATUS_CHOICES = [
        ('pending', 'Pending'),
        ('processing', 'Processing'),
        ('completed', 'Completed'),
        ('failed', 'Failed'),
    ]
    
    CONFIDENCE_CHOICES = [
        ('high', 'High'),
        ('medium', 'Medium'),
        ('low', 'Low'),
    ]
    
    # Query information
    question = models.TextField(help_text="The user's question")
    user = models.ForeignKey(User, on_delete=models.SET_NULL, null=True, blank=True)
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)
    
    # Response information
    response = models.TextField(blank=True, help_text="Generated response from the model")
    status = models.CharField(max_length=20, choices=STATUS_CHOICES, default='pending')
    confidence_level = models.CharField(max_length=10, choices=CONFIDENCE_CHOICES, blank=True)
    confidence_score = models.FloatField(null=True, blank=True, help_text="Numerical confidence score (0-1)")
    
    # Model information
    model_version = models.CharField(max_length=100, blank=True, help_text="Version of model used")
    processing_time = models.FloatField(null=True, blank=True, help_text="Time taken to process in seconds")
    
    # Enhanced evaluation information (Gemini-based)
    confidence_source = models.CharField(max_length=20, default='internal', help_text="Source of confidence score (internal/gemini)")
    evaluation_data = models.JSONField(default=dict, blank=True, help_text="Detailed evaluation results from Gemini")
    internal_confidence = models.FloatField(null=True, blank=True, help_text="Original internal model confidence")
    
    # Detailed Gemini evaluation scores
    relevance_score = models.FloatField(null=True, blank=True, help_text="Gemini relevance score (0-1)")
    accuracy_score = models.FloatField(null=True, blank=True, help_text="Gemini accuracy score (0-1)")
    completeness_score = models.FloatField(null=True, blank=True, help_text="Gemini completeness score (0-1)")
    coherence_score = models.FloatField(null=True, blank=True, help_text="Gemini coherence score (0-1)")
    gap_type = models.CharField(max_length=50, blank=True, help_text="Type of knowledge gap identified")
    missing_topic = models.CharField(max_length=200, blank=True, help_text="Specific topic/domain where knowledge is lacking")
    gemini_explanation = models.TextField(blank=True, help_text="Gemini's explanation of the evaluation")
    improvement_suggestions = models.TextField(blank=True, help_text="Gemini's suggestions for improvement")
    
    # Retrieved context (for RAG)
    retrieved_documents = models.JSONField(default=list, blank=True, help_text="Documents retrieved for context")
    
    # Feedback
    user_feedback = models.CharField(
        max_length=20,
        choices=[('thumbs_up', 'Thumbs Up'), ('thumbs_down', 'Thumbs Down')],
        blank=True
    )
    feedback_comment = models.TextField(blank=True)

    # Topic modeling tracking
    topic_assigned_at = models.DateTimeField(null=True, blank=True, help_text="When topic was assigned")
    topic_assignment_method = models.CharField(
        max_length=30,
        choices=[
            ('embedding_similarity', 'Embedding Similarity'),
            ('bertopic_full', 'BERTopic Full Analysis'),
            ('manual', 'Manual Assignment')
        ],
        blank=True,
        help_text="Method used to assign topic"
    )
    is_topic_processed = models.BooleanField(default=False, help_text="Whether question has been processed for topic modeling")

    class Meta:
        ordering = ['-created_at']
        
    def __str__(self):
        return f"Query {self.id}: {self.question[:50]}..."
    
    @property
    def is_failed_query(self):
        """Check if this query represents a knowledge gap"""
        return (
            self.confidence_level == 'low' or 
            self.confidence_score < 0.5 or 
            self.user_feedback == 'thumbs_down' or
            self.status == 'failed'
        )


class QueryEmbedding(models.Model):
    """Store embeddings for queries to enable semantic search and clustering"""
    
    query = models.OneToOneField(Query, on_delete=models.CASCADE, related_name='embedding')
    embedding_vector = models.JSONField(help_text="Vector embedding of the query")
    embedding_model = models.CharField(max_length=100, help_text="Model used for embedding")
    created_at = models.DateTimeField(auto_now_add=True)
    
    def __str__(self):
        return f"Embedding for Query {self.query.id}"


class TopicCluster(models.Model):
    """Store topic clusters identified from failed queries"""

    name = models.CharField(max_length=200, help_text="Human-readable topic name")
    description = models.TextField(blank=True, help_text="Description of the topic")
    keywords = models.JSONField(default=list, help_text="Key terms associated with this topic")

    # Clustering information
    cluster_id = models.IntegerField(help_text="Numeric cluster ID from topic modeling")
    confidence_score = models.FloatField(help_text="Confidence in topic coherence")

    # Metadata
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)
    is_selected_for_training = models.BooleanField(default=False)
    priority_score = models.FloatField(default=0.0, help_text="Priority for fine-tuning")

    # Incremental topic modeling fields
    last_question_at = models.DateTimeField(null=True, blank=True, help_text="Timestamp of last assigned question")
    embedding_centroid = models.JSONField(null=True, blank=True, help_text="Average embedding of all questions in this topic")
    is_active = models.BooleanField(default=True, help_text="Whether this topic is currently active")
    parent_topic = models.ForeignKey('self', on_delete=models.SET_NULL, null=True, blank=True,
                                     related_name='child_topics', help_text="Parent topic if this was split from another")
    query_count = models.IntegerField(default=0, help_text="Number of questions assigned to this topic")

    # Gemini-based semantic topic fields
    domain = models.CharField(max_length=200, blank=True, help_text="Knowledge domain (e.g., 'Medical', 'Sports')")
    subdomain = models.CharField(max_length=200, blank=True, help_text="Subdomain (e.g., 'Diabetes Management', 'Basketball Rules')")
    priority = models.CharField(
        max_length=20,
        choices=[
            ('critical', 'Critical'),
            ('high', 'High'),
            ('medium', 'Medium'),
            ('low', 'Low')
        ],
        default='medium',
        help_text="Priority level for fine-tuning"
    )
    suggested_documents = models.JSONField(default=list, blank=True, help_text="Types of documents needed for this topic")
    missing_knowledge = models.TextField(blank=True, help_text="Description of knowledge gaps")

    class Meta:
        ordering = ['-priority_score', '-confidence_score']

    def __str__(self):
        return f"Topic: {self.name}"


class QueryTopicAssignment(models.Model):
    """Many-to-many relationship between queries and topics"""
    
    query = models.ForeignKey(Query, on_delete=models.CASCADE)
    topic = models.ForeignKey(TopicCluster, on_delete=models.CASCADE)
    assignment_confidence = models.FloatField(help_text="Confidence in topic assignment")
    created_at = models.DateTimeField(auto_now_add=True)
    
    class Meta:
        unique_together = ['query', 'topic']
        ordering = ['-assignment_confidence']
        
    def __str__(self):
        return f"Query {self.query.id} -> Topic {self.topic.name}"