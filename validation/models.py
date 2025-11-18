from django.db import models
from django.contrib.auth.models import User


class ValidationSession(models.Model):
    """Track validation sessions for Q&A pairs"""
    
    STATUS_CHOICES = [
        ('active', 'Active'),
        ('completed', 'Completed'),
        ('paused', 'Paused'),
    ]
    
    # Session information
    session_name = models.CharField(max_length=200)
    validator = models.ForeignKey(User, on_delete=models.CASCADE, related_name='validation_sessions')
    topic_cluster = models.ForeignKey('query_system.TopicCluster', on_delete=models.CASCADE)
    
    # Session statistics
    total_pairs = models.PositiveIntegerField(default=0)
    validated_pairs = models.PositiveIntegerField(default=0)
    approved_pairs = models.PositiveIntegerField(default=0)
    rejected_pairs = models.PositiveIntegerField(default=0)
    
    # Status
    status = models.CharField(max_length=20, choices=STATUS_CHOICES, default='active')
    
    # Timestamps
    created_at = models.DateTimeField(auto_now_add=True)
    started_at = models.DateTimeField(null=True, blank=True)
    completed_at = models.DateTimeField(null=True, blank=True)
    
    class Meta:
        ordering = ['-created_at']
        
    def __str__(self):
        return f"Validation Session: {self.session_name}"
    
    @property
    def progress_percentage(self):
        if self.total_pairs > 0:
            return (self.validated_pairs / self.total_pairs) * 100
        return 0.0
    
    @property
    def approval_rate(self):
        if self.validated_pairs > 0:
            return (self.approved_pairs / self.validated_pairs) * 100
        return 0.0


class QAPairValidation(models.Model):
    """Store validation results for individual Q&A pairs"""
    
    DECISION_CHOICES = [
        ('pending', 'Pending Review'),
        ('approved', 'Approved'),
        ('rejected', 'Rejected'),
        ('needs_revision', 'Needs Revision'),
    ]
    
    QUALITY_CHOICES = [
        (1, 'Very Poor'),
        (2, 'Poor'),
        (3, 'Fair'),
        (4, 'Good'),
        (5, 'Excellent'),
    ]
    
    # Core relationships
    qa_pair = models.OneToOneField(
        'knowledge_base.SyntheticQAPair', 
        on_delete=models.CASCADE, 
        related_name='validation'
    )
    validation_session = models.ForeignKey(
        ValidationSession, 
        on_delete=models.CASCADE, 
        related_name='validations'
    )
    validator = models.ForeignKey(User, on_delete=models.CASCADE)
    
    # Validation decision
    decision = models.CharField(max_length=20, choices=DECISION_CHOICES, default='pending')
    
    # Quality ratings
    relevance_rating = models.PositiveIntegerField(
        choices=QUALITY_CHOICES, 
        null=True, 
        blank=True,
        help_text="How relevant is the Q&A to the source content?"
    )
    clarity_rating = models.PositiveIntegerField(
        choices=QUALITY_CHOICES, 
        null=True, 
        blank=True,
        help_text="How clear and understandable is the Q&A?"
    )
    accuracy_rating = models.PositiveIntegerField(
        choices=QUALITY_CHOICES, 
        null=True, 
        blank=True,
        help_text="How accurate is the answer?"
    )
    difficulty_rating = models.PositiveIntegerField(
        choices=QUALITY_CHOICES, 
        null=True, 
        blank=True,
        help_text="What's the difficulty level of the question?"
    )
    
    # Feedback
    feedback_comment = models.TextField(blank=True, help_text="Detailed feedback from validator")
    suggested_question = models.TextField(blank=True, help_text="Suggested improved question")
    suggested_answer = models.TextField(blank=True, help_text="Suggested improved answer")
    
    # Issues identified
    has_factual_errors = models.BooleanField(default=False)
    has_grammatical_errors = models.BooleanField(default=False)
    is_too_complex = models.BooleanField(default=False)
    is_too_simple = models.BooleanField(default=False)
    is_off_topic = models.BooleanField(default=False)
    is_ambiguous = models.BooleanField(default=False)
    
    # Validation metadata
    validation_time_seconds = models.PositiveIntegerField(null=True, blank=True)
    validated_at = models.DateTimeField(auto_now_add=True)
    
    class Meta:
        ordering = ['-validated_at']
        
    def __str__(self):
        return f"Validation for QA {self.qa_pair.id} - {self.decision}"
    
    @property
    def overall_quality_score(self):
        """Calculate overall quality score based on ratings"""
        ratings = [
            self.relevance_rating,
            self.clarity_rating,
            self.accuracy_rating,
            self.difficulty_rating
        ]
        valid_ratings = [r for r in ratings if r is not None]
        if valid_ratings:
            return sum(valid_ratings) / len(valid_ratings)
        return None
    
    @property
    def has_issues(self):
        """Check if any issues were identified"""
        return any([
            self.has_factual_errors,
            self.has_grammatical_errors,
            self.is_too_complex,
            self.is_too_simple,
            self.is_off_topic,
            self.is_ambiguous
        ])


class ValidationGuideline(models.Model):
    """Store guidelines for validators"""
    
    CATEGORY_CHOICES = [
        ('relevance', 'Relevance'),
        ('clarity', 'Clarity'),
        ('accuracy', 'Accuracy'),
        ('difficulty', 'Difficulty'),
        ('general', 'General'),
    ]
    
    category = models.CharField(max_length=20, choices=CATEGORY_CHOICES)
    title = models.CharField(max_length=200)
    description = models.TextField()
    examples = models.JSONField(default=list, blank=True, help_text="Examples demonstrating the guideline")
    
    # Metadata
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)
    is_active = models.BooleanField(default=True)
    
    class Meta:
        ordering = ['category', 'title']
        
    def __str__(self):
        return f"{self.get_category_display()}: {self.title}"


class ValidatorPerformance(models.Model):
    """Track validator performance and consistency"""
    
    validator = models.OneToOneField(User, on_delete=models.CASCADE, related_name='performance')
    
    # Statistics
    total_validations = models.PositiveIntegerField(default=0)
    total_time_spent = models.PositiveIntegerField(default=0, help_text="Total time in seconds")
    average_time_per_validation = models.FloatField(default=0.0, help_text="Average time in seconds")
    
    # Quality metrics
    consistency_score = models.FloatField(default=0.0, help_text="Consistency with other validators")
    agreement_rate = models.FloatField(default=0.0, help_text="Agreement rate with consensus")
    
    # Decision distribution
    approval_rate = models.FloatField(default=0.0)
    rejection_rate = models.FloatField(default=0.0)
    revision_rate = models.FloatField(default=0.0)
    
    # Timestamps
    last_updated = models.DateTimeField(auto_now=True)
    
    def __str__(self):
        return f"Performance for {self.validator.username}"
    
    def update_statistics(self):
        """Update statistics based on validations"""
        validations = QAPairValidation.objects.filter(validator=self.validator)
        
        self.total_validations = validations.count()
        
        if self.total_validations > 0:
            # Calculate approval/rejection rates
            approved = validations.filter(decision='approved').count()
            rejected = validations.filter(decision='rejected').count()
            needs_revision = validations.filter(decision='needs_revision').count()
            
            self.approval_rate = (approved / self.total_validations) * 100
            self.rejection_rate = (rejected / self.total_validations) * 100
            self.revision_rate = (needs_revision / self.total_validations) * 100
            
            # Calculate average time
            time_data = validations.filter(
                validation_time_seconds__isnull=False
            ).aggregate(
                total_time=models.Sum('validation_time_seconds'),
                count=models.Count('validation_time_seconds')
            )
            
            if time_data['count'] > 0:
                self.total_time_spent = time_data['total_time']
                self.average_time_per_validation = time_data['total_time'] / time_data['count']
        
        self.save()