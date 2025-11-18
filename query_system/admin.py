from django.contrib import admin
from .models import Query, QueryEmbedding, TopicCluster, QueryTopicAssignment


@admin.register(Query)
class QueryAdmin(admin.ModelAdmin):
    list_display = [
        'id', 'question_preview', 'status', 'confidence_level', 
        'confidence_score', 'user_feedback', 'created_at'
    ]
    list_filter = [
        'status', 'confidence_level', 'user_feedback', 'created_at'
    ]
    search_fields = ['question', 'response']
    readonly_fields = [
        'created_at', 'updated_at', 'processing_time', 'model_version'
    ]
    ordering = ['-created_at']
    
    def question_preview(self, obj):
        return obj.question[:50] + "..." if len(obj.question) > 50 else obj.question
    question_preview.short_description = "Question"
    
    fieldsets = (
        ('Query Information', {
            'fields': ('question', 'user', 'status')
        }),
        ('Response', {
            'fields': ('response', 'confidence_level', 'confidence_score')
        }),
        ('Model Information', {
            'fields': ('model_version', 'processing_time')
        }),
        ('Feedback', {
            'fields': ('user_feedback', 'feedback_comment')
        }),
        ('Metadata', {
            'fields': ('retrieved_documents', 'created_at', 'updated_at'),
            'classes': ('collapse',)
        }),
    )


@admin.register(TopicCluster)
class TopicClusterAdmin(admin.ModelAdmin):
    list_display = [
        'name', 'cluster_id', 'confidence_score', 'priority_score', 
        'is_selected_for_training', 'created_at'
    ]
    list_filter = [
        'is_selected_for_training', 'created_at'
    ]
    search_fields = ['name', 'description']
    ordering = ['-priority_score', '-confidence_score']
    
    fieldsets = (
        ('Topic Information', {
            'fields': ('name', 'description', 'keywords')
        }),
        ('Clustering Data', {
            'fields': ('cluster_id', 'confidence_score')
        }),
        ('Training Selection', {
            'fields': ('is_selected_for_training', 'priority_score')
        }),
        ('Metadata', {
            'fields': ('created_at', 'updated_at'),
            'classes': ('collapse',)
        }),
    )


@admin.register(QueryEmbedding)
class QueryEmbeddingAdmin(admin.ModelAdmin):
    list_display = ['query', 'embedding_model', 'created_at']
    list_filter = ['embedding_model', 'created_at']
    readonly_fields = ['created_at']
    
    def has_change_permission(self, request, obj=None):
        # Make embeddings read-only
        return False


@admin.register(QueryTopicAssignment)
class QueryTopicAssignmentAdmin(admin.ModelAdmin):
    list_display = ['query_preview', 'topic', 'assignment_confidence', 'created_at']
    list_filter = ['topic', 'created_at']
    ordering = ['-assignment_confidence']
    
    def query_preview(self, obj):
        return f"Query #{obj.query.id}: {obj.query.question[:30]}..."
    query_preview.short_description = "Query"