from django.urls import path
from . import views

app_name = 'query_system'

urlpatterns = [
    # Web interface
    path('', views.index, name='index'),
    path('dashboard/', views.enhanced_dashboard, name='dashboard'),
    path('old-dashboard/', views.queries_dashboard, name='old_dashboard'),
    path('enhanced-dashboard/', views.enhanced_dashboard, name='enhanced_dashboard'),
    path('topics/', views.topic_modeling, name='topic_modeling'),
    path('knowledge-gaps/', views.knowledge_gaps_page, name='knowledge_gaps_page'),
    
    # API endpoints
    path('api/submit/', views.submit_query, name='submit_query'),
    path('api/query/<int:query_id>/', views.query_detail, name='query_detail'),
    path('api/query/<int:query_id>/feedback/', views.submit_feedback, name='submit_feedback'),
    path('api/queries/', views.queries_api, name='queries_api'),
    path('api/failed-queries/', views.failed_queries, name='failed_queries'),
    path('api/available-models/', views.available_models, name='available_models'),
    path('api/knowledge-gaps-topics/', views.knowledge_gaps_topics, name='knowledge_gaps_topics'),
    path('api/model-status/', views.model_status, name='model_status'),
    path('api/statistics/', views.statistics, name='statistics'),

    # Topic modeling on questions
    path('api/analyze-question-topics/', views.analyze_question_topics, name='analyze_question_topics'),
    path('api/question-topics/', views.get_question_topics, name='get_question_topics'),
    path('api/topics/<int:topic_id>/', views.get_topic_detail, name='get_topic_detail'),
    path('api/topics/<int:topic_id>/select-for-training/', views.select_topic_for_training, name='select_topic_for_training'),
]
