from django.urls import path
from . import views

app_name = 'knowledge_base'

urlpatterns = [
    # Placeholder URLs - will be implemented later
    path('', views.index, name='index'),
    path('api/topics/from-sentences/', views.api_topics_from_sentences, name='topics_from_sentences'),
    path('api/topics/from-document/', views.api_topics_from_document, name='topics_from_document'),
]
