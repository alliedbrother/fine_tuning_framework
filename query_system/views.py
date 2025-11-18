from django.shortcuts import render, get_object_or_404
from django.http import JsonResponse
from django.views.decorators.csrf import csrf_exempt
from django.views.decorators.http import require_http_methods
from django.db import models
from django.conf import settings
from rest_framework import status
from rest_framework.decorators import api_view
from rest_framework.response import Response
from rest_framework import serializers
import json
import logging
import time
import torch

from .models import Query, TopicCluster
from .services import get_query_service
from .test_services import get_mock_query_service
from .optimized_services import get_optimized_query_service
import os

logger = logging.getLogger(__name__)


class QuerySerializer(serializers.ModelSerializer):
    """Serializer for Query model"""
    class Meta:
        model = Query
        fields = [
            'id', 'question', 'response', 'status', 'confidence_level', 
            'confidence_score', 'model_version', 'processing_time',
            'user_feedback', 'created_at', 'updated_at'
        ]
        read_only_fields = [
            'id', 'response', 'status', 'confidence_level', 
            'confidence_score', 'model_version', 'processing_time',
            'created_at', 'updated_at'
        ]


def index(request):
    """Main query interface"""
    recent_queries = Query.objects.order_by('-created_at')[:10]
    context = {
        'recent_queries': recent_queries,
        'total_queries': Query.objects.count(),
        'failed_queries': Query.objects.filter(
            models.Q(confidence_level='low') |
            models.Q(user_feedback='thumbs_down')
        ).count()
    }
    return render(request, 'query_system/index.html', context)


@api_view(['POST'])
def submit_query(request):
    """Submit a new query for processing with optional model selection"""
    try:
        question = request.data.get('question', '').strip()
        selected_model = request.data.get('model', getattr(settings, 'DEFAULT_LLM_MODEL', 'BIO_GPT'))
        
        if not question:
            return Response(
                {'error': 'Question is required'}, 
                status=status.HTTP_400_BAD_REQUEST
            )
        
        # Validate model selection
        if selected_model not in settings.ML_MODELS:
            return Response(
                {'error': f'Invalid model: {selected_model}. Available models: {list(settings.ML_MODELS.keys())}'}, 
                status=status.HTTP_400_BAD_REQUEST
            )
        
        # Use mock service for testing or multi-model service for production
        use_mock = os.environ.get('USE_MOCK_SERVICES', str(getattr(settings, 'USE_MOCK_SERVICES', False))).lower() == 'true'
        
        if use_mock:
            query_service = get_mock_query_service()
            logger.info("Using mock query service for testing")
            query = query_service.process_query(
                question=question,
                user=request.user if request.user.is_authenticated else None
            )
        else:
            # Use multi-model manager with Gemini evaluation
            from query_system.multi_model_manager import MultiModelManager
            model_manager = MultiModelManager()
            
            # Generate response with Gemini evaluation
            result = model_manager.generate_response_with_evaluation(
                question=question, 
                model_key=selected_model
            )
            
            # Extract detailed Gemini scores
            evaluation = result['evaluation']
            
            # Create query record with enhanced evaluation data
            query = Query.objects.create(
                question=question,
                response=result['response'],
                confidence_score=result['confidence_score'],
                confidence_level='high' if result['confidence_score'] >= 0.8 else 'medium' if result['confidence_score'] >= 0.5 else 'low',
                status='completed',
                model_version=f"{selected_model}_{result['model_name']}",
                processing_time=result['processing_time'],
                confidence_source=result['confidence_source'],
                evaluation_data=result['evaluation'],
                internal_confidence=result['internal_confidence'],
                # Detailed Gemini scores
                relevance_score=evaluation.get('relevance_score'),
                accuracy_score=evaluation.get('accuracy_score'),
                completeness_score=evaluation.get('completeness_score'),
                coherence_score=evaluation.get('coherence_score'),
                gap_type=evaluation.get('gap_type', ''),
                missing_topic=evaluation.get('missing_topic', ''),
                gemini_explanation=evaluation.get('explanation', ''),
                improvement_suggestions=evaluation.get('improvement_suggestions', ''),
                user=request.user if request.user.is_authenticated else None
            )
            
            logger.info(f"✅ Query processed with {selected_model}: confidence={result['confidence_score']:.3f} ({result['confidence_source']})")
        
        serializer = QuerySerializer(query)
        return Response(serializer.data, status=status.HTTP_201_CREATED)
        
    except Exception as e:
        logger.error(f"Error processing query: {str(e)}")
        return Response(
            {'error': 'Failed to process query'}, 
            status=status.HTTP_500_INTERNAL_SERVER_ERROR
        )


@api_view(['GET'])
def query_detail(request, query_id):
    """Get details of a specific query"""
    try:
        query = get_object_or_404(Query, id=query_id)
        serializer = QuerySerializer(query)
        return Response(serializer.data)
    except Exception as e:
        logger.error(f"Error fetching query {query_id}: {str(e)}")
        return Response(
            {'error': 'Query not found'}, 
            status=status.HTTP_404_NOT_FOUND
        )


@api_view(['POST'])
def submit_feedback(request, query_id):
    """Submit feedback for a query"""
    try:
        query = get_object_or_404(Query, id=query_id)
        
        feedback = request.data.get('feedback')
        comment = request.data.get('comment', '')
        
        if feedback not in ['thumbs_up', 'thumbs_down']:
            return Response(
                {'error': 'Invalid feedback. Must be thumbs_up or thumbs_down'}, 
                status=status.HTTP_400_BAD_REQUEST
            )
        
        query.user_feedback = feedback
        query.feedback_comment = comment
        query.save()
        
        serializer = QuerySerializer(query)
        return Response(serializer.data)
        
    except Exception as e:
        logger.error(f"Error submitting feedback for query {query_id}: {str(e)}")
        return Response(
            {'error': 'Failed to submit feedback'}, 
            status=status.HTTP_500_INTERNAL_SERVER_ERROR
        )


@api_view(['GET'])
def failed_queries(request):
    """Get queries that represent knowledge gaps"""
    try:
        query_service = get_query_service()
        failed_queries = query_service.get_failed_queries(limit=50)
        
        serializer = QuerySerializer(failed_queries, many=True)
        return Response(serializer.data)
        
    except Exception as e:
        logger.error(f"Error fetching failed queries: {str(e)}")
        return Response(
            {'error': 'Failed to fetch failed queries'}, 
            status=status.HTTP_500_INTERNAL_SERVER_ERROR
        )


@api_view(['GET'])
def available_models(request):
    """Get list of available models for selection"""
    try:
        from query_system.multi_model_manager import MultiModelManager
        model_manager = MultiModelManager()
        models = model_manager.get_available_models()
        
        # Add current default
        default_model = getattr(settings, 'DEFAULT_LLM_MODEL', 'BIO_GPT')
        
        return Response({
            'models': models,
            'default_model': default_model
        })
        
    except Exception as e:
        logger.error(f"Error getting available models: {str(e)}")
        return Response(
            {'error': 'Failed to get available models'}, 
            status=status.HTTP_500_INTERNAL_SERVER_ERROR
        )


@api_view(['GET'])
def model_status(request):
    """Get status of the ML models"""
    try:
        # Use mock service for testing or real service for production
        use_mock = os.environ.get('USE_MOCK_SERVICES', str(getattr(settings, 'USE_MOCK_SERVICES', False))).lower() == 'true'
        
        if use_mock:
            query_service = get_mock_query_service()
            llm_info = query_service.llm_service.get_model_info()
            
            status_info = {
                'llm_model': llm_info,
                'embedding_model': {
                    'model_name': 'Mock MiniLM (Testing Mode)',
                    'device': str(query_service.embedding_service.device),
                    'is_loaded': True
                },
                'system_info': {
                    'mps_available': torch.backends.mps.is_available() if hasattr(torch.backends, 'mps') else False,
                    'mps_built': torch.backends.mps.is_built() if hasattr(torch.backends, 'mps') else False,
                    'mode': 'TESTING - Using Mock Models'
                }
            }
        else:
            query_service = get_optimized_query_service()
            status_info = query_service.get_model_status()
        
        return Response(status_info)
        
    except Exception as e:
        logger.error(f"Error getting model status: {str(e)}")
        return Response(
            {'error': 'Failed to get model status'}, 
            status=status.HTTP_500_INTERNAL_SERVER_ERROR
        )


@api_view(['GET'])
def statistics(request):
    """Get query statistics"""
    try:
        from django.db import models
        
        total_queries = Query.objects.count()
        
        # Confidence level distribution
        confidence_stats = Query.objects.values('confidence_level').annotate(
            count=models.Count('id')
        ).order_by('confidence_level')
        
        # Recent activity (last 7 days)
        from django.utils import timezone
        from datetime import timedelta
        
        week_ago = timezone.now() - timedelta(days=7)
        recent_queries = Query.objects.filter(created_at__gte=week_ago).count()
        
        # Feedback stats
        feedback_stats = Query.objects.exclude(user_feedback='').values('user_feedback').annotate(
            count=models.Count('id')
        ).order_by('user_feedback')
        
        # Average processing time
        avg_processing_time = Query.objects.filter(
            processing_time__isnull=False
        ).aggregate(
            avg_time=models.Avg('processing_time')
        )['avg_time']
        
        stats = {
            'total_queries': total_queries,
            'recent_queries_7d': recent_queries,
            'confidence_distribution': list(confidence_stats),
            'feedback_distribution': list(feedback_stats),
            'average_processing_time': round(avg_processing_time, 3) if avg_processing_time else None,
            'topics_count': TopicCluster.objects.count()
        }
        
        return Response(stats)
        
    except Exception as e:
        logger.error(f"Error getting statistics: {str(e)}")
        return Response(
            {'error': 'Failed to get statistics'}, 
            status=status.HTTP_500_INTERNAL_SERVER_ERROR
        )


def topic_modeling(request):
    """Topic modeling interface"""
    return render(request, 'query_system/topic_modeling.html')


def knowledge_gaps_page(request):
    """Knowledge gaps visualization page"""
    return render(request, 'query_system/knowledge_gaps.html')


def queries_dashboard(request):
    """Comprehensive dashboard showing all queries, responses, and knowledge gaps"""
    from django.utils import timezone
    from datetime import timedelta
    from django.core.paginator import Paginator
    from django.db.models import Q, Count, Avg
    
    # Get filter parameters
    confidence_filter = request.GET.get('confidence', 'all')
    feedback_filter = request.GET.get('feedback', 'all')
    time_filter = request.GET.get('time', 'all')
    search_query = request.GET.get('search', '').strip()
    
    # Base queryset
    queries = Query.objects.all().order_by('-created_at')
    
    # Apply filters
    if confidence_filter != 'all':
        queries = queries.filter(confidence_level=confidence_filter)
    
    if feedback_filter != 'all':
        if feedback_filter == 'positive':
            queries = queries.filter(user_feedback='thumbs_up')
        elif feedback_filter == 'negative':
            queries = queries.filter(user_feedback='thumbs_down')
        elif feedback_filter == 'no_feedback':
            queries = queries.filter(user_feedback='')
    
    if time_filter != 'all':
        now = timezone.now()
        if time_filter == 'today':
            queries = queries.filter(created_at__gte=now - timedelta(days=1))
        elif time_filter == 'week':
            queries = queries.filter(created_at__gte=now - timedelta(days=7))
        elif time_filter == 'month':
            queries = queries.filter(created_at__gte=now - timedelta(days=30))
    
    if search_query:
        queries = queries.filter(
            Q(question__icontains=search_query) | 
            Q(response__icontains=search_query)
        )
    
    # Get knowledge gaps (failed queries)
    knowledge_gaps = queries.filter(
        Q(confidence_level='low') |
        Q(confidence_score__lt=0.5) |
        Q(user_feedback='thumbs_down') |
        Q(status='failed')
    )
    
    # Statistics
    total_queries = queries.count()
    knowledge_gaps_count = knowledge_gaps.count()
    avg_confidence = queries.filter(confidence_score__isnull=False).aggregate(
        avg_conf=Avg('confidence_score')
    )['avg_conf'] or 0
    
    # Calculate gap percentage
    gap_percentage = round((knowledge_gaps_count / total_queries * 100), 1) if total_queries > 0 else 0
    
    # Confidence distribution
    confidence_stats = queries.values('confidence_level').annotate(
        count=Count('id')
    ).order_by('confidence_level')
    
    # Feedback distribution
    feedback_stats = queries.exclude(user_feedback='').values('user_feedback').annotate(
        count=Count('id')
    ).order_by('user_feedback')
    
    # Paginate results
    paginator = Paginator(queries, 20)  # Show 20 queries per page
    page_number = request.GET.get('page')
    page_obj = paginator.get_page(page_number)
    
    # Paginate knowledge gaps
    gaps_paginator = Paginator(knowledge_gaps, 10)  # Show 10 gaps per page
    gaps_page_number = request.GET.get('gaps_page')
    gaps_page_obj = gaps_paginator.get_page(gaps_page_number)
    
    context = {
        'queries': page_obj,
        'knowledge_gaps': gaps_page_obj,
        'total_queries': total_queries,
        'knowledge_gaps_count': knowledge_gaps_count,
        'avg_confidence': round(avg_confidence, 3) if avg_confidence else 0,
        'gap_percentage': gap_percentage,
        'confidence_stats': list(confidence_stats),
        'feedback_stats': list(feedback_stats),
        'filters': {
            'confidence': confidence_filter,
            'feedback': feedback_filter,
            'time': time_filter,
            'search': search_query,
        }
    }
    
    return render(request, 'query_system/dashboard.html', context)


def enhanced_dashboard(request):
    """Enhanced dashboard with Gemini evaluation details"""
    import json
    from django.db.models import Avg, Count
    
    # Get recent queries with all evaluation data
    queries = Query.objects.order_by('-created_at')[:50]
    
    # Calculate enhanced statistics
    total_queries = Query.objects.count()
    knowledge_gaps = Query.objects.filter(
        models.Q(confidence_level='low') |
        models.Q(confidence_score__lt=0.5) |
        models.Q(user_feedback='thumbs_down') |
        models.Q(status='failed')
    ).count()
    
    gemini_evaluated = Query.objects.filter(confidence_source='gemini').count()
    avg_confidence = Query.objects.filter(
        confidence_score__isnull=False
    ).aggregate(avg_score=Avg('confidence_score'))['avg_score'] or 0
    
    # Prepare queries data for JavaScript (for modal analysis)
    queries_data = []
    for query in queries:
        queries_data.append({
            'id': query.id,
            'question': query.question,
            'response': query.response,
            'model_version': query.model_version,
            'confidence_score': float(query.confidence_score) if query.confidence_score is not None else None,
            'internal_confidence': float(query.internal_confidence) if query.internal_confidence is not None else None,
            'confidence_source': query.confidence_source,
            'relevance_score': float(query.relevance_score) if query.relevance_score is not None else None,
            'accuracy_score': float(query.accuracy_score) if query.accuracy_score is not None else None,
            'completeness_score': float(query.completeness_score) if query.completeness_score is not None else None,
            'coherence_score': float(query.coherence_score) if query.coherence_score is not None else None,
            'gap_type': query.gap_type or '',
            'missing_topic': query.missing_topic or '',
            'gemini_explanation': query.gemini_explanation or '',
            'improvement_suggestions': query.improvement_suggestions or '',
        })
    
    context = {
        'queries': queries,
        'total_queries': total_queries,
        'knowledge_gaps': knowledge_gaps,
        'gemini_evaluated': gemini_evaluated,
        'avg_confidence': avg_confidence,
        'queries_json': json.dumps(queries_data),
    }
    
    return render(request, 'query_system/dashboard_new.html', context)


@api_view(['GET'])
def queries_api(request):
    """API endpoint for queries with filtering"""
    from django.utils import timezone
    from datetime import timedelta
    from django.db.models import Q
    
    # Get filter parameters
    confidence_filter = request.GET.get('confidence', 'all')
    feedback_filter = request.GET.get('feedback', 'all')
    time_filter = request.GET.get('time', 'all')
    search_query = request.GET.get('search', '').strip()
    limit = int(request.GET.get('limit', 50))
    
    # Base queryset
    queries = Query.objects.all().order_by('-created_at')
    
    # Apply filters (same logic as dashboard)
    if confidence_filter != 'all':
        queries = queries.filter(confidence_level=confidence_filter)
    
    if feedback_filter != 'all':
        if feedback_filter == 'positive':
            queries = queries.filter(user_feedback='thumbs_up')
        elif feedback_filter == 'negative':
            queries = queries.filter(user_feedback='thumbs_down')
        elif feedback_filter == 'no_feedback':
            queries = queries.filter(user_feedback='')
    
    if time_filter != 'all':
        now = timezone.now()
        if time_filter == 'today':
            queries = queries.filter(created_at__gte=now - timedelta(days=1))
        elif time_filter == 'week':
            queries = queries.filter(created_at__gte=now - timedelta(days=7))
        elif time_filter == 'month':
            queries = queries.filter(created_at__gte=now - timedelta(days=30))
    
    if search_query:
        queries = queries.filter(
            Q(question__icontains=search_query) | 
            Q(response__icontains=search_query)
        )
    
    # Limit results
    queries = queries[:limit]
    
    serializer = QuerySerializer(queries, many=True)
    return Response(serializer.data)


@api_view(['GET'])
def knowledge_gaps_topics(request):
    """Get knowledge gaps aggregated by missing topics with frequencies"""
    try:
        from collections import Counter
        from django.db.models import Count
        
        # Get all queries with knowledge gaps and missing topics
        gap_queries = Query.objects.filter(
            models.Q(confidence_level='low') |
            models.Q(confidence_score__lt=0.5) |
            models.Q(user_feedback='thumbs_down') |
            models.Q(status='failed')
        ).exclude(
            models.Q(missing_topic__isnull=True) |
            models.Q(missing_topic='') |
            models.Q(missing_topic='none') |
            models.Q(missing_topic__icontains='unknown')
        )
        
        # Count frequency of each missing topic
        topic_counts = {}
        total_gaps = 0
        
        for query in gap_queries:
            topic = query.missing_topic.strip()
            if topic and topic.lower() not in ['none', 'unknown', '']:
                # Clean and normalize the topic
                topic = topic.title()  # Capitalize first letter of each word
                topic_counts[topic] = topic_counts.get(topic, 0) + 1
                total_gaps += 1
        
        # Create weighted topics list
        topics_data = []
        if topic_counts:
            max_count = max(topic_counts.values())
            min_count = min(topic_counts.values())
            
            for topic, count in topic_counts.items():
                # Calculate weight (0.5 to 2.0 scale for sizing)
                if max_count == min_count:
                    weight = 1.0
                else:
                    weight = 0.5 + (1.5 * (count - min_count) / (max_count - min_count))
                
                # Calculate percentage
                percentage = (count / total_gaps * 100) if total_gaps > 0 else 0
                
                topics_data.append({
                    'topic': topic,
                    'count': count,
                    'weight': weight,
                    'percentage': round(percentage, 1)
                })
        
        # Sort by count (descending)
        topics_data.sort(key=lambda x: x['count'], reverse=True)
        
        # Get some sample queries for each top topic
        top_topics_with_samples = []
        for topic_data in topics_data[:10]:  # Top 10 topics
            topic = topic_data['topic']
            sample_queries = gap_queries.filter(
                missing_topic__icontains=topic.lower()
            ).values('question', 'response', 'model_version')[:3]
            
            topic_data['sample_queries'] = list(sample_queries)
            top_topics_with_samples.append(topic_data)
        
        response_data = {
            'total_knowledge_gaps': total_gaps,
            'unique_topics': len(topics_data),
            'topics': top_topics_with_samples,
            'all_topics': topics_data  # For the visualization
        }
        
        return Response(response_data)
        
    except Exception as e:
        logger.error(f"Error getting knowledge gaps topics: {e}")
        return Response({'error': str(e)}, status=500)

@api_view(['POST'])
def analyze_question_topics(request):
    """
    Aggregate and rank missing topics from existing query evaluations.

    This endpoint:
    1. Aggregates missing_topic data from Query records (already populated by Gemini during evaluation)
    2. Ranks topics by frequency and severity (low confidence = high priority)
    3. Matches topics to relevant documents
    4. Much faster than re-analyzing with Gemini!
    """
    try:
        from knowledge_base.topic_aggregator import TopicAggregator
        from knowledge_base.models import Document, TopicDocumentRelevance, TopicModelingRun
        from .models import TopicCluster
        from django.utils import timezone

        logger.info("🔍 Aggregating missing topics from query evaluations...")

        # Create modeling run
        run = TopicModelingRun.objects.create(run_type='gemini_semantic')

        # Initialize aggregator
        aggregator = TopicAggregator()

        # Aggregate missing topics
        aggregation_result = aggregator.aggregate_missing_topics()

        if aggregation_result['status'] != 'success' or not aggregation_result['topics']:
            run.mark_completed()
            return Response({
                'status': 'success',
                'topics': [],
                'message': aggregation_result.get('message', 'No knowledge gaps found'),
                'meta': {
                    'questions_analyzed': 0,
                    'topics_discovered': 0
                }
            })

        # Match topics to documents
        topics_with_docs = aggregator.match_topics_to_documents(aggregation_result['topics'])

        # Clear old topics
        TopicCluster.objects.filter(is_active=True).update(is_active=False)
        logger.info("🗑️  Marked old topics as inactive")

        # Save topics to database
        topics_data = []
        for idx, topic in enumerate(topics_with_docs):
            topic_cluster = TopicCluster.objects.create(
                name=topic['name'],
                description=f"Knowledge gap identified in {topic['query_count']} questions",
                keywords=[],  # Keywords extracted from topic name
                cluster_id=idx,
                confidence_score=1.0 - topic['avg_confidence'],  # Inverse of avg confidence
                query_count=topic['query_count'],
                is_active=True,
                domain=topic['domain'],
                subdomain=topic['subdomain'],
                priority=topic['priority'],
                suggested_documents=[],
                missing_knowledge=topic.get('gap_type', ''),
                last_question_at=timezone.now()
            )

            # Save document relevance scores
            for doc_match in topic.get('matched_documents', []):
                if doc_match.get('id'):
                    TopicDocumentRelevance.objects.create(
                        topic=topic_cluster,
                        document_id=doc_match['id'],
                        relevance_score=doc_match['relevance_score'],
                        reasoning=doc_match.get('reasoning', ''),
                        calculation_method='keyword_matching'
                    )

            # Create QueryTopicAssignment records for all queries in this topic
            from .models import QueryTopicAssignment
            for query_id in topic.get('query_ids', []):
                try:
                    QueryTopicAssignment.objects.get_or_create(
                        query_id=query_id,
                        topic=topic_cluster,
                        defaults={'assignment_confidence': 1.0 - topic['avg_confidence']}
                    )
                except Exception as e:
                    logger.warning(f"Failed to create QueryTopicAssignment for query {query_id}: {e}")

            topics_data.append({
                'id': topic_cluster.id,
                'topic_id': idx,
                'name': topic['name'],
                'label': topic['name'],
                'domain': topic['domain'],
                'subdomain': topic['subdomain'],
                'keywords': [],
                'size': topic['query_count'],
                'priority': topic['priority'],
                'suggested_documents': [],
                'description': f"{topic['query_count']} questions with avg confidence {topic['avg_confidence']:.2f}",
                'matched_documents': topic.get('matched_documents', []),
                'sample_questions': topic.get('sample_questions', [])
            })

            logger.info(f"💾 Saved topic: {topic['name']} ({topic['query_count']} questions, priority: {topic['priority']})")

        # Update run statistics
        run.questions_processed = aggregation_result['total_queries_with_gaps']
        run.new_topics_created = len(topics_data)
        run.total_active_topics = len(topics_data)
        run.mark_completed()

        return Response({
            'status': 'success',
            'topics': topics_data,
            'meta': {
                'questions_analyzed': aggregation_result['total_queries_with_gaps'],
                'topics_discovered': len(topics_data),
                'run_id': run.id,
                'analysis_method': 'aggregation_from_evaluations'
            }
        })

    except Exception as e:
        import traceback
        logger.error(f"❌ Error in topic aggregation: {str(e)}")
        logger.error(traceback.format_exc())
        return Response({
            'status': 'error',
            'message': str(e),
            'topics': []
        }, status=500)


@api_view(['GET'])
def get_question_topics(request):
    """Get discovered semantic topics with document mappings and priorities"""
    try:
        from .models import TopicCluster
        from knowledge_base.models import TopicModelingRun, TopicDocumentRelevance
        from django.db.models import Prefetch

        # Get active topics with document relevances
        active_topics = TopicCluster.objects.filter(is_active=True).prefetch_related(
            Prefetch('document_relevances',
                    queryset=TopicDocumentRelevance.objects.select_related('document').order_by('-relevance_score'))
        ).order_by('-query_count')

        # Get latest modeling run statistics
        latest_run = TopicModelingRun.objects.filter(status='completed').first()

        topics_data = []
        for topic in active_topics:
            # Calculate if topic is stale (no questions in 30 days)
            from django.utils import timezone
            from datetime import timedelta
            is_stale = False
            if topic.last_question_at:
                is_stale = (timezone.now() - topic.last_question_at) > timedelta(days=30)

            # Get matched documents
            matched_documents = []
            for rel in topic.document_relevances.all()[:5]:  # Top 5 documents
                matched_documents.append({
                    'id': rel.document.id,
                    'title': rel.document.title,
                    'relevance_score': rel.relevance_score,
                    'reasoning': rel.reasoning
                })

            topics_data.append({
                'id': topic.id,
                'topic_id': topic.cluster_id,
                'name': topic.name,
                'description': topic.description,
                'domain': topic.domain or 'General',
                'subdomain': topic.subdomain or '',
                'keywords': topic.keywords,
                'query_count': topic.query_count,
                'confidence': topic.confidence_score,
                'priority': topic.priority,
                'suggested_documents': topic.suggested_documents or [],
                'matched_documents': matched_documents,
                'missing_knowledge': topic.missing_knowledge or '',
                'created_at': topic.created_at.isoformat(),
                'last_question_at': topic.last_question_at.isoformat() if topic.last_question_at else None,
                'is_stale': is_stale,
                'is_active': topic.is_active
            })

        response_data = {
            'topics': topics_data,
            'total_active_topics': len(topics_data)
        }

        # Include latest run stats if available
        if latest_run:
            response_data['latest_run'] = {
                'run_type': latest_run.run_type,
                'completed_at': latest_run.completed_at.isoformat() if latest_run.completed_at else None,
                'questions_processed': latest_run.questions_processed,
                'new_topics_created': latest_run.new_topics_created,
                'analysis_method': latest_run.run_type
            }

        return Response(response_data)

    except Exception as e:
        import traceback
        logger.error(f"Error getting question topics: {e}")
        logger.error(traceback.format_exc())
        return Response({'error': str(e)}, status=500)


@api_view(['GET'])
def get_topic_detail(request, topic_id):
    """Get detailed information about a specific topic including all questions"""
    try:
        from .models import TopicCluster, Query, QueryTopicAssignment
        from knowledge_base.models import TopicDocumentRelevance

        # Get the topic
        topic = TopicCluster.objects.get(id=topic_id)

        # Get all questions for this topic through QueryTopicAssignment
        assignments = QueryTopicAssignment.objects.filter(topic=topic).select_related('query').order_by('-created_at')

        questions_data = []
        for assignment in assignments:
            query = assignment.query
            questions_data.append({
                'id': query.id,
                'question': query.question,
                'answer': query.answer or '',
                'confidence_score': query.confidence_score,
                'relevance_score': query.relevance_score,
                'gap_type': query.gap_type or '',
                'created_at': query.created_at.isoformat(),
                'assignment_confidence': assignment.assignment_confidence
            })

        # Get matched documents
        matched_documents = []
        for rel in topic.document_relevances.all():
            matched_documents.append({
                'id': rel.document.id,
                'title': rel.document.title,
                'relevance_score': rel.relevance_score,
                'reasoning': rel.reasoning
            })

        return Response({
            'status': 'success',
            'topic': {
                'id': topic.id,
                'name': topic.name,
                'description': topic.description,
                'domain': topic.domain,
                'subdomain': topic.subdomain,
                'priority': topic.priority,
                'query_count': topic.query_count,
                'keywords': topic.keywords,
                'suggested_documents': topic.suggested_documents or [],
                'matched_documents': matched_documents,
                'missing_knowledge': topic.missing_knowledge or ''
            },
            'questions': questions_data,
            'total_questions': len(questions_data)
        })

    except TopicCluster.DoesNotExist:
        return Response({'error': 'Topic not found'}, status=404)
    except Exception as e:
        import traceback
        logger.error(f"Error getting topic detail: {e}")
        logger.error(traceback.format_exc())
        return Response({'error': str(e)}, status=500)


@api_view(['POST'])
def select_topic_for_training(request, topic_id):
    """Mark a topic as selected for fine-tuning"""
    try:
        from .models import TopicCluster

        topic = TopicCluster.objects.get(id=topic_id)
        topic.is_selected_for_training = True
        topic.save()

        logger.info(f"✅ Topic '{topic.name}' selected for fine-tuning")

        return Response({
            'status': 'success',
            'message': f"Topic '{topic.name}' selected for fine-tuning",
            'topic_id': topic.id
        })

    except TopicCluster.DoesNotExist:
        return Response({'error': 'Topic not found'}, status=404)
    except Exception as e:
        import traceback
        logger.error(f"Error selecting topic for training: {e}")
        logger.error(traceback.format_exc())
        return Response({'error': str(e)}, status=500)
