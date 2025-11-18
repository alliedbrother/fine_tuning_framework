"""
Test views that use mock services instead of real ML models
This allows testing the web interface without loading heavy models
"""

from django.shortcuts import render, get_object_or_404
from django.http import JsonResponse
from django.views.decorators.csrf import csrf_exempt
from django.views.decorators.http import require_http_methods
from django.db import models
from rest_framework import status
from rest_framework.decorators import api_view
from rest_framework.response import Response
from rest_framework import serializers
import json
import logging
import torch

from .models import Query, TopicCluster
from .test_services import get_mock_query_service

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


@api_view(['POST'])
def test_submit_query(request):
    """Submit a new query for processing using mock service"""
    try:
        question = request.data.get('question', '').strip()
        
        if not question:
            return Response(
                {'error': 'Question is required'}, 
                status=status.HTTP_400_BAD_REQUEST
            )
        
        # Process the query using mock service
        mock_query_service = get_mock_query_service()
        query = mock_query_service.process_query(
            question=question,
            user=request.user if request.user.is_authenticated else None
        )
        
        serializer = QuerySerializer(query)
        return Response(serializer.data, status=status.HTTP_201_CREATED)
        
    except Exception as e:
        logger.error(f"Error processing test query: {str(e)}")
        return Response(
            {'error': 'Failed to process query'}, 
            status=status.HTTP_500_INTERNAL_SERVER_ERROR
        )


@api_view(['GET'])
def test_model_status(request):
    """Get status of the mock ML models"""
    try:
        mock_query_service = get_mock_query_service()
        
        llm_info = mock_query_service.llm_service.get_model_info()
        
        status_info = {
            'llm_model': llm_info,
            'embedding_model': {
                'model_name': 'Mock MiniLM (Testing Mode)',
                'device': str(mock_query_service.embedding_service.device),
                'is_loaded': True
            },
            'system_info': {
                'mps_available': torch.backends.mps.is_available() if hasattr(torch.backends, 'mps') else False,
                'mps_built': torch.backends.mps.is_built() if hasattr(torch.backends, 'mps') else False,
                'mode': 'TESTING - Using Mock Models'
            }
        }
        
        return Response(status_info)
        
    except Exception as e:
        logger.error(f"Error getting test model status: {str(e)}")
        return Response(
            {'error': 'Failed to get model status'}, 
            status=status.HTTP_500_INTERNAL_SERVER_ERROR
        )
