"""
Optimized services using the model manager for fast inference
"""

import time
import logging
from typing import List
from django.db import models
from .models import Query, QueryEmbedding
from .model_manager import get_model_manager

logger = logging.getLogger(__name__)


class OptimizedQueryService:
    """Optimized query service using cached models"""
    
    def __init__(self):
        self.model_manager = get_model_manager()
        logger.info("🚀 OptimizedQueryService initialized with cached models")
    
    def process_query(self, question: str, user=None, context: str = "") -> Query:
        """Process a user query using cached models"""
        try:
            # Ensure models are ready
            if not self.model_manager.is_ready():
                raise RuntimeError("Models not ready for inference")
            
            # Create query record
            query = Query.objects.create(
                question=question,
                user=user,
                status='processing',
                model_version=self.model_manager.get_model_info()['llm_model']['model_name']
            )
            
            logger.info(f"🔄 Processing query {query.id}: {question[:50]}...")
            
            # Generate response using cached model
            response, confidence_score, processing_time = self.model_manager.generate_response(
                question, context
            )
            
            # Determine confidence level
            if confidence_score >= 0.8:
                confidence_level = 'high'
            elif confidence_score >= 0.5:
                confidence_level = 'medium'
            else:
                confidence_level = 'low'
            
            # Update query with results
            query.response = response
            query.confidence_score = confidence_score
            query.confidence_level = confidence_level
            query.processing_time = processing_time
            query.status = 'completed'
            query.save()
            
            # Generate and store embedding using cached model
            try:
                embedding_vector = self.model_manager.generate_embedding(question)
                QueryEmbedding.objects.create(
                    query=query,
                    embedding_vector=embedding_vector,
                    embedding_model=self.model_manager.get_model_info()['embedding_model']['model_name']
                )
            except Exception as e:
                logger.warning(f"⚠️ Failed to generate embedding for query {query.id}: {str(e)}")
            
            logger.info(f"✅ Query {query.id} processed in {processing_time:.2f}s with {confidence_level} confidence")
            return query
            
        except Exception as e:
            logger.error(f"❌ Error processing query: {str(e)}")
            if 'query' in locals():
                query.status = 'failed'
                query.save()
            raise
    
    def get_failed_queries(self, limit: int = 100) -> List[Query]:
        """Get queries that represent knowledge gaps"""
        return Query.objects.filter(
            models.Q(confidence_level='low') |
            models.Q(confidence_score__lt=0.5) |
            models.Q(user_feedback='thumbs_down') |
            models.Q(status='failed')
        ).order_by('-created_at')[:limit]
    
    def get_model_status(self) -> dict:
        """Get model status information"""
        return self.model_manager.get_model_info()


# Global optimized service instance
_optimized_query_service = None

def get_optimized_query_service() -> OptimizedQueryService:
    """Get singleton instance of optimized query service"""
    global _optimized_query_service
    if _optimized_query_service is None:
        _optimized_query_service = OptimizedQueryService()
    return _optimized_query_service
