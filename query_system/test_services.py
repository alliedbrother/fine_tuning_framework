import time
import logging
from typing import Dict, List, Tuple, Optional
from django.conf import settings
from django.db import models
from .models import Query, QueryEmbedding

logger = logging.getLogger(__name__)


class MockTinyLlamaService:
    """Mock service for testing without loading actual models"""
    
    def __init__(self):
        self.model = "mock_model"
        self.tokenizer = "mock_tokenizer"
        self.device = "mps" if hasattr(settings, 'ML_MODELS') else "cpu"
        logger.info("Mock TinyLlama service initialized")
    
    def generate_response(self, question: str, context: str = "") -> Tuple[str, float, float]:
        """Generate a mock response"""
        start_time = time.time()
        
        # Simulate processing time
        time.sleep(0.5)
        
        # Generate mock response based on question
        if "hello" in question.lower():
            response = "Hello! I'm a mock AI assistant. I'm here to help you test the system."
            confidence = 0.9
        elif "test" in question.lower():
            response = "This is a test response from the mock TinyLlama service. The system is working correctly!"
            confidence = 0.8
        elif len(question) < 10:
            response = "I need more context to provide a better answer. Could you please elaborate on your question?"
            confidence = 0.3
        else:
            response = f"Thank you for your question: '{question}'. This is a mock response for testing purposes. The actual TinyLlama model would provide a more sophisticated answer based on the question content."
            confidence = 0.7
        
        processing_time = time.time() - start_time
        
        logger.info(f"Mock response generated in {processing_time:.2f}s with confidence {confidence:.3f}")
        
        return response, confidence, processing_time
    
    def get_model_info(self) -> Dict:
        """Get mock model information"""
        return {
            'model_name': 'Mock TinyLlama (Testing Mode)',
            'device': self.device,
            'is_loaded': True,
            'parameters': 1100000000  # Mock 1.1B parameters
        }


class MockEmbeddingService:
    """Mock embedding service for testing"""
    
    def __init__(self):
        self.model = "mock_embedding_model"
        self.device = "mps" if hasattr(settings, 'ML_MODELS') else "cpu"
        logger.info("Mock embedding service initialized")
    
    def generate_embedding(self, text: str) -> List[float]:
        """Generate mock embedding"""
        # Generate a mock 384-dimensional embedding (typical for MiniLM)
        import hashlib
        import struct
        
        # Use hash of text to generate consistent mock embeddings
        hash_obj = hashlib.md5(text.encode())
        hash_bytes = hash_obj.digest()
        
        # Convert to float values between -1 and 1
        embedding = []
        for i in range(0, len(hash_bytes), 4):
            chunk = hash_bytes[i:i+4]
            if len(chunk) == 4:
                value = struct.unpack('f', chunk)[0]
                # Normalize to [-1, 1]
                normalized = max(-1.0, min(1.0, value / 1000000))
                embedding.append(normalized)
        
        # Pad or truncate to 384 dimensions
        while len(embedding) < 384:
            embedding.append(0.0)
        
        return embedding[:384]
    
    def generate_embeddings_batch(self, texts: List[str]) -> List[List[float]]:
        """Generate mock embeddings for multiple texts"""
        return [self.generate_embedding(text) for text in texts]
    
    def calculate_similarity(self, embedding1: List[float], embedding2: List[float]) -> float:
        """Calculate mock similarity"""
        # Simple dot product similarity
        similarity = sum(a * b for a, b in zip(embedding1, embedding2))
        return max(0.0, min(1.0, similarity))


class MockQueryService:
    """Mock query service for testing"""
    
    def __init__(self):
        self.llm_service = MockTinyLlamaService()
        self.embedding_service = MockEmbeddingService()
    
    def process_query(self, question: str, user=None, context: str = "") -> Query:
        """Process a query using mock services"""
        try:
            # Create query record
            query = Query.objects.create(
                question=question,
                user=user,
                status='processing',
                model_version=self.llm_service.get_model_info()['model_name']
            )
            
            # Generate response
            response, confidence_score, processing_time = self.llm_service.generate_response(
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
            
            # Generate and store embedding
            try:
                embedding_vector = self.embedding_service.generate_embedding(question)
                QueryEmbedding.objects.create(
                    query=query,
                    embedding_vector=embedding_vector,
                    embedding_model='Mock MiniLM (Testing Mode)'
                )
            except Exception as e:
                logger.warning(f"Failed to generate mock embedding for query {query.id}: {str(e)}")
            
            logger.info(f"Processed mock query {query.id} successfully")
            return query
            
        except Exception as e:
            logger.error(f"Error processing mock query: {str(e)}")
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


# Global mock service instances
_mock_query_service = None


def get_mock_query_service() -> MockQueryService:
    """Get singleton instance of mock query service"""
    global _mock_query_service
    if _mock_query_service is None:
        _mock_query_service = MockQueryService()
    return _mock_query_service
