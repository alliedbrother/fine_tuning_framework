import torch
import time
import logging
from typing import Dict, List, Tuple, Optional
from transformers import (
    AutoTokenizer, 
    AutoModelForCausalLM, 
    GenerationConfig,
    BitsAndBytesConfig
)
from sentence_transformers import SentenceTransformer
from django.conf import settings
from django.db import models
from .models import Query, QueryEmbedding

logger = logging.getLogger(__name__)


class TinyLlamaService:
    """Service for handling TinyLlama model interactions"""
    
    def __init__(self):
        self.model = None
        self.tokenizer = None
        self.device = None
        self.generation_config = None
        self._initialize_model()
    
    def _initialize_model(self):
        """Initialize the TinyLlama model with MPS support"""
        try:
            model_config = settings.ML_MODELS['TINY_LLAMA']
            model_name = model_config['model_name']
            
            # Set device - prefer MPS on M3 MacBook, fallback to CPU
            if torch.backends.mps.is_available():
                self.device = torch.device('mps')
                logger.info("Using MPS device for TinyLlama")
                use_mps = True
            else:
                self.device = torch.device('cpu')
                logger.info("Using CPU device for TinyLlama")
                use_mps = False
            
            # Load tokenizer
            logger.info(f"Loading tokenizer for {model_name}")
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
            
            # Add padding token if not present
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
            
            # Load model with appropriate configuration for M3 MacBook
            logger.info(f"Loading model {model_name}")
            
            if use_mps:
                # For MPS, load model normally and move to device
                self.model = AutoModelForCausalLM.from_pretrained(
                    model_name,
                    torch_dtype=torch.float16,
                    trust_remote_code=True,
                    low_cpu_mem_usage=True
                )
                # Move model to MPS device
                self.model = self.model.to(self.device)
            else:
                # For CPU, use 8-bit quantization to save memory
                quantization_config = BitsAndBytesConfig(
                    load_in_8bit=True,
                    llm_int8_enable_fp32_cpu_offload=True
                )
                
                self.model = AutoModelForCausalLM.from_pretrained(
                    model_name,
                    quantization_config=quantization_config,
                    device_map="auto",
                    torch_dtype=torch.float16,
                    trust_remote_code=True
                )
            
            # Set generation config
            self.generation_config = GenerationConfig(
                max_length=model_config['max_length'],
                temperature=model_config['temperature'],
                do_sample=True,
                top_p=0.9,
                top_k=50,
                repetition_penalty=1.1,
                pad_token_id=self.tokenizer.eos_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
            )
            
            logger.info("TinyLlama model loaded successfully")
            
        except Exception as e:
            logger.error(f"Failed to initialize TinyLlama model: {str(e)}")
            raise
    
    def generate_response(self, question: str, context: str = "") -> Tuple[str, float, float]:
        """
        Generate response for a given question
        
        Args:
            question: The user's question
            context: Optional context from retrieved documents
            
        Returns:
            Tuple of (response, confidence_score, processing_time)
        """
        start_time = time.time()
        
        try:
            # Format the prompt
            if context:
                prompt = self._format_prompt_with_context(question, context)
            else:
                prompt = self._format_prompt(question)
            
            # Tokenize
            inputs = self.tokenizer.encode(prompt, return_tensors="pt")
            
            # Move to device
            inputs = inputs.to(self.device)
            
            # Generate response
            with torch.no_grad():
                outputs = self.model.generate(
                    inputs,
                    generation_config=self.generation_config,
                    return_dict_in_generate=True,
                    output_scores=True
                )
            
            # Decode response
            generated_ids = outputs.sequences[0][len(inputs[0]):]
            response = self.tokenizer.decode(generated_ids, skip_special_tokens=True)
            
            # Calculate confidence score from generation scores
            confidence_score = self._calculate_confidence(outputs.scores)
            
            processing_time = time.time() - start_time
            
            logger.info(f"Generated response in {processing_time:.2f}s with confidence {confidence_score:.3f}")
            
            return response.strip(), confidence_score, processing_time
            
        except Exception as e:
            logger.error(f"Error generating response: {str(e)}")
            processing_time = time.time() - start_time
            return f"Error: Unable to generate response - {str(e)}", 0.0, processing_time
    
    def _format_prompt(self, question: str) -> str:
        """Format a simple prompt for the model"""
        return f"""<|system|>
You are a helpful AI assistant. Please provide accurate and informative answers to questions.
</s>
<|user|>
{question}
</s>
<|assistant|>
"""
    
    def _format_prompt_with_context(self, question: str, context: str) -> str:
        """Format a prompt with context for RAG"""
        return f"""<|system|>
You are a helpful AI assistant. Use the provided context to answer questions accurately. If the context doesn't contain relevant information, say so clearly.
</s>
<|user|>
Context: {context}

Question: {question}
</s>
<|assistant|>
"""
    
    def _calculate_confidence(self, scores: List[torch.Tensor]) -> float:
        """Calculate confidence score from generation scores"""
        try:
            if not scores:
                return 0.5  # Default confidence
            
            # Convert scores to probabilities and calculate average confidence
            confidences = []
            for score in scores:
                probs = torch.softmax(score[0], dim=-1)
                max_prob = torch.max(probs).item()
                confidences.append(max_prob)
            
            # Average confidence across all generated tokens
            avg_confidence = sum(confidences) / len(confidences)
            return min(max(avg_confidence, 0.0), 1.0)  # Clamp between 0 and 1
            
        except Exception as e:
            logger.warning(f"Error calculating confidence: {str(e)}")
            return 0.5
    
    def get_model_info(self) -> Dict:
        """Get information about the loaded model"""
        return {
            'model_name': settings.ML_MODELS['TINY_LLAMA']['model_name'],
            'device': str(self.device),
            'is_loaded': self.model is not None,
            'parameters': sum(p.numel() for p in self.model.parameters()) if self.model else 0
        }


class EmbeddingService:
    """Service for generating embeddings using sentence transformers"""
    
    def __init__(self):
        self.model = None
        self.device = None
        self._initialize_model()
    
    def _initialize_model(self):
        """Initialize the sentence transformer model"""
        try:
            model_config = settings.ML_MODELS['SENTENCE_TRANSFORMER']
            model_name = model_config['model_name']
            
            # Set device
            if torch.backends.mps.is_available():
                self.device = 'mps'
                logger.info("Using MPS device for embeddings")
            else:
                self.device = 'cpu'
                logger.info("Using CPU device for embeddings")
            
            # Load model
            logger.info(f"Loading sentence transformer: {model_name}")
            self.model = SentenceTransformer(model_name, device=self.device)
            
            logger.info("Sentence transformer loaded successfully")
            
        except Exception as e:
            logger.error(f"Failed to initialize embedding model: {str(e)}")
            raise
    
    def generate_embedding(self, text: str) -> List[float]:
        """Generate embedding for text"""
        try:
            embedding = self.model.encode(text, convert_to_tensor=False)
            return embedding.tolist()
        except Exception as e:
            logger.error(f"Error generating embedding: {str(e)}")
            raise
    
    def generate_embeddings_batch(self, texts: List[str]) -> List[List[float]]:
        """Generate embeddings for multiple texts"""
        try:
            embeddings = self.model.encode(texts, convert_to_tensor=False)
            return [emb.tolist() for emb in embeddings]
        except Exception as e:
            logger.error(f"Error generating batch embeddings: {str(e)}")
            raise
    
    def calculate_similarity(self, embedding1: List[float], embedding2: List[float]) -> float:
        """Calculate cosine similarity between two embeddings"""
        try:
            import numpy as np
            from sklearn.metrics.pairwise import cosine_similarity
            
            emb1 = np.array(embedding1).reshape(1, -1)
            emb2 = np.array(embedding2).reshape(1, -1)
            
            similarity = cosine_similarity(emb1, emb2)[0][0]
            return float(similarity)
        except Exception as e:
            logger.error(f"Error calculating similarity: {str(e)}")
            return 0.0


class QueryService:
    """Service for handling query processing and storage"""
    
    def __init__(self):
        self.llm_service = TinyLlamaService()
        self.embedding_service = EmbeddingService()
    
    def process_query(self, question: str, user=None, context: str = "") -> Query:
        """Process a user query and store results"""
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
                    embedding_model=settings.ML_MODELS['SENTENCE_TRANSFORMER']['model_name']
                )
            except Exception as e:
                logger.warning(f"Failed to generate embedding for query {query.id}: {str(e)}")
            
            logger.info(f"Processed query {query.id} successfully")
            return query
            
        except Exception as e:
            logger.error(f"Error processing query: {str(e)}")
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


# Global service instances
_llm_service = None
_embedding_service = None
_query_service = None


def get_llm_service() -> TinyLlamaService:
    """Get singleton instance of TinyLlama service"""
    global _llm_service
    if _llm_service is None:
        _llm_service = TinyLlamaService()
    return _llm_service


def get_embedding_service() -> EmbeddingService:
    """Get singleton instance of embedding service"""
    global _embedding_service
    if _embedding_service is None:
        _embedding_service = EmbeddingService()
    return _embedding_service


def get_query_service() -> QueryService:
    """Get singleton instance of query service"""
    global _query_service
    if _query_service is None:
        _query_service = QueryService()
    return _query_service
