"""
Optimized Model Manager for TinyLlama
Ensures models are loaded once and cached in memory for fast inference
"""

import torch
import time
import logging
from typing import Dict, List, Tuple, Optional
from transformers import (
    AutoTokenizer, 
    AutoModelForCausalLM, 
    GenerationConfig
)
from sentence_transformers import SentenceTransformer
from django.conf import settings
import threading

logger = logging.getLogger(__name__)

class ModelManager:
    """Singleton model manager that loads models once and keeps them in memory"""
    
    _instance = None
    _lock = threading.Lock()
    _initialized = False
    
    def __new__(cls):
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = super(ModelManager, cls).__new__(cls)
        return cls._instance
    
    def __init__(self):
        if not self._initialized:
            self.llm_model = None
            self.llm_tokenizer = None
            self.embedding_model = None
            self.device = None
            self.generation_config = None
            self._model_info = {}
            self._load_models()
            ModelManager._initialized = True
    
    def _load_models(self):
        """Load all models once during initialization"""
        try:
            logger.info("🚀 Starting model loading process...")
            start_time = time.time()
            
            # Determine device
            if torch.backends.mps.is_available():
                self.device = torch.device('mps')
                logger.info("✅ Using MPS device for models")
            else:
                self.device = torch.device('cpu')
                logger.info("✅ Using CPU device for models")
            
            # Load TinyLlama
            self._load_tinyllama()
            
            # Load Embedding Model
            self._load_embedding_model()
            
            total_time = time.time() - start_time
            logger.info(f"🎉 All models loaded successfully in {total_time:.2f} seconds")
            
        except Exception as e:
            logger.error(f"❌ Failed to load models: {str(e)}")
            raise
    
    def _load_tinyllama(self):
        """Load BioGPT model and tokenizer (formerly TinyLlama)"""
        try:
            # model_config = settings.ML_MODELS['TINY_LLAMA']  # Old TinyLlama config
            model_config = settings.ML_MODELS['BIO_GPT']  # New BioGPT config
            model_name = model_config['model_name']
            
            # logger.info(f"📥 Loading TinyLlama tokenizer: {model_name}")  # Old TinyLlama
            logger.info(f"📥 Loading BioGPT tokenizer: {model_name}")  # New BioGPT
            self.llm_tokenizer = AutoTokenizer.from_pretrained(model_name)
            
            if self.llm_tokenizer.pad_token is None:
                self.llm_tokenizer.pad_token = self.llm_tokenizer.eos_token
            
            # logger.info(f"📥 Loading TinyLlama model: {model_name}")  # Old TinyLlama
            logger.info(f"📥 Loading BioGPT model: {model_name}")  # New BioGPT
            load_start = time.time()
            
            # Determine torch dtype from config (BioGPT needs float32 on MPS)
            torch_dtype = torch.float32 if model_config.get('torch_dtype') == 'float32' else torch.float16
            
            # Load model with BioGPT-optimized settings
            self.llm_model = AutoModelForCausalLM.from_pretrained(
                model_name,
                torch_dtype=torch_dtype,  # Use config-specified dtype
                trust_remote_code=True,
                low_cpu_mem_usage=True,
                device_map=None  # We'll move manually
            )
            
            # Move to device
            self.llm_model = self.llm_model.to(self.device)
            logger.info(f"🎯 BioGPT loaded on {self.device} with {torch_dtype}")
            
            # Set to evaluation mode for inference
            self.llm_model.eval()
            
            # Setup optimized generation config for speed
            self.generation_config = GenerationConfig(
                max_new_tokens=min(256, model_config.get('max_length', 512)),  # BioGPT context limit
                temperature=model_config['temperature'],
                do_sample=True,
                top_p=0.9,
                top_k=40,  # Reduced for speed
                repetition_penalty=1.1,
                pad_token_id=self.llm_tokenizer.eos_token_id,
                eos_token_id=self.llm_tokenizer.eos_token_id,
                use_cache=True,  # Enable KV caching
                early_stopping=True,  # Stop early when appropriate
            )
            
            load_time = time.time() - load_start
            param_count = sum(p.numel() for p in self.llm_model.parameters())
            
            self._model_info['llm'] = {
                'model_name': model_name,
                'device': str(self.device),
                'is_loaded': True,
                'parameters': param_count,
                'load_time': load_time
            }
            
            logger.info(f"✅ TinyLlama loaded in {load_time:.2f}s ({param_count:,} parameters)")
            
        except Exception as e:
            logger.error(f"❌ Failed to load TinyLlama: {str(e)}")
            raise
    
    def _load_embedding_model(self):
        """Load sentence transformer model"""
        try:
            model_config = settings.ML_MODELS['SENTENCE_TRANSFORMER']
            model_name = model_config['model_name']
            
            logger.info(f"📥 Loading embedding model: {model_name}")
            load_start = time.time()
            
            device_str = 'mps' if self.device.type == 'mps' else 'cpu'
            self.embedding_model = SentenceTransformer(model_name, device=device_str)
            
            load_time = time.time() - load_start
            
            self._model_info['embedding'] = {
                'model_name': model_name,
                'device': device_str,
                'is_loaded': True,
                'load_time': load_time
            }
            
            logger.info(f"✅ Embedding model loaded in {load_time:.2f}s")
            
        except Exception as e:
            logger.error(f"❌ Failed to load embedding model: {str(e)}")
            raise
    
    def generate_response(self, question: str, context: str = "") -> Tuple[str, float, float]:
        """Generate response using cached model"""
        if self.llm_model is None or self.llm_tokenizer is None:
            raise RuntimeError("TinyLlama model not loaded")
        
        start_time = time.time()
        
        try:
            # Format prompt
            if context:
                prompt = self._format_prompt_with_context(question, context)
            else:
                prompt = self._format_prompt(question)
            
            # Tokenize (this is fast)
            inputs = self.llm_tokenizer.encode(prompt, return_tensors="pt")
            inputs = inputs.to(self.device)
            
            # Generate response with optimizations
            with torch.no_grad():
                # Use torch.compile for faster inference (if available)
                try:
                    if hasattr(torch, 'compile') and not hasattr(self.llm_model, '_compiled'):
                        self.llm_model = torch.compile(self.llm_model, mode='reduce-overhead')
                        self.llm_model._compiled = True
                        logger.info("🚀 Model compiled for faster inference")
                except Exception as e:
                    logger.debug(f"Torch compile not available: {e}")
                
                outputs = self.llm_model.generate(
                    inputs,
                    generation_config=self.generation_config,
                    return_dict_in_generate=True,
                    output_scores=True,
                    synced_gpus=False,  # Disable for single GPU
                )
            
            # Decode response
            generated_ids = outputs.sequences[0][len(inputs[0]):]
            response = self.llm_tokenizer.decode(generated_ids, skip_special_tokens=True)
            
            # Clean up response - remove extra whitespace and newlines
            response = response.strip()
            # Remove multiple consecutive spaces/newlines
            import re
            response = re.sub(r'\s+', ' ', response)
            response = re.sub(r'\n\s*\n', '\n\n', response)
            
            # Calculate confidence
            confidence_score = self._calculate_confidence(outputs.scores)
            
            processing_time = time.time() - start_time
            
            logger.info(f"⚡ Response generated in {processing_time:.2f}s (confidence: {confidence_score:.3f})")
            
            return response.strip(), confidence_score, processing_time
            
        except Exception as e:
            logger.error(f"❌ Error generating response: {str(e)}")
            processing_time = time.time() - start_time
            return f"Error: Unable to generate response - {str(e)}", 0.0, processing_time
    
    def generate_embedding(self, text: str) -> List[float]:
        """Generate embedding using cached model"""
        if self.embedding_model is None:
            raise RuntimeError("Embedding model not loaded")
        
        try:
            embedding = self.embedding_model.encode(text, convert_to_tensor=False)
            return embedding.tolist()
        except Exception as e:
            logger.error(f"❌ Error generating embedding: {str(e)}")
            raise
    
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
                return 0.5
            
            confidences = []
            for score in scores:
                probs = torch.softmax(score[0], dim=-1)
                max_prob = torch.max(probs).item()
                confidences.append(max_prob)
            
            avg_confidence = sum(confidences) / len(confidences)
            return min(max(avg_confidence, 0.0), 1.0)
            
        except Exception as e:
            logger.warning(f"⚠️ Error calculating confidence: {str(e)}")
            return 0.5
    
    def get_model_info(self) -> Dict:
        """Get information about loaded models"""
        return {
            'llm_model': self._model_info.get('llm', {}),
            'embedding_model': self._model_info.get('embedding', {}),
            'system_info': {
                'mps_available': torch.backends.mps.is_available() if hasattr(torch.backends, 'mps') else False,
                'mps_built': torch.backends.mps.is_built() if hasattr(torch.backends, 'mps') else False,
                'device': str(self.device),
                'mode': 'OPTIMIZED - Models Cached in Memory'
            }
        }
    
    def is_ready(self) -> bool:
        """Check if all models are loaded and ready"""
        return (
            self.llm_model is not None and 
            self.llm_tokenizer is not None and 
            self.embedding_model is not None
        )


# Global model manager instance
_model_manager = None

def get_model_manager() -> ModelManager:
    """Get the global model manager instance"""
    global _model_manager
    if _model_manager is None:
        _model_manager = ModelManager()
    return _model_manager
