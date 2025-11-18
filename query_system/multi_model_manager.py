"""
Multi-Model Manager for handling multiple LLM models dynamically.

Supports switching between different models (TinyLlama, BioGPT) based on user selection.
"""

import logging
import time
import torch
from typing import Dict, Tuple, List, Optional, Any
from transformers import (
    AutoModelForCausalLM, 
    AutoTokenizer, 
    GenerationConfig,
    BitsAndBytesConfig
)
from sentence_transformers import SentenceTransformer
from django.conf import settings
from .gemini_evaluator import GeminiEvaluator

logger = logging.getLogger(__name__)


class MultiModelManager:
    """Manages multiple LLM models and allows dynamic switching"""
    
    _instance = None
    _models: Dict[str, Any] = {}
    _tokenizers: Dict[str, Any] = {}
    _generation_configs: Dict[str, GenerationConfig] = {}
    embedding_model: Optional[SentenceTransformer] = None
    device: str = 'cpu'
    
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super(MultiModelManager, cls).__new__(cls)
            cls._instance._initialize()
        return cls._instance
    
    def _initialize(self):
        """Initialize the multi-model manager"""
        try:
            self._detect_device()
            self._load_embedding_model()
            
            # Initialize Gemini evaluator
            self.gemini_evaluator = GeminiEvaluator()
            logger.info(f"🔧 MultiModelManager initialized with device: {self.device}")
        except Exception as e:
            logger.error(f"❌ Failed to initialize MultiModelManager: {str(e)}")
            raise
    
    def _detect_device(self):
        """Detect the best available device"""
        try:
            if hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
                self.device = 'mps'
                logger.info("🚀 Using MPS (Apple Silicon) acceleration")
            elif torch.cuda.is_available():
                self.device = 'cuda'
                logger.info("🚀 Using CUDA acceleration")
            else:
                self.device = 'cpu'
                logger.info("💻 Using CPU (no acceleration available)")
        except Exception as e:
            logger.warning(f"⚠️ Device detection failed: {e}. Defaulting to CPU")
            self.device = 'cpu'
    
    def _load_embedding_model(self):
        """Load the sentence transformer model for embeddings"""
        try:
            embedding_config = settings.ML_MODELS['SENTENCE_TRANSFORMER']
            model_name = embedding_config['model_name']
            
            logger.info(f"📥 Loading SentenceTransformer: {model_name}")
            self.embedding_model = SentenceTransformer(model_name, device=self.device)
            logger.info("✅ SentenceTransformer loaded successfully")
        except Exception as e:
            logger.error(f"❌ Failed to load embedding model: {str(e)}")
            raise
    
    def _load_llm_model(self, model_key: str) -> bool:
        """Load a specific LLM model"""
        if model_key in self._models:
            logger.info(f"✅ Model {model_key} already loaded")
            return True
        
        try:
            model_config = settings.ML_MODELS[model_key]
            model_name = model_config['model_name']
            
            logger.info(f"📥 Loading {model_key} tokenizer: {model_name}")
            tokenizer = AutoTokenizer.from_pretrained(model_name)
            
            if tokenizer.pad_token is None:
                tokenizer.pad_token = tokenizer.eos_token
            
            # Set padding side for decoder-only models (like DialoGPT)
            if 'dialogpt' in model_name.lower():
                tokenizer.padding_side = 'left'
            
            logger.info(f"📥 Loading {model_key} model: {model_name}")
            load_start = time.time()
            
            # Determine torch dtype from config
            torch_dtype = torch.float32 if model_config.get('torch_dtype') == 'float32' else torch.float16
            
            # Load model with appropriate settings
            model = AutoModelForCausalLM.from_pretrained(
                model_name,
                torch_dtype=torch_dtype,
                trust_remote_code=True,
                low_cpu_mem_usage=True,
                device_map=None  # We'll move manually
            )
            
            # Move to device
            model = model.to(self.device)
            model.eval()  # Set to evaluation mode
            
            load_time = time.time() - load_start
            logger.info(f"✅ {model_key} loaded on {self.device} with {torch_dtype} in {load_time:.2f}s")
            
            # Setup generation config based on model type
            model_name = model_config['model_name'].lower()
            
            if 'dialogpt' in model_name:
                # DialoGPT-specific configuration for better conversational responses
                generation_config = GenerationConfig(
                    max_new_tokens=min(50, model_config.get('max_length', 512)),  # Shorter for conversation
                    temperature=model_config['temperature'],
                    do_sample=True,
                    top_p=0.9,
                    top_k=50,
                    repetition_penalty=1.1,
                    pad_token_id=tokenizer.eos_token_id,
                    eos_token_id=tokenizer.eos_token_id,
                    use_cache=True,
                    early_stopping=False,  # Disable early stopping for single beam
                )
            else:
                # Default configuration for other models
                generation_config = GenerationConfig(
                    max_new_tokens=min(256, model_config.get('max_length', 512)),
                    temperature=model_config['temperature'],
                    do_sample=True,
                    top_p=0.9,
                    top_k=40,
                    repetition_penalty=1.1,
                    pad_token_id=tokenizer.eos_token_id,
                    eos_token_id=tokenizer.eos_token_id,
                    use_cache=True,
                    early_stopping=False,
                )
            
            # Store in cache
            self._models[model_key] = model
            self._tokenizers[model_key] = tokenizer
            self._generation_configs[model_key] = generation_config
            
            return True
            
        except Exception as e:
            logger.error(f"❌ Failed to load {model_key}: {str(e)}")
            return False
    
    def get_available_models(self) -> List[Dict[str, str]]:
        """Get list of available models with metadata"""
        available_models = []
        # Dynamically get all LLM models (exclude SENTENCE_TRANSFORMER)
        for model_key, config in settings.ML_MODELS.items():
            if model_key != 'SENTENCE_TRANSFORMER':  # Skip embedding model
                available_models.append({
                    'key': model_key,
                    'display_name': config.get('display_name', model_key),
                    'description': config.get('description', ''),
                    'model_name': config['model_name']
                })
        return available_models
    
    def generate_response(self, question: str, model_key: str = None, context: str = "") -> Tuple[str, float, float]:
        """Generate response using specified model"""
        # Use default model if none specified
        if model_key is None:
            model_key = getattr(settings, 'DEFAULT_LLM_MODEL', 'BIO_GPT')
        
        # Validate model key
        if model_key not in settings.ML_MODELS:
            raise ValueError(f"Invalid model key: {model_key}")
        
        # Load model if not already loaded
        if not self._load_llm_model(model_key):
            raise RuntimeError(f"Failed to load model: {model_key}")
        
        # Get model components
        model = self._models[model_key]
        tokenizer = self._tokenizers[model_key]
        generation_config = self._generation_configs[model_key]
        
        start_time = time.time()
        
        try:
            # Format prompt based on model type
            model_name = settings.ML_MODELS[model_key]['model_name'].lower()
            
            if 'dialogpt' in model_name:
                # DialoGPT works best with conversational format and special tokens
                if context:
                    prompt = f"{context}{tokenizer.eos_token}{question}{tokenizer.eos_token}"
                else:
                    prompt = f"{question}{tokenizer.eos_token}"
            elif 'biogpt' in model_name:
                # BioGPT prefers medical context format
                if context:
                    prompt = f"Medical Context: {context}\n\nMedical Question: {question}\n\nMedical Answer:"
                else:
                    prompt = f"Medical Question: {question}\n\nMedical Answer:"
            else:
                # Default format for TinyLlama and others
                if context:
                    prompt = f"Context: {context}\n\nQuestion: {question}\n\nAnswer:"
                else:
                    prompt = f"Question: {question}\n\nAnswer:"
            
            # Tokenize input
            inputs = tokenizer.encode(prompt, return_tensors="pt").to(self.device)
            
            # Log detailed tokenization information
            input_token_count = inputs.shape[1] if len(inputs.shape) > 1 else len(inputs)
            token_ids = inputs[0].tolist() if len(inputs.shape) > 1 else inputs.tolist()
            
            logger.info(f"🔤 {model_key} tokenization: {input_token_count} input tokens")
            logger.info(f"📝 Prompt: {prompt[:100]}{'...' if len(prompt) > 100 else ''}")
            logger.info(f"🔢 Token IDs: {token_ids}")
            
            # Show token breakdown for debugging
            try:
                decoded_tokens = [tokenizer.decode([token_id]) for token_id in token_ids]
                logger.info(f"🔍 Decoded tokens: {decoded_tokens}")
            except Exception as e:
                logger.debug(f"Could not decode individual tokens: {e}")
            
            # Generate response
            with torch.no_grad():
                outputs = model.generate(
                    inputs,
                    generation_config=generation_config,
                    return_dict_in_generate=True,
                    output_scores=True,
                    synced_gpus=False,
                )
            
            # Decode response
            generated_ids = outputs.sequences[0][len(inputs[0]):]
            response = tokenizer.decode(generated_ids, skip_special_tokens=True)
            
            # Log output token information
            output_token_count = len(generated_ids)
            total_token_count = len(outputs.sequences[0])
            logger.info(f"🔤 {model_key} generation: {output_token_count} output tokens, {total_token_count} total tokens")
            
            # Clean response
            response = response.strip()
            import re
            response = re.sub(r'\s+', ' ', response)
            response = re.sub(r'\n\s*\n', '\n\n', response)
            
            # Calculate confidence from output scores
            confidence_score = self._calculate_confidence(outputs.scores) if outputs.scores else 0.5
            
            processing_time = time.time() - start_time
            
            logger.info(f"🎯 Generated response with {model_key}: {len(response)} chars, confidence: {confidence_score:.3f}, time: {processing_time:.2f}s")
            
            return response.strip(), confidence_score, processing_time
            
        except Exception as e:
            logger.error(f"❌ Error generating response with {model_key}: {str(e)}")
            processing_time = time.time() - start_time
            return f"Error generating response: {str(e)}", 0.0, processing_time
    
    def generate_response_with_evaluation(self, question: str, model_key: str = None, context: str = "") -> Dict:
        """
        Generate response and evaluate it using Gemini.
        
        Returns:
            Dict with response, evaluation results, and metadata
        """
        # Generate response using existing method
        response, internal_confidence, processing_time = self.generate_response(
            question=question, 
            model_key=model_key, 
            context=context
        )
        
        # Use default model if none specified
        if model_key is None:
            model_key = getattr(settings, 'DEFAULT_LLM_MODEL', 'BIO_GPT')
        
        # Get model display name for evaluation
        model_name = settings.ML_MODELS[model_key]['model_name']
        
        # Evaluate with Gemini if available and enabled
        if getattr(settings, 'USE_GEMINI_EVALUATION', True) and self.gemini_evaluator.is_available():
            logger.info("🔍 Evaluating response with Gemini...")
            evaluation = self.gemini_evaluator.evaluate_qa_pair(
                question=question,
                answer=response,
                model_name=model_name
            )
            
            # Use Gemini's overall confidence as the primary score
            final_confidence = evaluation['overall_confidence']
            confidence_source = 'gemini'
            
        else:
            logger.info("📊 Using internal confidence scoring...")
            # Fallback to internal confidence
            evaluation = {
                'relevance_score': internal_confidence,
                'accuracy_score': internal_confidence,
                'completeness_score': internal_confidence,
                'coherence_score': internal_confidence,
                'overall_confidence': internal_confidence,
                'has_knowledge_gap': internal_confidence < 0.6,
                'gap_type': 'low_confidence' if internal_confidence < 0.6 else 'none',
                'explanation': 'Internal confidence scoring used (Gemini not available)',
                'improvement_suggestions': 'Enable Gemini API for detailed evaluation',
                'evaluation_time': 0.0,
                'evaluator': 'internal_model_scores'
            }
            
            final_confidence = internal_confidence
            confidence_source = 'internal'
        
        return {
            'response': response,
            'confidence_score': final_confidence,
            'confidence_source': confidence_source,
            'processing_time': processing_time,
            'model_key': model_key,
            'model_name': model_name,
            'evaluation': evaluation,
            'internal_confidence': internal_confidence,  # Keep for comparison
        }
    
    def _calculate_confidence(self, scores: List[torch.Tensor]) -> float:
        """Calculate confidence score from generation scores"""
        if not scores:
            return 0.5
        
        try:
            # Convert scores to probabilities and calculate average confidence
            confidences = []
            for score_tensor in scores:
                probs = torch.softmax(score_tensor[0], dim=-1)
                max_prob = torch.max(probs).item()
                confidences.append(max_prob)
            
            return sum(confidences) / len(confidences) if confidences else 0.5
        except Exception as e:
            logger.debug(f"Confidence calculation failed: {e}")
            return 0.5
    
    def generate_embedding(self, text: str) -> List[float]:
        """Generate embedding for text using SentenceTransformer"""
        try:
            if self.embedding_model is None:
                self._load_embedding_model()
            
            embedding = self.embedding_model.encode(text, convert_to_tensor=True)
            return embedding.cpu().numpy().tolist()
        except Exception as e:
            logger.error(f"❌ Error generating embedding: {str(e)}")
            return []
    
    def get_model_status(self, model_key: str = None) -> Dict[str, Any]:
        """Get status information for specified model or all models"""
        if model_key:
            # Status for specific model
            if model_key not in settings.ML_MODELS:
                return {"error": f"Model {model_key} not found"}
            
            config = settings.ML_MODELS[model_key]
            is_loaded = model_key in self._models
            
            return {
                "model_key": model_key,
                "display_name": config.get('display_name', model_key),
                "model_name": config['model_name'],
                "is_loaded": is_loaded,
                "device": self.device,
                "torch_dtype": config.get('torch_dtype', 'float16'),
            }
        else:
            # Status for all models
            status = {
                "device": self.device,
                "loaded_models": list(self._models.keys()),
                "available_models": [model['key'] for model in self.get_available_models()],
                "embedding_model": {
                    "model_name": settings.ML_MODELS['SENTENCE_TRANSFORMER']['model_name'],
                    "is_loaded": self.embedding_model is not None,
                }
            }
            return status
