"""
Gemini-based evaluation service for assessing question-answer pairs
and detecting knowledge gaps.
"""

import os
import logging
import json
import time
from typing import Dict, Tuple, Optional
from google import genai
from google.genai import types
from django.conf import settings

logger = logging.getLogger(__name__)


class GeminiEvaluator:
    """
    Service for evaluating question-answer pairs using Google's Gemini model
    to determine if there are knowledge gaps.
    """

    def __init__(self):
        self.client = None
        self.model_name = "gemini-2.0-flash-exp"
        self.api_key = None
        self._initialize_gemini()

    def _initialize_gemini(self):
        """Initialize Gemini API with configuration"""
        try:
            # Try to get API key from environment variable
            self.api_key = os.getenv('GEMINI_API_KEY')

            if not self.api_key:
                logger.warning("GEMINI_API_KEY not found in environment variables")
                return

            # Initialize new Gemini client
            self.client = genai.Client(api_key=self.api_key)

            logger.info(f"✅ Gemini evaluator initialized successfully with model: {self.model_name}")

        except Exception as e:
            logger.error(f"❌ Failed to initialize Gemini: {e}")
            self.client = None
    
    def is_available(self) -> bool:
        """Check if Gemini evaluator is available"""
        return self.client is not None and self.api_key is not None
    
    def evaluate_qa_pair(self, question: str, answer: str, model_name: str = None) -> Dict:
        """
        Evaluate a question-answer pair using Gemini to detect knowledge gaps.
        
        Args:
            question (str): The user's question
            answer (str): The model's answer
            model_name (str): Name of the model that generated the answer
            
        Returns:
            Dict: Evaluation results with confidence, relevance, and knowledge gap info
        """
        if not self.is_available():
            logger.warning("Gemini evaluator not available, falling back to basic scoring")
            return self._fallback_evaluation(question, answer)
        
        try:
            start_time = time.time()
            
            # Create evaluation prompt
            evaluation_prompt = self._create_evaluation_prompt(question, answer, model_name)

            # Get evaluation from Gemini using new API
            response = self.client.models.generate_content(
                model=self.model_name,
                contents=evaluation_prompt,
                config=types.GenerateContentConfig(
                    temperature=0.1,
                )
            )

            # Parse the response
            evaluation_result = self._parse_gemini_response(response.text)

            # Add metadata
            evaluation_result['evaluation_time'] = time.time() - start_time
            evaluation_result['evaluator'] = self.model_name
            
            logger.info(f"✅ Gemini evaluation completed in {evaluation_result['evaluation_time']:.2f}s")
            
            return evaluation_result
            
        except Exception as e:
            logger.error(f"❌ Gemini evaluation failed: {e}")
            return self._fallback_evaluation(question, answer)
    
    def _create_evaluation_prompt(self, question: str, answer: str, model_name: str = None) -> str:
        """Create a cost-optimized prompt for Gemini evaluation focused on knowledge gaps"""
        
        model_context = f" (from {model_name})" if model_name else ""
        
        prompt = f"""
Analyze this Q&A pair and identify knowledge gaps. Respond in JSON format only.

**QUESTION:** {question}
**ANSWER{model_context}:** {answer}

{{
    "relevance_score": <float 0-1>,
    "accuracy_score": <float 0-1>, 
    "completeness_score": <float 0-1>,
    "coherence_score": <float 0-1>,
    "overall_confidence": <float 0-1>,
    "has_knowledge_gap": <boolean>,
    "gap_type": "<none|irrelevant|incomplete|inaccurate|off_topic>",
    "missing_topic": "<1-2 words ONLY describing the missing knowledge domain, or 'none' if no gap>"
}}

**EVALUATION:**
- Relevance: Does answer address the question?
- Accuracy: Is information factually correct?
- Completeness: Sufficient detail provided?
- Coherence: Well-structured and clear?
- Knowledge Gap: True if confidence < 0.6 OR any score < 0.5
- Missing Topic: Use MAXIMUM 1-2 words only (e.g., "Programming", "Geography", "Cooking", "Medicine", "History")

**CRITICAL:** missing_topic must be 1-2 words maximum. Examples: "Programming", "Geography", "Cooking", "Biology", "History", "Mathematics", "Physics", "Chemistry", "Literature", "Art"

Respond with JSON only, no extra text."""
        
        return prompt
    
    def _parse_gemini_response(self, response_text: str) -> Dict:
        """Parse Gemini's JSON response into evaluation results"""
        try:
            # Clean the response text
            response_text = response_text.strip()
            
            # Remove markdown code blocks if present
            if response_text.startswith('```json'):
                response_text = response_text[7:]
            if response_text.startswith('```'):
                response_text = response_text[3:]
            if response_text.endswith('```'):
                response_text = response_text[:-3]
            
            response_text = response_text.strip()
            
            # Parse JSON
            evaluation = json.loads(response_text)
            
            # Validate required fields and set defaults
            result = {
                'relevance_score': float(evaluation.get('relevance_score', 0.5)),
                'accuracy_score': float(evaluation.get('accuracy_score', 0.5)),
                'completeness_score': float(evaluation.get('completeness_score', 0.5)),
                'coherence_score': float(evaluation.get('coherence_score', 0.5)),
                'overall_confidence': float(evaluation.get('overall_confidence', 0.5)),
                'has_knowledge_gap': bool(evaluation.get('has_knowledge_gap', True)),
                'gap_type': evaluation.get('gap_type', 'unknown'),
                'missing_topic': evaluation.get('missing_topic', 'unknown'),
                'explanation': f"Knowledge gap in: {evaluation.get('missing_topic', 'unknown topic')}",
                'improvement_suggestions': '',  # Removed to save costs
            }
            
            # Ensure scores are within valid range
            for score_key in ['relevance_score', 'accuracy_score', 'completeness_score', 'coherence_score', 'overall_confidence']:
                result[score_key] = max(0.0, min(1.0, result[score_key]))
            
            return result
            
        except json.JSONDecodeError as e:
            logger.error(f"❌ Failed to parse Gemini JSON response: {e}")
            logger.error(f"Raw response: {response_text[:200]}...")
            return self._create_fallback_result(question="", answer="", reason="json_parse_error")
            
        except Exception as e:
            logger.error(f"❌ Error parsing Gemini response: {e}")
            return self._create_fallback_result(question="", answer="", reason="parse_error")
    
    def _fallback_evaluation(self, question: str, answer: str) -> Dict:
        """Fallback evaluation when Gemini is not available"""
        logger.info("Using fallback evaluation (Gemini not available)")
        
        # Simple heuristic-based evaluation
        question_len = len(question.strip())
        answer_len = len(answer.strip())
        
        # Basic relevance check (very simple)
        relevance = 0.7 if answer_len > 10 else 0.3
        
        # Simple completeness check
        completeness = min(1.0, answer_len / 100.0)  # Assume 100 chars is "complete"
        
        # Overall confidence
        confidence = (relevance + completeness) / 2.0
        
        return {
            'relevance_score': relevance,
            'accuracy_score': 0.5,  # Can't determine without external knowledge
            'completeness_score': completeness,
            'coherence_score': 0.6,  # Assume reasonable
            'overall_confidence': confidence,
            'has_knowledge_gap': confidence < 0.6,
            'gap_type': 'low_confidence' if confidence < 0.6 else 'none',
            'missing_topic': 'Unknown' if confidence < 0.6 else 'none',
            'explanation': f'Fallback evaluation - confidence: {confidence:.2f}',
            'improvement_suggestions': '',  # No longer using this
            'evaluation_time': 0.0,
            'evaluator': 'fallback_heuristic'
        }
    
    def _create_fallback_result(self, question: str, answer: str, reason: str) -> Dict:
        """Create a fallback result when evaluation fails"""
        return {
            'relevance_score': 0.3,
            'accuracy_score': 0.3,
            'completeness_score': 0.3,
            'coherence_score': 0.3,
            'overall_confidence': 0.3,
            'has_knowledge_gap': True,
            'gap_type': 'evaluation_failed',
            'missing_topic': 'Unknown',
            'explanation': f'Evaluation failed: {reason}',
            'improvement_suggestions': '',  # No longer using this
            'evaluation_time': 0.0,
            'evaluator': 'fallback_error'
        }
    
    def batch_evaluate(self, qa_pairs: list) -> list:
        """
        Evaluate multiple Q&A pairs in batch
        
        Args:
            qa_pairs: List of dicts with 'question', 'answer', and optional 'model_name'
            
        Returns:
            List of evaluation results
        """
        results = []
        
        for i, qa_pair in enumerate(qa_pairs):
            logger.info(f"Evaluating Q&A pair {i+1}/{len(qa_pairs)}")
            
            result = self.evaluate_qa_pair(
                question=qa_pair['question'],
                answer=qa_pair['answer'],
                model_name=qa_pair.get('model_name')
            )
            
            results.append(result)
            
            # Small delay to avoid rate limiting
            if self.is_available():
                time.sleep(0.5)
        
        return results
