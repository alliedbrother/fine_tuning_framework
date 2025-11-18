"""
Q&A Generation Agent
Generates question-answer pairs from selected documents using Gemini
"""

import logging
from typing import Dict, List, Any
import asyncio
from google import genai
from google.genai import types
from django.conf import settings
import json
import os
import time

logger = logging.getLogger(__name__)


class QAGenerationAgent:
    """Agent responsible for generating Q&A pairs from selected documents using Gemini"""

    def __init__(self):
        # Use new Google Genai Client
        self.client = genai.Client(api_key=settings.GEMINI_API_KEY)
        self.model_name = "gemini-2.0-flash-exp"  # Use the latest model
        self.qa_storage_dir = "/Users/saiakhil/Documents/Thesis/self_learning_llms/generated_qa_pairs"

        # Create storage directory if it doesn't exist
        os.makedirs(self.qa_storage_dir, exist_ok=True)

        logger.info(f"🤖 QA Generation Agent initialized with model: {self.model_name}")
    
    async def generate_qa_pairs(self, state: Dict[str, Any]) -> Dict[str, Any]:
        """
        Generate Q&A pairs from the selected document using Gemini
        
        Args:
            state: Current pipeline state with document retrieval results
            
        Returns:
            Dict containing Q&A generation results
        """
        try:
            logger.info("❓ Starting Q&A pair generation with Gemini...")
            
            # Get missing topic from Step 1
            gap_analysis = state.get('knowledge_gap_analysis', {})
            missing_topic = gap_analysis.get('top_missing_topic', 'general knowledge')
            
            # Get selected document from Step 2
            doc_retrieval = state.get('document_retrieval', {})
            selected_doc = doc_retrieval.get('selected_document')
            
            if not selected_doc:
                return {
                    "status": "error",
                    "error": "No document selected for Q&A generation",
                    "missing_topic": missing_topic,
                    "total_pairs_generated": 0
                }
            
            # Get document content
            document_content = selected_doc.get('full_content', '')
            if not document_content or len(document_content.strip()) < 50:
                return {
                    "status": "error", 
                    "error": f"Insufficient content from selected document (length: {len(document_content)})",
                    "missing_topic": missing_topic,
                    "source_document": selected_doc.get('file_name', 'unknown'),
                    "total_pairs_generated": 0,
                    "debug_info": {
                        "content_length": len(document_content),
                        "content_preview": document_content[:100] if document_content else "No content"
                    }
                }
            
            logger.info(f"🎯 Generating Q&A pairs for missing topic: '{missing_topic}'")
            logger.info(f"📄 Using document: {selected_doc.get('file_name')} ({len(document_content)} characters)")
            logger.info(f"📝 Document content preview (first 200 chars): {document_content[:200]}...")
            
            # Generate Q&A pairs using Gemini
            qa_pairs = await self._generate_qa_with_gemini(document_content, missing_topic, selected_doc)
            
            if not qa_pairs:
                return {
                    "status": "error",
                    "error": "Failed to generate Q&A pairs with Gemini",
                    "missing_topic": missing_topic,
                    "source_document": selected_doc.get('file_name', 'unknown'),
                    "total_pairs_generated": 0
                }
            
            # Save Q&A pairs to JSON file
            qa_file_path = await self._save_qa_pairs_to_file(qa_pairs, missing_topic, selected_doc, state)
            
            # Calculate basic metrics
            quality_metrics = {"total_pairs": len(qa_pairs)}
            
            result = {
                "status": "success",
                "missing_topic": missing_topic,
                "source_document": selected_doc.get('file_name', 'unknown'),
                "generation_method": "Google Gemini 2.0 Flash (Experimental)",
                "generation_model": self.model_name,
                "target_domain": missing_topic,
                "total_pairs_generated": len(qa_pairs),
                "qa_pairs": qa_pairs,
                "qa_file_path": qa_file_path,
                "quality_metrics": quality_metrics,
                "document_details": {
                    "file_name": selected_doc.get('file_name'),
                    "file_type": selected_doc.get('file_type'),
                    "relevance_score": selected_doc.get('relevance_score', 0.0),
                    "content_length": len(document_content)
                },
                "generation_details": {
                    "content_chunks_processed": 1,  # We process the full document
                    "gemini_model": self.model_name,
                    "api_version": "google-genai-1.46.0",
                    "temperature": 0.1,
                    "max_output_tokens": 8192,
                    "prompt_engineering": "Specialized for missing topic Q&A generation",
                    "validation": "Gemini internal validation"
                }
            }
            
            logger.info(f"✅ Q&A generation completed: {len(qa_pairs)} pairs generated and saved to {qa_file_path}")
            
            return result
            
        except Exception as e:
            logger.error(f"❌ Q&A generation failed: {str(e)}")
            return {
                "status": "error",
                "error": str(e),
                "missing_topic": gap_analysis.get('top_missing_topic', 'unknown'),
                "source_document": doc_retrieval.get('selected_document', {}).get('file_name', 'unknown'),
                "total_pairs_generated": 0
            }
    
    async def _generate_qa_with_gemini(self, document_content: str, missing_topic: str, selected_doc: Dict) -> List[Dict[str, Any]]:
        """
        Use Gemini to generate Q&A pairs from document content
        
        Args:
            document_content: Full text content of the document
            missing_topic: The missing topic from Step 1
            selected_doc: Selected document metadata
            
        Returns:
            List of Q&A pairs
        """
        try:
            # Truncate content if too long (Gemini has token limits)
            max_content_length = 8000  # Conservative limit
            original_length = len(document_content)
            if len(document_content) > max_content_length:
                document_content = document_content[:max_content_length] + "\n[Content truncated for processing]"
                logger.info(f"📏 Document content truncated from {original_length} to {len(document_content)} characters")
            else:
                logger.info(f"📏 Document content length: {len(document_content)} characters (no truncation needed)")
            
            prompt = f"""
You are an expert educational content creator. Your task is to generate high-quality question-answer pairs from the given document content, specifically focusing on the missing topic: "{missing_topic}".

DOCUMENT CONTENT:
{document_content}

TASK:
Generate exactly 20 high-quality question-answer pairs that:
1. Focus specifically on "{missing_topic}" 
2. Are based on the actual content from the document above
3. Are suitable for training a language model
4. Cover different aspects of the topic (basic concepts, applications, examples, definitions, procedures, etc.)
5. Have clear, accurate, and comprehensive answers

REQUIREMENTS:
- Questions should be diverse and educational
- Answers should be detailed but concise (2-4 sentences)
- All content must be derived from the provided document content above
- Focus on the missing topic: "{missing_topic}"
- Generate a variety of question types (what, how, why, when, where, etc.)

RESPONSE FORMAT:
Respond with a valid JSON array containing exactly 20 objects, each with this structure:
[
  {{
    "question": "Your question here",
    "answer": "Your detailed answer here"
  }}
]

IMPORTANT: Only respond with the JSON array. Do not include any other text or explanations.

Generate the 20 Q&A pairs now:
"""

            logger.info("🤖 Sending request to Gemini for Q&A generation...")

            # Use new API format
            response = self.client.models.generate_content(
                model=self.model_name,
                contents=prompt,
                config=types.GenerateContentConfig(
                    temperature=0.1,  # Lower temperature for more consistent JSON
                    max_output_tokens=8192,  # Allow longer responses
                )
            )
            response_text = response.text.strip()

            logger.info(f"📥 Received response from Gemini ({len(response_text)} characters)")
            
            # Parse JSON response
            qa_pairs = await self._parse_gemini_qa_response(response_text, missing_topic, selected_doc)
            
            return qa_pairs
            
        except Exception as e:
            logger.error(f"❌ Gemini Q&A generation error: {str(e)}")
            return []
    
    async def _parse_gemini_qa_response(self, response_text: str, missing_topic: str, selected_doc: Dict) -> List[Dict[str, Any]]:
        """
        Parse Gemini's response and extract Q&A pairs
        
        Args:
            response_text: Raw response from Gemini
            missing_topic: The target missing topic
            selected_doc: Document metadata
            
        Returns:
            List of parsed Q&A pairs
        """
        try:
            # Try to extract JSON from the response
            json_start = response_text.find('[')
            json_end = response_text.rfind(']') + 1
            
            if json_start == -1 or json_end == 0:
                logger.error("❌ No JSON array found in Gemini response")
                return []
            
            json_str = response_text[json_start:json_end]
            
            # Parse JSON
            raw_qa_pairs = json.loads(json_str)
            
            # Process and enhance the Q&A pairs
            processed_pairs = []
            for i, pair in enumerate(raw_qa_pairs):
                processed_pair = {
                    "id": i + 1,
                    "question": pair.get("question", "").strip(),
                    "answer": pair.get("answer", "").strip(),
                    "missing_topic": missing_topic,
                    "source_document": selected_doc.get('file_name', 'unknown'),
                    "generated_by": self.model_name,
                    "timestamp": time.time()
                }
                processed_pairs.append(processed_pair)
            
            logger.info(f"✅ Successfully parsed {len(processed_pairs)} Q&A pairs from Gemini response")
            return processed_pairs
            
        except json.JSONDecodeError as e:
            logger.error(f"❌ JSON parsing error: {str(e)}")
            logger.error(f"Raw response: {response_text[:500]}...")
            return []
        except Exception as e:
            logger.error(f"❌ Error parsing Gemini response: {str(e)}")
            return []
    
    
    async def _save_qa_pairs_to_file(self, qa_pairs: List[Dict], missing_topic: str, selected_doc: Dict, state: Dict) -> str:
        """
        Save Q&A pairs to a JSON file
        
        Args:
            qa_pairs: List of Q&A pairs
            missing_topic: The missing topic
            selected_doc: Selected document metadata
            state: Full pipeline state
            
        Returns:
            Path to the saved JSON file
        """
        try:
            # Create filename with timestamp
            timestamp = int(time.time())
            pipeline_id = state.get('pipeline_run_id', 'unknown')
            filename = f"qa_pairs_pipeline_{pipeline_id}_{missing_topic.replace(' ', '_')}_{timestamp}.json"
            file_path = os.path.join(self.qa_storage_dir, filename)
            
            # Prepare data for saving
            save_data = {
                "metadata": {
                    "pipeline_run_id": pipeline_id,
                    "missing_topic": missing_topic,
                    "source_document": selected_doc.get('file_name', 'unknown'),
                    "document_type": selected_doc.get('file_type', 'unknown'),
                    "document_relevance_score": selected_doc.get('relevance_score', 0.0),
                    "generation_timestamp": timestamp,
                    "generation_method": self.model_name,
                    "total_pairs": len(qa_pairs)
                },
                "qa_pairs": qa_pairs,
                "quality_metrics": {"total_pairs": len(qa_pairs)}
            }
            
            # Save to file
            with open(file_path, 'w', encoding='utf-8') as f:
                json.dump(save_data, f, indent=2, ensure_ascii=False)
            
            logger.info(f"💾 Q&A pairs saved to: {file_path}")
            return file_path
            
        except Exception as e:
            logger.error(f"❌ Failed to save Q&A pairs: {str(e)}")
            return ""