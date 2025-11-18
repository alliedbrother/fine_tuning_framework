"""
Gemini-based semantic topic analyzer for intelligent, actionable topic discovery.

This module replaces BERTopic with Gemini's semantic understanding to create
knowledge-domain-specific topics that directly map to documents and fine-tuning needs.
"""

import logging
import json
from typing import List, Dict, Any, Optional
from collections import defaultdict

from google import genai
from google.genai import types

logger = logging.getLogger(__name__)


class GeminiTopicAnalyzer:
    """
    Uses Gemini to analyze questions and extract semantic, knowledge-domain-based topics
    that are actionable for document selection and fine-tuning.
    """

    def __init__(self, api_key: str):
        """
        Initialize Gemini topic analyzer.

        Args:
            api_key: Gemini API key
        """
        self.client = genai.Client(api_key=api_key)
        self.model_name = "gemini-2.0-flash-exp"

    def analyze_questions_batch(self, questions: List[str], batch_size: int = 20) -> Dict[str, Any]:
        """
        Analyze a batch of questions to extract semantic topics using Gemini.

        Args:
            questions: List of user questions
            batch_size: Number of questions to analyze per Gemini call

        Returns:
            Dict with topics, document suggestions, and metadata
        """
        if not questions:
            return {
                'status': 'error',
                'message': 'No questions provided',
                'topics': []
            }

        logger.info(f"🔍 Analyzing {len(questions)} questions with Gemini semantic clustering")

        all_topics = {}  # topic_name -> topic_data
        question_assignments = {}  # question_idx -> topic_name

        # Process questions in batches
        for i in range(0, len(questions), batch_size):
            batch = questions[i:i + batch_size]
            batch_start_idx = i

            try:
                batch_result = self._analyze_batch_with_gemini(batch, batch_start_idx)

                # Merge topics from this batch
                for topic_name, topic_data in batch_result['topics'].items():
                    if topic_name in all_topics:
                        # Merge with existing topic
                        all_topics[topic_name]['questions'].extend(topic_data['questions'])
                        all_topics[topic_name]['question_indices'].extend(topic_data['question_indices'])
                        all_topics[topic_name]['size'] = len(all_topics[topic_name]['questions'])

                        # Merge keywords (keep unique)
                        existing_keywords = set(all_topics[topic_name]['keywords'])
                        existing_keywords.update(topic_data['keywords'])
                        all_topics[topic_name]['keywords'] = list(existing_keywords)[:10]  # Keep top 10
                    else:
                        all_topics[topic_name] = topic_data

                # Merge question assignments
                question_assignments.update(batch_result['question_assignments'])

            except Exception as e:
                logger.error(f"Error analyzing batch {i}-{i+batch_size}: {str(e)}")
                continue

        # Convert to list format
        topics_list = []
        for idx, (topic_name, topic_data) in enumerate(all_topics.items()):
            topics_list.append({
                'topic_id': idx,
                'name': topic_name,
                'label': topic_name,
                'domain': topic_data['domain'],
                'subdomain': topic_data['subdomain'],
                'keywords': topic_data['keywords'],
                'size': topic_data['size'],
                'priority': topic_data['priority'],
                'suggested_documents': topic_data['suggested_documents'],
                'description': topic_data['description']
            })

        logger.info(f"✅ Discovered {len(topics_list)} semantic topics")

        return {
            'status': 'success',
            'topics': topics_list,
            'question_assignments': question_assignments,
            'total_questions': len(questions),
            'total_topics': len(topics_list)
        }

    def _analyze_batch_with_gemini(self, questions: List[str], batch_start_idx: int) -> Dict[str, Any]:
        """
        Analyze a single batch of questions with Gemini.

        Args:
            questions: Batch of questions to analyze
            batch_start_idx: Starting index of this batch in the overall question list

        Returns:
            Dict with topics and question assignments for this batch
        """
        # Build Gemini prompt
        questions_formatted = "\n".join([f"{i+1}. {q}" for i, q in enumerate(questions)])

        prompt = f"""You are an expert knowledge domain analyzer. Analyze these user questions and group them into semantic, actionable knowledge topics.

**Questions to analyze:**
{questions_formatted}

**Your task:**
1. Identify distinct knowledge domains and subdomains (e.g., "Medical - Diabetes Management", "Sports - Basketball Rules")
2. Group questions into semantic topics based on the knowledge needed to answer them
3. For each topic, suggest what types of documents/resources would help answer these questions
4. Assign priority based on how critical this knowledge gap is

**Output format (valid JSON only):**
{{
  "topics": [
    {{
      "name": "Medical - Diabetes Management",
      "domain": "Medical",
      "subdomain": "Endocrinology - Diabetes",
      "description": "Questions about diabetes symptoms, treatment, and management",
      "keywords": ["diabetes", "symptoms", "insulin", "blood sugar", "treatment"],
      "priority": "high",
      "suggested_documents": ["Medical textbooks on endocrinology", "Clinical guidelines for diabetes", "Patient education materials"],
      "question_numbers": [1, 3, 7]
    }},
    {{
      "name": "Sports - Basketball Rules",
      "domain": "Sports",
      "subdomain": "Basketball - Official Rules",
      "description": "Questions about basketball game rules and regulations",
      "keywords": ["basketball", "rules", "fouls", "scoring", "violations"],
      "priority": "medium",
      "suggested_documents": ["Official NBA rulebook", "FIBA basketball regulations", "Basketball referee handbook"],
      "question_numbers": [2, 5]
    }}
  ]
}}

**Important:**
- Create concrete, actionable topic names (not generic like "topic_0")
- Suggest specific document types that would help
- Priority should be: "critical", "high", "medium", or "low"
- Only output valid JSON, no additional text"""

        try:
            # Call Gemini
            response = self.client.models.generate_content(
                model=self.model_name,
                contents=prompt,
                config=types.GenerateContentConfig(
                    temperature=0.3,  # Lower temperature for more consistent categorization
                    top_p=0.95,
                    max_output_tokens=4096,
                )
            )

            # Parse response
            response_text = response.text.strip()

            # Remove markdown code blocks if present
            if response_text.startswith("```json"):
                response_text = response_text[7:]
            if response_text.startswith("```"):
                response_text = response_text[3:]
            if response_text.endswith("```"):
                response_text = response_text[:-3]

            response_text = response_text.strip()

            # Parse JSON
            result = json.loads(response_text)

            # Process and structure the result
            topics = {}
            question_assignments = {}

            for topic_data in result.get('topics', []):
                topic_name = topic_data['name']
                question_numbers = topic_data.get('question_numbers', [])

                # Get actual questions for this topic
                topic_questions = []
                topic_question_indices = []

                for qnum in question_numbers:
                    if 1 <= qnum <= len(questions):
                        q_idx = qnum - 1  # Convert to 0-based index
                        actual_idx = batch_start_idx + q_idx
                        topic_questions.append(questions[q_idx])
                        topic_question_indices.append(actual_idx)
                        question_assignments[actual_idx] = topic_name

                topics[topic_name] = {
                    'domain': topic_data.get('domain', 'General'),
                    'subdomain': topic_data.get('subdomain', ''),
                    'description': topic_data.get('description', ''),
                    'keywords': topic_data.get('keywords', [])[:10],
                    'priority': topic_data.get('priority', 'medium'),
                    'suggested_documents': topic_data.get('suggested_documents', []),
                    'questions': topic_questions,
                    'question_indices': topic_question_indices,
                    'size': len(topic_questions)
                }

            return {
                'topics': topics,
                'question_assignments': question_assignments
            }

        except json.JSONDecodeError as e:
            logger.error(f"Failed to parse Gemini response as JSON: {str(e)}")
            logger.error(f"Response text: {response_text[:500]}")

            # Fallback: create a single generic topic
            return self._create_fallback_topic(questions, batch_start_idx)

        except Exception as e:
            logger.error(f"Error calling Gemini: {str(e)}")
            return self._create_fallback_topic(questions, batch_start_idx)

    def _create_fallback_topic(self, questions: List[str], batch_start_idx: int) -> Dict[str, Any]:
        """Create a fallback topic when Gemini analysis fails."""
        topic_name = "General Knowledge"

        return {
            'topics': {
                topic_name: {
                    'domain': 'General',
                    'subdomain': '',
                    'description': 'Questions requiring further analysis',
                    'keywords': ['general', 'knowledge', 'questions'],
                    'priority': 'medium',
                    'suggested_documents': ['General knowledge resources'],
                    'questions': questions,
                    'question_indices': list(range(batch_start_idx, batch_start_idx + len(questions))),
                    'size': len(questions)
                }
            },
            'question_assignments': {
                i: topic_name for i in range(batch_start_idx, batch_start_idx + len(questions))
            }
        }

    def refine_topic_with_context(self, topic_name: str, questions: List[str],
                                   existing_documents: List[Dict[str, str]]) -> Dict[str, Any]:
        """
        Refine a topic by matching it with existing documents in the database.

        Args:
            topic_name: Name of the topic
            questions: Questions belonging to this topic
            existing_documents: List of documents with 'title' and 'description' fields

        Returns:
            Dict with refined topic data including document matches and relevance scores
        """
        if not existing_documents:
            return {
                'matched_documents': [],
                'relevance_scores': {}
            }

        questions_text = "\n".join([f"- {q}" for q in questions[:10]])  # Max 10 questions
        documents_text = "\n".join([
            f"{i+1}. {doc['title']}" + (f" - {doc.get('description', '')}" if doc.get('description') else "")
            for i, doc in enumerate(existing_documents[:20])  # Max 20 documents
        ])

        prompt = f"""You are analyzing a knowledge topic to find relevant documents for fine-tuning an AI model.

**Topic:** {topic_name}

**Questions in this topic:**
{questions_text}

**Available documents in database:**
{documents_text}

**Task:**
Identify which documents are most relevant for answering these questions.
Rate relevance from 0.0 (not relevant) to 1.0 (highly relevant).

**Output format (valid JSON only):**
{{
  "matched_documents": [
    {{"document_number": 1, "relevance_score": 0.95, "reasoning": "This document covers the exact topic"}},
    {{"document_number": 3, "relevance_score": 0.80, "reasoning": "Partially relevant, covers related concepts"}}
  ],
  "missing_knowledge": "Brief description of what's still missing"
}}

Only output valid JSON, no additional text."""

        try:
            response = self.client.models.generate_content(
                model=self.model_name,
                contents=prompt,
                config=types.GenerateContentConfig(
                    temperature=0.2,
                    top_p=0.90,
                    max_output_tokens=2048,
                )
            )

            response_text = response.text.strip()

            # Clean markdown
            if response_text.startswith("```json"):
                response_text = response_text[7:]
            if response_text.startswith("```"):
                response_text = response_text[3:]
            if response_text.endswith("```"):
                response_text = response_text[:-3]

            response_text = response_text.strip()

            result = json.loads(response_text)

            # Map document numbers to actual documents
            matched_documents = []
            relevance_scores = {}

            for match in result.get('matched_documents', []):
                doc_num = match['document_number']
                if 1 <= doc_num <= len(existing_documents):
                    doc = existing_documents[doc_num - 1]
                    relevance_score = match['relevance_score']

                    matched_documents.append({
                        'document_id': doc.get('id'),
                        'document_title': doc['title'],
                        'relevance_score': relevance_score,
                        'reasoning': match.get('reasoning', '')
                    })

                    if doc.get('id'):
                        relevance_scores[doc['id']] = relevance_score

            return {
                'matched_documents': matched_documents,
                'relevance_scores': relevance_scores,
                'missing_knowledge': result.get('missing_knowledge', '')
            }

        except Exception as e:
            logger.error(f"Error refining topic: {str(e)}")
            return {
                'matched_documents': [],
                'relevance_scores': {},
                'missing_knowledge': ''
            }
