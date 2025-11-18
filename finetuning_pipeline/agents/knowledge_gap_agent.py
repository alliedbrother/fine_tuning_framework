"""
Knowledge Gap Analysis Agent
Analyzes existing queries to identify the most critical knowledge gaps
"""

import logging
from typing import Dict, List, Any
from collections import Counter
from django.db.models import Count, Q
from asgiref.sync import sync_to_async
from query_system.models import Query
from query_system.gemini_evaluator import GeminiEvaluator

logger = logging.getLogger(__name__)


class KnowledgeGapAgent:
    """Agent responsible for analyzing knowledge gaps and identifying priority domains"""
    
    def __init__(self):
        self.gemini_evaluator = GeminiEvaluator()
    
    async def analyze_gaps(self, state: Dict[str, Any]) -> Dict[str, Any]:
        """
        Analyze knowledge gaps from existing queries and identify the top domain for improvement
        
        Args:
            state: Current pipeline state
            
        Returns:
            Dict containing gap analysis results
        """
        try:
            logger.info("📊 Starting knowledge gap analysis...")
            
            # Step 1: Fetch queries with knowledge gaps
            gap_queries = await self._fetch_gap_queries()
            
            if not gap_queries:
                return {
                    "status": "no_gaps",
                    "message": "No knowledge gaps found in existing queries",
                    "top_domain": "general",
                    "gap_severity": 0.0,
                    "affected_queries": 0,
                    "reasoning": "No queries with identified knowledge gaps"
                }
            
            # Step 2: Aggregate missing topics
            topic_analysis = self._aggregate_missing_topics(gap_queries)
            
            # Step 3: Use Gemini to consolidate and prioritize
            if self.gemini_evaluator.is_available():
                consolidated_analysis = await self._gemini_consolidate_topics(topic_analysis, gap_queries)
            else:
                consolidated_analysis = self._fallback_topic_analysis(topic_analysis)
            
            # Step 4: Calculate additional metrics
            result = self._calculate_gap_metrics(consolidated_analysis, gap_queries)
            
            logger.info(f"✅ Knowledge gap analysis completed: {result['top_domain']} (severity: {result['gap_severity']:.2f})")
            
            return result
            
        except Exception as e:
            logger.error(f"❌ Knowledge gap analysis failed: {str(e)}")
            raise
    
    async def _fetch_gap_queries(self) -> List[Query]:
        """Fetch queries that have identified knowledge gaps"""
        try:
            # Get queries with missing topics or low confidence scores
            @sync_to_async
            def get_gap_queries():
                return list(Query.objects.filter(
                    Q(missing_topic__isnull=False) & ~Q(missing_topic='') |
                    Q(confidence_score__lt=0.5) |
                    Q(gap_type__isnull=False) & ~Q(gap_type='')
                ).order_by('-created_at')[:100])  # Limit to recent 100 queries
            
            gap_queries = await get_gap_queries()
            
            logger.info(f"📈 Found {len(gap_queries)} queries with knowledge gaps")
            return gap_queries
            
        except Exception as e:
            logger.error(f"❌ Failed to fetch gap queries: {str(e)}")
            return []
    
    def _aggregate_missing_topics(self, gap_queries: List[Query]) -> Dict[str, Any]:
        """Aggregate and count missing topics"""
        try:
            # Count missing topics
            missing_topics = []
            topic_queries = {}
            
            for query in gap_queries:
                topic = query.missing_topic
                if topic and topic.strip() and topic.lower() not in ['unknown', 'n/a', 'none']:
                    clean_topic = topic.strip().lower()
                    missing_topics.append(clean_topic)
                    
                    if clean_topic not in topic_queries:
                        topic_queries[clean_topic] = []
                    topic_queries[clean_topic].append({
                        'question': query.question,
                        'confidence': query.confidence_score or 0.0,
                        'created_at': query.created_at.isoformat()
                    })
            
            # Count frequencies
            topic_counts = Counter(missing_topics)
            
            # Prepare analysis data
            analysis = {
                'total_gap_queries': len(gap_queries),
                'unique_topics': len(topic_counts),
                'topic_frequencies': dict(topic_counts.most_common(10)),
                'topic_queries': topic_queries,
                'most_common_topic': topic_counts.most_common(1)[0] if topic_counts else ('general', 1)
            }
            
            logger.info(f"📊 Topic analysis: {analysis['unique_topics']} unique topics, top: {analysis['most_common_topic'][0]}")
            
            return analysis
            
        except Exception as e:
            logger.error(f"❌ Failed to aggregate topics: {str(e)}")
            return {'total_gap_queries': 0, 'unique_topics': 0, 'topic_frequencies': {}}
    
    async def _gemini_consolidate_topics(self, topic_analysis: Dict, gap_queries: List[Query]) -> Dict[str, Any]:
        """Use Gemini to consolidate and prioritize topics"""
        try:
            # Prepare data for Gemini analysis
            prompt = self._create_consolidation_prompt(topic_analysis, gap_queries)
            
            # Call Gemini for analysis
            response = await self.gemini_evaluator.model.generate_content_async(prompt)
            
            # Parse Gemini response (expecting JSON, possibly wrapped in markdown)
            import json
            try:
                response_text = response.text.strip()
                
                # Check if response is wrapped in markdown code blocks
                if response_text.startswith('```json') and response_text.endswith('```'):
                    # Extract JSON from markdown code blocks
                    json_text = response_text[7:-3].strip()  # Remove ```json and ```
                elif response_text.startswith('```') and response_text.endswith('```'):
                    # Extract from generic code blocks
                    json_text = response_text[3:-3].strip()
                elif '{' in response_text and '}' in response_text:
                    # Extract JSON part from response
                    start = response_text.find('{')
                    end = response_text.rfind('}') + 1
                    json_text = response_text[start:end]
                else:
                    json_text = response_text
                
                result = json.loads(json_text)
                logger.info("✅ Successfully parsed Gemini JSON response")
                
            except json.JSONDecodeError as e:
                # Fallback if JSON parsing fails
                logger.warning(f"⚠️ Gemini response was not valid JSON: {e}")
                logger.warning(f"Raw response: '{response.text[:200]}...'")
                return self._fallback_topic_analysis(topic_analysis)
            
            # Validate and enhance result
            consolidated = {
                'primary_domain': result.get('primary_domain', topic_analysis['most_common_topic'][0]),
                'severity_score': float(result.get('severity_score', 0.5)),
                'consolidation_reasoning': result.get('reasoning', 'Gemini analysis'),
                'related_topics': result.get('related_topics', []),
                'improvement_priority': result.get('priority', 'medium'),
                'estimated_impact': result.get('estimated_impact', 'moderate')
            }
            
            logger.info(f"🧠 Gemini consolidation: {consolidated['primary_domain']} (priority: {consolidated['improvement_priority']})")
            
            return consolidated
            
        except Exception as e:
            logger.error(f"❌ Gemini consolidation failed: {str(e)}")
            return self._fallback_topic_analysis(topic_analysis)
    
    def _create_consolidation_prompt(self, topic_analysis: Dict, gap_queries: List[Query]) -> str:
        """Create prompt for Gemini topic consolidation"""
        
        top_topics = list(topic_analysis['topic_frequencies'].items())[:5]
        
        prompt = f"""
You are an AI assistant helping to prioritize knowledge gaps for model improvement.

ANALYSIS DATA:
- Total queries with gaps: {topic_analysis['total_gap_queries']}
- Unique missing topics: {topic_analysis['unique_topics']}
- Top missing topics: {top_topics}

SAMPLE QUESTIONS WITH GAPS:
"""
        
        # Add sample questions for context
        for i, query in enumerate(gap_queries[:5]):
            prompt += f"{i+1}. Question: {query.question}\n"
            prompt += f"   Missing Topic: {query.missing_topic}\n"
            prompt += f"   Confidence: {query.confidence_score or 0.0:.2f}\n\n"
        
        prompt += """
TASK:
Analyze the knowledge gaps and identify the single most critical domain that should be prioritized for model improvement.

Respond with JSON in this exact format:
{
    "primary_domain": "single most critical domain (1-2 words)",
    "severity_score": 0.8,
    "reasoning": "explanation of why this domain is most critical",
    "related_topics": ["topic1", "topic2"],
    "priority": "high/medium/low",
    "estimated_impact": "high/moderate/low"
}

Consider:
1. Frequency of the gap (how often it appears)
2. Impact on user experience
3. Feasibility of improvement
4. Domain coherence (related topics that can be improved together)
"""
        
        return prompt
    
    def _fallback_topic_analysis(self, topic_analysis: Dict) -> Dict[str, Any]:
        """Fallback analysis when Gemini is not available"""
        
        most_common = topic_analysis['most_common_topic']
        frequency = most_common[1]
        total_queries = topic_analysis['total_gap_queries']
        
        severity_score = min(frequency / max(total_queries, 1), 1.0)
        
        return {
            'primary_domain': most_common[0],
            'severity_score': severity_score,
            'consolidation_reasoning': f'Most frequent missing topic ({frequency} occurrences)',
            'related_topics': list(topic_analysis['topic_frequencies'].keys())[:3],
            'improvement_priority': 'high' if severity_score > 0.7 else 'medium' if severity_score > 0.4 else 'low',
            'estimated_impact': 'moderate'
        }
    
    def _calculate_gap_metrics(self, consolidated_analysis: Dict, gap_queries: List[Query]) -> Dict[str, Any]:
        """Calculate additional metrics for the gap analysis"""
        
        primary_domain = consolidated_analysis['primary_domain']
        
        # Count queries related to primary domain
        related_queries = [
            q for q in gap_queries 
            if q.missing_topic and primary_domain.lower() in q.missing_topic.lower()
        ]
        
        # Calculate average confidence for related queries
        if related_queries:
            avg_confidence = sum(q.confidence_score or 0.0 for q in related_queries) / len(related_queries)
        else:
            avg_confidence = 0.0
        
        return {
            'status': 'success',
            'top_domain': primary_domain,
            'gap_severity': consolidated_analysis['severity_score'],
            'affected_queries': len(related_queries),
            'total_gap_queries': len(gap_queries),
            'average_confidence': avg_confidence,
            'reasoning': consolidated_analysis['consolidation_reasoning'],
            'improvement_priority': consolidated_analysis['improvement_priority'],
            'estimated_impact': consolidated_analysis['estimated_impact'],
            'related_topics': consolidated_analysis['related_topics'],
            'analysis_timestamp': logger.name,  # Placeholder for timestamp
            'sample_questions': [q.question for q in related_queries[:3]]
        }
