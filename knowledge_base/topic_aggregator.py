"""
Simple topic aggregator that uses existing missing_topic data from Query model.

Instead of running expensive Gemini analysis, this simply aggregates and ranks
the missing topics that Gemini already identified during query evaluation.
"""

import logging
from typing import Dict, List, Any
from collections import Counter, defaultdict
from django.db.models import Q, Count, Avg

logger = logging.getLogger(__name__)


class TopicAggregator:
    """Aggregates and ranks missing topics from query evaluations."""

    def _group_similar_topics(self, topics: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Group similar topics under umbrella categories.

        For example:
        - "Chess Rules", "Chess Openings", "Chess Strategy" -> "Chess" umbrella
        - "Basketball Rules", "Basketball History" -> "Basketball" umbrella
        """
        from difflib import SequenceMatcher

        # First pass: identify potential umbrellas by looking at topic prefixes
        umbrella_groups = defaultdict(list)

        for topic in topics:
            topic_name = topic['name']

            # Extract potential umbrella (first part before dash or first 1-2 words)
            if ' - ' in topic_name:
                # Format: "Chess - Rules" -> umbrella: "Chess"
                umbrella = topic_name.split(' - ')[0].strip()
                subtopic = topic_name.split(' - ', 1)[1].strip()
            else:
                # Look for first significant word (2+ chars)
                words = topic_name.split()
                if len(words) >= 2:
                    umbrella = words[0]
                    subtopic = ' '.join(words[1:])
                else:
                    umbrella = topic_name
                    subtopic = topic_name

            # Skip generic umbrellas
            if umbrella.lower() in ['general', 'knowledge', 'information', 'topic']:
                continue

            umbrella_groups[umbrella].append({
                **topic,
                'subtopic': subtopic,
                'original_name': topic_name
            })

        # Second pass: merge umbrellas with high similarity
        merged_umbrellas = {}
        umbrella_names = list(umbrella_groups.keys())

        for i, umbrella1 in enumerate(umbrella_names):
            if umbrella1 in merged_umbrellas:
                continue

            merged_umbrellas[umbrella1] = umbrella1

            for umbrella2 in umbrella_names[i+1:]:
                if umbrella2 in merged_umbrellas:
                    continue

                # Check similarity
                similarity = SequenceMatcher(None, umbrella1.lower(), umbrella2.lower()).ratio()
                if similarity > 0.7:  # 70% similar
                    merged_umbrellas[umbrella2] = umbrella1

        # Third pass: create final grouped topics
        final_groups = defaultdict(list)
        for umbrella, topics_list in umbrella_groups.items():
            canonical_umbrella = merged_umbrellas.get(umbrella, umbrella)
            final_groups[canonical_umbrella].extend(topics_list)

        # Fourth pass: create unified topic entries
        grouped_topics = []

        for umbrella, topics_list in final_groups.items():
            if len(topics_list) == 1:
                # Single topic - no need for umbrella
                grouped_topics.append(topics_list[0])
            else:
                # Multiple topics - create umbrella with subtopics
                total_query_count = sum(t['query_count'] for t in topics_list)
                avg_confidence = sum(t['avg_confidence'] * t['query_count'] for t in topics_list) / total_query_count

                # Recalculate priority for umbrella
                frequency_score = min(total_query_count / 5, 1.0)
                severity_score = 1.0 - avg_confidence
                priority_score = (frequency_score * 0.6) + (severity_score * 0.4)

                if priority_score >= 0.75:
                    priority = 'critical'
                elif priority_score >= 0.55:
                    priority = 'high'
                elif priority_score >= 0.35:
                    priority = 'medium'
                else:
                    priority = 'low'

                # Combine sample questions from all subtopics
                all_sample_questions = []
                for t in topics_list:
                    all_sample_questions.extend(t.get('sample_questions', []))

                subtopics_info = [
                    f"{t['subtopic']} ({t['query_count']} questions)"
                    for t in topics_list
                ]

                grouped_topics.append({
                    'name': umbrella,
                    'domain': topics_list[0]['domain'],
                    'subdomain': ', '.join([t['subtopic'] for t in topics_list]),
                    'query_count': total_query_count,
                    'avg_confidence': round(avg_confidence, 3),
                    'priority': priority,
                    'priority_score': round(priority_score, 3),
                    'gap_type': topics_list[0].get('gap_type', ''),
                    'sample_questions': all_sample_questions[:5],
                    'query_ids': [qid for t in topics_list for qid in t['query_ids']],
                    'subtopics': subtopics_info,
                    'is_umbrella': True
                })

        return grouped_topics

    def aggregate_missing_topics(self) -> Dict[str, Any]:
        """
        Aggregate missing topics from Query records and rank them by importance.

        Returns:
            Dict with aggregated topics, rankings, and metadata
        """
        from query_system.models import Query

        logger.info("🔍 Aggregating missing topics from query evaluations...")

        # Get all queries with missing topics (knowledge gaps)
        queries_with_gaps = Query.objects.filter(
            Q(missing_topic__isnull=False) & ~Q(missing_topic='')
        ).values(
            'id', 'question', 'missing_topic', 'gap_type',
            'confidence_score', 'relevance_score', 'created_at'
        )

        if not queries_with_gaps:
            return {
                'status': 'success',
                'topics': [],
                'message': 'No knowledge gaps found. All queries answered successfully!'
            }

        # Group by missing_topic
        topic_groups = defaultdict(list)
        for query in queries_with_gaps:
            topic_name = query['missing_topic'].strip()
            if topic_name:
                topic_groups[topic_name].append(query)

        logger.info(f"📊 Found {len(topic_groups)} unique missing topics")

        # Build topic summaries with rankings
        topics_list = []

        for topic_name, queries in topic_groups.items():
            # Calculate metrics
            query_count = len(queries)

            # Average confidence score (lower = more critical)
            avg_confidence = sum(q.get('confidence_score', 0) or 0 for q in queries) / query_count

            # Calculate priority based on:
            # 1. Number of questions (more = higher priority)
            # 2. Low confidence scores (lower = higher priority)
            # 3. Recent questions (more recent = higher priority)

            # Priority score: higher is more important
            frequency_score = min(query_count / 5, 1.0)  # Normalize to 0-1, cap at 5 questions
            severity_score = 1.0 - avg_confidence  # Lower confidence = higher severity
            priority_score = (frequency_score * 0.6) + (severity_score * 0.4)

            # Assign priority level
            if priority_score >= 0.75:
                priority = 'critical'
            elif priority_score >= 0.55:
                priority = 'high'
            elif priority_score >= 0.35:
                priority = 'medium'
            else:
                priority = 'low'

            # Extract domain from topic name (e.g., "Medical - Diabetes" -> "Medical")
            domain = topic_name.split('-')[0].strip() if '-' in topic_name else ''
            subdomain = topic_name.split('-')[1].strip() if '-' in topic_name else topic_name

            # Skip if domain is generic
            if domain.lower() in ['general', 'knowledge', 'information']:
                domain = ''

            # Get sample questions
            sample_questions = [q['question'] for q in queries[:5]]

            # Get gap types
            gap_types = [q.get('gap_type', '') for q in queries if q.get('gap_type')]
            most_common_gap_type = Counter(gap_types).most_common(1)[0][0] if gap_types else ''

            topics_list.append({
                'name': topic_name,
                'domain': domain,
                'subdomain': subdomain,
                'query_count': query_count,
                'avg_confidence': round(avg_confidence, 3),
                'priority': priority,
                'priority_score': round(priority_score, 3),
                'gap_type': most_common_gap_type,
                'sample_questions': sample_questions,
                'query_ids': [q['id'] for q in queries]
            })

        # Group similar topics under umbrellas
        grouped_topics = self._group_similar_topics(topics_list)

        # Sort by priority score (highest first)
        grouped_topics.sort(key=lambda x: x['priority_score'], reverse=True)

        logger.info(f"✅ Aggregated {len(topics_list)} topics into {len(grouped_topics)} groups, sorted by priority")

        return {
            'status': 'success',
            'topics': grouped_topics,
            'total_topics': len(grouped_topics),
            'total_queries_with_gaps': sum(len(queries) for queries in topic_groups.values())
        }

    def match_topics_to_documents(self, topics: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Match aggregated topics to existing documents using simple keyword matching.

        Args:
            topics: List of aggregated topic dictionaries

        Returns:
            Topics with matched documents added
        """
        from knowledge_base.models import Document
        from django.db.models import Q

        logger.info("🔗 Matching topics to documents...")

        documents = list(Document.objects.filter(status='processed').values('id', 'title', 'file'))

        if not documents:
            logger.warning("No processed documents found in database")
            return topics

        for topic in topics:
            topic_keywords = topic['name'].lower().split()
            matched_docs = []

            for doc in documents:
                doc_title_lower = doc['title'].lower()

                # Simple keyword matching - check if any topic keyword appears in document title
                matches = sum(1 for keyword in topic_keywords if keyword in doc_title_lower)
                relevance = matches / len(topic_keywords) if topic_keywords else 0

                if relevance > 0.3:  # At least 30% keyword match
                    matched_docs.append({
                        'id': doc['id'],
                        'title': doc['title'],
                        'relevance_score': round(relevance, 2),
                        'reasoning': f"Matches {matches}/{len(topic_keywords)} keywords from topic"
                    })

            # Sort by relevance
            matched_docs.sort(key=lambda x: x['relevance_score'], reverse=True)
            topic['matched_documents'] = matched_docs[:5]  # Top 5 matches

        logger.info(f"✅ Matched documents for {len([t for t in topics if t.get('matched_documents')])} topics")

        return topics
