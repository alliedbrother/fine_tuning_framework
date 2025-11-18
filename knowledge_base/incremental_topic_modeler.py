"""
Incremental topic modeling system for self-evolving topic discovery.

This module provides intelligent, scalable topic modeling that:
- Quickly assigns new questions to existing topics using embeddings
- Creates new topics when questions don't match existing ones
- Automatically triggers BERTopic refresh when unassigned questions accumulate
- Evolves topics by merging similar ones, splitting large ones, and retiring stale ones
"""

import logging
import numpy as np
from typing import List, Dict, Any, Optional, Tuple
from datetime import timedelta
from django.utils import timezone
from django.db import transaction, models
from django.db.models import Count, Q

from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

from query_system.models import Query, TopicCluster, QueryTopicAssignment
from knowledge_base.models import TopicModelingRun
from knowledge_base.topic_modeler import topics_from_sentences

logger = logging.getLogger(__name__)


class IncrementalTopicModeler:
    """Handles incremental topic modeling with smart assignment and evolution."""

    def __init__(self, similarity_threshold: float = 0.75, unassigned_threshold: int = 15):
        """
        Initialize the incremental topic modeler.

        Args:
            similarity_threshold: Minimum cosine similarity to assign to existing topic (default 0.75)
            unassigned_threshold: Number of unassigned questions before triggering full BERTopic (default 15)
        """
        self.similarity_threshold = similarity_threshold
        self.unassigned_threshold = unassigned_threshold
        self.embedding_model = None

    def _get_embedding_model(self) -> SentenceTransformer:
        """Lazy load the embedding model."""
        if self.embedding_model is None:
            logger.info("Loading SentenceTransformer model for incremental topic modeling")
            self.embedding_model = SentenceTransformer('all-MiniLM-L6-v2')
        return self.embedding_model

    def _calculate_embedding(self, text: str) -> np.ndarray:
        """Calculate embedding for a single text."""
        model = self._get_embedding_model()
        return model.encode([text])[0]

    def _update_topic_centroid(self, topic: TopicCluster) -> None:
        """Recalculate and update the centroid embedding for a topic."""
        # Get all questions assigned to this topic
        assignments = QueryTopicAssignment.objects.filter(topic=topic).select_related('query')

        if not assignments.exists():
            topic.embedding_centroid = None
            topic.save()
            return

        # Calculate average embedding
        embeddings = []
        for assignment in assignments:
            if assignment.query.question:
                embedding = self._calculate_embedding(assignment.query.question)
                embeddings.append(embedding)

        if embeddings:
            centroid = np.mean(embeddings, axis=0).tolist()
            topic.embedding_centroid = centroid
            topic.query_count = len(embeddings)
            topic.save()
            logger.info(f"Updated centroid for topic '{topic.name}' with {len(embeddings)} questions")

    def _find_best_matching_topic(self, question: str) -> Tuple[Optional[TopicCluster], float]:
        """
        Find the best matching topic for a question using embedding similarity.

        Returns:
            Tuple of (best_topic, similarity_score) or (None, 0.0) if no good match
        """
        # Get all active topics with centroids
        active_topics = TopicCluster.objects.filter(
            is_active=True,
            embedding_centroid__isnull=False
        )

        if not active_topics.exists():
            return None, 0.0

        # Calculate question embedding
        question_embedding = self._calculate_embedding(question)

        # Find best matching topic
        best_topic = None
        best_similarity = 0.0

        for topic in active_topics:
            topic_centroid = np.array(topic.embedding_centroid)
            similarity = cosine_similarity([question_embedding], [topic_centroid])[0][0]

            if similarity > best_similarity:
                best_similarity = similarity
                best_topic = topic

        return best_topic, best_similarity

    def assign_question_to_topic(self, query: Query) -> Dict[str, Any]:
        """
        Assign a single question to the best matching topic.

        Returns:
            Dict with 'assigned', 'topic', 'similarity', 'method'
        """
        if query.is_topic_processed:
            return {
                'assigned': True,
                'topic': None,
                'similarity': None,
                'method': 'already_processed',
                'message': 'Question already processed'
            }

        best_topic, similarity = self._find_best_matching_topic(query.question)

        if best_topic and similarity >= self.similarity_threshold:
            # Assign to existing topic
            with transaction.atomic():
                QueryTopicAssignment.objects.get_or_create(
                    query=query,
                    topic=best_topic,
                    defaults={'assignment_confidence': similarity}
                )

                query.is_topic_processed = True
                query.topic_assigned_at = timezone.now()
                query.topic_assignment_method = 'embedding_similarity'
                query.save()

                best_topic.last_question_at = timezone.now()
                best_topic.query_count = QueryTopicAssignment.objects.filter(topic=best_topic).count()
                best_topic.save()

                # Update centroid incrementally
                self._update_topic_centroid(best_topic)

            logger.info(f"Assigned query {query.id} to topic '{best_topic.name}' (similarity: {similarity:.3f})")

            return {
                'assigned': True,
                'topic': best_topic.name,
                'topic_id': best_topic.id,
                'similarity': float(similarity),
                'method': 'embedding_similarity'
            }
        else:
            # Could not assign - mark as unassigned
            query.is_topic_processed = False
            query.save()

            logger.info(f"Could not assign query {query.id} (best similarity: {similarity:.3f})")

            return {
                'assigned': False,
                'topic': None,
                'similarity': float(similarity) if best_topic else 0.0,
                'method': 'unassigned'
            }

    def process_unprocessed_questions(self) -> Dict[str, Any]:
        """
        Process all unprocessed questions incrementally.

        Returns:
            Dict with statistics about the processing run
        """
        # Create a new run record
        run = TopicModelingRun.objects.create(
            run_type='incremental',
            similarity_threshold=self.similarity_threshold
        )

        try:
            # Get all unprocessed questions
            unprocessed_queries = Query.objects.filter(is_topic_processed=False).order_by('created_at')
            total_unprocessed = unprocessed_queries.count()

            logger.info(f"Processing {total_unprocessed} unprocessed questions")

            assigned_count = 0
            unassigned_count = 0

            for query in unprocessed_queries:
                result = self.assign_question_to_topic(query)

                if result['assigned']:
                    assigned_count += 1
                else:
                    unassigned_count += 1

            # Update run statistics
            run.questions_processed = total_unprocessed
            run.questions_assigned = assigned_count
            run.questions_unassigned = unassigned_count
            run.total_active_topics = TopicCluster.objects.filter(is_active=True).count()
            run.mark_completed()

            # Check if we need to trigger full BERTopic refresh
            should_refresh = unassigned_count >= self.unassigned_threshold

            result = {
                'status': 'success',
                'questions_processed': total_unprocessed,
                'questions_assigned': assigned_count,
                'questions_unassigned': unassigned_count,
                'should_trigger_full_refresh': should_refresh,
                'run_id': run.id
            }

            logger.info(f"Incremental processing complete: {assigned_count} assigned, {unassigned_count} unassigned")

            return result

        except Exception as e:
            logger.error(f"Error in incremental processing: {str(e)}")
            run.mark_failed(str(e))
            raise

    def run_full_bertopic_on_unassigned(self) -> Dict[str, Any]:
        """
        Run full BERTopic analysis on unassigned questions to discover new topics.

        Returns:
            Dict with statistics about new topics discovered
        """
        # Create a new run record
        run = TopicModelingRun.objects.create(
            run_type='full_bertopic',
            similarity_threshold=self.similarity_threshold,
            min_topic_size=3
        )

        try:
            # Get all unassigned questions
            unassigned_queries = Query.objects.filter(is_topic_processed=False).order_by('created_at')
            unassigned_count = unassigned_queries.count()

            if unassigned_count == 0:
                run.mark_completed()
                return {
                    'status': 'success',
                    'message': 'No unassigned questions to process',
                    'new_topics_created': 0
                }

            logger.info(f"Running full BERTopic on {unassigned_count} unassigned questions")

            # Extract questions
            questions = [q.question for q in unassigned_queries]

            # Run BERTopic
            result = topics_from_sentences(
                questions,
                min_topic_size=3,
                nr_topics='auto',
                top_n_words=10,
                max_sentences=1000
            )

            if result['meta'].get('topic_count', 0) == 0:
                run.mark_completed()
                return {
                    'status': 'success',
                    'message': 'No new topics discovered',
                    'new_topics_created': 0
                }

            # Get the highest existing cluster_id
            max_cluster_id = TopicCluster.objects.aggregate(
                max_id=models.Max('cluster_id')
            )['max_id'] or -1

            # Create new topics
            new_topics_created = 0
            topic_id_mapping = {}  # Maps BERTopic topic_id to TopicCluster instance

            for topic_data in result['topics']:
                new_cluster_id = max_cluster_id + 1 + new_topics_created

                topic_cluster = TopicCluster.objects.create(
                    name=topic_data['label'],
                    description=f"Topic discovered from {topic_data['size']} questions",
                    keywords=topic_data['keywords'],
                    cluster_id=new_cluster_id,
                    confidence_score=0.8,
                    query_count=0,  # Will be updated when questions are assigned
                    is_active=True
                )

                topic_id_mapping[topic_data['topic_id']] = topic_cluster
                new_topics_created += 1

            # Assign questions to new topics using embeddings
            assigned_count = 0
            for query in unassigned_queries:
                result = self.assign_question_to_topic(query)
                if result['assigned']:
                    assigned_count += 1

            # Update run statistics
            run.questions_processed = unassigned_count
            run.questions_assigned = assigned_count
            run.questions_unassigned = unassigned_count - assigned_count
            run.new_topics_created = new_topics_created
            run.total_active_topics = TopicCluster.objects.filter(is_active=True).count()
            run.mark_completed()

            logger.info(f"Full BERTopic complete: {new_topics_created} new topics, {assigned_count} questions assigned")

            return {
                'status': 'success',
                'new_topics_created': new_topics_created,
                'questions_assigned': assigned_count,
                'questions_unassigned': unassigned_count - assigned_count,
                'run_id': run.id
            }

        except Exception as e:
            logger.error(f"Error in full BERTopic analysis: {str(e)}")
            run.mark_failed(str(e))
            raise

    def merge_similar_topics(self, similarity_threshold: float = 0.85) -> int:
        """
        Merge topics that are too similar based on embedding similarity.

        Returns:
            Number of topics merged
        """
        from django.db import models

        active_topics = list(TopicCluster.objects.filter(
            is_active=True,
            embedding_centroid__isnull=False
        ))

        if len(active_topics) < 2:
            return 0

        merged_count = 0
        topics_to_merge = set()

        # Find similar topic pairs
        for i, topic1 in enumerate(active_topics):
            if topic1.id in topics_to_merge:
                continue

            centroid1 = np.array(topic1.embedding_centroid)

            for topic2 in active_topics[i+1:]:
                if topic2.id in topics_to_merge:
                    continue

                centroid2 = np.array(topic2.embedding_centroid)
                similarity = cosine_similarity([centroid1], [centroid2])[0][0]

                if similarity >= similarity_threshold:
                    # Merge topic2 into topic1 (keep the one with more questions)
                    if topic2.query_count > topic1.query_count:
                        topic1, topic2 = topic2, topic1

                    logger.info(f"Merging topic '{topic2.name}' into '{topic1.name}' (similarity: {similarity:.3f})")

                    with transaction.atomic():
                        # Reassign all questions from topic2 to topic1
                        QueryTopicAssignment.objects.filter(topic=topic2).update(topic=topic1)

                        # Mark topic2 as inactive
                        topic2.is_active = False
                        topic2.parent_topic = topic1
                        topic2.save()

                        # Update topic1 centroid and count
                        self._update_topic_centroid(topic1)

                    topics_to_merge.add(topic2.id)
                    merged_count += 1

        return merged_count

    def split_large_topics(self, min_size_for_split: int = 50) -> int:
        """
        Split large topics that show subclusters.

        Returns:
            Number of topics split
        """
        from django.db import models

        large_topics = TopicCluster.objects.filter(
            is_active=True,
            query_count__gte=min_size_for_split
        )

        split_count = 0

        for topic in large_topics:
            # Get all questions in this topic
            assignments = QueryTopicAssignment.objects.filter(topic=topic).select_related('query')
            questions = [a.query.question for a in assignments if a.query.question]

            if len(questions) < min_size_for_split:
                continue

            # Run mini-BERTopic on this topic's questions
            try:
                result = topics_from_sentences(
                    questions,
                    min_topic_size=max(3, len(questions) // 5),
                    nr_topics='auto',
                    top_n_words=10,
                    max_sentences=1000
                )

                # If we found multiple topics, split
                if result['meta'].get('topic_count', 0) > 1:
                    logger.info(f"Splitting topic '{topic.name}' into {result['meta']['topic_count']} subtopics")

                    # Get the highest existing cluster_id
                    max_cluster_id = TopicCluster.objects.aggregate(
                        max_id=models.Max('cluster_id')
                    )['max_id'] or -1

                    # Create new subtopics
                    for i, topic_data in enumerate(result['topics']):
                        new_cluster_id = max_cluster_id + 1 + i

                        subtopic = TopicCluster.objects.create(
                            name=f"{topic.name} - {topic_data['label']}",
                            description=f"Subtopic split from '{topic.name}'",
                            keywords=topic_data['keywords'],
                            cluster_id=new_cluster_id,
                            confidence_score=0.75,
                            parent_topic=topic,
                            is_active=True
                        )

                    # Mark original topic as inactive (it's been split)
                    topic.is_active = False
                    topic.save()

                    # Reassign questions to new subtopics
                    for query in Query.objects.filter(id__in=[a.query.id for a in assignments]):
                        query.is_topic_processed = False
                        query.save()

                    # Assign questions to subtopics
                    for query in Query.objects.filter(id__in=[a.query.id for a in assignments]):
                        self.assign_question_to_topic(query)

                    split_count += 1

            except Exception as e:
                logger.error(f"Error splitting topic '{topic.name}': {str(e)}")
                continue

        return split_count

    def retire_stale_topics(self, days_inactive: int = 30) -> int:
        """
        Mark topics as inactive if they haven't received questions recently.

        Returns:
            Number of topics retired
        """
        cutoff_date = timezone.now() - timedelta(days=days_inactive)

        stale_topics = TopicCluster.objects.filter(
            is_active=True,
            last_question_at__lt=cutoff_date
        )

        retired_count = stale_topics.count()

        if retired_count > 0:
            stale_topics.update(is_active=False)
            logger.info(f"Retired {retired_count} stale topics (inactive for {days_inactive}+ days)")

        return retired_count

    def evolve_topics(self) -> Dict[str, Any]:
        """
        Run all topic evolution operations: merge, split, retire.

        Returns:
            Dict with statistics about evolution operations
        """
        # Create a new run record
        run = TopicModelingRun.objects.create(run_type='evolution')

        try:
            logger.info("Starting topic evolution")

            # Merge similar topics
            merged_count = self.merge_similar_topics(similarity_threshold=0.85)

            # Split large diverging topics
            split_count = self.split_large_topics(min_size_for_split=50)

            # Retire stale topics
            retired_count = self.retire_stale_topics(days_inactive=30)

            # Update run statistics
            run.topics_merged = merged_count
            run.topics_split = split_count
            run.topics_retired = retired_count
            run.total_active_topics = TopicCluster.objects.filter(is_active=True).count()
            run.mark_completed()

            logger.info(f"Topic evolution complete: {merged_count} merged, {split_count} split, {retired_count} retired")

            return {
                'status': 'success',
                'topics_merged': merged_count,
                'topics_split': split_count,
                'topics_retired': retired_count,
                'total_active_topics': run.total_active_topics,
                'run_id': run.id
            }

        except Exception as e:
            logger.error(f"Error in topic evolution: {str(e)}")
            run.mark_failed(str(e))
            raise
