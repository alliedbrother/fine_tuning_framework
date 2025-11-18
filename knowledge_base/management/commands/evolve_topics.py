"""
Django management command to manually trigger topic evolution.

Usage:
    python manage.py evolve_topics
    python manage.py evolve_topics --merge-only
    python manage.py evolve_topics --split-only
    python manage.py evolve_topics --retire-only
"""

from django.core.management.base import BaseCommand
from knowledge_base.incremental_topic_modeler import IncrementalTopicModeler


class Command(BaseCommand):
    help = 'Evolve topics by merging similar ones, splitting large ones, and retiring stale ones'

    def add_arguments(self, parser):
        parser.add_argument(
            '--merge-only',
            action='store_true',
            help='Only merge similar topics',
        )
        parser.add_argument(
            '--split-only',
            action='store_true',
            help='Only split large diverging topics',
        )
        parser.add_argument(
            '--retire-only',
            action='store_true',
            help='Only retire stale topics',
        )
        parser.add_argument(
            '--merge-threshold',
            type=float,
            default=0.85,
            help='Similarity threshold for merging (default: 0.85)',
        )
        parser.add_argument(
            '--split-size',
            type=int,
            default=50,
            help='Minimum size for splitting topics (default: 50)',
        )
        parser.add_argument(
            '--retire-days',
            type=int,
            default=30,
            help='Days of inactivity before retiring (default: 30)',
        )

    def handle(self, *args, **options):
        self.stdout.write(self.style.SUCCESS('🔄 Starting topic evolution...\n'))

        modeler = IncrementalTopicModeler()

        merge_count = 0
        split_count = 0
        retired_count = 0

        # Run merge if requested (or if no specific flag is set)
        if options['merge_only'] or not (options['split_only'] or options['retire_only']):
            self.stdout.write('🔗 Merging similar topics...')
            merge_count = modeler.merge_similar_topics(
                similarity_threshold=options['merge_threshold']
            )
            if merge_count > 0:
                self.stdout.write(self.style.SUCCESS(f'   ✅ Merged {merge_count} topic(s)'))
            else:
                self.stdout.write('   ℹ️  No topics to merge')

        # Run split if requested (or if no specific flag is set)
        if options['split_only'] or not (options['merge_only'] or options['retire_only']):
            self.stdout.write('\n✂️  Splitting large topics...')
            split_count = modeler.split_large_topics(
                min_size_for_split=options['split_size']
            )
            if split_count > 0:
                self.stdout.write(self.style.SUCCESS(f'   ✅ Split {split_count} topic(s)'))
            else:
                self.stdout.write('   ℹ️  No topics to split')

        # Run retire if requested (or if no specific flag is set)
        if options['retire_only'] or not (options['merge_only'] or options['split_only']):
            self.stdout.write('\n🗑️  Retiring stale topics...')
            retired_count = modeler.retire_stale_topics(
                days_inactive=options['retire_days']
            )
            if retired_count > 0:
                self.stdout.write(self.style.SUCCESS(f'   ✅ Retired {retired_count} topic(s)'))
            else:
                self.stdout.write('   ℹ️  No topics to retire')

        # Summary
        self.stdout.write(self.style.SUCCESS('\n' + '='*50))
        self.stdout.write(self.style.SUCCESS('✅ Topic evolution complete!'))
        self.stdout.write(self.style.SUCCESS(f'   Merged: {merge_count}'))
        self.stdout.write(self.style.SUCCESS(f'   Split: {split_count}'))
        self.stdout.write(self.style.SUCCESS(f'   Retired: {retired_count}'))
        self.stdout.write(self.style.SUCCESS('='*50))

        # Show current state
        from query_system.models import TopicCluster
        active_count = TopicCluster.objects.filter(is_active=True).count()
        self.stdout.write(f'\n📊 Total active topics: {active_count}')
