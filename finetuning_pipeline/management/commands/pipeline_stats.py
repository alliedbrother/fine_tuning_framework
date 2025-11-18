"""
Django management command to display pipeline execution statistics
Usage: python manage.py pipeline_stats [--pipeline-id ID] [--detailed]
"""

from django.core.management.base import BaseCommand
from django.utils import timezone
from finetuning_pipeline.models import PipelineRun, FinetuningJob
import json
from datetime import timedelta


class Command(BaseCommand):
    help = 'Display pipeline execution statistics and tracking information'

    def add_arguments(self, parser):
        parser.add_argument(
            '--pipeline-id',
            type=int,
            help='Show detailed stats for a specific pipeline ID',
        )
        parser.add_argument(
            '--detailed',
            action='store_true',
            help='Show detailed information including step durations',
        )
        parser.add_argument(
            '--limit',
            type=int,
            default=10,
            help='Number of recent pipelines to show (default: 10)',
        )

    def handle(self, *args, **options):
        pipeline_id = options.get('pipeline_id')
        detailed = options.get('detailed')
        limit = options.get('limit')

        if pipeline_id:
            self.show_pipeline_details(pipeline_id)
        else:
            self.show_pipeline_summary(limit, detailed)

    def show_pipeline_summary(self, limit, detailed):
        """Show summary of recent pipelines"""
        self.stdout.write("=" * 100)
        self.stdout.write(self.style.SUCCESS("📊 PIPELINE EXECUTION STATISTICS"))
        self.stdout.write("=" * 100)

        # Overall statistics
        total_runs = PipelineRun.objects.count()
        completed_runs = PipelineRun.objects.filter(status='completed').count()
        failed_runs = PipelineRun.objects.filter(status='failed').count()
        running_runs = PipelineRun.objects.filter(status='running').count()
        total_finetuning_jobs = FinetuningJob.objects.count()

        self.stdout.write(f"\n📈 Overall Statistics:")
        self.stdout.write(f"   Total Pipeline Runs: {total_runs}")
        self.stdout.write(f"   ✅ Completed: {completed_runs}")
        self.stdout.write(f"   ❌ Failed: {failed_runs}")
        self.stdout.write(f"   🏃 Running: {running_runs}")
        self.stdout.write(f"   🧠 Fine-tuning Jobs Created: {total_finetuning_jobs}")

        # Calculate average duration for completed pipelines
        completed_with_duration = PipelineRun.objects.filter(
            status='completed',
            total_duration__isnull=False
        )
        if completed_with_duration.exists():
            avg_duration = sum(r.total_duration for r in completed_with_duration) / completed_with_duration.count()
            self.stdout.write(f"   ⏱️  Average Pipeline Duration: {avg_duration:.2f}s ({avg_duration/60:.2f} minutes)")

        # Recent pipelines
        self.stdout.write(f"\n📋 Recent Pipelines (Last {limit}):")
        self.stdout.write("-" * 100)

        recent_runs = PipelineRun.objects.all().order_by('-created_at')[:limit]

        for run in recent_runs:
            status_icon = {
                'completed': '✅',
                'failed': '❌',
                'running': '🏃',
                'pending': '⏳',
                'cancelled': '🚫'
            }.get(run.status, '❓')

            duration_str = f"{run.total_duration:.2f}s" if run.total_duration else "N/A"

            self.stdout.write(
                f"{status_icon} ID: {run.id:3d} | "
                f"Model: {run.target_model:20s} | "
                f"Status: {run.status:10s} | "
                f"Duration: {duration_str:10s} | "
                f"Created: {run.created_at.strftime('%Y-%m-%d %H:%M')}"
            )

            if detailed and run.step_durations:
                self.stdout.write(f"   📊 Step Durations:")
                for step_name, step_info in run.step_durations.items():
                    duration = step_info.get('duration_seconds', 0)
                    step_status = step_info.get('status', 'success')
                    status_emoji = '✅' if step_status == 'success' else '❌'
                    self.stdout.write(
                        f"      {status_emoji} {step_name:30s}: {duration:6.2f}s ({duration/60:5.2f} min)"
                    )

        self.stdout.write("=" * 100)

    def show_pipeline_details(self, pipeline_id):
        """Show detailed information for a specific pipeline"""
        try:
            run = PipelineRun.objects.get(id=pipeline_id)
        except PipelineRun.DoesNotExist:
            self.stdout.write(self.style.ERROR(f"❌ Pipeline {pipeline_id} not found"))
            return

        self.stdout.write("=" * 100)
        self.stdout.write(self.style.SUCCESS(f"📊 PIPELINE RUN #{pipeline_id} - DETAILED REPORT"))
        self.stdout.write("=" * 100)

        # Basic Information
        self.stdout.write("\n📋 Basic Information:")
        self.stdout.write(f"   ID: {run.id}")
        self.stdout.write(f"   Status: {run.status}")
        self.stdout.write(f"   Target Model: {run.target_model}")
        self.stdout.write(f"   Fine-tuning Method: {run.finetuning_method}")
        self.stdout.write(f"   Current Step: {run.current_step}")
        self.stdout.write(f"   Progress: {run.progress_percentage}%")
        self.stdout.write(f"   Created: {run.created_at.strftime('%Y-%m-%d %H:%M:%S')}")
        self.stdout.write(f"   Updated: {run.updated_at.strftime('%Y-%m-%d %H:%M:%S')}")

        # Timing Information
        self.stdout.write("\n⏱️  Timing Information:")
        if run.total_duration:
            self.stdout.write(f"   Total Duration: {run.total_duration:.2f}s ({run.total_duration/60:.2f} minutes)")
        else:
            self.stdout.write(f"   Total Duration: Not completed")

        if run.step_durations:
            self.stdout.write("\n   📊 Step-by-Step Breakdown:")
            for step_name, step_info in run.step_durations.items():
                duration = step_info.get('duration_seconds', 0)
                start_time = step_info.get('start_time_readable', 'N/A')
                end_time = step_info.get('end_time_readable', 'N/A')
                step_status = step_info.get('status', 'success')

                status_emoji = '✅' if step_status == 'success' else '❌'

                self.stdout.write(f"\n      {status_emoji} {step_name.replace('_', ' ').title()}:")
                self.stdout.write(f"         Duration: {duration:.2f}s ({duration/60:.2f} minutes)")
                self.stdout.write(f"         Start: {start_time}")
                self.stdout.write(f"         End: {end_time}")

                if 'error' in step_info:
                    self.stdout.write(self.style.ERROR(f"         Error: {step_info['error']}"))

        # Step Results
        self.stdout.write("\n📈 Step Results:")

        if run.knowledge_gap_analysis:
            status = run.knowledge_gap_analysis.get('status', 'unknown')
            self.stdout.write(f"   Step 1 - Knowledge Gap Analysis: {status}")
            if status == 'success':
                top_topic = run.knowledge_gap_analysis.get('top_missing_topic', 'N/A')
                self.stdout.write(f"      Top Missing Topic: {top_topic}")

        if run.document_retrieval:
            status = run.document_retrieval.get('status', 'unknown')
            self.stdout.write(f"   Step 2 - Document Retrieval: {status}")
            if status == 'success':
                doc = run.document_retrieval.get('selected_document', {})
                self.stdout.write(f"      Selected Document: {doc.get('file_name', 'N/A')}")

        if run.qa_generation:
            status = run.qa_generation.get('status', 'unknown')
            self.stdout.write(f"   Step 3 - Q&A Generation: {status}")
            if status == 'success':
                pairs = run.qa_generation.get('total_pairs_generated', 0)
                self.stdout.write(f"      Q&A Pairs Generated: {pairs}")

        if run.finetuning_results:
            status = run.finetuning_results.get('status', 'unknown')
            self.stdout.write(f"   Step 4 - Fine-tuning: {status}")
            if status == 'success':
                loss = run.finetuning_results.get('final_loss', 'N/A')
                model_path = run.finetuning_results.get('model_path', 'N/A')
                self.stdout.write(f"      Final Loss: {loss}")
                self.stdout.write(f"      Model Path: {model_path}")

        # FinetuningJob Information
        if hasattr(run, 'finetuning_job'):
            ft_job = run.finetuning_job
            self.stdout.write("\n🧠 Fine-tuning Job Details:")
            self.stdout.write(f"   Job ID: {ft_job.id}")
            self.stdout.write(f"   Model Output Path: {ft_job.model_output_path}")
            self.stdout.write(f"   Final Loss: {ft_job.final_loss}")
            self.stdout.write(f"   Learning Rate: {ft_job.learning_rate}")
            self.stdout.write(f"   Epochs: {ft_job.num_epochs}")
            self.stdout.write(f"   Batch Size: {ft_job.batch_size}")
            self.stdout.write(f"   LoRA Rank: {ft_job.lora_rank}")
            self.stdout.write(f"   LoRA Alpha: {ft_job.lora_alpha}")

        # Error Information
        if run.error_message:
            self.stdout.write(self.style.ERROR(f"\n❌ Error Message:"))
            self.stdout.write(self.style.ERROR(f"   {run.error_message}"))

        self.stdout.write("=" * 100)
