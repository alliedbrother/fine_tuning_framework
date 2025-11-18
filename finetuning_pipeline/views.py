from django.shortcuts import render, redirect, get_object_or_404
from django.http import JsonResponse
from django.views.decorators.csrf import csrf_exempt
from django.views.decorators.http import require_http_methods
from django.contrib import messages
from rest_framework.decorators import api_view
from rest_framework.response import Response
from rest_framework import status
import json
import logging
import asyncio
import time
from threading import Thread

from .models import PipelineRun
from .workflow import pipeline

logger = logging.getLogger(__name__)


def pipeline_flow(request):
    """Main pipeline flow page with server-side step management"""
    pipeline_run_id = request.GET.get('pipeline_id')
    executing_step = request.GET.get('executing')
    pipeline_run = None
    
    if pipeline_run_id:
        try:
            pipeline_run = PipelineRun.objects.get(id=pipeline_run_id)
        except PipelineRun.DoesNotExist:
            messages.error(request, 'Pipeline run not found')
            pipeline_run = None
    
    # Determine step availability and completion status
    step_status = {
        'step1_available': True,  # Always available
        'step2_available': False,
        'step3_available': False,
        'step4_available': False,
        'step1_completed': False,
        'step2_completed': False,
        'step3_completed': False,
        'step4_completed': False,
        'step1_running': False,
        'step2_running': False,
        'step3_running': False,
        'step4_running': False,
    }
    
    if pipeline_run:
        # Check step 1 (Knowledge Gap Analysis)
        if pipeline_run.knowledge_gap_analysis:
            if pipeline_run.knowledge_gap_analysis.get('status') == 'success':
                step_status['step1_completed'] = True
                step_status['step2_available'] = True
            elif pipeline_run.current_step == 'analyze_knowledge_gaps' and pipeline_run.status == 'running':
                step_status['step1_running'] = True
        
        # Check step 2 (Document Retrieval)
        if pipeline_run.document_retrieval:
            if pipeline_run.document_retrieval.get('status') == 'success':
                step_status['step2_completed'] = True
                step_status['step3_available'] = True
            elif pipeline_run.current_step == 'retrieve_documents' and pipeline_run.status == 'running':
                step_status['step2_running'] = True
        
        # Check step 3 (Q&A Generation)
        if pipeline_run.qa_generation:
            if pipeline_run.qa_generation.get('status') == 'success':
                step_status['step3_completed'] = True
                step_status['step4_available'] = True
            elif pipeline_run.current_step == 'generate_qa_pairs' and pipeline_run.status == 'running':
                step_status['step3_running'] = True
        
        # Check step 4 (Fine-tuning)
        if pipeline_run.finetuning_results:
            if pipeline_run.finetuning_results.get('status') == 'success':
                step_status['step4_completed'] = True
            elif pipeline_run.current_step == 'finetune_model' and pipeline_run.status == 'running':
                step_status['step4_running'] = True
    
    context = {
        'pipeline_run': pipeline_run,
        'step_status': step_status,
        'executing_step': executing_step,
    }
    
    return render(request, 'finetuning_pipeline/pipeline_flow.html', context)


@require_http_methods(["POST"])
def start_pipeline(request):
    """Start a new pipeline run"""
    try:
        target_model = request.POST.get('target_model')
        finetuning_method = request.POST.get('finetuning_method', 'lora')
        
        if not target_model:
            messages.error(request, 'Target model is required')
            return redirect('finetuning_pipeline:pipeline_flow')
        
        # Validate target model
        from django.conf import settings
        if target_model not in settings.ML_MODELS:
            messages.error(request, f'Invalid target model: {target_model}')
            return redirect('finetuning_pipeline:pipeline_flow')
        
        # Validate finetuning method
        valid_methods = ['lora', 'full']
        if finetuning_method not in valid_methods:
            messages.error(request, f'Invalid finetuning method: {finetuning_method}')
            return redirect('finetuning_pipeline:pipeline_flow')
        
        # Create new pipeline run
        pipeline_run = PipelineRun.objects.create(
            target_model=target_model,
            finetuning_method=finetuning_method,
            status='pending',
            current_step='initialize',
            step_durations={}  # Initialize empty dict for step tracking
        )

        logger.info("=" * 80)
        logger.info(f"🚀 NEW PIPELINE INITIALIZED")
        logger.info("=" * 80)
        logger.info(f"📋 Pipeline ID: {pipeline_run.id}")
        logger.info(f"🎯 Target Model: {target_model}")
        logger.info(f"⚙️  Fine-tuning Method: {finetuning_method}")
        logger.info(f"⏰ Created At: {pipeline_run.created_at.strftime('%Y-%m-%d %H:%M:%S')}")
        logger.info(f"👤 User: {request.user if request.user.is_authenticated else 'Anonymous'}")
        logger.info("=" * 80)

        messages.success(request, f'Pipeline initialized successfully! (ID: {pipeline_run.id})')
        return redirect(f'/finetuning-pipeline/?pipeline_id={pipeline_run.id}')
        
    except Exception as e:
        logger.error(f"❌ Error starting pipeline: {str(e)}")
        messages.error(request, f'Error starting pipeline: {str(e)}')
        return redirect('finetuning_pipeline:pipeline_flow')


@require_http_methods(["POST"])
def execute_step(request, pipeline_run_id, step_name):
    """Execute a specific pipeline step"""
    try:
        pipeline_run = get_object_or_404(PipelineRun, id=pipeline_run_id)
        
        # Check if pipeline is already running
        if pipeline_run.status == 'running':
            messages.warning(request, 'Pipeline is already running. Please wait for the current step to complete.')
            return redirect(f'/finetuning-pipeline/?pipeline_id={pipeline_run_id}')
        
        # Validate step name and check prerequisites
        step_prerequisites = {
            'analyze_knowledge_gaps': [],  # No prerequisites
            'retrieve_documents': ['knowledge_gap_analysis'],
            'generate_qa_pairs': ['knowledge_gap_analysis', 'document_retrieval'],
            'finetune_model': ['knowledge_gap_analysis', 'document_retrieval', 'qa_generation']
        }
        
        if step_name not in step_prerequisites:
            messages.error(request, f'Invalid step name: {step_name}')
            return redirect(f'/finetuning-pipeline/?pipeline_id={pipeline_run_id}')
        
        # Check prerequisites
        for prereq in step_prerequisites[step_name]:
            step_data = getattr(pipeline_run, prereq, None)
            if not step_data or step_data.get('status') != 'success':
                messages.error(request, f'Previous steps must be completed successfully before executing {step_name.replace("_", " ").title()}')
                return redirect(f'/finetuning-pipeline/?pipeline_id={pipeline_run_id}')
        
        # Update pipeline status IMMEDIATELY and ensure it's saved
        pipeline_run.current_step = step_name
        pipeline_run.status = 'running'
        pipeline_run.save()
        
        # Force database commit to ensure status is immediately available
        from django.db import transaction
        transaction.commit()
        
        # Add a small delay to ensure the database update is visible
        import time
        time.sleep(0.5)
        
        logger.info(f"✅ Pipeline {pipeline_run_id} status set to 'running' for step {step_name}")
        
        # Execute step in background thread
        def run_step_async():
            try:
                loop = asyncio.new_event_loop()
                asyncio.set_event_loop(loop)

                step_start_time = time.time()

                logger.info(f"🏃 Starting step '{step_name}' for pipeline {pipeline_run_id}")
                logger.info(f"⏰ Step start time: {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(step_start_time))}")

                # Import agents
                from .agents.knowledge_gap_agent import KnowledgeGapAgent
                from .agents.document_retrieval_agent import DocumentRetrievalAgent
                from .agents.qa_generation_agent import QAGenerationAgent
                from .agents.finetuning_agent import FinetuningAgent

                # Refresh pipeline_run to get latest data
                from .models import PipelineRun
                pipeline_run_fresh = PipelineRun.objects.get(id=pipeline_run_id)

                # Prepare state
                state = {
                    'pipeline_run_id': pipeline_run_id,
                    'target_model': pipeline_run_fresh.target_model,
                    'finetuning_method': pipeline_run_fresh.finetuning_method,
                    'knowledge_gap_analysis': pipeline_run_fresh.knowledge_gap_analysis,
                    'document_retrieval': pipeline_run_fresh.document_retrieval,
                    'qa_generation': pipeline_run_fresh.qa_generation,
                    'finetuning_results': pipeline_run_fresh.finetuning_results,
                }

                result = None

                # Execute the appropriate step
                if step_name == 'analyze_knowledge_gaps':
                    logger.info("📊 Executing Knowledge Gap Analysis Agent...")
                    agent = KnowledgeGapAgent()
                    result = loop.run_until_complete(agent.analyze_gaps(state))
                    pipeline_run_fresh.knowledge_gap_analysis = result

                elif step_name == 'retrieve_documents':
                    logger.info("📁 Executing Document Retrieval Agent...")
                    agent = DocumentRetrievalAgent()
                    result = loop.run_until_complete(agent.find_relevant_documents(state))
                    pipeline_run_fresh.document_retrieval = result

                elif step_name == 'generate_qa_pairs':
                    logger.info("❓ Executing Q&A Generation Agent...")
                    agent = QAGenerationAgent()
                    result = loop.run_until_complete(agent.generate_qa_pairs(state))
                    pipeline_run_fresh.qa_generation = result

                elif step_name == 'finetune_model':
                    logger.info("🧠 Executing Fine-tuning Agent...")
                    agent = FinetuningAgent()
                    result = loop.run_until_complete(agent.finetune_model(state))
                    pipeline_run_fresh.finetuning_results = result

                    # Create FinetuningJob record if fine-tuning succeeded
                    if result and result.get('status') == 'success':
                        from .models import FinetuningJob
                        try:
                            finetuning_job, created = FinetuningJob.objects.get_or_create(
                                pipeline_run=pipeline_run_fresh,
                                defaults={
                                    'training_data_path': result.get('qa_file_path', ''),
                                    'model_output_path': result.get('model_path', ''),
                                    'lora_rank': result.get('hyperparameters', {}).get('lora_rank', 16),
                                    'lora_alpha': result.get('hyperparameters', {}).get('lora_alpha', 32),
                                    'lora_dropout': result.get('hyperparameters', {}).get('lora_dropout', 0.05),
                                    'learning_rate': result.get('hyperparameters', {}).get('learning_rate', 2e-4),
                                    'num_epochs': result.get('epochs_completed', 3),
                                    'batch_size': result.get('hyperparameters', {}).get('batch_size', 2),
                                    'gradient_accumulation_steps': result.get('hyperparameters', {}).get('gradient_accumulation_steps', 4),
                                    'final_loss': result.get('final_loss'),
                                    'best_loss': result.get('initial_loss'),
                                    'training_logs': result.get('training_logs', []),
                                }
                            )
                            if created:
                                logger.info(f"💾 Created FinetuningJob record (ID: {finetuning_job.id})")
                            else:
                                logger.info(f"♻️  Updated existing FinetuningJob record (ID: {finetuning_job.id})")
                        except Exception as ft_error:
                            logger.error(f"❌ Failed to create FinetuningJob record: {str(ft_error)}")

                # Calculate execution time
                step_end_time = time.time()
                execution_time = step_end_time - step_start_time

                logger.info(f"⏰ Step end time: {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(step_end_time))}")
                logger.info(f"⏱️  Step duration: {execution_time:.2f}s ({execution_time / 60:.2f} minutes)")

                # Add execution metadata to result
                if result:
                    result['execution_time'] = round(execution_time, 2)
                    result['step_start_time'] = step_start_time
                    result['step_end_time'] = step_end_time
                    result['timestamp'] = step_end_time

                # Update step_durations in database
                step_durations = pipeline_run_fresh.step_durations or {}
                step_durations[step_name] = {
                    'start_time': step_start_time,
                    'end_time': step_end_time,
                    'duration_seconds': round(execution_time, 2),
                    'duration_minutes': round(execution_time / 60, 2),
                    'start_time_readable': time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(step_start_time)),
                    'end_time_readable': time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(step_end_time)),
                }
                pipeline_run_fresh.step_durations = step_durations

                # Calculate total duration if all steps completed
                if step_name == 'finetune_model' and result and result.get('status') == 'success':
                    # Sum up all step durations
                    total_seconds = sum(step['duration_seconds'] for step in step_durations.values())
                    pipeline_run_fresh.total_duration = round(total_seconds, 2)
                    logger.info(f"🏁 Total pipeline duration: {total_seconds:.2f}s ({total_seconds / 60:.2f} minutes)")

                # Update pipeline status
                pipeline_run_fresh.status = 'completed' if result and result.get('status') == 'success' else 'failed'
                pipeline_run_fresh.save()

                loop.close()

                logger.info(f"✅ Step '{step_name}' completed for pipeline {pipeline_run_id}")
                logger.info(f"📊 Status: {result.get('status', 'unknown') if result else 'unknown'}")
                
            except Exception as e:
                import traceback
                error_traceback = traceback.format_exc()

                step_end_time = time.time()
                execution_time = step_end_time - step_start_time

                logger.error(f"❌ Step '{step_name}' failed for pipeline {pipeline_run_id}")
                logger.error(f"⏱️  Failed after: {execution_time:.2f}s ({execution_time / 60:.2f} minutes)")
                logger.error(f"🔥 Error: {str(e)}")
                logger.error(f"📋 Traceback:\n{error_traceback}")

                # Update with error status
                error_result = {
                    'status': 'error',
                    'error': str(e),
                    'error_traceback': error_traceback,
                    'execution_time': round(execution_time, 2),
                    'step_start_time': step_start_time,
                    'step_end_time': step_end_time,
                    'timestamp': step_end_time
                }

                # Refresh pipeline_run
                from .models import PipelineRun
                pipeline_run_fresh = PipelineRun.objects.get(id=pipeline_run_id)

                if step_name == 'analyze_knowledge_gaps':
                    pipeline_run_fresh.knowledge_gap_analysis = error_result
                elif step_name == 'retrieve_documents':
                    pipeline_run_fresh.document_retrieval = error_result
                elif step_name == 'generate_qa_pairs':
                    pipeline_run_fresh.qa_generation = error_result
                elif step_name == 'finetune_model':
                    pipeline_run_fresh.finetuning_results = error_result

                # Track failed step duration
                step_durations = pipeline_run_fresh.step_durations or {}
                step_durations[step_name] = {
                    'start_time': step_start_time,
                    'end_time': step_end_time,
                    'duration_seconds': round(execution_time, 2),
                    'duration_minutes': round(execution_time / 60, 2),
                    'start_time_readable': time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(step_start_time)),
                    'end_time_readable': time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(step_end_time)),
                    'status': 'failed',
                    'error': str(e)
                }
                pipeline_run_fresh.step_durations = step_durations

                pipeline_run_fresh.status = 'failed'
                pipeline_run_fresh.error_message = str(e)
                pipeline_run_fresh.save()
        
        # Start execution in background thread
        execution_thread = Thread(target=run_step_async)
        execution_thread.daemon = True
        execution_thread.start()
        
        step_display_name = step_name.replace('_', ' ').title()
        messages.info(request, f'{step_display_name} started! The page will refresh automatically to show progress.')
        
        # Redirect with executing parameter for auto-refresh
        return redirect(f'/finetuning-pipeline/?pipeline_id={pipeline_run_id}&executing={step_name}')
        
    except Exception as e:
        logger.error(f"❌ Error executing step {step_name}: {str(e)}")
        messages.error(request, f'Error executing step: {str(e)}')
        return redirect(f'/finetuning-pipeline/?pipeline_id={pipeline_run_id}')


@require_http_methods(["POST"])
def cancel_pipeline(request, pipeline_run_id):
    """Cancel a running pipeline"""
    try:
        pipeline_run = get_object_or_404(PipelineRun, id=pipeline_run_id)
        
        if pipeline_run.status not in ['pending', 'running']:
            messages.warning(request, 'Pipeline is not running and cannot be cancelled')
            return redirect(f'/finetuning-pipeline/?pipeline_id={pipeline_run_id}')
        
        pipeline_run.status = 'cancelled'
        pipeline_run.error_message = 'Pipeline cancelled by user'
        pipeline_run.save()
        
        messages.success(request, 'Pipeline cancelled successfully')
        return redirect(f'/finetuning-pipeline/?pipeline_id={pipeline_run_id}')
        
    except Exception as e:
        logger.error(f"❌ Error cancelling pipeline: {str(e)}")
        messages.error(request, f'Error cancelling pipeline: {str(e)}')
        return redirect(f'/finetuning-pipeline/?pipeline_id={pipeline_run_id}')


# Keep API endpoints for status checks
@api_view(['GET'])
def pipeline_status_api(request, pipeline_run_id):
    """Get current pipeline status via API"""
    try:
        pipeline_run = PipelineRun.objects.get(id=pipeline_run_id)

        logger.debug(f"📡 API Request: Pipeline {pipeline_run_id} status - {pipeline_run.status} ({pipeline_run.current_step})")

        # Calculate elapsed time for current step
        elapsed_time = None
        if pipeline_run.status == 'running' and pipeline_run.step_durations:
            current_step = pipeline_run.current_step
            if current_step in pipeline_run.step_durations:
                step_start = pipeline_run.step_durations[current_step].get('start_time')
                if step_start:
                    elapsed_time = round(time.time() - step_start, 2)

        response_data = {
            'pipeline_run_id': pipeline_run.id,
            'status': pipeline_run.status,
            'current_step': pipeline_run.current_step,
            'progress_percentage': pipeline_run.progress_percentage,
            'target_model': pipeline_run.target_model,
            'finetuning_method': pipeline_run.finetuning_method,
            'created_at': pipeline_run.created_at.isoformat(),
            'updated_at': pipeline_run.updated_at.isoformat(),
            'total_duration': pipeline_run.total_duration,
            'total_duration_readable': f"{pipeline_run.total_duration / 60:.2f} minutes" if pipeline_run.total_duration else None,
            'step_durations': pipeline_run.step_durations,
            'current_step_elapsed': elapsed_time,
            'error_message': pipeline_run.error_message,

            # Step results
            'knowledge_gap_analysis': pipeline_run.knowledge_gap_analysis,
            'document_retrieval': pipeline_run.document_retrieval,
            'qa_generation': pipeline_run.qa_generation,
            'finetuning_results': pipeline_run.finetuning_results,

            # FinetuningJob if exists
            'has_finetuning_job': hasattr(pipeline_run, 'finetuning_job'),
        }

        # Add FinetuningJob details if exists
        if hasattr(pipeline_run, 'finetuning_job'):
            ft_job = pipeline_run.finetuning_job
            response_data['finetuning_job'] = {
                'id': ft_job.id,
                'model_output_path': ft_job.model_output_path,
                'final_loss': ft_job.final_loss,
                'learning_rate': ft_job.learning_rate,
                'num_epochs': ft_job.num_epochs,
                'lora_rank': ft_job.lora_rank,
                'lora_alpha': ft_job.lora_alpha,
            }

        return Response(response_data)

    except PipelineRun.DoesNotExist:
        logger.warning(f"⚠️  API Request: Pipeline {pipeline_run_id} not found")
        return Response(
            {'error': 'Pipeline run not found'},
            status=status.HTTP_404_NOT_FOUND
        )
    except Exception as e:
        logger.error(f"❌ Failed to get pipeline status for {pipeline_run_id}: {str(e)}")
        return Response(
            {'error': 'Failed to get pipeline status'},
            status=status.HTTP_500_INTERNAL_SERVER_ERROR
        )


@api_view(['GET'])
def pipeline_history(request):
    """Get history of pipeline runs"""
    try:
        logger.debug("📡 API Request: Pipeline history")

        # Get recent pipeline runs
        pipeline_runs = PipelineRun.objects.all().order_by('-created_at')[:20]

        runs_data = []
        for run in pipeline_runs:
            run_data = {
                'id': run.id,
                'status': run.status,
                'target_model': run.target_model,
                'finetuning_method': run.finetuning_method,
                'created_at': run.created_at.isoformat(),
                'updated_at': run.updated_at.isoformat(),
                'current_step': run.current_step,
                'progress_percentage': run.progress_percentage,
                'total_duration': run.total_duration,
                'total_duration_readable': f"{run.total_duration / 60:.2f} min" if run.total_duration else None,
                'error_message': run.error_message,
                'step_durations': run.step_durations,
                'has_finetuning_job': hasattr(run, 'finetuning_job'),
            }

            # Add step completion info
            run_data['steps_completed'] = {
                'step1': bool(run.knowledge_gap_analysis and run.knowledge_gap_analysis.get('status') == 'success'),
                'step2': bool(run.document_retrieval and run.document_retrieval.get('status') == 'success'),
                'step3': bool(run.qa_generation and run.qa_generation.get('status') == 'success'),
                'step4': bool(run.finetuning_results and run.finetuning_results.get('status') == 'success'),
            }

            runs_data.append(run_data)

        logger.info(f"📊 Returned {len(runs_data)} pipeline runs from history")

        return Response({
            'pipeline_runs': runs_data,
            'total_count': PipelineRun.objects.count()
        })

    except Exception as e:
        logger.error(f"❌ Failed to get pipeline history: {str(e)}")
        import traceback
        logger.error(traceback.format_exc())
        return Response(
            {'error': 'Failed to get pipeline history'},
            status=status.HTTP_500_INTERNAL_SERVER_ERROR
        )