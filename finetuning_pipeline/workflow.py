"""
LangGraph workflow for self-finetuning pipeline
"""

from typing import Dict, List, Any, TypedDict, Optional
from langgraph.graph import StateGraph, START, END
import logging
import time
import asyncio
from django.conf import settings
from asgiref.sync import sync_to_async

from .agents.knowledge_gap_agent import KnowledgeGapAgent
from .agents.document_retrieval_agent import DocumentRetrievalAgent
from .agents.qa_generation_agent import QAGenerationAgent
from .agents.finetuning_agent import FinetuningAgent
from .models import PipelineRun

logger = logging.getLogger(__name__)


class PipelineState(TypedDict):
    """State structure for the pipeline workflow"""
    pipeline_run_id: int
    target_model: str
    finetuning_method: str
    
    # Step results
    knowledge_gap_analysis: Dict[str, Any]
    document_retrieval: Dict[str, Any]
    qa_generation: Dict[str, Any]
    finetuning_results: Dict[str, Any]
    
    # Progress tracking
    current_step: str
    progress_percentage: float
    step_start_time: float
    total_start_time: float
    
    # Error handling
    errors: List[str]
    should_continue: bool


class FinetuningPipeline:
    """Main pipeline orchestrator using LangGraph"""
    
    def __init__(self):
        self.knowledge_gap_agent = KnowledgeGapAgent()
        self.document_retrieval_agent = DocumentRetrievalAgent()
        self.qa_generation_agent = QAGenerationAgent()
        self.finetuning_agent = FinetuningAgent()
        
        self.workflow = self._create_workflow()
    
    def _create_workflow(self) -> StateGraph:
        """Create and configure the LangGraph workflow"""
        
        workflow = StateGraph(PipelineState)
        
        # Add nodes for each step
        workflow.add_node("analyze_knowledge_gaps", self._analyze_knowledge_gaps_node)
        workflow.add_node("retrieve_documents", self._retrieve_documents_node)
        workflow.add_node("generate_qa_pairs", self._generate_qa_pairs_node)
        workflow.add_node("finetune_model", self._finetune_model_node)
        workflow.add_node("handle_error", self._handle_error_node)
        
        # Define the flow
        workflow.add_edge(START, "analyze_knowledge_gaps")
        
        # Add conditional edges for error handling
        workflow.add_conditional_edges(
            "analyze_knowledge_gaps",
            self._should_continue,
            {
                True: "retrieve_documents",
                False: "handle_error"
            }
        )
        
        workflow.add_conditional_edges(
            "retrieve_documents",
            self._should_continue,
            {
                True: "generate_qa_pairs",
                False: "handle_error"
            }
        )
        
        workflow.add_conditional_edges(
            "generate_qa_pairs",
            self._should_continue,
            {
                True: "finetune_model",
                False: "handle_error"
            }
        )
        
        workflow.add_edge("finetune_model", END)
        workflow.add_edge("handle_error", END)
        
        return workflow.compile()
    
    async def run_pipeline(self, pipeline_run_id: int, target_model: str, finetuning_method: str) -> Dict[str, Any]:
        """Execute the complete pipeline"""
        
        # Initialize state
        initial_state = PipelineState(
            pipeline_run_id=pipeline_run_id,
            target_model=target_model,
            finetuning_method=finetuning_method,
            knowledge_gap_analysis={},
            document_retrieval={},
            qa_generation={},
            finetuning_results={},
            current_step="initializing",
            progress_percentage=0.0,
            step_start_time=time.time(),
            total_start_time=time.time(),
            errors=[],
            should_continue=True
        )
        
        try:
            # Update pipeline status
            pipeline_run = await sync_to_async(PipelineRun.objects.get)(id=pipeline_run_id)
            pipeline_run.status = 'running'
            pipeline_run.current_step = 'initializing'
            await sync_to_async(pipeline_run.save)()
            
            logger.info(f"🚀 Starting pipeline run {pipeline_run_id} for model {target_model}")
            
            # Execute workflow
            final_state = await self.workflow.ainvoke(initial_state)
            
            # Update final results
            total_duration = time.time() - initial_state['total_start_time']
            
            # Refresh pipeline_run from database
            pipeline_run = await sync_to_async(PipelineRun.objects.get)(id=pipeline_run_id)
            pipeline_run.status = 'completed' if final_state['should_continue'] else 'failed'
            pipeline_run.current_step = 'completed'
            pipeline_run.progress_percentage = 100.0
            pipeline_run.total_duration = total_duration
            pipeline_run.knowledge_gap_analysis = final_state['knowledge_gap_analysis']
            pipeline_run.document_retrieval = final_state['document_retrieval']
            pipeline_run.qa_generation = final_state['qa_generation']
            pipeline_run.finetuning_results = final_state['finetuning_results']
            
            if final_state['errors']:
                pipeline_run.error_message = '; '.join(final_state['errors'])
            
            await sync_to_async(pipeline_run.save)()
            
            logger.info(f"✅ Pipeline run {pipeline_run_id} completed in {total_duration:.2f}s")
            
            return final_state
            
        except Exception as e:
            logger.error(f"❌ Pipeline run {pipeline_run_id} failed: {str(e)}")
            
            # Update pipeline with error
            try:
                pipeline_run = await sync_to_async(PipelineRun.objects.get)(id=pipeline_run_id)
                pipeline_run.status = 'failed'
                pipeline_run.error_message = str(e)
                await sync_to_async(pipeline_run.save)()
            except Exception as save_error:
                logger.error(f"Failed to update pipeline status: {str(save_error)}")
            
            raise
    
    # Node implementations
    async def _analyze_knowledge_gaps_node(self, state: PipelineState) -> PipelineState:
        """Node for knowledge gap analysis"""
        try:
            state['current_step'] = 'analyze_knowledge_gaps'
            state['step_start_time'] = time.time()
            state['progress_percentage'] = 10.0
            
            await self._update_pipeline_progress(state)
            
            logger.info("📊 Analyzing knowledge gaps...")
            result = await self.knowledge_gap_agent.analyze_gaps(state)
            
            state['knowledge_gap_analysis'] = result
            state['progress_percentage'] = 25.0
            
            logger.info(f"✅ Knowledge gap analysis completed: {result.get('top_domain', 'Unknown')}")
            
        except Exception as e:
            logger.error(f"❌ Knowledge gap analysis failed: {str(e)}")
            state['errors'].append(f"Knowledge gap analysis: {str(e)}")
            state['should_continue'] = False
        
        return state
    
    async def _retrieve_documents_node(self, state: PipelineState) -> PipelineState:
        """Node for document retrieval"""
        try:
            state['current_step'] = 'retrieve_documents'
            state['step_start_time'] = time.time()
            state['progress_percentage'] = 30.0
            
            await self._update_pipeline_progress(state)
            
            logger.info("📁 Retrieving relevant documents...")
            result = await self.document_retrieval_agent.find_relevant_documents(state)
            
            state['document_retrieval'] = result
            state['progress_percentage'] = 50.0
            
            logger.info(f"✅ Document retrieval completed: {result.get('selected_document', {}).get('file_name', 'Unknown')}")
            
        except Exception as e:
            logger.error(f"❌ Document retrieval failed: {str(e)}")
            state['errors'].append(f"Document retrieval: {str(e)}")
            state['should_continue'] = False
        
        return state
    
    async def _generate_qa_pairs_node(self, state: PipelineState) -> PipelineState:
        """Node for Q&A pair generation"""
        try:
            state['current_step'] = 'generate_qa_pairs'
            state['step_start_time'] = time.time()
            state['progress_percentage'] = 55.0
            
            await self._update_pipeline_progress(state)
            
            logger.info("❓ Generating Q&A pairs...")
            result = await self.qa_generation_agent.generate_qa_pairs(state)
            
            state['qa_generation'] = result
            state['progress_percentage'] = 75.0
            
            logger.info(f"✅ Q&A generation completed: {len(result.get('qa_pairs', []))} pairs generated")
            
        except Exception as e:
            logger.error(f"❌ Q&A generation failed: {str(e)}")
            state['errors'].append(f"Q&A generation: {str(e)}")
            state['should_continue'] = False
        
        return state
    
    async def _finetune_model_node(self, state: PipelineState) -> PipelineState:
        """Node for model fine-tuning"""
        try:
            state['current_step'] = 'finetune_model'
            state['step_start_time'] = time.time()
            state['progress_percentage'] = 80.0
            
            await self._update_pipeline_progress(state)
            
            logger.info(f"🧠 Fine-tuning model with {state['finetuning_method']}...")
            result = await self.finetuning_agent.finetune_model(state)
            
            state['finetuning_results'] = result
            state['progress_percentage'] = 100.0
            
            logger.info(f"✅ Fine-tuning completed: Loss {result.get('final_loss', 'Unknown')}")
            
        except Exception as e:
            logger.error(f"❌ Fine-tuning failed: {str(e)}")
            state['errors'].append(f"Fine-tuning: {str(e)}")
            state['should_continue'] = False
        
        return state
    
    async def _handle_error_node(self, state: PipelineState) -> PipelineState:
        """Node for error handling"""
        state['current_step'] = 'error'
        self._update_pipeline_progress(state)
        
        logger.error(f"❌ Pipeline failed at step {state['current_step']}: {'; '.join(state['errors'])}")
        return state
    
    def _should_continue(self, state: PipelineState) -> bool:
        """Determine if pipeline should continue"""
        return state['should_continue']
    
    async def _update_pipeline_progress(self, state: PipelineState):
        """Update pipeline progress in database"""
        try:
            pipeline_run = await sync_to_async(PipelineRun.objects.get)(id=state['pipeline_run_id'])
            pipeline_run.current_step = state['current_step']
            pipeline_run.progress_percentage = state['progress_percentage']
            await sync_to_async(pipeline_run.save)()
        except Exception as e:
            logger.warning(f"Failed to update pipeline progress: {str(e)}")


# Global pipeline instance
pipeline = FinetuningPipeline()
