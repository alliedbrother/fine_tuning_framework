"""
Django management command to pre-load and warm up models
Usage: python manage.py warmup_models
"""

from django.core.management.base import BaseCommand
from query_system.model_manager import get_model_manager
import time


class Command(BaseCommand):
    help = 'Pre-load and warm up TinyLlama and embedding models for fast inference'

    def handle(self, *args, **options):
        self.stdout.write(self.style.SUCCESS('🚀 Starting model warmup...'))
        
        start_time = time.time()
        
        try:
            # Get model manager (this triggers model loading)
            model_manager = get_model_manager()
            
            # Test inference to warm up the models
            self.stdout.write('🔥 Warming up models with test inference...')
            
            test_response, confidence, inference_time = model_manager.generate_response(
                "Hello, this is a test question to warm up the model."
            )
            
            test_embedding = model_manager.generate_embedding("Test text for embedding warmup")
            
            total_time = time.time() - start_time
            
            # Display results
            self.stdout.write(self.style.SUCCESS(f'✅ Models warmed up successfully in {total_time:.2f}s'))
            self.stdout.write(f'📊 Test inference time: {inference_time:.2f}s')
            self.stdout.write(f'📊 Test confidence: {confidence:.3f}')
            self.stdout.write(f'📊 Embedding dimensions: {len(test_embedding)}')
            
            # Display model info
            model_info = model_manager.get_model_info()
            self.stdout.write('\n📋 Model Status:')
            self.stdout.write(f"  🤖 LLM: {model_info['llm_model']['model_name']}")
            self.stdout.write(f"  🧠 Embedding: {model_info['embedding_model']['model_name']}")
            self.stdout.write(f"  💾 Device: {model_info['system_info']['device']}")
            self.stdout.write(f"  ⚡ Mode: {model_info['system_info']['mode']}")
            
            self.stdout.write(self.style.SUCCESS('\n🎉 Models are ready for fast inference!'))
            
        except Exception as e:
            self.stdout.write(self.style.ERROR(f'❌ Model warmup failed: {str(e)}'))
            raise
