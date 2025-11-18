"""
Medical Chat Model Testing - Focused on Working Models
Testing specific medical/domain models that should work with our setup
"""

import os
import sys

# Test basic imports first
print("🔍 Testing basic imports...")
try:
    import torch
    print(f"✅ PyTorch: {torch.__version__}")
except Exception as e:
    print(f"❌ PyTorch import failed: {e}")
    sys.exit(1)

try:
    from transformers import AutoTokenizer, AutoModelForCausalLM
    print(f"✅ Transformers imported successfully")
except Exception as e:
    print(f"❌ Transformers import failed: {e}")
    sys.exit(1)

# Device setup
device = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
print(f"🖥️  Using device: {device}")
print("=" * 60)

def test_simple_model(model_name, test_prompt="What are the symptoms of diabetes?"):
    """Test a model with a simple medical question"""
    print(f"\n🧪 Testing: {model_name}")
    print("-" * 40)
    
    try:
        # Load tokenizer
        print("📥 Loading tokenizer...")
        tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        
        print("📥 Loading model...")
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.float32 if device == "mps" else torch.float16,
            device_map="auto" if device != "mps" else None,
            trust_remote_code=True
        )
        
        if device == "mps":
            model = model.to(device)
        
        print(f"✅ Model loaded successfully")
        
        # Test generation
        print(f"❓ Testing question: {test_prompt}")
        
        # Choose prompt format based on model type
        if "gemma" in model_name.lower():
            # Gemma models prefer instruction format
            prompt = f"<start_of_turn>user\n{test_prompt}<end_of_turn>\n<start_of_turn>model\n"
        elif "biogpt" in model_name.lower():
            # BioGPT prefers medical context
            prompt = f"Medical Question: {test_prompt}\nMedical Answer:"
        elif "dialogpt" in model_name.lower():
            # DialoGPT is conversational
            prompt = f"{test_prompt}"
        else:
            # Default format
            prompt = f"Question: {test_prompt}\nAnswer:"
        
        inputs = tokenizer.encode(prompt, return_tensors="pt").to(device)
        
        with torch.no_grad():
            outputs = model.generate(
                inputs,
                max_new_tokens=50,
                temperature=0.7,
                do_sample=True,
                pad_token_id=tokenizer.eos_token_id,
                eos_token_id=tokenizer.eos_token_id
            )
        
        response = tokenizer.decode(outputs[0][len(inputs[0]):], skip_special_tokens=True)
        print(f"💬 Response: {response.strip()}")
        
        print(f"✅ {model_name} - WORKING!")
        return True
        
    except Exception as e:
        print(f"❌ {model_name} - FAILED: {e}")
        return False

def test_medgemma_style(model_name, test_prompt="What are the symptoms of diabetes?"):
    """Test MedGemma models with specialized medical prompting"""
    print(f"\n🏥 Testing MedGemma-style: {model_name}")
    print("-" * 40)
    
    try:
        # Load tokenizer and model
        print("📥 Loading tokenizer...")
        tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        
        print("📥 Loading model...")
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.bfloat16 if device != "mps" else torch.float32,
            device_map="auto" if device != "mps" else None,
            trust_remote_code=True
        )
        
        if device == "mps":
            model = model.to(device)
        
        print(f"✅ Model loaded successfully")
        
        # Medical-focused prompting similar to MedGemma
        medical_prompt = f"""You are a medical AI assistant. Answer the following medical question accurately and concisely.

Question: {test_prompt}
Answer:"""
        
        print(f"❓ Testing medical question: {test_prompt}")
        
        inputs = tokenizer.encode(medical_prompt, return_tensors="pt").to(device)
        input_len = inputs.shape[-1]
        
        with torch.inference_mode():
            generation = model.generate(
                inputs,
                max_new_tokens=100,
                temperature=0.7,
                do_sample=True,
                pad_token_id=tokenizer.eos_token_id,
                eos_token_id=tokenizer.eos_token_id
            )
            generation = generation[0][input_len:]
        
        decoded = tokenizer.decode(generation, skip_special_tokens=True)
        print(f"🏥 Medical Response: {decoded.strip()}")
        
        print(f"✅ {model_name} - WORKING (MedGemma-style)!")
        return True
        
    except Exception as e:
        print(f"❌ {model_name} - FAILED: {e}")
        return False

# Medical/Healthcare models to test (smaller, more likely to work)
models_to_test = [
    # Start with known working models
    "microsoft/DialoGPT-small",  # Baseline conversational model
    "microsoft/DialoGPT-medium",  # Larger conversational model
    "distilgpt2",  # Lightweight GPT-2 variant
    "gpt2",  # Standard GPT-2
    
    # Medical models (if available)
    "microsoft/BioGPT",  # We know this loads but isn't chat-optimized
    
    # Google MedGemma models (text-only variants)
    "google/gemma-2b",  # Base Gemma model
    "google/gemma-7b",  # Larger Gemma model
    
    # Other medical/instruction models
    "microsoft/DialoGPT-large",  # Largest conversational model
]

print("🚀 Starting Medical Model Testing")
print("=" * 60)

working_models = []
failed_models = []

for model_name in models_to_test:
    # Test with appropriate method based on model type
    if "gemma" in model_name.lower():
        success = test_medgemma_style(model_name)
    else:
        success = test_simple_model(model_name)
    
    if success:
        working_models.append(model_name)
    else:
        failed_models.append(model_name)
    
    print("\n" + "="*60)

# Results
print("\n🏆 FINAL RESULTS")
print("=" * 60)

print(f"\n✅ WORKING MODELS ({len(working_models)}):")
for model in working_models:
    print(f"   • {model}")

print(f"\n❌ FAILED MODELS ({len(failed_models)}):")
for model in failed_models:
    print(f"   • {model}")

if working_models:
    print(f"\n🎯 RECOMMENDATIONS:")
    
    # Find best models by category
    gemma_models = [m for m in working_models if 'gemma' in m.lower()]
    dialog_models = [m for m in working_models if 'dialogpt' in m.lower()]
    medical_models = [m for m in working_models if 'biogpt' in m.lower()]
    
    if gemma_models:
        print(f"\n1. **🏆 BEST FOR MEDICAL**: {gemma_models[0]}")
        print(f"   - Reason: Google's medical-focused model with excellent instruction following")
        print(f"   - Use Case: Primary medical Q&A model")
    
    if dialog_models:
        print(f"\n2. **Best for Chat**: {dialog_models[0]}")
        print(f"   - Reason: Designed for conversational AI")
        print(f"   - Use Case: General conversational responses")
    
    if medical_models:
        print(f"\n3. **Medical Domain**: {medical_models[0]}")
        print(f"   - Reason: Trained on biomedical text")
        print(f"   - Use Case: Medical knowledge base")
    
    print(f"\n4. **Lightweight Option**: distilgpt2 or gpt2 (if working)")
    print(f"   - Reason: Fast, small, good for development testing")
    
    print(f"\n📝 INTEGRATION STEPS:")
    if gemma_models:
        print(f"🏆 RECOMMENDED: Use {gemma_models[0]} as your primary model")
        print(f"1. Replace BioGPT in MultiModelManager with {gemma_models[0]}")
        print(f"2. Use medical instruction prompting format")
        print(f"3. Set torch_dtype to bfloat16 for non-MPS devices")
        print(f"4. Test with medical vs general questions")
    else:
        print(f"1. Choose the best working model from above")
        print(f"2. Replace BioGPT in MultiModelManager with chosen model")
        print(f"3. Adjust prompt formatting for chat-style responses")
        print(f"4. Test with medical vs general questions")
    
else:
    print(f"\n⚠️  No models worked. Possible issues:")
    print(f"1. Environment compatibility problems")
    print(f"2. Network/download issues")
    print(f"3. Memory constraints")
    print(f"\nTry running with a fresh conda environment.")

print(f"\n🔬 Test completed!")

# If we have working models, show next steps
if working_models:
    best_model = working_models[0]
    print(f"\n🚀 READY FOR INTEGRATION:")
    print(f"Best model: {best_model}")
    print(f"Device: {device}")
    print(f"Next: Update MultiModelManager to use {best_model}")    