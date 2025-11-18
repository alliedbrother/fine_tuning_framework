"""
Fine-tuning Agent
Handles real model fine-tuning with LoRA (Low-Rank Adaptation)
"""

import logging
import os
import json
import torch
from typing import Dict, List, Any, Optional
from pathlib import Path
from datetime import datetime

# Import ML libraries
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    TrainingArguments
)
from peft import (
    LoraConfig,
    get_peft_model,
    PeftModel
)
from trl import SFTTrainer
from datasets import Dataset
from django.conf import settings

# Import quantization only if available (bitsandbytes doesn't work on MPS/Mac)
try:
    from transformers import BitsAndBytesConfig
    from peft import prepare_model_for_kbit_training
    QUANTIZATION_AVAILABLE = True
except Exception as e:
    QUANTIZATION_AVAILABLE = False
    BitsAndBytesConfig = None
    prepare_model_for_kbit_training = None

logger = logging.getLogger(__name__)


class FinetuningAgent:
    """Agent responsible for fine-tuning models with generated Q&A pairs using LoRA"""

    def __init__(self):
        self.device = self._detect_device()
        self.models_dir = Path("/Users/saiakhil/Documents/Thesis/self_learning_llms/finetuned_models")
        self.models_dir.mkdir(exist_ok=True)
        logger.info(f"🔧 FinetuningAgent initialized with device: {self.device}")

    def _detect_device(self) -> str:
        """Detect the best available device for training"""
        if torch.cuda.is_available():
            return "cuda"
        elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
            return "mps"
        else:
            return "cpu"

    async def finetune_model(self, state: Dict[str, Any]) -> Dict[str, Any]:
        """
        Fine-tune the selected model with generated Q&A pairs using LoRA

        Args:
            state: Current pipeline state with Q&A generation results

        Returns:
            Dict containing fine-tuning results
        """
        try:
            logger.info("🧠 Starting REAL LoRA fine-tuning...")

            # Get configuration
            target_model = state.get('target_model', 'BIO_GPT')
            finetuning_method = state.get('finetuning_method', 'lora')
            qa_data = state.get('qa_generation', {})
            qa_pairs = qa_data.get('qa_pairs', [])

            if not qa_pairs:
                return {
                    "status": "error",
                    "message": "No Q&A pairs available for fine-tuning",
                    "training_loss": None,
                    "epochs_completed": 0,
                    "model_path": None
                }

            logger.info(f"🔧 Fine-tuning {target_model} with {finetuning_method} method")
            logger.info(f"📊 Training data: {len(qa_pairs)} Q&A pairs")
            logger.info(f"🖥️  Device: {self.device}")

            # Perform actual fine-tuning
            if finetuning_method == 'lora':
                result = await self._train_with_lora(target_model, qa_pairs, state)
            else:
                result = {
                    "status": "error",
                    "message": "Full fine-tuning not implemented. Use 'lora' method.",
                    "training_loss": None,
                    "epochs_completed": 0,
                    "model_path": None
                }

            if result.get('status') == 'success':
                logger.info(f"✅ Fine-tuning completed: Loss {result.get('final_loss', 'N/A')}")
            else:
                logger.error(f"❌ Fine-tuning failed: {result.get('message', 'Unknown error')}")

            return result

        except Exception as e:
            logger.error(f"❌ Fine-tuning failed with exception: {str(e)}")
            import traceback
            logger.error(traceback.format_exc())
            return {
                "status": "error",
                "message": str(e),
                "training_loss": None,
                "epochs_completed": 0,
                "model_path": None
            }

    async def _train_with_lora(self, target_model: str, qa_pairs: List[Dict], state: Dict[str, Any]) -> Dict[str, Any]:
        """
        Train model with LoRA (Low-Rank Adaptation)

        Args:
            target_model: Model key from settings (e.g., 'BIO_GPT')
            qa_pairs: List of Q&A pairs
            state: Pipeline state

        Returns:
            Training results dictionary
        """
        import time
        start_time = time.time()

        try:
            # Step 1: Get model configuration
            model_config = settings.ML_MODELS.get(target_model)
            if not model_config:
                raise ValueError(f"Model {target_model} not found in settings")

            base_model_name = model_config['model_name']
            logger.info(f"📦 Loading base model: {base_model_name}")

            # Step 2: Prepare dataset
            logger.info("📝 Preparing training dataset...")
            dataset = self._prepare_dataset(qa_pairs)
            logger.info(f"✅ Dataset prepared: {len(dataset)} samples")

            # Step 3: Load tokenizer
            logger.info("🔤 Loading tokenizer...")
            tokenizer = AutoTokenizer.from_pretrained(base_model_name, trust_remote_code=True)

            # Set padding token if not present
            if tokenizer.pad_token is None:
                tokenizer.pad_token = tokenizer.eos_token
                tokenizer.pad_token_id = tokenizer.eos_token_id

            # Step 4: Configure quantization for memory efficiency (if available)
            quantization_config = None
            if QUANTIZATION_AVAILABLE and self.device == "cuda":
                logger.info("⚙️  Configuring 4-bit quantization...")
                quantization_config = self._get_quantization_config()
            else:
                logger.info("⚠️  Quantization not available (using float16 on MPS/CPU)")

            # Step 5: Load model
            logger.info(f"🤖 Loading model: {base_model_name}")
            model = AutoModelForCausalLM.from_pretrained(
                base_model_name,
                quantization_config=quantization_config,
                device_map="auto" if self.device == "cuda" and quantization_config else None,
                trust_remote_code=True,
                torch_dtype=torch.float16 if self.device != "cpu" else torch.float32,
            )

            # Move to device if not using device_map
            if self.device in ["mps", "cpu"]:
                model = model.to(self.device)

            logger.info("✅ Model loaded successfully")

            # Step 6: Prepare model for k-bit training (only if quantization is used)
            model.gradient_checkpointing_enable()
            if quantization_config and QUANTIZATION_AVAILABLE:
                logger.info("🔧 Preparing model for k-bit training...")
                model = prepare_model_for_kbit_training(model)

            # Step 7: Configure LoRA
            logger.info("🎛️  Configuring LoRA adapters...")
            peft_config = self._get_lora_config()
            model = get_peft_model(model, peft_config)

            # Print trainable parameters
            trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
            total_params = sum(p.numel() for p in model.parameters())
            logger.info(f"📊 Trainable params: {trainable_params:,} / {total_params:,} ({100 * trainable_params / total_params:.2f}%)")

            # Step 8: Configure training arguments
            logger.info("📋 Configuring training arguments...")

            # Create output directory with timestamp
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            output_dir = self.models_dir / f"{target_model}_lora_{timestamp}"
            output_dir.mkdir(exist_ok=True)

            training_args = TrainingArguments(
                output_dir=str(output_dir),
                num_train_epochs=3,
                per_device_train_batch_size=2,  # Small batch for memory
                gradient_accumulation_steps=4,  # Effective batch size = 2*4 = 8
                learning_rate=2e-4,
                warmup_steps=50,
                logging_steps=5,
                save_steps=100,
                save_total_limit=2,
                fp16=True if self.device == "cuda" else False,
                optim="adamw_torch",
                report_to="none",  # Disable wandb/tensorboard
                disable_tqdm=False,
            )

            # Step 9: Create trainer
            logger.info("🏋️  Creating SFT Trainer...")

            def formatting_func(example):
                """Format examples for training"""
                text = f"### Question: {example['question']}\n### Answer: {example['answer']}"
                return text

            trainer = SFTTrainer(
                model=model,
                train_dataset=dataset,
                tokenizer=tokenizer,
                args=training_args,
                peft_config=peft_config,
                formatting_func=formatting_func,
                max_seq_length=512,
            )

            # Step 10: Train!
            logger.info("🚀 Starting training...")
            logger.info("=" * 60)

            train_result = trainer.train()

            logger.info("=" * 60)
            logger.info("✅ Training completed!")

            # Step 11: Save the model
            logger.info("💾 Saving LoRA adapters...")
            final_model_path = output_dir / "final_checkpoint"
            trainer.save_model(str(final_model_path))
            tokenizer.save_pretrained(str(final_model_path))

            # Save training metadata
            metadata = {
                "base_model": base_model_name,
                "target_model": target_model,
                "training_samples": len(qa_pairs),
                "epochs": training_args.num_train_epochs,
                "learning_rate": training_args.learning_rate,
                "lora_rank": peft_config.r,
                "lora_alpha": peft_config.lora_alpha,
                "device": self.device,
                "timestamp": timestamp,
            }

            with open(output_dir / "metadata.json", "w") as f:
                json.dump(metadata, f, indent=2)

            logger.info(f"💾 Model saved to: {final_model_path}")

            # Step 12: Extract metrics
            training_duration = time.time() - start_time
            final_loss = train_result.training_loss

            # Get training logs
            training_logs = []
            if hasattr(trainer.state, 'log_history'):
                for entry in trainer.state.log_history:
                    if 'loss' in entry:
                        training_logs.append({
                            'epoch': entry.get('epoch', 0),
                            'step': entry.get('step', 0),
                            'loss': entry.get('loss', 0),
                            'learning_rate': entry.get('learning_rate', 0),
                        })

            result = {
                "status": "success",
                "final_loss": round(final_loss, 4),
                "initial_loss": training_logs[0]['loss'] if training_logs else None,
                "epochs_completed": int(training_args.num_train_epochs),
                "model_path": str(final_model_path),
                "adapter_path": str(final_model_path),
                "training_duration": round(training_duration, 2),
                "training_logs": training_logs[-10:],  # Last 10 entries
                "method_used": "lora",
                "target_model": target_model,
                "base_model": base_model_name,
                "training_data_size": len(qa_pairs),
                "trainable_parameters": trainable_params,
                "total_parameters": total_params,
                "trainable_percentage": round(100 * trainable_params / total_params, 2),
                "hyperparameters": {
                    "learning_rate": training_args.learning_rate,
                    "batch_size": training_args.per_device_train_batch_size,
                    "gradient_accumulation_steps": training_args.gradient_accumulation_steps,
                    "lora_rank": peft_config.r,
                    "lora_alpha": peft_config.lora_alpha,
                    "lora_dropout": peft_config.lora_dropout,
                    "max_seq_length": 512,
                },
                "device": self.device,
                "metadata": metadata,
            }

            return result

        except Exception as e:
            logger.error(f"❌ Training failed: {str(e)}")
            import traceback
            logger.error(traceback.format_exc())

            return {
                "status": "error",
                "message": str(e),
                "training_loss": None,
                "epochs_completed": 0,
                "model_path": None,
            }

    def _prepare_dataset(self, qa_pairs: List[Dict]) -> Dataset:
        """
        Prepare HuggingFace dataset from Q&A pairs

        Args:
            qa_pairs: List of Q&A dictionaries

        Returns:
            HuggingFace Dataset
        """
        # Extract questions and answers
        data = {
            "question": [qa["question"] for qa in qa_pairs],
            "answer": [qa["answer"] for qa in qa_pairs],
        }

        return Dataset.from_dict(data)

    def _get_quantization_config(self) -> Optional[object]:
        """
        Get quantization configuration based on device

        Returns:
            BitsAndBytesConfig or None
        """
        if not QUANTIZATION_AVAILABLE or self.device != "cuda":
            return None

        # Use 4-bit quantization for memory efficiency (CUDA only)
        return BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
        )

    def _get_lora_config(self) -> LoraConfig:
        """
        Get LoRA configuration

        Returns:
            LoraConfig
        """
        return LoraConfig(
            r=16,  # Rank - lower for faster training
            lora_alpha=32,  # Alpha scaling
            lora_dropout=0.05,  # Dropout for regularization
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=[
                "q_proj",
                "k_proj",
                "v_proj",
                "o_proj",
                "gate_proj",
                "up_proj",
                "down_proj",
            ],  # Target attention and MLP layers
        )

    def load_finetuned_model(self, model_path: str, base_model: str):
        """
        Load a fine-tuned model with LoRA adapters

        Args:
            model_path: Path to saved LoRA adapters
            base_model: Base model name

        Returns:
            Tuple of (model, tokenizer)
        """
        try:
            logger.info(f"📦 Loading fine-tuned model from: {model_path}")

            # Load tokenizer
            tokenizer = AutoTokenizer.from_pretrained(model_path)

            # Load base model
            base_model_obj = AutoModelForCausalLM.from_pretrained(
                base_model,
                device_map="auto",
                trust_remote_code=True,
            )

            # Load LoRA adapters
            model = PeftModel.from_pretrained(base_model_obj, model_path)

            logger.info("✅ Fine-tuned model loaded successfully")

            return model, tokenizer

        except Exception as e:
            logger.error(f"❌ Failed to load fine-tuned model: {str(e)}")
            raise









