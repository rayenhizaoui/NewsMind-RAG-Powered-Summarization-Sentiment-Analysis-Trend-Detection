"""
Fine-Tuning Script for Mistral Model on Multi-News Dataset
============================================================

This script fine-tunes a Mistral model to improve RAG performance on document summarization.
It uses QLoRA (Quantized Low-Rank Adaptation) for efficient training on consumer hardware.

Features:
- Uses Mistral-7B as base model
- QLoRA for memory-efficient training
- Custom prompt templates for RAG tasks
- Evaluation metrics (ROUGE, BLEU)
- Model saving and Ollama integration

Requirements:
    pip install transformers peft datasets accelerate bitsandbytes trl rouge-score nltk torch

Author: RAG Fine-Tuning Pipeline
Date: 2025-10-17
"""

import os
import json
import time
from datetime import datetime
import pandas as pd
import torch
from datasets import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    BitsAndBytesConfig,
    TrainingArguments,
    Trainer,
    DataCollatorForLanguageModeling
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from trl import SFTTrainer
import nltk
from rouge_score import rouge_scorer
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction

# Download NLTK data
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt', quiet=True)

# ============================================================
# Configuration
# ============================================================

class FineTuningConfig:
    """Configuration for fine-tuning process"""
    
    # Model Configuration
    BASE_MODEL = "mistralai/Mistral-7B-v0.1"  # Base Mistral model
    OUTPUT_DIR = "./fine_tuned_mistral"
    
    # Dataset Configuration
    DATASET_PATH = "llm_cleaned_dataset/llm_cleaned_dataset.csv"
    DOC_COLUMN = "llm_cleaned_document"
    SUMMARY_COLUMN = "llm_cleaned_summary"
    MAX_SAMPLES = None  # None = use all data, or set a number for testing
    TRAIN_TEST_SPLIT = 0.1  # 10% for validation
    
    # QLoRA Configuration
    LOAD_IN_4BIT = True
    BNB_4BIT_COMPUTE_DTYPE = torch.float16
    BNB_4BIT_QUANT_TYPE = "nf4"
    USE_NESTED_QUANT = True
    
    # LoRA Configuration
    LORA_R = 64  # Rank of LoRA matrices
    LORA_ALPHA = 16  # Scaling factor
    LORA_DROPOUT = 0.1
    LORA_TARGET_MODULES = [
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj"
    ]
    
    # Training Configuration
    NUM_EPOCHS = 3
    BATCH_SIZE = 4  # Per device
    GRADIENT_ACCUMULATION_STEPS = 4  # Effective batch size = 4 * 4 = 16
    LEARNING_RATE = 2e-4
    MAX_GRAD_NORM = 0.3
    WARMUP_RATIO = 0.03
    LR_SCHEDULER_TYPE = "cosine"
    LOGGING_STEPS = 10
    SAVE_STEPS = 100
    EVAL_STEPS = 100
    
    # Generation Configuration
    MAX_LENGTH = 2048  # Maximum sequence length
    MAX_NEW_TOKENS = 512  # Maximum tokens to generate
    TEMPERATURE = 0.7
    TOP_P = 0.9
    
    # Prompt Template
    PROMPT_TEMPLATE = """### Instruction:
Tu es un assistant expert en résumé de documents. Voici plusieurs documents d'actualité. Génère un résumé concis et informatif qui capture les points clés.

### Documents:
{documents}

### Question:
{question}

### Réponse:
"""

    @classmethod
    def save_config(cls, filepath):
        """Save configuration to JSON file"""
        # Create directory if it doesn't exist
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        
        config_dict = {}
        for key, value in cls.__dict__.items():
            if not key.startswith('_') and not callable(value):
                # Convert torch dtypes to string
                if hasattr(value, '__module__') and 'torch' in str(value.__module__):
                    config_dict[key] = str(value)
                else:
                    config_dict[key] = value
        
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(config_dict, f, indent=2)
        print(f"✅ Configuration sauvegardée: {filepath}")


# ============================================================
# Data Preparation
# ============================================================

class DataPreparator:
    """Prepares dataset for fine-tuning"""
    
    def __init__(self, config):
        self.config = config
        
    def load_data(self):
        """Load and prepare dataset"""
        print("📂 Chargement du dataset...")
        
        if not os.path.exists(self.config.DATASET_PATH):
            raise FileNotFoundError(f"Dataset non trouvé: {self.config.DATASET_PATH}")
        
        df = pd.read_csv(self.config.DATASET_PATH)
        print(f"   ✓ {len(df)} exemples chargés")
        
        # Filter valid examples
        df = df[
            (df[self.config.DOC_COLUMN].notna()) & 
            (df[self.config.SUMMARY_COLUMN].notna())
        ]
        
        # Limit samples if specified
        if self.config.MAX_SAMPLES:
            df = df.head(self.config.MAX_SAMPLES)
            print(f"   ✓ Limité à {len(df)} exemples")
        
        return df
    
    def create_prompts(self, df):
        """Create training prompts from documents and summaries"""
        print("🔧 Création des prompts d'entraînement...")
        
        prompts = []
        for _, row in df.iterrows():
            doc = row[self.config.DOC_COLUMN]
            summary = row[self.config.SUMMARY_COLUMN]
            
            # Truncate document if too long
            if len(doc) > 3000:
                doc = doc[:3000] + "..."
            
            # Create instruction-following prompt
            prompt = f"""### Instruction:
Tu es un assistant expert en résumé de documents. Génère un résumé concis et informatif du document suivant.

### Document:
{doc}

### Résumé:
{summary}"""
            
            prompts.append({"text": prompt})
        
        print(f"   ✓ {len(prompts)} prompts créés")
        return Dataset.from_list(prompts)
    
    def prepare_datasets(self):
        """Load data and split into train/validation"""
        df = self.load_data()
        dataset = self.create_prompts(df)
        
        # Split dataset
        split = dataset.train_test_split(
            test_size=self.config.TRAIN_TEST_SPLIT,
            seed=42
        )
        
        train_dataset = split['train']
        eval_dataset = split['test']
        
        print(f"📊 Split: {len(train_dataset)} train, {len(eval_dataset)} validation")
        
        return train_dataset, eval_dataset


# ============================================================
# Model Training
# ============================================================

class MistralFineTuner:
    """Fine-tunes Mistral model using QLoRA"""
    
    def __init__(self, config):
        self.config = config
        self.model = None
        self.tokenizer = None
        
    def setup_model_and_tokenizer(self):
        """Load model and tokenizer with quantization"""
        print("🤖 Chargement du modèle de base...")
        
        # BitsAndBytes configuration for 4-bit quantization
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=self.config.LOAD_IN_4BIT,
            bnb_4bit_compute_dtype=self.config.BNB_4BIT_COMPUTE_DTYPE,
            bnb_4bit_quant_type=self.config.BNB_4BIT_QUANT_TYPE,
            bnb_4bit_use_double_quant=self.config.USE_NESTED_QUANT
        )
        
        # Load tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.config.BASE_MODEL,
            trust_remote_code=True
        )
        self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = "right"
        
        # Load model with quantization
        self.model = AutoModelForCausalLM.from_pretrained(
            self.config.BASE_MODEL,
            quantization_config=bnb_config,
            device_map="auto",
            trust_remote_code=True
        )
        
        print(f"   ✓ Modèle chargé: {self.config.BASE_MODEL}")
        
    def setup_peft(self):
        """Configure PEFT (LoRA)"""
        print("🔧 Configuration de LoRA...")
        
        # Prepare model for k-bit training
        self.model = prepare_model_for_kbit_training(self.model)
        
        # LoRA configuration
        peft_config = LoraConfig(
            r=self.config.LORA_R,
            lora_alpha=self.config.LORA_ALPHA,
            lora_dropout=self.config.LORA_DROPOUT,
            target_modules=self.config.LORA_TARGET_MODULES,
            bias="none",
            task_type="CAUSAL_LM"
        )
        
        # Apply LoRA
        self.model = get_peft_model(self.model, peft_config)
        
        # Print trainable parameters
        trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        all_params = sum(p.numel() for p in self.model.parameters())
        trainable_percent = 100 * trainable_params / all_params
        
        print(f"   ✓ Paramètres entraînables: {trainable_params:,} / {all_params:,} ({trainable_percent:.2f}%)")
        
    def train(self, train_dataset, eval_dataset):
        """Train the model"""
        print("🚀 Démarrage de l'entraînement...")
        
        # Create output directory
        os.makedirs(self.config.OUTPUT_DIR, exist_ok=True)
        
        # Training arguments
        training_args = TrainingArguments(
            output_dir=self.config.OUTPUT_DIR,
            num_train_epochs=self.config.NUM_EPOCHS,
            per_device_train_batch_size=self.config.BATCH_SIZE,
            per_device_eval_batch_size=self.config.BATCH_SIZE,
            gradient_accumulation_steps=self.config.GRADIENT_ACCUMULATION_STEPS,
            learning_rate=self.config.LEARNING_RATE,
            max_grad_norm=self.config.MAX_GRAD_NORM,
            warmup_ratio=self.config.WARMUP_RATIO,
            lr_scheduler_type=self.config.LR_SCHEDULER_TYPE,
            logging_steps=self.config.LOGGING_STEPS,
            save_steps=self.config.SAVE_STEPS,
            eval_steps=self.config.EVAL_STEPS,
            evaluation_strategy="steps",
            save_strategy="steps",
            load_best_model_at_end=True,
            report_to="none",
            fp16=True,
            optim="paged_adamw_8bit",
            save_total_limit=3
        )
        
        # SFT Trainer (Supervised Fine-Tuning)
        trainer = SFTTrainer(
            model=self.model,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            tokenizer=self.tokenizer,
            args=training_args,
            dataset_text_field="text",
            max_seq_length=self.config.MAX_LENGTH,
            packing=False
        )
        
        # Start training
        start_time = time.time()
        print(f"\n{'='*60}")
        print("🎯 Entraînement en cours...")
        print(f"{'='*60}\n")
        
        trainer.train()
        
        training_time = time.time() - start_time
        print(f"\n✅ Entraînement terminé en {training_time/60:.2f} minutes")
        
        # Save final model
        print("💾 Sauvegarde du modèle...")
        trainer.save_model()
        self.tokenizer.save_pretrained(self.config.OUTPUT_DIR)
        
        print(f"   ✓ Modèle sauvegardé dans: {self.config.OUTPUT_DIR}")
        
        return trainer


# ============================================================
# Model Evaluation
# ============================================================

class ModelEvaluator:
    """Evaluates fine-tuned model"""
    
    def __init__(self, model, tokenizer, config):
        self.model = model
        self.tokenizer = tokenizer
        self.config = config
        self.rouge_scorer = rouge_scorer.RougeScorer(
            ['rouge1', 'rouge2', 'rougeL'],
            use_stemmer=True
        )
        
    def generate_summary(self, document, question="Génère un résumé de ce document"):
        """Generate summary for a document"""
        prompt = f"""### Instruction:
Tu es un assistant expert en résumé de documents. Génère un résumé concis et informatif du document suivant.

### Document:
{document}

### Résumé:
"""
        
        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=self.config.MAX_LENGTH
        ).to(self.model.device)
        
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=self.config.MAX_NEW_TOKENS,
                temperature=self.config.TEMPERATURE,
                top_p=self.config.TOP_P,
                do_sample=True,
                pad_token_id=self.tokenizer.eos_token_id
            )
        
        generated_text = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        
        # Extract only the generated summary
        if "### Résumé:" in generated_text:
            summary = generated_text.split("### Résumé:")[-1].strip()
        else:
            summary = generated_text.strip()
        
        return summary
    
    def evaluate_on_samples(self, eval_df, num_samples=10):
        """Evaluate model on sample documents"""
        print(f"\n📊 Évaluation sur {num_samples} exemples...")
        
        eval_df = eval_df.head(num_samples)
        results = []
        
        for idx, row in eval_df.iterrows():
            doc = row[self.config.DOC_COLUMN]
            reference = row[self.config.SUMMARY_COLUMN]
            
            # Truncate document
            if len(doc) > 2000:
                doc = doc[:2000] + "..."
            
            print(f"\n{'─'*60}")
            print(f"Exemple {idx + 1}/{num_samples}")
            print(f"{'─'*60}")
            
            # Generate summary
            start_time = time.time()
            generated = self.generate_summary(doc)
            gen_time = time.time() - start_time
            
            # Calculate metrics
            rouge_scores = self.rouge_scorer.score(reference, generated)
            
            # BLEU score
            reference_tokens = reference.lower().split()
            generated_tokens = generated.lower().split()
            smoothing = SmoothingFunction().method1
            bleu = sentence_bleu(
                [reference_tokens],
                generated_tokens,
                smoothing_function=smoothing
            )
            
            result = {
                'rouge1_f': rouge_scores['rouge1'].fmeasure,
                'rouge2_f': rouge_scores['rouge2'].fmeasure,
                'rougeL_f': rouge_scores['rougeL'].fmeasure,
                'bleu': bleu,
                'gen_time': gen_time,
                'reference': reference,
                'generated': generated
            }
            results.append(result)
            
            # Print results
            print(f"\n📄 Document (extrait): {doc[:200]}...")
            print(f"\n✅ Référence: {reference[:200]}...")
            print(f"\n🤖 Généré: {generated[:200]}...")
            print(f"\n📈 Métriques:")
            print(f"   • ROUGE-1: {result['rouge1_f']:.3f}")
            print(f"   • ROUGE-2: {result['rouge2_f']:.3f}")
            print(f"   • ROUGE-L: {result['rougeL_f']:.3f}")
            print(f"   • BLEU: {result['bleu']:.3f}")
            print(f"   • Temps: {gen_time:.2f}s")
        
        # Aggregate results
        avg_results = {
            'avg_rouge1': sum(r['rouge1_f'] for r in results) / len(results),
            'avg_rouge2': sum(r['rouge2_f'] for r in results) / len(results),
            'avg_rougeL': sum(r['rougeL_f'] for r in results) / len(results),
            'avg_bleu': sum(r['bleu'] for r in results) / len(results),
            'avg_time': sum(r['gen_time'] for r in results) / len(results)
        }
        
        print(f"\n{'='*60}")
        print("📊 RÉSULTATS MOYENS")
        print(f"{'='*60}")
        print(f"ROUGE-1: {avg_results['avg_rouge1']:.3f}")
        print(f"ROUGE-2: {avg_results['avg_rouge2']:.3f}")
        print(f"ROUGE-L: {avg_results['avg_rougeL']:.3f}")
        print(f"BLEU: {avg_results['avg_bleu']:.3f}")
        print(f"Temps moyen: {avg_results['avg_time']:.2f}s")
        
        return results, avg_results


# ============================================================
# Model Export for Ollama
# ============================================================

class OllamaExporter:
    """Export fine-tuned model for Ollama"""
    
    def __init__(self, config):
        self.config = config
        
    def create_modelfile(self, model_name="mistral-finetuned-multinews"):
        """Create Ollama Modelfile"""
        modelfile_path = os.path.join(self.config.OUTPUT_DIR, "Modelfile")
        
        modelfile_content = f"""FROM {self.config.OUTPUT_DIR}/merged_model

TEMPLATE \"\"\"### Instruction:
Tu es un assistant expert en résumé de documents. Voici plusieurs documents d'actualité. Génère un résumé concis et informatif qui capture les points clés.

### Documents:
{{{{ .Prompt }}}}

### Résumé:
\"\"\"

PARAMETER temperature {self.config.TEMPERATURE}
PARAMETER top_p {self.config.TOP_P}
PARAMETER stop "###"
PARAMETER stop "</s>"

SYSTEM \"\"\"Tu es un assistant expert en résumé de documents d'actualité. Tu génères des résumés concis, informatifs et bien structurés.\"\"\"
"""
        
        with open(modelfile_path, 'w', encoding='utf-8') as f:
            f.write(modelfile_content)
        
        print(f"✅ Modelfile créé: {modelfile_path}")
        print(f"\nPour importer dans Ollama:")
        print(f"   1. Mergez d'abord les adapters LoRA avec le modèle de base")
        print(f"   2. Ensuite exécutez: ollama create {model_name} -f {modelfile_path}")
        
        return modelfile_path
    
    def save_merge_script(self):
        """Create script to merge LoRA adapters"""
        script_path = os.path.join(self.config.OUTPUT_DIR, "merge_adapters.py")
        
        script_content = '''"""
Script to merge LoRA adapters with base model
"""
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

# Paths
base_model = "mistralai/Mistral-7B-v0.1"
adapter_path = "./fine_tuned_mistral"
output_path = "./fine_tuned_mistral/merged_model"

print("Loading base model...")
model = AutoModelForCausalLM.from_pretrained(
    base_model,
    torch_dtype="auto",
    device_map="auto"
)

print("Loading LoRA adapters...")
model = PeftModel.from_pretrained(model, adapter_path)

print("Merging adapters with base model...")
model = model.merge_and_unload()

print("Saving merged model...")
model.save_pretrained(output_path)

print("Loading and saving tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(base_model)
tokenizer.save_pretrained(output_path)

print(f"✅ Merged model saved to: {output_path}")
'''
        
        with open(script_path, 'w', encoding='utf-8') as f:
            f.write(script_content)
        
        print(f"✅ Script de merge créé: {script_path}")
        
        return script_path


# ============================================================
# Main Pipeline
# ============================================================

def main():
    """Main fine-tuning pipeline"""
    print("\n" + "="*60)
    print("🚀 FINE-TUNING MISTRAL POUR RAG - MULTI-NEWS")
    print("="*60 + "\n")
    
    config = FineTuningConfig()
    
    # Create output directory
    os.makedirs(config.OUTPUT_DIR, exist_ok=True)
    
    # Step 1: Prepare data
    print("\n" + "─"*60)
    print("ÉTAPE 1: PRÉPARATION DES DONNÉES")
    print("─"*60)
    preparator = DataPreparator(config)
    train_dataset, eval_dataset = preparator.prepare_datasets()
    
    # Step 2: Setup and train model
    print("\n" + "─"*60)
    print("ÉTAPE 2: ENTRAÎNEMENT DU MODÈLE")
    print("─"*60)
    fine_tuner = MistralFineTuner(config)
    fine_tuner.setup_model_and_tokenizer()
    fine_tuner.setup_peft()
    trainer = fine_tuner.train(train_dataset, eval_dataset)
    
    # Step 3: Evaluate model
    print("\n" + "─"*60)
    print("ÉTAPE 3: ÉVALUATION DU MODÈLE")
    print("─"*60)
    
    # Load evaluation data
    eval_df = pd.read_csv(config.DATASET_PATH).tail(20)  # Last 20 for evaluation
    
    evaluator = ModelEvaluator(fine_tuner.model, fine_tuner.tokenizer, config)
    results, avg_results = evaluator.evaluate_on_samples(eval_df, num_samples=10)
    
    # Save evaluation results
    eval_results_path = os.path.join(config.OUTPUT_DIR, "evaluation_results.json")
    with open(eval_results_path, 'w', encoding='utf-8') as f:
        json.dump({
            'average_metrics': avg_results,
            'detailed_results': results
        }, f, indent=2, ensure_ascii=False)
    print(f"\n✅ Résultats d'évaluation sauvegardés: {eval_results_path}")
    
    # Step 4: Export for Ollama
    print("\n" + "─"*60)
    print("ÉTAPE 4: EXPORT POUR OLLAMA")
    print("─"*60)
    exporter = OllamaExporter(config)
    exporter.save_merge_script()
    exporter.create_modelfile()
    
    # Final summary
    print("\n" + "="*60)
    print("✅ FINE-TUNING TERMINÉ AVEC SUCCÈS!")
    print("="*60)
    print(f"\n📁 Modèle sauvegardé dans: {config.OUTPUT_DIR}")
    print(f"\n📊 Métriques finales:")
    print(f"   • ROUGE-1: {avg_results['avg_rouge1']:.3f}")
    print(f"   • ROUGE-2: {avg_results['avg_rouge2']:.3f}")
    print(f"   • ROUGE-L: {avg_results['avg_rougeL']:.3f}")
    print(f"   • BLEU: {avg_results['avg_bleu']:.3f}")
    
    print(f"\n📝 Prochaines étapes:")
    print(f"   1. Exécutez: python {config.OUTPUT_DIR}/merge_adapters.py")
    print(f"   2. Créez le modèle Ollama: ollama create mistral-multinews -f {config.OUTPUT_DIR}/Modelfile")
    print(f"   3. Utilisez-le dans votre RAG: ollama run mistral-multinews")
    
    print("\n" + "="*60 + "\n")


if __name__ == "__main__":
    main()
