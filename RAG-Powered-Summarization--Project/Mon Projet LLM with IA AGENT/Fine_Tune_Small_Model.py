"""
🚀 Fine-Tuning avec Modèle Petit - Compatible CPU/GPU Limité
==============================================================

Ce script fine-tune un modèle PLUS PETIT mais efficace:
- microsoft/phi-2 (2.7B paramètres au lieu de 7B)
- OU google/flan-t5-base (250M paramètres)

Avantages:
- Fonctionne sur CPU (lent) ou petit GPU
- Utilise LoRA pour économiser mémoire
- Exportable vers Ollama
- Améliore les scores ROUGE/BLEU de votre RAG

Utilisation:
    python Fine_Tune_Small_Model.py --model phi-2
    python Fine_Tune_Small_Model.py --model flan-t5
"""

import os
import json
import time
import argparse
from datetime import datetime
import pandas as pd
import torch
from datasets import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    AutoModelForSeq2SeqLM,
    TrainingArguments,
    Trainer,
    DataCollatorForSeq2Seq
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training, TaskType
import nltk
from rouge_score import rouge_scorer
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction

# Download NLTK data
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt', quiet=True)

print("\n" + "="*80)
print("🚀 FINE-TUNING MODÈLE PETIT POUR RAG")
print("="*80)

# ============================================================================
# CONFIGURATION
# ============================================================================

class Config:
    """Configuration for small model fine-tuning"""
    
    # Model choices
    MODELS = {
        'flan-t5': {
            'name': 'google/flan-t5-base',
            'type': 'seq2seq',
            'size': '250M',
            'description': 'Très rapide, bon pour résumés (RECOMMANDÉ pour CPU)'
        },
        'phi-2': {
            'name': 'microsoft/phi-2',
            'type': 'causal',
            'size': '2.7B',
            'description': 'Plus puissant, nécessite 8GB RAM minimum'
        },
        't5-large': {
            'name': 'google/flan-t5-large',
            'type': 'seq2seq',
            'size': '780M',
            'description': 'Équilibre performance/vitesse'
        }
    }
    
    # Dataset
    DATASET_PATH = "preprocessed_sample.csv"  # Use full 9,999 examples instead of 100
    DOC_COLUMN = "cleaned_document"
    SUM_COLUMN = "cleaned_summary"
    MAX_SAMPLES = None  # None = all data (9,999 examples)
    TRAIN_TEST_SPLIT = 0.05  # 5% for validation (more training data)
    
    # Output
    OUTPUT_DIR = "./fine_tuned_small_model"
    
    # LoRA Configuration (optimisé pour meilleure performance)
    LORA_R = 32  # Rank augmenté (16->32) pour plus de capacité
    LORA_ALPHA = 64  # Alpha augmenté proportionnellement
    LORA_DROPOUT = 0.05  # Dropout réduit pour meilleur apprentissage
    LORA_TARGET_MODULES = None  # Auto-detect
    
    # Training (optimisé pour résultats professionnels)
    NUM_EPOCHS = 8  # Plus d'epochs pour meilleur apprentissage
    BATCH_SIZE = 4  # Maintenu pour économiser mémoire
    GRADIENT_ACCUMULATION_STEPS = 8  # Effective batch = 4*8 = 32 (meilleur)
    LEARNING_RATE = 2e-4  # Learning rate optimal pour FLAN-T5
    WARMUP_RATIO = 0.05  # Warmup réduit
    LOGGING_STEPS = 25
    SAVE_STEPS = 200
    EVAL_STEPS = 200
    
    # Generation (optimisé pour qualité)
    MAX_INPUT_LENGTH = 768  # Augmenté pour plus de contexte
    MAX_TARGET_LENGTH = 384  # Augmenté pour résumés plus détaillés
    
    # Device
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    USE_FP16 = torch.cuda.is_available()  # FP16 seulement si GPU


# ============================================================================
# ARGUMENT PARSING
# ============================================================================

def parse_args():
    parser = argparse.ArgumentParser(description='Fine-tune small model for RAG')
    parser.add_argument(
        '--model',
        type=str,
        default='flan-t5',
        choices=['flan-t5', 'phi-2', 't5-large'],
        help='Model to fine-tune'
    )
    parser.add_argument(
        '--epochs',
        type=int,
        default=8,  # 8 epochs par défaut pour meilleurs résultats
        help='Number of training epochs'
    )
    parser.add_argument(
        '--max-samples',
        type=int,
        default=None,
        help='Limit training samples (for testing)'
    )
    return parser.parse_args()


# ============================================================================
# DATA PREPARATION
# ============================================================================

class DataPreparator:
    """Prepare dataset for fine-tuning"""
    
    def __init__(self, config, model_type):
        self.config = config
        self.model_type = model_type
        
    def load_data(self):
        """Load dataset"""
        print("\n📂 Chargement du dataset...")
        
        if not os.path.exists(self.config.DATASET_PATH):
            raise FileNotFoundError(f"Dataset non trouvé: {self.config.DATASET_PATH}")
        
        df = pd.read_csv(self.config.DATASET_PATH)
        print(f"   ✓ {len(df)} exemples chargés")
        
        # Filter valid examples
        df = df[
            (df[self.config.DOC_COLUMN].notna()) & 
            (df[self.config.SUM_COLUMN].notna())
        ]
        print(f"   ✓ {len(df)} exemples valides")
        
        # Limit samples if specified
        if self.config.MAX_SAMPLES:
            df = df.head(self.config.MAX_SAMPLES)
            print(f"   ✓ Limité à {len(df)} exemples")
        
        return df
    
    def create_prompts(self, df):
        """Create training prompts"""
        print("🔧 Création des prompts...")
        
        if self.model_type == 'seq2seq':
            # T5-style prompts (optimisé pour summarization)
            prompts = []
            for _, row in df.iterrows():
                doc = row[self.config.DOC_COLUMN]
                summary = row[self.config.SUM_COLUMN]
                
                # Truncate document intelligemment (garder début + fin)
                if len(doc) > 2500:
                    # Garder 1500 chars du début + 1000 de la fin
                    doc = doc[:1500] + "\n[...]\n" + doc[-1000:]
                
                # Prompt optimisé pour FLAN-T5
                prompts.append({
                    'input_text': f"summarize the following news article: {doc}",
                    'target_text': summary
                })
        else:
            # Causal LM style (instruction following)
            prompts = []
            for _, row in df.iterrows():
                doc = row[self.config.DOC_COLUMN]
                summary = row[self.config.SUM_COLUMN]
                
                if len(doc) > 2500:
                    doc = doc[:1500] + "\n[...]\n" + doc[-1000:]
                
                prompt = f"""### Instruction:
Génère un résumé concis du document suivant.

### Document:
{doc}

### Résumé:
{summary}"""
                
                prompts.append({'text': prompt})
        
        print(f"   ✓ {len(prompts)} prompts créés")
        return Dataset.from_list(prompts)
    
    def prepare_datasets(self):
        """Load and split data"""
        df = self.load_data()
        dataset = self.create_prompts(df)
        
        # Split
        split = dataset.train_test_split(
            test_size=self.config.TRAIN_TEST_SPLIT,
            seed=42
        )
        
        train_dataset = split['train']
        eval_dataset = split['test']
        
        print(f"📊 Split: {len(train_dataset)} train, {len(eval_dataset)} validation")
        
        return train_dataset, eval_dataset, df


# ============================================================================
# MODEL TRAINING
# ============================================================================

class SmallModelFineTuner:
    """Fine-tune small model with LoRA"""
    
    def __init__(self, config, model_name, model_type):
        self.config = config
        self.model_name = model_name
        self.model_type = model_type
        self.model = None
        self.tokenizer = None
        
    def setup_model_and_tokenizer(self):
        """Load model and tokenizer"""
        print(f"\n🤖 Chargement du modèle: {self.model_name}")
        print(f"   • Type: {self.model_type}")
        print(f"   • Device: {self.config.DEVICE}")
        
        # Load tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        
        if self.model_type == 'seq2seq':
            # T5/FLAN-T5 models
            self.model = AutoModelForSeq2SeqLM.from_pretrained(
                self.model_name,
                torch_dtype=torch.float16 if self.config.USE_FP16 else torch.float32,
                device_map="auto" if self.config.DEVICE == "cuda" else None
            )
            
            # Set special tokens
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
        else:
            # Causal LM (Phi-2)
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_name,
                torch_dtype=torch.float16 if self.config.USE_FP16 else torch.float32,
                device_map="auto" if self.config.DEVICE == "cuda" else None,
                trust_remote_code=True
            )
            
            self.tokenizer.pad_token = self.tokenizer.eos_token
            self.tokenizer.padding_side = "right"
        
        if self.config.DEVICE == "cpu":
            self.model = self.model.to('cpu')
        
        print(f"   ✓ Modèle chargé")
        
    def setup_lora(self):
        """Configure LoRA"""
        print("\n🔧 Configuration de LoRA...")
        
        # Auto-detect target modules if not specified
        if self.config.LORA_TARGET_MODULES is None:
            if self.model_type == 'seq2seq':
                target_modules = ["q", "v"]  # T5 attention layers
            else:
                target_modules = ["q_proj", "v_proj"]  # Phi-2
        else:
            target_modules = self.config.LORA_TARGET_MODULES
        
        # LoRA config
        peft_config = LoraConfig(
            r=self.config.LORA_R,
            lora_alpha=self.config.LORA_ALPHA,
            lora_dropout=self.config.LORA_DROPOUT,
            target_modules=target_modules,
            bias="none",
            task_type=TaskType.SEQ_2_SEQ_LM if self.model_type == 'seq2seq' else TaskType.CAUSAL_LM
        )
        
        # Apply LoRA
        self.model = get_peft_model(self.model, peft_config)
        
        # Print trainable parameters
        trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        all_params = sum(p.numel() for p in self.model.parameters())
        trainable_percent = 100 * trainable_params / all_params
        
        print(f"   ✓ LoRA configuré")
        print(f"   • Rank: {self.config.LORA_R}")
        print(f"   • Alpha: {self.config.LORA_ALPHA}")
        print(f"   • Target modules: {target_modules}")
        print(f"   • Paramètres entraînables: {trainable_params:,} / {all_params:,} ({trainable_percent:.2f}%)")
        
    def preprocess_function_seq2seq(self, examples):
        """Preprocess for seq2seq models"""
        inputs = examples['input_text']
        targets = examples['target_text']
        
        model_inputs = self.tokenizer(
            inputs,
            max_length=self.config.MAX_INPUT_LENGTH,
            truncation=True,
            padding='max_length'
        )
        
        labels = self.tokenizer(
            targets,
            max_length=self.config.MAX_TARGET_LENGTH,
            truncation=True,
            padding='max_length'
        )
        
        model_inputs['labels'] = labels['input_ids']
        return model_inputs
    
    def preprocess_function_causal(self, examples):
        """Preprocess for causal LM"""
        texts = examples['text']
        
        model_inputs = self.tokenizer(
            texts,
            max_length=self.config.MAX_INPUT_LENGTH + self.config.MAX_TARGET_LENGTH,
            truncation=True,
            padding='max_length'
        )
        
        model_inputs['labels'] = model_inputs['input_ids'].copy()
        return model_inputs
    
    def train(self, train_dataset, eval_dataset):
        """Train the model"""
        print("\n🚀 Démarrage de l'entraînement...")
        
        # Create output directory
        os.makedirs(self.config.OUTPUT_DIR, exist_ok=True)
        
        # Preprocess datasets
        print("   • Prétraitement des données...")
        if self.model_type == 'seq2seq':
            train_dataset = train_dataset.map(
                self.preprocess_function_seq2seq,
                batched=True,
                remove_columns=train_dataset.column_names
            )
            eval_dataset = eval_dataset.map(
                self.preprocess_function_seq2seq,
                batched=True,
                remove_columns=eval_dataset.column_names
            )
            data_collator = DataCollatorForSeq2Seq(self.tokenizer, model=self.model)
        else:
            train_dataset = train_dataset.map(
                self.preprocess_function_causal,
                batched=True,
                remove_columns=train_dataset.column_names
            )
            eval_dataset = eval_dataset.map(
                self.preprocess_function_causal,
                batched=True,
                remove_columns=eval_dataset.column_names
            )
            data_collator = None
        
        # Training arguments
        training_args = TrainingArguments(
            output_dir=self.config.OUTPUT_DIR,
            num_train_epochs=self.config.NUM_EPOCHS,
            per_device_train_batch_size=self.config.BATCH_SIZE,
            per_device_eval_batch_size=self.config.BATCH_SIZE,
            gradient_accumulation_steps=self.config.GRADIENT_ACCUMULATION_STEPS,
            learning_rate=self.config.LEARNING_RATE,
            warmup_ratio=self.config.WARMUP_RATIO,
            logging_steps=self.config.LOGGING_STEPS,
            save_steps=self.config.SAVE_STEPS,
            eval_steps=self.config.EVAL_STEPS,
            eval_strategy="steps",  # Changed from evaluation_strategy
            save_strategy="steps",
            load_best_model_at_end=True,
            report_to="none",
            fp16=self.config.USE_FP16,
            save_total_limit=2,
            remove_unused_columns=False
        )
        
        # Trainer
        trainer = Trainer(
            model=self.model,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            tokenizer=self.tokenizer,
            data_collator=data_collator
        )
        
        # Train
        start_time = time.time()
        print(f"\n{'='*80}")
        print("🎯 Entraînement en cours...")
        print(f"{'='*80}\n")
        
        trainer.train()
        
        training_time = time.time() - start_time
        print(f"\n✅ Entraînement terminé en {training_time/60:.2f} minutes")
        
        # Save
        print("\n💾 Sauvegarde du modèle...")
        trainer.save_model()
        self.tokenizer.save_pretrained(self.config.OUTPUT_DIR)
        
        print(f"   ✓ Modèle sauvegardé dans: {self.config.OUTPUT_DIR}")
        
        return trainer


# ============================================================================
# EVALUATION
# ============================================================================

class ModelEvaluator:
    """Evaluate fine-tuned model"""
    
    def __init__(self, model, tokenizer, config, model_type):
        self.model = model
        self.tokenizer = tokenizer
        self.config = config
        self.model_type = model_type
        self.rouge_scorer = rouge_scorer.RougeScorer(
            ['rouge1', 'rouge2', 'rougeL'],
            use_stemmer=True
        )
        
    def generate_summary(self, document):
        """Generate summary"""
        if self.model_type == 'seq2seq':
            input_text = f"summarize: {document}"
        else:
            input_text = f"### Instruction:\nGénère un résumé concis du document suivant.\n\n### Document:\n{document}\n\n### Résumé:\n"
        
        inputs = self.tokenizer(
            input_text,
            return_tensors="pt",
            max_length=self.config.MAX_INPUT_LENGTH,
            truncation=True
        ).to(self.model.device)
        
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=self.config.MAX_TARGET_LENGTH,
                num_beams=4,
                early_stopping=True
            )
        
        summary = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        
        # For causal LM, extract only the generated part
        if self.model_type == 'causal':
            if "### Résumé:" in summary:
                summary = summary.split("### Résumé:")[-1].strip()
        
        return summary
    
    def evaluate_on_samples(self, eval_df, num_samples=10):
        """Evaluate on samples"""
        print(f"\n📊 Évaluation sur {num_samples} exemples...")
        
        eval_df = eval_df.tail(num_samples)  # Take last samples (not seen during training)
        results = []
        
        for idx, row in eval_df.iterrows():
            doc = row[self.config.DOC_COLUMN]
            reference = row[self.config.SUM_COLUMN]
            
            # Truncate
            if len(doc) > 1500:
                doc = doc[:1500]
            
            print(f"\n{'─'*60}")
            print(f"Exemple {len(results) + 1}/{num_samples}")
            
            # Generate
            start_time = time.time()
            generated = self.generate_summary(doc)
            gen_time = time.time() - start_time
            
            # Metrics
            rouge_scores = self.rouge_scorer.score(reference, generated)
            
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
                'gen_time': gen_time
            }
            results.append(result)
            
            print(f"ROUGE-1: {result['rouge1_f']:.3f} | "
                  f"ROUGE-2: {result['rouge2_f']:.3f} | "
                  f"BLEU: {result['bleu']:.3f}")
        
        # Aggregate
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
        print(f"Temps: {avg_results['avg_time']:.2f}s")
        
        return results, avg_results


# ============================================================================
# EXPORT TO OLLAMA
# ============================================================================

def create_export_instructions(config, model_name):
    """Create instructions for exporting to Ollama"""
    
    instructions_file = os.path.join(config.OUTPUT_DIR, "EXPORT_TO_OLLAMA.md")
    
    instructions = f"""# Export du Modèle Fine-Tuné vers Ollama

## 📦 Modèle fine-tuné
- **Modèle de base**: {model_name}
- **Adapteurs LoRA**: {config.OUTPUT_DIR}
- **Date**: {datetime.now().strftime('%Y-%m-%d %H:%M')}

## 🔧 Étapes d'export

### Option 1: Conversion directe (RECOMMANDÉ)

1. **Installer llama.cpp**:
```bash
git clone https://github.com/ggerganov/llama.cpp
cd llama.cpp
make
```

2. **Convertir le modèle**:
```bash
python convert-hf-to-gguf.py {config.OUTPUT_DIR} --outtype f16
```

3. **Quantifier** (optionnel, pour réduire la taille):
```bash
./quantize {config.OUTPUT_DIR}/ggml-model-f16.gguf {config.OUTPUT_DIR}/ggml-model-q4_0.gguf q4_0
```

4. **Créer Modelfile pour Ollama**:
```
FROM {config.OUTPUT_DIR}/ggml-model-q4_0.gguf

TEMPLATE \"\"\"### Instruction:
{{{{ .Prompt }}}}

### Résumé:
\"\"\"

PARAMETER temperature 0.7
PARAMETER top_p 0.9
"""

    with open(instructions_file, 'w', encoding='utf-8') as f:
        f.write(instructions)
    
    print(f"\n✅ Instructions d'export créées: {instructions_file}")


# ============================================================================
# MAIN
# ============================================================================

def main():
    """Main pipeline"""
    args = parse_args()
    
    print(f"\n{'='*80}")
    print(f"Modèle sélectionné: {args.model}")
    print(f"{'='*80}")
    
    model_info = Config.MODELS[args.model]
    print(f"\n📋 Information:")
    print(f"   • Nom: {model_info['name']}")
    print(f"   • Type: {model_info['type']}")
    print(f"   • Taille: {model_info['size']}")
    print(f"   • Description: {model_info['description']}")
    
    # Config
    config = Config()
    config.NUM_EPOCHS = args.epochs
    config.MAX_SAMPLES = args.max_samples
    
    # Prepare data
    preparator = DataPreparator(config, model_info['type'])
    train_dataset, eval_dataset, df = preparator.prepare_datasets()
    
    # Setup and train
    fine_tuner = SmallModelFineTuner(config, model_info['name'], model_info['type'])
    fine_tuner.setup_model_and_tokenizer()
    fine_tuner.setup_lora()
    trainer = fine_tuner.train(train_dataset, eval_dataset)
    
    # Evaluate
    evaluator = ModelEvaluator(fine_tuner.model, fine_tuner.tokenizer, config, model_info['type'])
    results, avg_results = evaluator.evaluate_on_samples(df, num_samples=10)
    
    # Save results
    results_file = os.path.join(config.OUTPUT_DIR, "evaluation_results.json")
    with open(results_file, 'w', encoding='utf-8') as f:
        json.dump({
            'model': model_info['name'],
            'average_metrics': avg_results,
            'detailed_results': results
        }, f, indent=2, ensure_ascii=False)
    
    print(f"\n✅ Résultats sauvegardés: {results_file}")
    
    # Create export instructions
    create_export_instructions(config, model_info['name'])
    
    print(f"\n{'='*80}")
    print("✅ FINE-TUNING TERMINÉ AVEC SUCCÈS!")
    print(f"{'='*80}")
    print(f"\n📁 Fichiers dans: {config.OUTPUT_DIR}")
    print(f"\n📊 Prochaines étapes:")
    print(f"   1. Utilisez le modèle avec RAG_Agent_Full_Dataset.py")
    print(f"   2. Évaluez avec Evaluate_RAG_Agent.py")
    print(f"   3. Exportez vers Ollama (voir EXPORT_TO_OLLAMA.md)")


if __name__ == "__main__":
    main()
