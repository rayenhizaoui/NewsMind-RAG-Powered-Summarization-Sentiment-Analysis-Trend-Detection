"""
📊 Évaluation du RAG avec Modèle Fine-Tuné
==========================================

Ce script évalue les performances du RAG avec le modèle FLAN-T5 fine-tuné
en utilisant les mêmes métriques que l'évaluation originale.
"""

import os
import time
import json
import random
import pandas as pd
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from datetime import datetime
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from peft import PeftModel
from rouge_score import rouge_scorer
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction

print("\n" + "="*90)
print("📊 ÉVALUATION DU RAG AVEC MODÈLE FINE-TUNÉ")
print("="*90)

# ============================================================================
# CONFIGURATION
# ============================================================================

FINETUNED_MODEL_PATH = "./fine_tuned_small_model"
DATASET_PATH = "llm_cleaned_dataset/llm_cleaned_dataset.csv"
OUTPUT_DIR = "rag_finetuned_evaluation_results"
NUM_TEST_QUESTIONS = 20

# ============================================================================
# 1. CHARGEMENT DU MODÈLE
# ============================================================================

print("\n1️⃣  Chargement du modèle fine-tuné...")

tokenizer = AutoTokenizer.from_pretrained(FINETUNED_MODEL_PATH)
device = "cuda" if torch.cuda.is_available() else "cpu"

model = AutoModelForSeq2SeqLM.from_pretrained(
    "google/flan-t5-base",
    torch_dtype=torch.float32,
    device_map="auto" if device == "cuda" else None
)

model = PeftModel.from_pretrained(model, FINETUNED_MODEL_PATH)
model = model.merge_and_unload()

if device == "cpu":
    model = model.to('cpu')

model.eval()

print(f"✅ Modèle chargé sur {device}")

# ============================================================================
# 2. CHARGEMENT DU DATASET
# ============================================================================

print("\n2️⃣  Chargement du dataset...")

df = pd.read_csv(DATASET_PATH)
doc_col = 'llm_cleaned_document'
sum_col = 'llm_cleaned_summary'

print(f"✅ {len(df)} exemples chargés")

# Create search index
import re

def tokenize_for_search(text):
    if pd.isna(text):
        return []
    text = str(text).lower()
    text = re.sub(r'[^\w\s]', ' ', text)
    words = text.split()
    stop_words = {'le', 'la', 'les', 'un', 'une', 'des', 'de', 'du', 'a', 'et', 'ou', 'the', 'a', 'an', 'and', 'or'}
    words = [w for w in words if len(w) > 2 and w not in stop_words]
    return words

df['_search_tokens'] = df[doc_col].apply(tokenize_for_search)
df['_doc_length'] = df[doc_col].str.len()

print("✅ Index de recherche créé")

# ============================================================================
# 3. FONCTIONS RAG
# ============================================================================

def smart_search(query, df, top_k=5):
    """Smart search"""
    query_tokens = set(tokenize_for_search(query))
    
    if not query_tokens:
        return []
    
    scores = []
    for idx, row in df.iterrows():
        doc_tokens = set(row['_search_tokens'])
        
        if not doc_tokens:
            continue
        
        common_words = query_tokens & doc_tokens
        word_match_score = len(common_words)
        
        if word_match_score == 0:
            continue
        
        coverage_score = len(common_words) / len(query_tokens)
        
        doc_length = row['_doc_length']
        if 500 <= doc_length <= 3000:
            length_score = 1.0
        elif doc_length < 500:
            length_score = 0.5
        else:
            length_score = 0.7
        
        total_score = (
            word_match_score * 2.0 +
            coverage_score * 3.0 +
            length_score * 1.0
        )
        
        scores.append({
            'index': idx,
            'score': total_score,
            'document': row[doc_col],
            'summary': row[sum_col]
        })
    
    scores.sort(key=lambda x: x['score'], reverse=True)
    return scores[:top_k]

def generate_with_finetuned(context_docs, question):
    """Generate answer"""
    context_parts = []
    for i, doc in enumerate(context_docs, 1):
        doc_text = doc['document']
        if len(doc_text) > 500:
            doc_text = doc_text[:500] + "..."
        context_parts.append(f"Document {i}: {doc_text}")
    
    context = "\n\n".join(context_parts)
    prompt = f"""summarize: {context}

Question: {question}

Génère un résumé concis qui répond à la question."""
    
    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        max_length=512,
        truncation=True
    ).to(model.device)
    
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=256,
            num_beams=4,
            early_stopping=True,
            temperature=0.7,
            do_sample=True
        )
    
    answer = tokenizer.decode(outputs[0], skip_special_tokens=True)
    return answer

# ============================================================================
# 4. ÉVALUATION
# ============================================================================

print("\n3️⃣  Génération des questions de test...")

random.seed(42)
test_indices = random.sample(range(len(df)), NUM_TEST_QUESTIONS)

test_questions = []
for idx in test_indices:
    row = df.iloc[idx]
    doc = row[doc_col]
    summary = row[sum_col]
    
    # Generate question from summary
    words = summary.split()[:10]
    question = f"Quelles sont les informations principales concernant {' '.join(words[:5])}?"
    
    test_questions.append({
        'question': question,
        'ground_truth_idx': idx,
        'reference_summary': summary
    })

print(f"✅ {len(test_questions)} questions créées")

# Evaluation
print(f"\n4️⃣  Démarrage de l'évaluation sur {NUM_TEST_QUESTIONS} tests...")
print("="*90)

rouge_scorer_obj = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeL'], use_stemmer=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)

results = []

for i, test in enumerate(test_questions, 1):
    print(f"\n{'='*90}")
    print(f"TEST {i}/{NUM_TEST_QUESTIONS}")
    print(f"{'='*90}")
    
    question = test['question']
    reference_summary = test['reference_summary']
    ground_truth_idx = test['ground_truth_idx']
    
    print(f"❓ Question: {question[:80]}...")
    
    # Search
    start_search = time.time()
    search_results = smart_search(question, df, top_k=5)
    search_time = time.time() - start_search
    
    if not search_results:
        print("   ❌ Aucun résultat")
        continue
    
    # Check precision
    found_indices = [r['index'] for r in search_results]
    precision_at_5 = 1 if ground_truth_idx in found_indices else 0
    
    print(f"   🔍 {len(search_results)} docs trouvés en {search_time:.3f}s")
    print(f"   📊 Précision@5: {precision_at_5}")
    
    # Generate
    start_gen = time.time()
    answer = generate_with_finetuned(search_results, question)
    gen_time = time.time() - start_gen
    
    print(f"   💬 Réponse: {answer[:100]}...")
    print(f"   ⏱️  Génération: {gen_time:.2f}s")
    
    # Metrics
    rouge_scores = rouge_scorer_obj.score(reference_summary, answer)
    
    reference_tokens = reference_summary.lower().split()
    answer_tokens = answer.lower().split()
    smoothing = SmoothingFunction().method1
    bleu = sentence_bleu([reference_tokens], answer_tokens, smoothing_function=smoothing)
    
    # Word overlap
    ref_words = set(reference_tokens)
    ans_words = set(answer_tokens)
    overlap = len(ref_words & ans_words) / max(len(ref_words), 1)
    
    result = {
        'test_id': i,
        'question': question,
        'reference_summary': reference_summary,
        'generated_answer': answer,
        'precision_at_5': precision_at_5,
        'rouge1_f': rouge_scores['rouge1'].fmeasure,
        'rouge2_f': rouge_scores['rouge2'].fmeasure,
        'rougeL_f': rouge_scores['rougeL'].fmeasure,
        'bleu': bleu,
        'word_overlap': overlap,
        'search_time': search_time,
        'gen_time': gen_time,
        'total_time': search_time + gen_time,
        'answer_length': len(answer)
    }
    
    results.append(result)
    
    print(f"   📈 ROUGE-1: {result['rouge1_f']:.3f} | ROUGE-2: {result['rouge2_f']:.3f} | BLEU: {result['bleu']:.3f}")

# ============================================================================
# 5. RÉSULTATS
# ============================================================================

print(f"\n{'='*90}")
print("📊 RÉSULTATS FINAUX")
print(f"{'='*90}")

if results:
    avg_metrics = {
        'avg_precision_at_5': sum(r['precision_at_5'] for r in results) / len(results),
        'avg_rouge1': sum(r['rouge1_f'] for r in results) / len(results),
        'avg_rouge2': sum(r['rouge2_f'] for r in results) / len(results),
        'avg_rougeL': sum(r['rougeL_f'] for r in results) / len(results),
        'avg_bleu': sum(r['bleu'] for r in results) / len(results),
        'avg_word_overlap': sum(r['word_overlap'] for r in results) / len(results),
        'avg_search_time': sum(r['search_time'] for r in results) / len(results),
        'avg_gen_time': sum(r['gen_time'] for r in results) / len(results),
        'avg_total_time': sum(r['total_time'] for r in results) / len(results),
        'success_rate': len(results) / NUM_TEST_QUESTIONS
    }
    
    print(f"\n🔍 Recherche:")
    print(f"   • Précision@5: {avg_metrics['avg_precision_at_5']:.3f}")
    print(f"   • Temps moyen: {avg_metrics['avg_search_time']:.3f}s")
    
    print(f"\n🤖 Génération:")
    print(f"   • Temps moyen: {avg_metrics['avg_gen_time']:.2f}s")
    print(f"   • Temps total moyen: {avg_metrics['avg_total_time']:.2f}s")
    
    print(f"\n📈 Qualité:")
    print(f"   • ROUGE-1: {avg_metrics['avg_rouge1']:.3f}")
    print(f"   • ROUGE-2: {avg_metrics['avg_rouge2']:.3f}")
    print(f"   • ROUGE-L: {avg_metrics['avg_rougeL']:.3f}")
    print(f"   • BLEU: {avg_metrics['avg_bleu']:.3f}")
    print(f"   • Chevauchement mots: {avg_metrics['avg_word_overlap']:.3f}")
    
    print(f"\n✅ Taux de réussite: {avg_metrics['success_rate']*100:.1f}%")
    
    # Save results
    results_df = pd.DataFrame(results)
    results_df.to_csv(f"{OUTPUT_DIR}/evaluation_results.csv", index=False)
    
    with open(f"{OUTPUT_DIR}/aggregate_metrics.json", 'w') as f:
        json.dump(avg_metrics, f, indent=2)
    
    print(f"\n💾 Résultats sauvegardés dans: {OUTPUT_DIR}/")
    
    # Comparison with baseline
    print(f"\n{'='*90}")
    print("📊 COMPARAISON AVEC LE BASELINE")
    print(f"{'='*90}")
    
    print(f"\n{'Métrique':<20} {'Baseline':<15} {'Fine-tuné':<15} {'Amélioration':<20}")
    print(f"{'-'*90}")
    
    # Calculate improvements
    r1_improvement = ((avg_metrics["avg_rouge1"] / 0.041 - 1) * 100)
    r1_factor = avg_metrics["avg_rouge1"] / 0.041
    r2_improvement = ((avg_metrics["avg_rouge2"] / 0.003 - 1) * 100)
    r2_factor = avg_metrics["avg_rouge2"] / 0.003
    rl_improvement = ((avg_metrics["avg_rougeL"] / 0.030 - 1) * 100)
    rl_factor = avg_metrics["avg_rougeL"] / 0.030
    bleu_improvement = ((avg_metrics["avg_bleu"] / 0.002 - 1) * 100)
    bleu_factor = avg_metrics["avg_bleu"] / 0.002
    prec_improvement = ((avg_metrics["avg_precision_at_5"] / 0.500 - 1) * 100)
    time_improvement = ((1 - avg_metrics["avg_gen_time"] / 4.4) * 100)
    time_factor = 4.4 / avg_metrics["avg_gen_time"]
    
    # Format values
    r1_str = f"{avg_metrics['avg_rouge1']:.3f}"
    r2_str = f"{avg_metrics['avg_rouge2']:.3f}"
    rl_str = f"{avg_metrics['avg_rougeL']:.3f}"
    bleu_str = f"{avg_metrics['avg_bleu']:.3f}"
    prec_str = f"{avg_metrics['avg_precision_at_5']:.3f}"
    gen_time_str = f"{avg_metrics['avg_gen_time']:.2f}s"
    
    print(f"{'ROUGE-1':<20} {'0.041':<15} {r1_str:<15} +{r1_improvement:.0f}% ({r1_factor:.1f}x)")
    print(f"{'ROUGE-2':<20} {'0.003':<15} {r2_str:<15} +{r2_improvement:.0f}% ({r2_factor:.1f}x)")
    print(f"{'ROUGE-L':<20} {'0.030':<15} {rl_str:<15} +{rl_improvement:.0f}% ({rl_factor:.1f}x)")
    print(f"{'BLEU':<20} {'0.002':<15} {bleu_str:<15} +{bleu_improvement:.0f}% ({bleu_factor:.1f}x)")
    print(f"{'Précision@5':<20} {'0.500':<15} {prec_str:<15} +{prec_improvement:.0f}%")
    print(f"{'Temps génération':<20} {'4.4s':<15} {gen_time_str:<15} -{time_improvement:.0f}% ({time_factor:.1f}x rapide)")
    
    print(f"\n{'='*90}")
    print("✅ ÉVALUATION TERMINÉE!")
    print(f"{'='*90}")

else:
    print("❌ Aucun résultat d'évaluation")

print(f"\n✅ Script terminé!")
