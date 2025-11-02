"""
📊 Évaluation Complète de l'Agent RAG
=====================================
Ce script évalue les performances de votre agent RAG sur plusieurs métriques:
- Précision des recherches
- Qualité des réponses générées
- Temps de réponse
- Pertinence des documents récupérés
- Métriques ROUGE pour les résumés
"""

import requests
import json
import pandas as pd
from pathlib import Path
import re
import time
from collections import Counter, defaultdict
import numpy as np
from datetime import datetime
import matplotlib.pyplot as plt
import seaborn as sns

print("\n" + "="*90)
print("📊 ÉVALUATION DE L'AGENT RAG")
print("="*90)

# =============================================================================
# CONFIGURATION
# =============================================================================

OLLAMA_URL = "http://localhost:11434"
MODEL_NAME = "mistral:latest"
DATASET_PATH = "llm_cleaned_dataset/llm_cleaned_dataset.csv"
FALLBACK_PATH = "llm_cleaned_dataset/llm_cleaned_for_training.csv"

# Paramètres d'évaluation
NUM_TEST_QUESTIONS = 20  # Nombre de questions de test
TOP_K_RETRIEVAL = 5      # Nombre de documents à récupérer
OUTPUT_DIR = "rag_evaluation_results"

# =============================================================================
# 1. CHARGEMENT DES DÉPENDANCES
# =============================================================================

print("\n1️⃣  Vérification des dépendances...")

try:
    from rouge_score import rouge_scorer
    ROUGE_AVAILABLE = True
    print("✅ rouge-score disponible")
except ImportError:
    ROUGE_AVAILABLE = False
    print("⚠️  rouge-score non installé (pip install rouge-score)")

try:
    from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
    import nltk
    BLEU_AVAILABLE = True
    print("✅ NLTK disponible pour BLEU")
except ImportError:
    BLEU_AVAILABLE = False
    print("⚠️  NLTK non installé (pip install nltk)")

# =============================================================================
# 2. CHARGEMENT DU DATASET
# =============================================================================

print("\n2️⃣  Chargement du dataset...")

if Path(DATASET_PATH).exists():
    dataset_file = DATASET_PATH
elif Path(FALLBACK_PATH).exists():
    dataset_file = FALLBACK_PATH
else:
    print("❌ Dataset non trouvé")
    exit(1)

df = pd.read_csv(dataset_file)
print(f"✅ {len(df)} exemples chargés")

# Identifier les colonnes
if 'llm_cleaned_document' in df.columns:
    doc_col = 'llm_cleaned_document'
    sum_col = 'llm_cleaned_summary'
elif 'cleaned_document' in df.columns:
    doc_col = 'cleaned_document'
    sum_col = 'cleaned_summary'
else:
    doc_col = 'input_text'
    sum_col = 'target_text'

# =============================================================================
# 3. FONCTIONS DE RECHERCHE (COPIÉES DU RAG AGENT)
# =============================================================================

def tokenize_for_search(text):
    """Tokenize le texte pour la recherche"""
    text = str(text).lower()
    text = re.sub(r'[^a-z0-9\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return set(text.split())

# Créer l'index
print("\n3️⃣  Création de l'index de recherche...")
df['_search_tokens'] = df[doc_col].apply(tokenize_for_search)
df['_doc_length'] = df[doc_col].str.len()
print("✅ Index créé")

def smart_search(query, df, doc_col, sum_col, top_k=5, min_score=1):
    """Recherche intelligente"""
    query_tokens = tokenize_for_search(query)
    
    if not query_tokens:
        return df.sample(n=min(top_k, len(df))).to_dict('records')
    
    scores = []
    
    for idx, row in df.iterrows():
        doc_tokens = row['_search_tokens']
        common_tokens = query_tokens & doc_tokens
        word_match_score = len(common_tokens)
        coverage_score = len(common_tokens) / len(query_tokens) * 10
        
        length = row['_doc_length']
        if 500 < length < 3000:
            length_score = 2
        elif 300 < length < 5000:
            length_score = 1
        else:
            length_score = 0
        
        total_score = word_match_score + coverage_score + length_score
        
        if total_score >= min_score:
            scores.append({
                'idx': idx,
                'score': total_score,
                'doc': row[doc_col],
                'summary': row[sum_col],
                'common_words': common_tokens
            })
    
    scores.sort(key=lambda x: x['score'], reverse=True)
    return scores[:top_k]

def ask_ollama(prompt, model=MODEL_NAME, timeout=120):
    """Interroge Ollama sans streaming"""
    url = f"{OLLAMA_URL}/api/generate"
    
    payload = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "options": {
            "temperature": 0.7,
            "num_predict": 512,
        }
    }
    
    try:
        response = requests.post(url, json=payload, timeout=timeout)
        if response.status_code == 200:
            return response.json()['response']
        else:
            return None
    except Exception as e:
        return None

# =============================================================================
# 4. MÉTRIQUES D'ÉVALUATION
# =============================================================================

class RAGEvaluator:
    """Classe pour évaluer les performances du RAG"""
    
    def __init__(self):
        self.results = []
        self.metrics = defaultdict(list)
        
        if ROUGE_AVAILABLE:
            self.rouge_scorer = rouge_scorer.RougeScorer(
                ['rouge1', 'rouge2', 'rougeL'], 
                use_stemmer=True
            )
        
    def calculate_rouge(self, reference, generated):
        """Calcule les scores ROUGE"""
        if not ROUGE_AVAILABLE or not reference or not generated:
            return None
        
        try:
            scores = self.rouge_scorer.score(reference, generated)
            return {
                'rouge1': scores['rouge1'].fmeasure,
                'rouge2': scores['rouge2'].fmeasure,
                'rougeL': scores['rougeL'].fmeasure
            }
        except:
            return None
    
    def calculate_bleu(self, reference, generated):
        """Calcule le score BLEU"""
        if not BLEU_AVAILABLE or not reference or not generated:
            return None
        
        try:
            reference_tokens = reference.lower().split()
            generated_tokens = generated.lower().split()
            
            smoothing = SmoothingFunction().method1
            score = sentence_bleu(
                [reference_tokens], 
                generated_tokens,
                smoothing_function=smoothing
            )
            return score
        except:
            return None
    
    def evaluate_retrieval(self, query, ground_truth_doc_idx, retrieved_docs):
        """Évalue la qualité de la recherche"""
        # Précision@K: Le bon document est-il dans les K premiers?
        retrieved_indices = [doc['idx'] for doc in retrieved_docs]
        precision_at_k = 1 if ground_truth_doc_idx in retrieved_indices else 0
        
        # Position du document pertinent
        if ground_truth_doc_idx in retrieved_indices:
            rank = retrieved_indices.index(ground_truth_doc_idx) + 1
        else:
            rank = None
        
        # Score de pertinence moyen
        avg_score = np.mean([doc['score'] for doc in retrieved_docs]) if retrieved_docs else 0
        
        return {
            'precision_at_k': precision_at_k,
            'rank': rank,
            'avg_retrieval_score': avg_score,
            'num_retrieved': len(retrieved_docs)
        }
    
    def evaluate_generation(self, reference_summary, generated_answer):
        """Évalue la qualité de la génération"""
        metrics = {}
        
        # Longueur de la réponse
        metrics['answer_length'] = len(generated_answer)
        metrics['answer_words'] = len(generated_answer.split())
        
        # ROUGE scores
        rouge_scores = self.calculate_rouge(reference_summary, generated_answer)
        if rouge_scores:
            metrics.update(rouge_scores)
        
        # BLEU score
        bleu_score = self.calculate_bleu(reference_summary, generated_answer)
        if bleu_score:
            metrics['bleu'] = bleu_score
        
        # Ratio de couverture (mots en commun)
        ref_words = set(reference_summary.lower().split())
        gen_words = set(generated_answer.lower().split())
        common_words = ref_words & gen_words
        
        if ref_words:
            metrics['word_overlap_ratio'] = len(common_words) / len(ref_words)
        else:
            metrics['word_overlap_ratio'] = 0
        
        return metrics
    
    def evaluate_single_query(self, query, ground_truth_idx, reference_summary, 
                             df, doc_col, sum_col, top_k=5, verbose=False):
        """Évalue une seule requête complète"""
        
        result = {
            'query': query,
            'ground_truth_idx': ground_truth_idx,
            'timestamp': datetime.now().isoformat()
        }
        
        # ÉTAPE 1: RECHERCHE
        if verbose:
            print(f"\n🔍 Recherche pour: '{query[:60]}...'")
        
        search_start = time.time()
        retrieved_docs = smart_search(query, df, doc_col, sum_col, top_k=top_k)
        search_time = time.time() - search_start
        
        result['search_time'] = search_time
        result['num_retrieved'] = len(retrieved_docs)
        
        # Évaluer la recherche
        retrieval_metrics = self.evaluate_retrieval(
            query, ground_truth_idx, retrieved_docs
        )
        result.update(retrieval_metrics)
        
        if verbose:
            print(f"   ✅ {len(retrieved_docs)} docs en {search_time:.3f}s")
            print(f"   Précision@{top_k}: {retrieval_metrics['precision_at_k']}")
        
        # ÉTAPE 2: GÉNÉRATION
        if retrieved_docs:
            # Construire le contexte
            context_parts = []
            for i, doc in enumerate(retrieved_docs[:3], 1):  # Max 3 docs pour accélérer
                doc_text = doc['doc'][:500]
                context_parts.append(f"[Doc {i}] {doc_text}")
            
            context = "\n\n".join(context_parts)
            
            prompt = f"""Réponds à la question en te basant sur ces documents.

Documents:
{context}

Question: {query}

Réponse courte:"""
            
            if verbose:
                print(f"   🤖 Génération de la réponse...")
            
            gen_start = time.time()
            generated_answer = ask_ollama(prompt, model=MODEL_NAME)
            gen_time = time.time() - gen_start
            
            result['generation_time'] = gen_time
            result['total_time'] = search_time + gen_time
            
            if generated_answer:
                result['generated_answer'] = generated_answer
                
                # Évaluer la génération
                gen_metrics = self.evaluate_generation(
                    reference_summary, generated_answer
                )
                result.update(gen_metrics)
                
                if verbose:
                    print(f"   ✅ Réponse générée en {gen_time:.1f}s")
                    if 'rouge1' in result:
                        print(f"   📊 ROUGE-1: {result['rouge1']:.3f}")
            else:
                result['error'] = 'Generation failed'
                if verbose:
                    print(f"   ❌ Échec de la génération")
        else:
            result['error'] = 'No documents retrieved'
            if verbose:
                print(f"   ❌ Aucun document trouvé")
        
        self.results.append(result)
        return result
    
    def compute_aggregate_metrics(self):
        """Calcule les métriques agrégées"""
        if not self.results:
            return {}
        
        df_results = pd.DataFrame(self.results)
        
        metrics = {}
        
        # Métriques de recherche
        metrics['avg_precision_at_k'] = df_results['precision_at_k'].mean()
        metrics['avg_retrieval_score'] = df_results['avg_retrieval_score'].mean()
        
        # Métriques de temps
        metrics['avg_search_time'] = df_results['search_time'].mean()
        if 'generation_time' in df_results:
            metrics['avg_generation_time'] = df_results['generation_time'].mean()
            metrics['avg_total_time'] = df_results['total_time'].mean()
        
        # Métriques de qualité
        if 'rouge1' in df_results:
            metrics['avg_rouge1'] = df_results['rouge1'].mean()
            metrics['avg_rouge2'] = df_results['rouge2'].mean()
            metrics['avg_rougeL'] = df_results['rougeL'].mean()
        
        if 'bleu' in df_results:
            metrics['avg_bleu'] = df_results['bleu'].mean()
        
        if 'word_overlap_ratio' in df_results:
            metrics['avg_word_overlap'] = df_results['word_overlap_ratio'].mean()
        
        # Taux de réussite
        successful = len([r for r in self.results if 'error' not in r])
        metrics['success_rate'] = successful / len(self.results)
        
        return metrics

# =============================================================================
# 5. GÉNÉRATION DES QUESTIONS DE TEST
# =============================================================================

def generate_test_questions(df, doc_col, sum_col, num_questions=20):
    """Génère des questions de test basées sur le dataset"""
    
    print(f"\n4️⃣  Génération de {num_questions} questions de test...")
    
    # Sélectionner des documents aléatoires
    sample_df = df.sample(n=min(num_questions, len(df)))
    
    test_cases = []
    
    for idx, row in sample_df.iterrows():
        doc = row[doc_col]
        summary = row[sum_col]
        
        # Extraire des mots-clés du document
        words = tokenize_for_search(doc)
        # Prendre 2-4 mots importants (les plus longs)
        important_words = sorted(words, key=len, reverse=True)[:3]
        
        # Créer différents types de questions
        question_templates = [
            f"Résume les informations sur {' et '.join(list(important_words)[:2])}",
            f"Que dit le document à propos de {list(important_words)[0]}?",
            f"Quelles sont les informations principales concernant {list(important_words)[0]}?",
            f"Explique le sujet principal de l'article",
            f"Donne un résumé court du document"
        ]
        
        # Choisir un template aléatoire
        import random
        question = random.choice(question_templates)
        
        test_cases.append({
            'question': question,
            'ground_truth_idx': idx,
            'reference_summary': summary,
            'doc_preview': doc[:200]
        })
    
    print(f"✅ {len(test_cases)} questions de test créées")
    return test_cases

# =============================================================================
# 6. EXÉCUTION DE L'ÉVALUATION
# =============================================================================

def run_evaluation(df, doc_col, sum_col, test_cases, top_k=5):
    """Exécute l'évaluation complète"""
    
    print(f"\n5️⃣  Démarrage de l'évaluation...")
    print("="*90)
    
    evaluator = RAGEvaluator()
    
    for i, test_case in enumerate(test_cases, 1):
        print(f"\n{'='*90}")
        print(f"TEST {i}/{len(test_cases)}")
        print(f"{'='*90}")
        
        try:
            result = evaluator.evaluate_single_query(
                query=test_case['question'],
                ground_truth_idx=test_case['ground_truth_idx'],
                reference_summary=test_case['reference_summary'],
                df=df,
                doc_col=doc_col,
                sum_col=sum_col,
                top_k=top_k,
                verbose=True
            )
            
        except KeyboardInterrupt:
            print("\n\n⚠️  Évaluation interrompue par l'utilisateur")
            break
        except Exception as e:
            print(f"\n❌ Erreur: {e}")
            import traceback
            traceback.print_exc()
    
    return evaluator

# =============================================================================
# 7. GÉNÉRATION DES RAPPORTS
# =============================================================================

def create_evaluation_report(evaluator, output_dir):
    """Crée un rapport complet d'évaluation"""
    
    Path(output_dir).mkdir(exist_ok=True)
    
    print(f"\n6️⃣  Génération des rapports...")
    print("="*90)
    
    # 1. Métriques agrégées
    metrics = evaluator.compute_aggregate_metrics()
    
    print("\n📊 MÉTRIQUES GLOBALES:")
    print("-"*90)
    
    print(f"\n🔍 Recherche:")
    print(f"   • Précision@{TOP_K_RETRIEVAL}: {metrics.get('avg_precision_at_k', 0):.3f}")
    print(f"   • Score moyen: {metrics.get('avg_retrieval_score', 0):.3f}")
    print(f"   • Temps moyen: {metrics.get('avg_search_time', 0):.3f}s")
    
    print(f"\n🤖 Génération:")
    if 'avg_generation_time' in metrics:
        print(f"   • Temps moyen: {metrics['avg_generation_time']:.1f}s")
        print(f"   • Temps total moyen: {metrics['avg_total_time']:.1f}s")
    
    print(f"\n📈 Qualité:")
    if 'avg_rouge1' in metrics:
        print(f"   • ROUGE-1: {metrics['avg_rouge1']:.3f}")
        print(f"   • ROUGE-2: {metrics['avg_rouge2']:.3f}")
        print(f"   • ROUGE-L: {metrics['avg_rougeL']:.3f}")
    if 'avg_bleu' in metrics:
        print(f"   • BLEU: {metrics['avg_bleu']:.3f}")
    if 'avg_word_overlap' in metrics:
        print(f"   • Chevauchement mots: {metrics['avg_word_overlap']:.3f}")
    
    print(f"\n✅ Taux de réussite: {metrics['success_rate']:.1%}")
    
    # 2. Sauvegarder les résultats détaillés
    results_file = Path(output_dir) / 'evaluation_results.json'
    with open(results_file, 'w', encoding='utf-8') as f:
        json.dump({
            'metrics': metrics,
            'results': evaluator.results,
            'timestamp': datetime.now().isoformat()
        }, f, indent=2, ensure_ascii=False)
    print(f"\n💾 Résultats détaillés: {results_file}")
    
    # 3. Sauvegarder les métriques
    metrics_file = Path(output_dir) / 'aggregate_metrics.json'
    with open(metrics_file, 'w', encoding='utf-8') as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)
    print(f"💾 Métriques agrégées: {metrics_file}")
    
    # 4. Créer un DataFrame avec les résultats
    df_results = pd.DataFrame(evaluator.results)
    csv_file = Path(output_dir) / 'evaluation_results.csv'
    df_results.to_csv(csv_file, index=False, encoding='utf-8')
    print(f"💾 Résultats CSV: {csv_file}")
    
    # 5. Créer des visualisations
    create_visualizations(df_results, output_dir)
    
    # 6. Créer un rapport HTML
    create_html_report(metrics, df_results, output_dir)
    
    print(f"\n✅ Tous les rapports générés dans: {output_dir}/")

def create_visualizations(df_results, output_dir):
    """Crée des visualisations des résultats"""
    
    print(f"\n📊 Création des visualisations...")
    
    sns.set_style("whitegrid")
    
    # 1. Distribution des temps
    if 'total_time' in df_results:
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        axes[0].hist(df_results['search_time'], bins=20, color='skyblue', edgecolor='black')
        axes[0].set_xlabel('Temps (secondes)')
        axes[0].set_ylabel('Fréquence')
        axes[0].set_title('Distribution des Temps de Recherche')
        
        axes[1].hist(df_results['generation_time'], bins=20, color='lightcoral', edgecolor='black')
        axes[1].set_xlabel('Temps (secondes)')
        axes[1].set_ylabel('Fréquence')
        axes[1].set_title('Distribution des Temps de Génération')
        
        plt.tight_layout()
        plt.savefig(Path(output_dir) / 'time_distribution.png', dpi=300, bbox_inches='tight')
        plt.close()
        print(f"   ✅ time_distribution.png")
    
    # 2. Scores ROUGE
    if 'rouge1' in df_results:
        fig, ax = plt.subplots(figsize=(10, 6))
        
        rouge_data = df_results[['rouge1', 'rouge2', 'rougeL']].dropna()
        rouge_data.boxplot(ax=ax)
        ax.set_ylabel('Score')
        ax.set_title('Distribution des Scores ROUGE')
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(Path(output_dir) / 'rouge_scores.png', dpi=300, bbox_inches='tight')
        plt.close()
        print(f"   ✅ rouge_scores.png")
    
    # 3. Précision de la recherche
    fig, ax = plt.subplots(figsize=(8, 6))
    
    precision_counts = df_results['precision_at_k'].value_counts()
    colors = ['#ff6b6b' if x == 0 else '#51cf66' for x in precision_counts.index]
    
    ax.bar(['Échec', 'Succès'], 
           [precision_counts.get(0, 0), precision_counts.get(1, 0)],
           color=colors, edgecolor='black')
    ax.set_ylabel('Nombre de requêtes')
    ax.set_title(f'Précision@{TOP_K_RETRIEVAL} de la Recherche')
    ax.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.savefig(Path(output_dir) / 'retrieval_precision.png', dpi=300, bbox_inches='tight')
    plt.close()
    print(f"   ✅ retrieval_precision.png")

def create_html_report(metrics, df_results, output_dir):
    """Crée un rapport HTML interactif"""
    
    html_content = f"""
    <!DOCTYPE html>
    <html>
    <head>
        <meta charset="utf-8">
        <title>Rapport d'Évaluation RAG</title>
        <style>
            body {{ 
                font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif; 
                margin: 0; 
                padding: 20px; 
                background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            }}
            .container {{ 
                max-width: 1200px; 
                margin: 0 auto; 
                background: white; 
                padding: 40px; 
                border-radius: 15px; 
                box-shadow: 0 10px 40px rgba(0,0,0,0.3);
            }}
            h1 {{ 
                color: #2c3e50; 
                border-bottom: 4px solid #667eea; 
                padding-bottom: 15px;
                font-size: 2.5em;
            }}
            h2 {{ 
                color: #34495e; 
                margin-top: 40px; 
                font-size: 1.8em;
                border-left: 5px solid #667eea;
                padding-left: 15px;
            }}
            .metrics-grid {{ 
                display: grid; 
                grid-template-columns: repeat(auto-fit, minmax(250px, 1fr)); 
                gap: 20px; 
                margin: 30px 0; 
            }}
            .metric-card {{ 
                background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                color: white;
                padding: 25px; 
                border-radius: 12px; 
                box-shadow: 0 4px 15px rgba(0,0,0,0.1);
                transition: transform 0.3s;
            }}
            .metric-card:hover {{
                transform: translateY(-5px);
            }}
            .metric-value {{ 
                font-size: 2.5em; 
                font-weight: bold; 
                margin: 10px 0;
            }}
            .metric-label {{ 
                font-size: 0.9em; 
                opacity: 0.9;
                text-transform: uppercase;
                letter-spacing: 1px;
            }}
            table {{ 
                width: 100%; 
                border-collapse: collapse; 
                margin: 20px 0; 
                box-shadow: 0 2px 10px rgba(0,0,0,0.1);
            }}
            th, td {{ 
                padding: 15px; 
                text-align: left; 
                border-bottom: 1px solid #ddd; 
            }}
            th {{ 
                background: #667eea; 
                color: white; 
                font-weight: 600;
            }}
            tr:hover {{ 
                background: #f8f9fa; 
            }}
            .success {{ color: #51cf66; font-weight: bold; }}
            .fail {{ color: #ff6b6b; font-weight: bold; }}
            .chart-container {{
                margin: 30px 0;
                text-align: center;
            }}
            .chart-container img {{
                max-width: 100%;
                border-radius: 8px;
                box-shadow: 0 4px 15px rgba(0,0,0,0.1);
            }}
            .timestamp {{
                text-align: right;
                color: #666;
                font-style: italic;
                margin-top: 40px;
            }}
        </style>
    </head>
    <body>
        <div class="container">
            <h1>📊 Rapport d'Évaluation de l'Agent RAG</h1>
            
            <div class="metrics-grid">
                <div class="metric-card">
                    <div class="metric-label">Précision@{TOP_K_RETRIEVAL}</div>
                    <div class="metric-value">{metrics.get('avg_precision_at_k', 0):.1%}</div>
                </div>
                <div class="metric-card">
                    <div class="metric-label">ROUGE-1</div>
                    <div class="metric-value">{metrics.get('avg_rouge1', 0):.3f}</div>
                </div>
                <div class="metric-card">
                    <div class="metric-label">ROUGE-2</div>
                    <div class="metric-value">{metrics.get('avg_rouge2', 0):.3f}</div>
                </div>
                <div class="metric-card">
                    <div class="metric-label">Temps Moyen Total</div>
                    <div class="metric-value">{metrics.get('avg_total_time', 0):.1f}s</div>
                </div>
            </div>
            
            <h2>🔍 Détails de la Recherche</h2>
            <div class="metrics-grid">
                <div class="metric-card">
                    <div class="metric-label">Temps de Recherche</div>
                    <div class="metric-value">{metrics.get('avg_search_time', 0)*1000:.0f}ms</div>
                </div>
                <div class="metric-card">
                    <div class="metric-label">Score Moyen</div>
                    <div class="metric-value">{metrics.get('avg_retrieval_score', 0):.2f}</div>
                </div>
            </div>
            
            <h2>🤖 Qualité de la Génération</h2>
            <table>
                <tr>
                    <th>Métrique</th>
                    <th>Valeur</th>
                </tr>
                <tr>
                    <td>ROUGE-L</td>
                    <td>{metrics.get('avg_rougeL', 0):.3f}</td>
                </tr>
                <tr>
                    <td>BLEU</td>
                    <td>{metrics.get('avg_bleu', 0):.3f}</td>
                </tr>
                <tr>
                    <td>Chevauchement Mots</td>
                    <td>{metrics.get('avg_word_overlap', 0):.3f}</td>
                </tr>
                <tr>
                    <td>Temps de Génération</td>
                    <td>{metrics.get('avg_generation_time', 0):.1f}s</td>
                </tr>
            </table>
            
            <h2>📈 Visualisations</h2>
            <div class="chart-container">
                <img src="time_distribution.png" alt="Distribution des temps">
            </div>
            <div class="chart-container">
                <img src="rouge_scores.png" alt="Scores ROUGE">
            </div>
            <div class="chart-container">
                <img src="retrieval_precision.png" alt="Précision de la recherche">
            </div>
            
            <h2>📋 Résultats Détaillés (Top 10)</h2>
            <table>
                <tr>
                    <th>Question</th>
                    <th>Précision</th>
                    <th>ROUGE-1</th>
                    <th>Temps</th>
                </tr>
    """
    
    for _, row in df_results.head(10).iterrows():
        precision_class = 'success' if row.get('precision_at_k', 0) == 1 else 'fail'
        precision_text = '✅' if row.get('precision_at_k', 0) == 1 else '❌'
        
        html_content += f"""
                <tr>
                    <td>{row['query'][:80]}...</td>
                    <td class="{precision_class}">{precision_text}</td>
                    <td>{row.get('rouge1', 0):.3f}</td>
                    <td>{row.get('total_time', 0):.1f}s</td>
                </tr>
        """
    
    html_content += f"""
            </table>
            
            <div class="timestamp">
                Rapport généré le {datetime.now().strftime('%d/%m/%Y à %H:%M:%S')}
            </div>
        </div>
    </body>
    </html>
    """
    
    report_file = Path(output_dir) / 'evaluation_report.html'
    with open(report_file, 'w', encoding='utf-8') as f:
        f.write(html_content)
    
    print(f"   ✅ evaluation_report.html")

# =============================================================================
# 8. MAIN
# =============================================================================

def main():
    """Fonction principale"""
    
    print("\n" + "="*90)
    print("🚀 DÉMARRAGE DE L'ÉVALUATION")
    print("="*90)
    
    # Vérifier qu'Ollama fonctionne
    try:
        response = requests.get(f"{OLLAMA_URL}/api/tags", timeout=5)
        if response.status_code != 200:
            print("❌ Ollama n'est pas accessible")
            exit(1)
    except:
        print("❌ Ollama n'est pas en cours d'exécution")
        exit(1)
    
    # Générer les questions de test
    test_cases = generate_test_questions(df, doc_col, sum_col, NUM_TEST_QUESTIONS)
    
    # Exécuter l'évaluation
    evaluator = run_evaluation(df, doc_col, sum_col, test_cases, TOP_K_RETRIEVAL)
    
    # Générer les rapports
    create_evaluation_report(evaluator, OUTPUT_DIR)
    
    print("\n" + "="*90)
    print("✅ ÉVALUATION TERMINÉE!")
    print("="*90)
    print(f"\n📁 Résultats disponibles dans: {OUTPUT_DIR}/")
    print(f"   • evaluation_report.html  - Rapport interactif")
    print(f"   • evaluation_results.csv  - Résultats détaillés")
    print(f"   • aggregate_metrics.json  - Métriques agrégées")
    print(f"   • *.png                   - Visualisations")

if __name__ == "__main__":
    main()
