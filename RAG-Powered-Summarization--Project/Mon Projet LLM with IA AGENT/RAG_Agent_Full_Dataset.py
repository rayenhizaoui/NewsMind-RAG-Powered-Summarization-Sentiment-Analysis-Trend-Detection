"""
🤖 Agent RAG Complet - Tout le Dataset LLM Nettoyé
===================================================
Version optimisée pour gérer efficacement tout le dataset
"""

import requests
import json
import pandas as pd
from pathlib import Path
import re
import time
from collections import Counter

print("\n" + "="*80)
print("🤖 AGENT RAG - DATASET COMPLET")
print("="*80)

# =============================================================================
# CONFIGURATION
# =============================================================================

OLLAMA_URL = "http://localhost:11434"
MODEL_NAME = "mistral:latest"

# Utiliser le dataset complet
DATASET_PATH = "llm_cleaned_dataset/llm_cleaned_dataset.csv"
FALLBACK_PATH = "llm_cleaned_dataset/llm_cleaned_for_training.csv"

# =============================================================================
# 1. VÉRIFICATION OLLAMA
# =============================================================================

print("\n1️⃣  Vérification d'Ollama...")
try:
    response = requests.get(f"{OLLAMA_URL}/api/tags", timeout=5)
    models = response.json().get('models', [])
    print(f"✅ Ollama opérationnel - {len(models)} modèles disponibles")
    
    # Vérifier que Mistral est présent
    mistral_found = any(MODEL_NAME in m['name'] for m in models)
    if mistral_found:
        print(f"✅ Modèle {MODEL_NAME} détecté")
    else:
        print(f"⚠️  Modèle {MODEL_NAME} non trouvé, utilisation du premier modèle disponible")
        if models:
            MODEL_NAME = models[0]['name']
            print(f"   Modèle utilisé: {MODEL_NAME}")
        
except Exception as e:
    print(f"❌ Impossible de se connecter à Ollama: {e}")
    print("💡 Assurez-vous qu'Ollama est lancé")
    exit(1)

# =============================================================================
# 2. CHARGEMENT DU DATASET COMPLET
# =============================================================================

print(f"\n2️⃣  Chargement du dataset complet...")

# Essayer le dataset complet d'abord
if Path(DATASET_PATH).exists():
    dataset_file = DATASET_PATH
elif Path(FALLBACK_PATH).exists():
    dataset_file = FALLBACK_PATH
else:
    print(f"❌ Aucun dataset trouvé")
    exit(1)

print(f"📥 Chargement de: {dataset_file}")
print("⏳ Cela peut prendre quelques secondes...")

start_time = time.time()
df = pd.read_csv(dataset_file)
load_time = time.time() - start_time

print(f"✅ {len(df)} exemples chargés en {load_time:.1f} secondes")
print(f"   Taille mémoire: {df.memory_usage(deep=True).sum() / 1024 / 1024:.1f} MB")

# Identifier les colonnes
columns = df.columns.tolist()
print(f"   Colonnes: {columns}")

# Déterminer les colonnes de document et résumé
if 'llm_cleaned_document' in df.columns:
    doc_col = 'llm_cleaned_document'
    sum_col = 'llm_cleaned_summary'
elif 'cleaned_document' in df.columns:
    doc_col = 'cleaned_document'
    sum_col = 'cleaned_summary'
elif 'input_text' in df.columns:
    doc_col = 'input_text'
    sum_col = 'target_text'
else:
    print(f"❌ Structure de colonnes non reconnue")
    exit(1)

print(f"   • Documents: {doc_col}")
print(f"   • Résumés: {sum_col}")

# Statistiques du dataset
print(f"\n📊 Statistiques du dataset:")
avg_doc_len = df[doc_col].str.len().mean()
avg_sum_len = df[sum_col].str.len().mean()
print(f"   • Longueur moyenne documents: {avg_doc_len:.0f} caractères")
print(f"   • Longueur moyenne résumés: {avg_sum_len:.0f} caractères")

if 'quality_status' in df.columns:
    quality_dist = df['quality_status'].value_counts()
    print(f"   • Distribution qualité:")
    for status, count in quality_dist.items():
        print(f"     - {status}: {count} ({count/len(df)*100:.1f}%)")

# =============================================================================
# 3. PRÉTRAITEMENT POUR RECHERCHE RAPIDE
# =============================================================================

print(f"\n3️⃣  Préparation de l'index de recherche...")
print("⏳ Création des tokens pour la recherche rapide...")

start_time = time.time()

def tokenize_for_search(text):
    """Tokenize le texte pour la recherche"""
    text = str(text).lower()
    # Supprimer caractères spéciaux sauf espaces
    text = re.sub(r'[^a-z0-9\s]', ' ', text)
    # Supprimer espaces multiples
    text = re.sub(r'\s+', ' ', text).strip()
    # Retourner les mots
    return set(text.split())

# Créer un index avec les mots-clés de chaque document
df['_search_tokens'] = df[doc_col].apply(tokenize_for_search)

# Calculer la longueur pour le scoring
df['_doc_length'] = df[doc_col].str.len()

index_time = time.time() - start_time
print(f"✅ Index créé en {index_time:.1f} secondes")

# =============================================================================
# 4. RECHERCHE OPTIMISÉE
# =============================================================================

def smart_search(query, df, doc_col, sum_col, top_k=5, min_score=1):
    """
    Recherche intelligente avec scoring multiple
    """
    # Tokeniser la question
    query_tokens = tokenize_for_search(query)
    
    if not query_tokens:
        # Pas de mots-clés, retourner des documents aléatoires
        return df.sample(n=min(top_k, len(df))).to_dict('records')
    
    # Calculer les scores
    scores = []
    
    for idx, row in df.iterrows():
        doc_tokens = row['_search_tokens']
        
        # Score 1: Nombre de mots en commun
        common_tokens = query_tokens & doc_tokens
        word_match_score = len(common_tokens)
        
        # Score 2: Pourcentage de la question couverte
        coverage_score = len(common_tokens) / len(query_tokens) * 10
        
        # Score 3: Bonus pour longueur optimale (ni trop court, ni trop long)
        length = row['_doc_length']
        if 500 < length < 3000:
            length_score = 2
        elif 300 < length < 5000:
            length_score = 1
        else:
            length_score = 0
        
        # Score total
        total_score = word_match_score + coverage_score + length_score
        
        if total_score >= min_score:
            scores.append({
                'idx': idx,
                'score': total_score,
                'doc': row[doc_col],
                'summary': row[sum_col],
                'common_words': common_tokens
            })
    
    # Trier par score
    scores.sort(key=lambda x: x['score'], reverse=True)
    
    # Retourner top_k
    return scores[:top_k]

# =============================================================================
# 5. GÉNÉRATION AVEC OLLAMA (AVEC STREAMING)
# =============================================================================

def ask_ollama_stream(prompt, model=MODEL_NAME):
    """Génère une réponse avec streaming (affichage progressif)"""
    url = f"{OLLAMA_URL}/api/generate"
    
    payload = {
        "model": model,
        "prompt": prompt,
        "stream": True,
        "options": {
            "temperature": 0.7,
            "num_predict": 512,
            "top_p": 0.9,
            "top_k": 40
        }
    }
    
    try:
        response = requests.post(url, json=payload, stream=True, timeout=180)
        full_response = ""
        
        for line in response.iter_lines():
            if line:
                data = json.loads(line)
                if 'response' in data:
                    token = data['response']
                    print(token, end='', flush=True)
                    full_response += token
                
                if data.get('done', False):
                    break
        
        print()  # Nouvelle ligne
        return full_response
        
    except Exception as e:
        return f"Erreur: {e}"

# =============================================================================
# 6. PIPELINE RAG COMPLET
# =============================================================================

def rag_pipeline(question, df, doc_col, sum_col, top_k=5, verbose=True):
    """
    Pipeline RAG complet: Recherche + Génération
    """
    
    if verbose:
        print(f"\n{'='*80}")
        print(f"❓ QUESTION: {question}")
        print(f"{'='*80}")
    
    # ÉTAPE 1: RECHERCHE
    if verbose:
        print(f"\n🔍 Recherche dans {len(df):,} documents...")
        search_start = time.time()
    
    results = smart_search(question, df, doc_col, sum_col, top_k=top_k)
    
    if verbose:
        search_time = time.time() - search_start
        print(f"✅ {len(results)} documents trouvés en {search_time:.2f}s")
    
    if not results:
        if verbose:
            print("⚠️  Aucun document pertinent trouvé")
        return "Je n'ai pas trouvé de documents pertinents pour répondre à cette question."
    
    # Afficher les documents trouvés
    if verbose:
        for i, result in enumerate(results, 1):
            score = result['score']
            doc_preview = result['doc'][:120] + "..." if len(result['doc']) > 120 else result['doc']
            common = ', '.join(list(result['common_words'])[:5])
            print(f"\n   📄 Doc {i} (score: {score:.1f}):")
            print(f"      Mots-clés: {common}")
            print(f"      Extrait: {doc_preview}")
    
    # ÉTAPE 2: CONSTRUCTION DU CONTEXTE
    context_parts = []
    for i, result in enumerate(results, 1):
        # Limiter chaque document à 600 caractères pour ne pas surcharger
        doc_text = result['doc'][:600] + "..." if len(result['doc']) > 600 else result['doc']
        context_parts.append(f"[Document {i}]\n{doc_text}")
    
    context = "\n\n".join(context_parts)
    
    # ÉTAPE 3: CRÉATION DU PROMPT
    prompt = f"""Tu es un assistant expert en analyse d'actualités et de documents.

CONTEXTE (Documents les plus pertinents):
{context}

QUESTION: {question}

INSTRUCTIONS:
- Base ta réponse UNIQUEMENT sur les documents fournis
- Sois précis, clair et concis
- Cite les sources avec [Doc X]
- Si l'info n'est pas dans les documents, dis-le clairement

RÉPONSE:"""

    # ÉTAPE 4: GÉNÉRATION
    if verbose:
        print(f"\n{'='*80}")
        print(f"🤖 GÉNÉRATION AVEC {MODEL_NAME.upper()}")
        print(f"{'='*80}\n")
    
    response = ask_ollama_stream(prompt, model=MODEL_NAME)
    
    if verbose:
        print(f"\n{'='*80}\n")
    
    return response

# =============================================================================
# 7. TESTS AUTOMATIQUES
# =============================================================================

def main():
    """Fonction principale pour exécuter les tests et le mode interactif."""
    print(f"\n4️⃣  Tests du système RAG...")
    print("="*80)

    test_questions = [
        "Résume les actualités principales du dataset",
        "Quels sont les sujets les plus fréquents?",
        "Y a-t-il des informations sur la politique américaine?",
    ]

    print(f"\n🧪 Lancement de {len(test_questions)} tests...\n")

    for i, question in enumerate(test_questions, 1):
        print(f"\n{'#'*80}")
        print(f"TEST {i}/{len(test_questions)}")
        print(f"{'#'*80}")
        
        try:
            rag_pipeline(question, df, doc_col, sum_col, top_k=5, verbose=True)
        except KeyboardInterrupt:
            print("\n\n⚠️  Tests interrompus par l'utilisateur")
            break
        except Exception as e:
            print(f"\n❌ Erreur: {e}")
            import traceback
            traceback.print_exc()

    # =============================================================================
    # 8. MODE INTERACTIF
    # =============================================================================

    print(f"\n{'='*80}")
    print(f"🎯 MODE INTERACTIF - {len(df):,} DOCUMENTS DISPONIBLES")
    print(f"{'='*80}")

    print(f"\n💡 COMMANDES:")
    print(f"   • Posez n'importe quelle question")
    print(f"   • 'stats' - Afficher les statistiques du dataset")
    print(f"   • 'help' - Afficher les exemples")
    print(f"   • 'quit' - Quitter")
    print(f"{'='*80}\n")

    while True:
        try:
            user_input = input(f"💬 Vous [{len(df):,} docs]: ").strip()
            
            if not user_input:
                continue
            
            if user_input.lower() in ['quit', 'exit', 'q']:
                print("\n👋 Au revoir!")
                break
            
            if user_input.lower() == 'stats':
                print(f"\n📊 STATISTIQUES DU DATASET:")
                print(f"   • Total documents: {len(df):,}")
                print(f"   • Longueur moy. documents: {df[doc_col].str.len().mean():.0f} chars")
                print(f"   • Longueur moy. résumés: {df[sum_col].str.len().mean():.0f} chars")
                if 'quality_status' in df.columns:
                    print(f"   • Qualité OK: {len(df[df['quality_status']=='OK']):,}")
                    print(f"   • Avec warnings: {len(df[df['quality_status']=='WARNING']):,}")
                continue
            
            if user_input.lower() == 'help':
                print("\n📝 EXEMPLES DE QUESTIONS:")
                print("   • Résume les actualités principales")
                print("   • Quels sont les sujets abordés?")
                print("   • Parle-t-on de l'économie?")
                print("   • Y a-t-il des articles sur la technologie?")
                print("   • Quelles sont les tendances politiques?")
                print("   • Trouve des informations sur [votre sujet]")
                continue
            
            # Traiter la question
            rag_pipeline(user_input, df, doc_col, sum_col, top_k=5, verbose=True)
            
        except KeyboardInterrupt:
            print("\n\n👋 Au revoir!")
            break
        except Exception as e:
            print(f"\n❌ Erreur: {e}")
            import traceback
            traceback.print_exc()

if __name__ == '__main__':
    main()
