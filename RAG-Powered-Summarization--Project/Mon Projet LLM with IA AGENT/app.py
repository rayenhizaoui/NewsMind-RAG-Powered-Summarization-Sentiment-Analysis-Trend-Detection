# app.py
import time
import requests
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
import pandas as pd
from pathlib import Path
import sys

# Ajouter le chemin du projet pour importer les modules locaux
sys.path.append(str(Path(__file__).parent))

# Importer les fonctions nécessaires depuis le script RAG existant
# Note: Nous allons devoir modifier RAG_Agent_Full_Dataset.py pour éviter 
# que tout le script ne s'exécute à l'import.
from RAG_Agent_Full_Dataset import smart_search, ask_ollama_stream, tokenize_for_search, MODEL_NAME

app = Flask(__name__, static_folder='Interface')
CORS(app)  # Activer CORS pour autoriser les requêtes depuis le front-end

# --- DÉBUT: Initialisation du RAG (copié et adapté de RAG_Agent_Full_Dataset.py) ---

print("="*80)
print("🚀 INITIALISATION DU SERVEUR RAG")
print("="*80)

# 1. CHARGEMENT DU DATASET
print("\n1️⃣  Chargement du dataset...")
DATASET_PATH = "llm_cleaned_dataset/llm_cleaned_dataset.csv"
FALLBACK_PATH = "llm_cleaned_dataset/llm_cleaned_for_training.csv"

if Path(DATASET_PATH).exists():
    dataset_file = DATASET_PATH
elif Path(FALLBACK_PATH).exists():
    dataset_file = FALLBACK_PATH
else:
    print(f"❌ Aucun dataset trouvé. Assurez-vous que le fichier est à l'emplacement correct.")
    exit(1)

print(f"📥 Chargement de: {dataset_file}")
start_time = time.time()
df = pd.read_csv(dataset_file)
print(f"✅ {len(df)} exemples chargés en {time.time() - start_time:.1f}s")

# Déterminer les colonnes
if 'llm_cleaned_document' in df.columns:
    doc_col = 'llm_cleaned_document'
    sum_col = 'llm_cleaned_summary'
else:
    doc_col = 'cleaned_document'
    sum_col = 'cleaned_summary'

print(f"   • Colonnes utilisées: '{doc_col}' et '{sum_col}'")

# 2. PRÉPARATION DE L'INDEX DE RECHERCHE
print("\n2️⃣  Préparation de l'index de recherche...")
start_time = time.time()
df['_search_tokens'] = df[doc_col].apply(tokenize_for_search)
df['_doc_length'] = df[doc_col].str.len()
print(f"✅ Index créé en {time.time() - start_time:.1f}s")

print("\n" + "="*80)
print("✅ Serveur prêt à recevoir des requêtes sur http://127.0.0.1:5000")
print("="*80 + "\n")

# --- FIN: Initialisation du RAG ---


def rag_pipeline_for_api(question, top_k=5):
    """
    Pipeline RAG adapté pour l'API, retourne directement la réponse.
    """
    # 1. Recherche
    results = smart_search(question, df, doc_col, sum_col, top_k=top_k)
    
    if not results:
        return "Je n'ai pas trouvé de documents pertinents pour répondre à cette question."

    # 2. Construction du contexte
    context_parts = []
    for i, result in enumerate(results, 1):
        doc_text = result['doc'][:600] + "..." if len(result['doc']) > 600 else result['doc']
        context_parts.append(f"[Document {i}]\n{doc_text}")
    
    context = "\n\n".join(context_parts)
    
    # 3. Création du prompt
    prompt = f"""Tu es un assistant expert en analyse d'actualités.
CONTEXTE:
{context}

QUESTION: {question}

INSTRUCTIONS:
- Base ta réponse UNIQUEMENT sur les documents fournis.
- Sois précis, clair et concis.
- Cite les sources avec [Doc X] si possible.
- Si l'info n'est pas dans les documents, dis-le clairement.

RÉPONSE:"""

    # 4. Génération (sans streaming pour l'API simple)
    url = "http://localhost:11434/api/generate"
    payload = {
        "model": MODEL_NAME,
        "prompt": prompt,
        "stream": False, # On ne streame pas pour l'API
        "options": {"temperature": 0.7}
    }
    try:
        response = requests.post(url, json=payload, timeout=180)
        response.raise_for_status()
        return response.json().get('response', "Aucune réponse du modèle.")
    except Exception as e:
        print(f"Erreur lors de la génération: {e}")
        return "Erreur lors de la communication avec le modèle Ollama."


@app.route('/ask', methods=['POST'])
def ask():
    """
    Endpoint de l'API pour poser une question.
    """
    data = request.get_json()
    question = data.get('question')

    if not question:
        return jsonify({'error': 'La question est manquante.'}), 400

    print(f"Reçu une question: {question}")
    
    # Lancer le pipeline RAG
    answer = rag_pipeline_for_api(question)
    
    print(f"Réponse générée: {answer[:100]}...")
    
    return jsonify({'answer': answer})

@app.route('/')
def serve_index():
    """Sert le fichier principal de l'interface."""
    return send_from_directory(app.static_folder, 'index.html')

@app.route('/<path:path>')
def serve_static(path):
    """Sert les autres fichiers statiques (CSS, JS)."""
    return send_from_directory(app.static_folder, path)


if __name__ == '__main__':
    # Lancer le serveur Flask
    # host='0.0.0.0' pour le rendre accessible depuis le réseau local
    app.run(host='127.0.0.1', port=5000, debug=True)
