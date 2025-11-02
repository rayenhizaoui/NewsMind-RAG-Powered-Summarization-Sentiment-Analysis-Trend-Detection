# 🤖 Agent RAG avec LangChain + Mistral Local

## 📋 Description

Ce script crée un **agent RAG (Retrieval-Augmented Generation)** qui combine:
- 🗄️ **FAISS** - Base vectorielle pour recherche sémantique
- 🧠 **Mistral 7B** - Votre modèle LLM local
- 🔗 **LangChain** - Framework pour orchestrer le tout
- 📚 **Multi-News Dataset** - Base de connaissances

## 🎯 Fonctionnalités

### 1️⃣ Création de la Base Vectorielle
- Charge votre dataset nettoyé (`llm_cleaned_for_training.csv`)
- Découpe les documents en chunks intelligents
- Génère des embeddings avec `all-MiniLM-L6-v2`
- Sauvegarde dans FAISS pour réutilisation rapide

### 2️⃣ Connexion au Modèle Mistral Local
- Support des modèles GGUF (format optimisé)
- Téléchargement automatique si non trouvé
- Configuration CPU/GPU flexible
- Paramètres ajustables (température, contexte, etc.)

### 3️⃣ Agent RAG Intelligent
- Recherche sémantique dans la base vectorielle
- Récupère les K documents les plus pertinents
- Génère des réponses basées sur le contexte
- Retourne les sources pour vérification

### 4️⃣ Mode Interactif
- Posez des questions en langage naturel
- Obtenez des résumés intelligents
- Visualisez les documents sources utilisés

## 🚀 Utilisation

### Première Exécution

```bash
python RAG_Agent_Mistral.py
```

Le script va:
1. ✅ Charger votre dataset
2. ✅ Créer la base vectorielle FAISS (~5-10 minutes)
3. ✅ Télécharger Mistral si nécessaire (~4GB, 10-30 minutes)
4. ✅ Lancer le mode interactif

### Exécutions Suivantes

La base vectorielle est sauvegardée, donc c'est **beaucoup plus rapide**:
- Chargement de la base: ~10 secondes
- Prêt à répondre!

## ⚙️ Configuration

### 🔹 Votre Modèle Mistral Local

Dans `RAG_Agent_Mistral.py`, ligne 64-70:

```python
# 🔹 Chemin vers votre modèle Mistral local
MISTRAL_MODEL_PATH = "models/mistral-7b-instruct-v0.2.Q4_K_M.gguf"

# Si vous avez déjà téléchargé Mistral, mettez le chemin ici:
# Exemples:
# Windows: "C:/Users/rayen/models/mistral-7b-instruct-v0.2.Q4_K_M.gguf"
# Linux/Mac: "/home/user/models/mistral-7b-instruct-v0.2.Q4_K_M.gguf"
```

### 🔹 Téléchargement Automatique

Si vous n'avez pas le modèle, le script le télécharge automatiquement:

```python
AUTO_DOWNLOAD_MODEL = True  # Changez en False pour désactiver
HUGGINGFACE_MODEL_REPO = "TheBloke/Mistral-7B-Instruct-v0.2-GGUF"
HUGGINGFACE_MODEL_FILE = "mistral-7b-instruct-v0.2.Q4_K_M.gguf"
```

### 🔹 Modèles Mistral Recommandés (GGUF)

| Modèle | Taille | RAM nécessaire | Qualité |
|--------|--------|----------------|---------|
| **Q4_K_M** (recommandé) | ~4.1GB | 8GB | Très bon compromis |
| Q5_K_M | ~5.0GB | 10GB | Meilleure qualité |
| Q3_K_M | ~3.3GB | 6GB | Plus rapide, moins précis |
| Q8_0 | ~7.7GB | 12GB | Qualité maximale |

### 🔹 Dataset

Le script utilise automatiquement:
1. `llm_cleaned_dataset/llm_cleaned_for_training.csv` (nettoyé par LLM)
2. `preprocessed_sample.csv` (fallback)

Pour changer:
```python
DATASET_PATH = "votre_dataset.csv"
```

### 🔹 GPU Support

Pour utiliser votre GPU (beaucoup plus rapide):

```python
N_GPU_LAYERS = 35  # 0 = CPU uniquement, 35 = tout sur GPU
```

**Important:** Nécessite `llama-cpp-python` compilé avec CUDA:
```bash
pip install llama-cpp-python --force-reinstall --no-cache-dir --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cu121
```

### 🔹 Paramètres RAG

```python
RETRIEVAL_K = 5           # Nombre de documents récupérés (3-10)
CHUNK_SIZE = 1000         # Taille des chunks (500-2000)
CHUNK_OVERLAP = 200       # Chevauchement (100-300)
TEMPERATURE = 0.7         # Créativité (0.1-1.0)
MAX_TOKENS = 512          # Longueur réponse (256-2048)
```

## 💬 Exemples de Questions

### Questions Générales
```
- Résume les principales actualités du dataset
- Quels sont les sujets les plus mentionnés?
- Y a-t-il des articles sur l'économie?
```

### Questions Spécifiques
```
- Trouve des informations sur [sujet précis]
- Quels événements sportifs sont mentionnés?
- Résume les articles sur la technologie
```

### Génération de Résumés
```
- Résume cet article: [copier-coller un texte]
- Crée un résumé en 3 points des actualités politiques
- Quelles sont les tendances importantes?
```

## 📊 Architecture du Système

```
┌─────────────────────────────────────────────────────────────┐
│                    Dataset Multi-News                       │
│              (llm_cleaned_for_training.csv)                 │
└────────────────────┬────────────────────────────────────────┘
                     │
                     ▼
┌─────────────────────────────────────────────────────────────┐
│              Text Splitter (LangChain)                      │
│         Découpe en chunks de 1000 caractères                │
└────────────────────┬────────────────────────────────────────┘
                     │
                     ▼
┌─────────────────────────────────────────────────────────────┐
│         Embedding Model (all-MiniLM-L6-v2)                  │
│            Convertit texte → vecteurs                       │
└────────────────────┬────────────────────────────────────────┘
                     │
                     ▼
┌─────────────────────────────────────────────────────────────┐
│              FAISS Vector Store                             │
│       Base vectorielle pour recherche rapide                │
└────────────────────┬────────────────────────────────────────┘
                     │
                     ▼
        ┌────────────────────────────┐
        │   Question de l'utilisateur │
        └────────────┬───────────────┘
                     │
                     ▼
┌─────────────────────────────────────────────────────────────┐
│            Retriever (LangChain)                            │
│    Recherche les K documents les plus pertinents            │
└────────────────────┬────────────────────────────────────────┘
                     │
                     ▼
┌─────────────────────────────────────────────────────────────┐
│         Prompt Template + Context                           │
│   Combine question + documents récupérés                    │
└────────────────────┬────────────────────────────────────────┘
                     │
                     ▼
┌─────────────────────────────────────────────────────────────┐
│         Mistral 7B Local (via LlamaCpp)                     │
│         Génère la réponse finale                            │
└────────────────────┬────────────────────────────────────────┘
                     │
                     ▼
        ┌────────────────────────────┐
        │  Réponse + Documents sources│
        └────────────────────────────┘
```

## 🔧 Dépannage

### ❌ Erreur: Modèle Mistral non trouvé

**Solution 1:** Téléchargez manuellement depuis HuggingFace
```bash
# Visitez: https://huggingface.co/TheBloke/Mistral-7B-Instruct-v0.2-GGUF
# Téléchargez: mistral-7b-instruct-v0.2.Q4_K_M.gguf
# Placez dans: models/
```

**Solution 2:** Activez le téléchargement automatique
```python
AUTO_DOWNLOAD_MODEL = True
```

### ❌ Erreur: Pas assez de RAM

**Solution:** Utilisez un modèle plus petit
```python
HUGGINGFACE_MODEL_FILE = "mistral-7b-instruct-v0.2.Q3_K_M.gguf"  # Plus léger
```

### ❌ Erreur: FAISS lent à créer

**Normal!** La première création prend 5-10 minutes pour 10K exemples.
Les fois suivantes, le chargement est instantané (~10 secondes).

### ❌ Erreur: llama-cpp-python ne fonctionne pas

**Réinstallez:**
```bash
pip uninstall llama-cpp-python
pip install llama-cpp-python --no-cache-dir
```

**Pour GPU (CUDA):**
```bash
pip install llama-cpp-python --force-reinstall --no-cache-dir --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cu121
```

### ❌ Réponses lentes

**Solutions:**
1. Réduire `RETRIEVAL_K` (moins de documents récupérés)
2. Réduire `MAX_TOKENS` (réponses plus courtes)
3. Utiliser un modèle Q3 ou Q4 (plus rapide)
4. Activer GPU si disponible (`N_GPU_LAYERS = 35`)

## 📈 Performance

### Vitesse de Génération (CPU i7, 16GB RAM)

| Configuration | Tokens/sec | Temps réponse |
|---------------|------------|---------------|
| Q3_K_M CPU | ~5-8 | 30-60s |
| Q4_K_M CPU | ~3-5 | 60-90s |
| Q4_K_M GPU | ~20-30 | 15-25s |

### Mémoire Requise

| Composant | RAM utilisée |
|-----------|--------------|
| Embeddings | ~500MB |
| FAISS (10K docs) | ~200MB |
| Mistral Q4 | ~4-5GB |
| **Total** | **~6GB** |

## 🎓 Concepts Clés

### RAG (Retrieval-Augmented Generation)
Au lieu de générer des réponses uniquement depuis sa mémoire, le LLM:
1. 🔍 **Cherche** des informations pertinentes dans votre base
2. 📖 **Lit** les documents trouvés
3. 💡 **Génère** une réponse basée sur ces sources

**Avantages:**
- ✅ Réponses basées sur VOS données
- ✅ Réduction des hallucinations
- ✅ Sources vérifiables
- ✅ Mise à jour facile (pas de ré-entraînement)

### FAISS (Facebook AI Similarity Search)
Base de données vectorielle ultra-rapide pour trouver des documents similaires.

**Comment ça marche:**
1. Texte → Vecteur (embedding de 384 dimensions)
2. Recherche par similarité cosinus
3. Retourne les K plus proches voisins

### LangChain
Framework qui simplifie la création d'applications LLM:
- 🔗 Chaîne des opérations (load → split → embed → retrieve → generate)
- 📝 Templates de prompts
- 🔄 Gestion de la mémoire
- 🛠️ Intégrations (OpenAI, HuggingFace, etc.)

## 📁 Structure des Fichiers

```
Mon Projet LLM with IA AGENT/
├── RAG_Agent_Mistral.py          ← Script principal
├── llm_cleaned_dataset/
│   └── llm_cleaned_for_training.csv  ← Dataset source
├── models/
│   └── mistral-7b-instruct-v0.2.Q4_K_M.gguf  ← Modèle Mistral
├── vector_store/
│   └── multi_news_faiss/         ← Base vectorielle FAISS
│       ├── index.faiss
│       └── index.pkl
└── README_RAG.md                 ← Ce fichier
```

## 🚀 Prochaines Étapes

### 1. Améliorer les Prompts
Modifiez le `prompt_template` dans le code pour des réponses plus ciblées.

### 2. Ajouter une Interface Web
Utilisez Streamlit ou Gradio:
```bash
pip install streamlit
streamlit run RAG_Agent_Web.py
```

### 3. Multi-langues
Changez le modèle d'embeddings:
```python
EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
```

### 4. Fine-tuning Mistral
Entraînez Mistral sur votre dataset spécifique pour de meilleures performances.

## 📚 Ressources

- [LangChain Documentation](https://python.langchain.com/)
- [FAISS Documentation](https://faiss.ai/)
- [Mistral AI](https://mistral.ai/)
- [HuggingFace Models](https://huggingface.co/TheBloke)
- [llama.cpp](https://github.com/ggerganov/llama.cpp)

## 🤝 Support

Pour toute question ou problème, vérifiez:
1. Les logs du terminal (erreurs détaillées)
2. Les chemins des fichiers (absolus vs relatifs)
3. La RAM disponible (`Task Manager` sur Windows)
4. La version de Python (`python --version`, 3.10+ recommandé)

---

**Créé avec ❤️ pour votre projet LLM with IA Agent**
