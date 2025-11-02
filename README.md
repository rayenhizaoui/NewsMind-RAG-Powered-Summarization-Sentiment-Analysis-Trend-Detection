# Projet RAG de Résumé et Analyse — Fine‑Tuning (LoRA/QLoRA) + Automations n8n

Ce dépôt regroupe un agent RAG complet pour le résumé et l’analyse d’articles (avec fine‑tuning), un notebook d’expérimentation LangChain/PEFT/QLoRA autour de Mistral, et un workflow n8n clé‑en‑main pour résumer l’actualité, analyser le sentiment et détecter des tendances.

## Vue d’ensemble

- Données: Multi‑News (Hugging Face) nettoyé et pré‑traité (NLP classique + nettoyage assisté par LLM)
- RAG: recherche documentaire (mots‑clés et/ou FAISS + embeddings) + génération de réponses
- Modèles: Mistral via Ollama/llama.cpp (baseline) et FLAN‑T5 fine‑tuné (LoRA) pour la génération rapide et précise
- Évaluation: métriques ROUGE/BLEU + rapports HTML/CSV/JSON et visualisations
- Serving: API Flask + mini interface web pour poser des questions à l’agent
- Automations: workflow n8n (RSS → résumé → sentiment → tendances → Google Doc)

## Cartographie du dépôt

- `RAG-Powered-Summarization--Project/Mon Projet LLM with IA AGENT/` — Pipeline principal (prétraitement → RAG → fine‑tuning → évaluation → API + interface)
- `LLM_LangChain_RAG_Agent_QLoRA_LoRA_Notebook/` — Notebook d’exploration/validation (Mistral + LangChain + PEFT/QLoRA)
- `n8n_workflow_Summarization_Sentiment Analysis_Trend Detection/` — Workflow n8n prêt à l’emploi (résumé, sentiment, tendances, Google Docs)

## Architecture (niveau système)

1. Ingestion & Prétraitement
   - `Preprocessing_Dataset.py`: pipeline NLP (tokenization, stopwords, lemmatization, POS, NER) + nettoyage robuste (encodage, HTML, URLs, ponctuation, séparateurs)
   - `LLM_Data_Cleaning.py`: nettoyage « intelligible » avec LLM (facebook/opt‑350m par défaut), standardisation du style, détection d’anomalies, rapports HTML/JSON
2. Indexation & Recherche
   - Recherche par mots‑clés pondérée (baseline) dans `RAG_Agent_Full_Dataset.py`
   - Recherche sémantique FAISS + `sentence-transformers/all-MiniLM-L6-v2` (dans `Improve_RAG_Advanced.py`) → `vector_store/multi_news_faiss/`
3. Génération & Agent RAG
   - Baseline: Mistral via Ollama (`mistral:latest`) ou llama.cpp (paramétrable dans `config_rag.py`)
   - Variante améliorée: contexte multi‑docs, prompts structurés, contrôle de température/longueur
4. Fine‑tuning
   - `Fine_Tune_Small_Model.py`: LoRA sur `google/flan-t5-base` (recommandé, CPU‑friendly) → dossier `fine_tuned_small_model/`
   - `Fine_Tune_Mistral.py`: QLoRA sur Mistral‑7B (plus lourd, prévu pour GPU)
5. Évaluation & Rapports
   - `Evaluate_RAG_Agent.py`: baseline (Ollama/Mistral) → `rag_evaluation_results/`
   - `Evaluate_RAG_FineTuned.py`: modèle fine‑tuné → `rag_finetuned_evaluation_results/`
6. Serving & UI
   - API Flask: `app.py` (endpoints `/ask`, static `/`)
   - Frontend minimal: `Interface/index.html`, `script.js`, `style.css`
7. Automations (n8n)
   - `AI Agent workflow final.json`: RSS (The Verge + BBC) → résumé (Gemini) → sentiment → tendances → insertion Google Doc

---

## 1) Pipeline principal (RAG + Fine‑Tuning)
Chemin: `RAG-Powered-Summarization--Project/Mon Projet LLM with IA AGENT/`

### Fichiers importants
- Prétraitement et nettoyage
  - `Preprocessing_Dataset.py` — Prépare `preprocessed_sample.csv` (≈10k exemples)
  - `LLM_Data_Cleaning.py` — Produit `llm_cleaned_dataset/llm_cleaned_dataset.csv` et `llm_cleaned_for_training.csv` (+ rapports)
  - `CLEANING_IMPROVEMENTS.md` — Détails des heuristiques de nettoyage (UTF‑8, séparateurs, ponctuation, etc.)
- RAG & amélioration
  - `RAG_Agent_Full_Dataset.py` — Baseline (recherche mots‑clés + génération via Ollama/Mistral)
  - `Improve_RAG_Advanced.py` — RAG avancé avec FAISS + embeddings
  - `config_rag.py` — Paramètres (chunks, overlap, modèle d’embeddings, Mistral local, retrieval K, prompts…)
- Fine‑tuning
  - `Fine_Tune_Small_Model.py` — LoRA sur FLAN‑T5 (CPU/GPU léger) + export Ollama (instructions)
  - `Fine_Tune_Mistral.py` — QLoRA sur Mistral‑7B (GPU recommandé)
- Évaluation
  - `Evaluate_RAG_Agent.py` — Baseline (Ollama/Mistral): ROUGE/BLEU, précision@K, temps, rapports HTML/CSV/JSON
  - `Evaluate_RAG_FineTuned.py` — RAG avec modèle fine‑tuné (FLAN‑T5)
- Serving & UI
  - `app.py` — API Flask qui réutilise la recherche « smart_search » et génère via Ollama
  - `Interface/` — Mini UI pour poser des questions et afficher les réponses

### Données et artefacts
- `llm_cleaned_dataset/` — Dataset nettoyé (CSV + stats + rapport HTML)
- `vector_store/multi_news_faiss/` — Index FAISS (créé au premier run lorsque FAISS est utilisé)
- `fine_tuned_small_model/` — Adapters LoRA, tokenizer, checkpoints, résultats d’entraînement
- `rag_evaluation_results/` et `rag_finetuned_evaluation_results/` — Rapports d’évaluation

### Résultats (résumé observé)
- Baseline RAG (Mistral/Ollama): ROUGE‑1 ≈ 0,041 | ROUGE‑2 ≈ 0,003 | Temps ≈ 4,4s
- RAG + FAISS: +qualité de recherche (meilleurs candidats)
- RAG + FLAN‑T5 fine‑tuné (LoRA): ROUGE‑1 ≈ 0,134 | ROUGE‑2 ≈ 0,078 | Temps ≈ 1,38s

### Prérequis (exemples)
- Python 3.10+
- Bibliothèques: transformers, peft, trl, torch, datasets, sentence-transformers, faiss‑cpu, nltk, spacy (modèle `en_core_web_sm`), rouge-score, seaborn, matplotlib, flask, flask-cors, requests
- Pour baseline Ollama: installer Ollama localement et pull `mistral:latest`
- Pour Mistral via llama.cpp: `llama-cpp-python` (CPU ou build CUDA selon votre GPU)

### Exécution typique (ordre conseillé)
1. Préparer les données
   - Exécuter `Preprocessing_Dataset.py` pour générer `preprocessed_sample.csv`
   - Exécuter `LLM_Data_Cleaning.py` pour produire le dataset nettoyé (100 échantillons de haute qualité + rapport)
2. Construire l’index et tester le RAG
   - Baseline (Ollama/Mistral): `RAG_Agent_Full_Dataset.py` ou démarrez l’API Flask `app.py` et utilisez `Interface/`
   - Variante FAISS: `Improve_RAG_Advanced.py` (crée/charge `vector_store/multi_news_faiss/`)
3. Fine‑tuning (option recommandée)
   - `Fine_Tune_Small_Model.py --model flan-t5 --epochs 3..8` (CPU ok)
   - Utiliser le modèle fine‑tuné avec `RAG_Agent_FineTuned.py`
4. Évaluation
   - Baseline: `Evaluate_RAG_Agent.py`
   - Fine‑tuné: `Evaluate_RAG_FineTuned.py`

### API & Interface
- `app.py` lance un serveur Flask (par défaut sur `http://127.0.0.1:5000`) avec:
  - `POST /ask` — body JSON `{ "question": "..." }` → `{ "answer": "..." }`
  - UI statique: `Interface/index.html` (champ de question + affichage réponse)
- L’API attend Ollama opérationnel sur `http://localhost:11434` et un tag de modèle Mistral disponible (voir `MODEL_NAME` dans le code importé)

---

## 2) Notebook d’expérimentation QLoRA/LoRA (Mistral + LangChain)
Chemin: `LLM_LangChain_RAG_Agent_QLoRA_LoRA_Notebook/Validation_finale_mistral_rag_langchain_peft_qlora_2.ipynb`

- Notebook de validation intégrant:
  - Chaînes LangChain (split, embeddings, retriever)
  - Modèle Mistral local (GGUF) + intégration llama.cpp
  - PEFT (LoRA/QLoRA) pour adapter finement le modèle
  - Cellules pour créer index FAISS, tester prompts, ajuster paramètres (température, contexte)
- Usage: ouvrir le `.ipynb` et exécuter les cellules séquentiellement (prévoir le téléchargement du modèle et des embeddings si non présents)

---

## 3) Automations n8n — Résumé, Sentiment, Tendances
Chemin: `n8n_workflow_Summarization_Sentiment Analysis_Trend Detection/AI Agent workflow final.json`

- Sources RSS: The Verge, BBC World
- Modèle LLM: Google Gemini (via n8n LangChain nodes)
- Étapes du workflow:
  1. Lecture RSS (dernières 24h)
  2. Agent de résumé (10 bullet points, sections « World news » et « Tech news »)
  3. Agent d’analyse de sentiment (global + justification)
  4. Agent de détection de tendances (3–5 tendances: nom, description, impact)
  5. Fusion des sorties et insertion dans un document Google Docs
- Pour l’utiliser:
  - Importer le JSON dans n8n
  - Configurer les credentials: Google Gemini/PaLM et Google Docs OAuth2
  - Exécuter manuellement depuis l’éditeur n8n

---

## Données, modèles et configuration

- Dataset principal: Multi‑News (Hugging Face). Scripts fournis pour téléchargement/preprocessing
- Embeddings: `sentence-transformers/all-MiniLM-L6-v2` (384 dims, rapide et efficace)
- Modèles de génération:
  - Baseline: Mistral via Ollama (`mistral:latest`) ou llama.cpp (GGUF)
  - Fine‑tuning: `google/flan-t5-base` + LoRA (fortement recommandé pour CPU)
- Fichiers de configuration: voir `config_rag.py` (chemins de données, tailles de chunk, K de retrieval, prompts, etc.)

## Dépannage (FAQ rapide)

- Ollama non joignable / aucune réponse du modèle
  - Vérifier qu’Ollama tourne sur `localhost:11434` et que le tag `mistral:latest` est installé
- FAISS absent ou très lent à la première création
  - Premier build d’index: normal (quelques minutes). Les runs suivants sont quasi instantanés
- `spacy` ou ressources NLTK manquantes
  - Installer le modèle `en_core_web_sm`; télécharger `punkt`, `stopwords`, etc. (les scripts guident via logs)
- `rouge-score`/`nltk` introuvables
  - Installer ces packages avant l’évaluation
- Conflit de ports (Flask)
  - Adapter `host/port` dans `app.py`

## Performances (indications mesurées dans les rapports)

- RAG baseline (Ollama/Mistral): réponses correctes mais limitées (ROUGE‑1 ~0,041)
- RAG + FLAN‑T5 fine‑tuné: amélioration nette (ROUGE‑1 ~0,134; ROUGE‑2 ~0,078) et latence réduite (~1,38s/réponse)
- L’index FAISS améliore la pertinence de la recherche pour des corpus plus larges

## À propos et prochaines étapes

- Ce projet démontre une chaîne complète et reproductible de RAG, depuis la qualité des données jusqu’au déploiement API/UI, avec évaluation sérieuse et automatisations opérationnelles.
- Pistes d’amélioration:
  - Étendre le fine‑tuning (plus d’epochs/échantillons)
  - Adopter un embedding multilingue si nécessaire
  - Ajouter des tests unitaires pour les modules clés et un fichier `requirements.txt`
  - Intégrer un front Streamlit/Gradio enrichi

—

Racine utile:
- Notebook de validation: `LLM_LangChain_RAG_Agent_QLoRA_LoRA_Notebook/`
- Pipeline RAG/Fine‑tuning/Éval/API: `RAG-Powered-Summarization--Project/Mon Projet LLM with IA AGENT/`
- Automations n8n: `n8n_workflow_Summarization_Sentiment Analysis_Trend Detection/`
