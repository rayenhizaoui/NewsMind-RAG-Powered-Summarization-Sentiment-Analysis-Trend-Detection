# ⚙️ Configuration de l'Agent RAG
# Modifiez ce fichier selon vos besoins

# =============================================================================
# 🗂️ CHEMINS DES DONNÉES
# =============================================================================

# Dataset à utiliser (CSV avec colonnes document/summary)
DATASET_PATH = "llm_cleaned_dataset/llm_cleaned_for_training.csv"

# Alternative si le dataset nettoyé n'existe pas
ALTERNATIVE_DATASET = "preprocessed_sample.csv"

# Dossier où sauvegarder la base vectorielle FAISS
VECTOR_STORE_PATH = "vector_store/multi_news_faiss"


# =============================================================================
# 🤖 MODÈLE MISTRAL LOCAL
# =============================================================================

# Chemin vers votre fichier .gguf Mistral
# Exemples de chemins:
#   Windows: "C:/Users/rayen/models/mistral-7b-instruct-v0.2.Q4_K_M.gguf"
#   Linux:   "/home/rayen/models/mistral-7b-instruct-v0.2.Q4_K_M.gguf"
#   Relatif: "models/mistral-7b-instruct-v0.2.Q4_K_M.gguf"

MISTRAL_MODEL_PATH = "models/mistral-7b-instruct-v0.2.Q4_K_M.gguf"

# Téléchargement automatique si le modèle n'existe pas
AUTO_DOWNLOAD_MODEL = True

# Si AUTO_DOWNLOAD_MODEL = True, ces paramètres sont utilisés:
HUGGINGFACE_MODEL_REPO = "TheBloke/Mistral-7B-Instruct-v0.2-GGUF"
HUGGINGFACE_MODEL_FILE = "mistral-7b-instruct-v0.2.Q4_K_M.gguf"


# =============================================================================
# 🧠 MODÈLE D'EMBEDDINGS
# =============================================================================

# Modèle HuggingFace pour créer les embeddings
# Options recommandées:
#   - "sentence-transformers/all-MiniLM-L6-v2"  (léger, rapide, 384 dim)
#   - "sentence-transformers/all-mpnet-base-v2" (meilleur, plus lent, 768 dim)
#   - "BAAI/bge-small-en-v1.5"                  (très bon pour RAG, 384 dim)

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

# Device pour les embeddings ("cpu" ou "cuda")
EMBEDDING_DEVICE = "cpu"


# =============================================================================
# 📝 PARAMÈTRES DE DÉCOUPAGE DU TEXTE
# =============================================================================

# Taille des chunks de texte (en caractères)
# Plus petit = plus précis mais plus de chunks
# Plus grand = contexte plus large mais moins précis
# Recommandé: 500-2000
CHUNK_SIZE = 1000

# Chevauchement entre les chunks (en caractères)
# Évite de couper au milieu d'informations importantes
# Recommandé: 10-20% de CHUNK_SIZE
CHUNK_OVERLAP = 200


# =============================================================================
# 🎛️ PARAMÈTRES DU MODÈLE MISTRAL
# =============================================================================

# Taille du contexte (en tokens)
# Mistral supporte jusqu'à 32768, mais 4096 suffit généralement
# Plus grand = plus de mémoire utilisée
N_CTX = 4096

# Taille des batchs pour le traitement
N_BATCH = 512

# Nombre de couches sur GPU
# 0 = CPU uniquement (lent mais fonctionne partout)
# 35 = tout sur GPU (rapide mais nécessite CUDA + bon GPU)
# Valeurs intermédiaires = hybride CPU/GPU
N_GPU_LAYERS = 0

# Température (0.0 - 1.0)
# 0.0 = déterministe, toujours la même réponse
# 0.7 = bon équilibre
# 1.0 = très créatif, réponses variées
TEMPERATURE = 0.7

# Nombre maximum de tokens générés par réponse
# Plus = réponses plus longues mais plus lent
# Recommandé: 256-1024
MAX_TOKENS = 512

# Top-p sampling (0.0 - 1.0)
# Contrôle la diversité des réponses
TOP_P = 0.95

# Top-k sampling
# Limite les choix aux k tokens les plus probables
TOP_K = 40


# =============================================================================
# 🔍 PARAMÈTRES RAG
# =============================================================================

# Nombre de documents à récupérer pour chaque question
# Plus = plus de contexte mais peut diluer l'information
# Recommandé: 3-7
RETRIEVAL_K = 5

# Retourner les documents sources avec la réponse
# True = vous voyez d'où vient l'information (recommandé)
# False = seulement la réponse
RETURN_SOURCE_DOCUMENTS = True

# Type de chaîne RAG
# "stuff" = met tout le contexte dans un seul prompt (rapide, limité par contexte)
# "map_reduce" = traite chaque doc séparément puis combine (lent, pas de limite)
# "refine" = améliore itérativement la réponse (lent, très précis)
# "map_rerank" = génère plusieurs réponses et choisit la meilleure
CHAIN_TYPE = "stuff"


# =============================================================================
# 💬 PROMPTS PERSONNALISÉS
# =============================================================================

# Prompt système pour l'agent
SYSTEM_PROMPT = """Tu es un assistant expert en résumé et analyse de texte.
Utilise les informations suivantes pour répondre à la question de l'utilisateur.
Si tu ne connais pas la réponse, dis-le simplement sans inventer.
Réponds de manière claire, concise et structurée."""

# Template du prompt pour les questions
QUESTION_PROMPT_TEMPLATE = """Contexte récupéré:
{context}

Question: {question}

Réponse détaillée:"""


# =============================================================================
# 🎨 PARAMÈTRES D'AFFICHAGE
# =============================================================================

# Afficher la progression du streaming (génération mot par mot)
VERBOSE_STREAMING = True

# Afficher les détails de recherche dans la base vectorielle
VERBOSE_RETRIEVAL = True

# Nombre maximum de caractères à afficher pour chaque document source
MAX_SOURCE_DISPLAY_LENGTH = 200


# =============================================================================
# ⚡ OPTIMISATIONS
# =============================================================================

# Utiliser la précision float16 pour économiser la mémoire
# Nécessite un GPU compatible
USE_FLOAT16 = False

# Activer la quantification dynamique (réduit l'utilisation mémoire)
USE_QUANTIZATION = False

# Taille du cache de recherche FAISS
# Plus = plus rapide mais plus de RAM
FAISS_CACHE_SIZE = 1000


# =============================================================================
# 📊 LOGGING ET DEBUG
# =============================================================================

# Niveau de logging
# "DEBUG", "INFO", "WARNING", "ERROR"
LOG_LEVEL = "INFO"

# Sauvegarder les conversations
SAVE_CONVERSATIONS = True
CONVERSATIONS_PATH = "conversations_history.json"

# Sauvegarder les statistiques d'utilisation
SAVE_STATISTICS = True
STATISTICS_PATH = "rag_statistics.json"


# =============================================================================
# 🔒 SÉCURITÉ
# =============================================================================

# Longueur maximale d'une question (caractères)
# Évite les abus et les problèmes de mémoire
MAX_QUESTION_LENGTH = 2000

# Timeout pour la génération (secondes)
# Si la génération prend trop de temps, elle est annulée
GENERATION_TIMEOUT = 120

# Filtrer les questions inappropriées
ENABLE_CONTENT_FILTER = False


# =============================================================================
# 🌐 API (OPTIONNEL)
# =============================================================================

# Si vous voulez exposer l'agent via une API REST
ENABLE_API = False
API_HOST = "0.0.0.0"
API_PORT = 8000


# =============================================================================
# 📝 NOTES
# =============================================================================

# IMPORTANT: Si vous modifiez les paramètres d'embeddings ou de chunking,
# vous devrez recréer la base vectorielle FAISS.
# Supprimez le dossier VECTOR_STORE_PATH et relancez le script.

# OPTIMISATION MÉMOIRE:
# - Réduire N_CTX (ex: 2048)
# - Réduire CHUNK_SIZE (ex: 500)
# - Réduire RETRIEVAL_K (ex: 3)
# - Utiliser un modèle Q3 au lieu de Q4

# OPTIMISATION VITESSE:
# - Augmenter N_GPU_LAYERS (si GPU disponible)
# - Réduire MAX_TOKENS (ex: 256)
# - Réduire RETRIEVAL_K (ex: 3)
# - Utiliser "stuff" pour CHAIN_TYPE

# OPTIMISATION QUALITÉ:
# - Augmenter RETRIEVAL_K (ex: 7-10)
# - Utiliser un meilleur EMBEDDING_MODEL
# - Augmenter CHUNK_SIZE (ex: 1500)
# - Utiliser "refine" ou "map_reduce" pour CHAIN_TYPE
