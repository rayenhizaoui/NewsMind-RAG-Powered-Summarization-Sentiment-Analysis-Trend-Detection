"""
🧠 Nettoyage Intelligent du Dataset avec LLM
==============================================
Ce script utilise un LLM pour nettoyer et améliorer la qualité du dataset.

Fonctionnalités:
1. Suppression intelligente de caractères indésirables (URLs, HTML, caractères spéciaux)
2. Correction des fautes et uniformisation du style
3. Détection automatique d'anomalies et textes incohérents
4. Standardisation du format et de la structure
5. Validation de la qualité du nettoyage
"""

import pandas as pd
import numpy as np
from pathlib import Path
import json
import re
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

# Importation des librairies LLM
try:
    from transformers import pipeline, AutoTokenizer, AutoModelForCausalLM
    import torch
    HAS_TRANSFORMERS = True
except ImportError:
    HAS_TRANSFORMERS = False
    print("⚠️  transformers non installé. Installation recommandée: pip install transformers torch")

try:
    import openai
    HAS_OPENAI = True
except ImportError:
    HAS_OPENAI = False


# ============================================================================
# 🔧 CONFIGURATION
# ============================================================================

class LLMCleaningConfig:
    """Configuration pour le nettoyage avec LLM"""
    
    # Choix du modèle LLM
    # Options: 'gpt-3.5-turbo', 'gpt-4', 'local' (modèle Hugging Face local)
    MODEL_TYPE = 'local'  # Par défaut, utilise un modèle local gratuit
    
    # Pour GPT (si vous avez une clé API)
    OPENAI_API_KEY = None  # Mettez votre clé ici si vous utilisez GPT
    
    # Pour modèle local (Hugging Face)
    LOCAL_MODEL_NAME = "facebook/opt-350m"  # Modèle léger et gratuit
    # Alternatives: "gpt2", "EleutherAI/gpt-neo-125M", "distilgpt2"
    
    # Paramètres de nettoyage
    BATCH_SIZE = 10  # Nombre de textes à traiter en même temps
    MAX_LENGTH = 512  # Longueur maximale pour le modèle
    TEMPERATURE = 0.3  # Créativité du modèle (0 = déterministe, 1 = créatif)
    
    # Seuils de qualité
    MIN_TEXT_LENGTH = 50  # Longueur minimale après nettoyage
    MAX_REPETITION_RATIO = 0.3  # Ratio max de mots répétés


# ============================================================================
# 🤖 CLASSE LLM CLEANER
# ============================================================================

class LLMCleaner:
    """Classe pour nettoyer les données avec un LLM"""
    
    def __init__(self, config=None):
        self.config = config or LLMCleaningConfig()
        self.model = None
        self.tokenizer = None
        self.stats = {
            'total_processed': 0,
            'successfully_cleaned': 0,
            'failed_cleaning': 0,
            'flagged_as_anomaly': 0,
            'improvements': []
        }
        
    def initialize_model(self):
        """Initialise le modèle LLM"""
        print("\n🤖 Initialisation du modèle LLM...")
        print(f"Type de modèle: {self.config.MODEL_TYPE}")
        
        if self.config.MODEL_TYPE == 'local':
            if not HAS_TRANSFORMERS:
                raise ImportError("transformers n'est pas installé. Installez-le avec: pip install transformers torch")
            
            print(f"📥 Chargement du modèle local: {self.config.LOCAL_MODEL_NAME}")
            print("⏳ Cela peut prendre quelques minutes la première fois...")
            
            try:
                # Utiliser un modèle de génération de texte
                self.tokenizer = AutoTokenizer.from_pretrained(self.config.LOCAL_MODEL_NAME)
                self.model = AutoModelForCausalLM.from_pretrained(
                    self.config.LOCAL_MODEL_NAME,
                    torch_dtype=torch.float32,
                    low_cpu_mem_usage=True
                )
                
                # Configurer le pad token si nécessaire
                if self.tokenizer.pad_token is None:
                    self.tokenizer.pad_token = self.tokenizer.eos_token
                
                print("✅ Modèle local chargé avec succès!")
                
            except Exception as e:
                print(f"❌ Erreur lors du chargement du modèle: {e}")
                print("💡 Essayez un modèle plus petit comme 'distilgpt2' ou 'gpt2'")
                raise
                
        elif self.config.MODEL_TYPE in ['gpt-3.5-turbo', 'gpt-4']:
            if not HAS_OPENAI:
                raise ImportError("openai n'est pas installé. Installez-le avec: pip install openai")
            
            if not self.config.OPENAI_API_KEY:
                raise ValueError("OPENAI_API_KEY non configurée dans LLMCleaningConfig")
            
            openai.api_key = self.config.OPENAI_API_KEY
            print(f"✅ Configuration OpenAI pour {self.config.MODEL_TYPE}")
        
        else:
            raise ValueError(f"Type de modèle non supporté: {self.config.MODEL_TYPE}")
    
    
    # ========================================================================
    # 🔹 TÂCHE 1: Suppression de caractères indésirables
    # ========================================================================
    
    def clean_text_basic(self, text):
        """Nettoyage de base sans LLM (rapide)"""
        if not text or len(text) < 10:
            return None
            
        # Suppression des URLs
        text = re.sub(r'http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\\(\\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+', '', text)
        
        # Suppression des balises HTML
        text = re.sub(r'<[^>]+>', '', text)
        
        # Suppression des emails
        text = re.sub(r'\S+@\S+', '', text)
        
        # Normalisation des espaces
        text = re.sub(r'\s+', ' ', text).strip()
        
        return text if len(text) >= self.config.MIN_TEXT_LENGTH else None
    
    
    def clean_with_llm_task1(self, text):
        """
        Tâche 1: Suppression de caractères indésirables avec LLM
        """
        prompt = f"""Clean the following text by:
- Remove URLs, special characters, and HTML tags
- Fix simple typos
- Keep only meaningful content
- Output ONLY the cleaned text, no explanations

Text: {text[:500]}

Cleaned text:"""

        try:
            if self.config.MODEL_TYPE == 'local':
                return self._generate_local(prompt, max_new_tokens=256)
            else:
                return self._generate_openai(prompt, max_tokens=256)
        except Exception as e:
            print(f"⚠️  Erreur LLM Task 1: {e}")
            return self.clean_text_basic(text)
    
    
    # ========================================================================
    # 🔹 TÂCHE 2: Uniformisation du style
    # ========================================================================
    
    def standardize_with_llm_task2(self, text):
        """
        Tâche 2: Uniformiser et standardiser le style
        """
        prompt = f"""Standardize this text by:
- Keep only complete sentences
- Remove repetitions
- Fix capitalization (proper sentence case)
- Ensure consistent punctuation
- Output ONLY the standardized text

Text: {text[:500]}

Standardized text:"""

        try:
            if self.config.MODEL_TYPE == 'local':
                return self._generate_local(prompt, max_new_tokens=256)
            else:
                return self._generate_openai(prompt, max_tokens=256)
        except Exception as e:
            print(f"⚠️  Erreur LLM Task 2: {e}")
            return text
    
    
    # ========================================================================
    # 🔹 TÂCHE 3: Détection d'anomalies
    # ========================================================================
    
    def detect_anomalies_task3(self, text):
        """
        Tâche 3: Détecter les anomalies et textes incohérents
        """
        # Vérifications heuristiques rapides
        anomalies = []
        
        # 1. Texte trop court
        if len(text) < self.config.MIN_TEXT_LENGTH:
            anomalies.append("TEXT_TOO_SHORT")
        
        # 2. Trop de répétitions
        words = text.lower().split()
        if len(words) > 0:
            unique_ratio = len(set(words)) / len(words)
            if unique_ratio < (1 - self.config.MAX_REPETITION_RATIO):
                anomalies.append("HIGH_REPETITION")
        
        # 3. Trop de caractères non-alphabétiques
        alpha_ratio = sum(c.isalpha() or c.isspace() for c in text) / len(text) if len(text) > 0 else 0
        if alpha_ratio < 0.7:
            anomalies.append("TOO_MANY_SPECIAL_CHARS")
        
        # 4. Vérification avec LLM (optionnel, plus lent)
        if len(anomalies) == 0 and len(text) > 100:
            try:
                prompt = f"""Is this text coherent and well-written? Answer ONLY 'YES' or 'NO' with a brief reason.

Text: {text[:300]}

Answer:"""
                
                if self.config.MODEL_TYPE == 'local':
                    response = self._generate_local(prompt, max_new_tokens=50)
                else:
                    response = self._generate_openai(prompt, max_tokens=50)
                
                if response and 'no' in response.lower()[:20]:
                    anomalies.append("LLM_FLAGGED_INCOHERENT")
                    
            except Exception as e:
                pass  # Ignorer les erreurs de détection LLM
        
        return anomalies
    
    
    # ========================================================================
    # 🔄 PIPELINE COMPLET
    # ========================================================================
    
    def clean_document_full_pipeline(self, document, apply_llm=True):
        """
        Pipeline complet de nettoyage d'un document
        
        Args:
            document: Texte à nettoyer
            apply_llm: Si True, applique le LLM (plus lent mais meilleur)
        
        Returns:
            dict avec le texte nettoyé et les métadonnées
        """
        result = {
            'original_text': document,
            'cleaned_text': None,
            'anomalies': [],
            'cleaning_method': 'basic',
            'improvement_score': 0,
            'status': 'pending'
        }
        
        try:
            # Étape 1: Nettoyage de base (toujours appliqué)
            cleaned = self.clean_text_basic(document)
            
            if not cleaned:
                result['status'] = 'rejected_too_short'
                return result
            
            # Étape 2: Détection d'anomalies
            anomalies = self.detect_anomalies_task3(cleaned)
            result['anomalies'] = anomalies
            
            # Étape 3: Nettoyage avec LLM si demandé et pas trop d'anomalies
            if apply_llm and len(anomalies) <= 2:
                try:
                    # Tâche 1: Suppression de caractères indésirables
                    cleaned_llm = self.clean_with_llm_task1(cleaned)
                    
                    if cleaned_llm and len(cleaned_llm) >= self.config.MIN_TEXT_LENGTH:
                        # Tâche 2: Uniformisation du style
                        cleaned_llm = self.standardize_with_llm_task2(cleaned_llm)
                        
                        if cleaned_llm and len(cleaned_llm) >= self.config.MIN_TEXT_LENGTH:
                            cleaned = cleaned_llm
                            result['cleaning_method'] = 'llm_full'
                        else:
                            result['cleaning_method'] = 'llm_partial'
                    else:
                        result['cleaning_method'] = 'basic_fallback'
                        
                except Exception as e:
                    print(f"⚠️  Erreur pipeline LLM: {e}")
                    result['cleaning_method'] = 'basic_fallback'
            
            # Calcul du score d'amélioration
            original_len = len(document)
            cleaned_len = len(cleaned)
            result['improvement_score'] = self._calculate_improvement_score(document, cleaned)
            
            result['cleaned_text'] = cleaned
            result['status'] = 'success' if len(anomalies) == 0 else 'success_with_warnings'
            
            self.stats['successfully_cleaned'] += 1
            if len(anomalies) > 0:
                self.stats['flagged_as_anomaly'] += 1
            
        except Exception as e:
            result['status'] = 'failed'
            result['error'] = str(e)
            self.stats['failed_cleaning'] += 1
        
        finally:
            self.stats['total_processed'] += 1
        
        return result
    
    
    def _calculate_improvement_score(self, original, cleaned):
        """Calcule un score d'amélioration de 0 à 100"""
        score = 50  # Score de base
        
        # Bonus: réduction de la longueur (suppression de bruit)
        len_reduction = (len(original) - len(cleaned)) / len(original) if len(original) > 0 else 0
        if 0 < len_reduction < 0.3:  # Réduction raisonnable
            score += 20
        
        # Bonus: ratio de mots uniques
        words_cleaned = cleaned.lower().split()
        if len(words_cleaned) > 0:
            unique_ratio = len(set(words_cleaned)) / len(words_cleaned)
            score += unique_ratio * 30
        
        return min(100, max(0, score))
    
    
    # ========================================================================
    # 🔧 MÉTHODES DE GÉNÉRATION
    # ========================================================================
    
    def _generate_local(self, prompt, max_new_tokens=256):
        """Génère du texte avec un modèle local"""
        if not self.model or not self.tokenizer:
            raise RuntimeError("Le modèle n'est pas initialisé. Appelez initialize_model() d'abord.")
        
        # Tokenization
        inputs = self.tokenizer(prompt, return_tensors="pt", truncation=True, max_length=self.config.MAX_LENGTH)
        
        # Génération
        with torch.no_grad():
            outputs = self.model.generate(
                inputs.input_ids,
                max_new_tokens=max_new_tokens,
                temperature=self.config.TEMPERATURE,
                do_sample=True,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
                top_p=0.9,
                top_k=50
            )
        
        # Décodage
        generated_text = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        
        # Extraire seulement la réponse (après le prompt)
        if "Cleaned text:" in generated_text:
            response = generated_text.split("Cleaned text:")[-1].strip()
        elif "Standardized text:" in generated_text:
            response = generated_text.split("Standardized text:")[-1].strip()
        elif "Answer:" in generated_text:
            response = generated_text.split("Answer:")[-1].strip()
        else:
            response = generated_text[len(prompt):].strip()
        
        return response if len(response) > 10 else None
    
    
    def _generate_openai(self, prompt, max_tokens=256):
        """Génère du texte avec OpenAI API"""
        try:
            response = openai.ChatCompletion.create(
                model=self.config.MODEL_TYPE,
                messages=[
                    {"role": "system", "content": "You are a helpful assistant that cleans and improves text data."},
                    {"role": "user", "content": prompt}
                ],
                max_tokens=max_tokens,
                temperature=self.config.TEMPERATURE
            )
            return response.choices[0].message.content.strip()
        except Exception as e:
            print(f"❌ Erreur OpenAI: {e}")
            return None


# ============================================================================
# 📊 TRAITEMENT DU DATASET
# ============================================================================

def process_dataset(input_csv='preprocessed_sample.csv', 
                   output_dir='llm_cleaned_dataset',
                   sample_size=100,
                   apply_llm=True):
    """
    Traite le dataset avec le LLM
    
    Args:
        input_csv: Chemin vers le CSV d'entrée
        output_dir: Dossier de sortie
        sample_size: Nombre d'exemples à traiter (None = tous)
        apply_llm: Si True, applique le LLM (sinon nettoyage de base uniquement)
    """
    print("\n" + "=" * 90)
    print("🧠 NETTOYAGE INTELLIGENT DU DATASET AVEC LLM")
    print("=" * 90)
    
    # 1. Charger le dataset
    if not Path(input_csv).exists():
        print(f"\n❌ Fichier '{input_csv}' non trouvé!")
        return
    
    print(f"\n📥 Chargement de '{input_csv}'...")
    df = pd.read_csv(input_csv)
    print(f"✅ {len(df)} exemples chargés")
    
    # Limiter à un échantillon si demandé
    if sample_size and sample_size < len(df):
        df = df.head(sample_size)
        print(f"📊 Traitement d'un échantillon de {sample_size} exemples")
    
    # 2. Initialiser le cleaner
    config = LLMCleaningConfig()
    cleaner = LLMCleaner(config)
    
    try:
        cleaner.initialize_model()
    except Exception as e:
        print(f"\n❌ Impossible d'initialiser le modèle LLM: {e}")
        print("\n💡 Mode fallback: utilisation du nettoyage de base uniquement")
        apply_llm = False
    
    # 3. Traiter les documents et résumés
    print(f"\n🔄 Début du traitement ({('avec LLM' if apply_llm else 'mode de base')})")
    print("=" * 90)
    
    results = []
    
    for idx, row in tqdm(df.iterrows(), total=len(df), desc="Nettoyage en cours"):
        # Nettoyer le document
        doc_result = cleaner.clean_document_full_pipeline(
            row['cleaned_document'], 
            apply_llm=apply_llm
        )
        
        # Nettoyer le résumé
        sum_result = cleaner.clean_document_full_pipeline(
            row['cleaned_summary'],
            apply_llm=apply_llm
        )
        
        # Stocker les résultats
        if doc_result['status'] in ['success', 'success_with_warnings'] and \
           sum_result['status'] in ['success', 'success_with_warnings']:
            results.append({
                'id': idx + 1,
                'original_document': row['original_document'],
                'original_summary': row['original_summary'],
                'llm_cleaned_document': doc_result['cleaned_text'],
                'llm_cleaned_summary': sum_result['cleaned_text'],
                'doc_anomalies': ', '.join(doc_result['anomalies']) if doc_result['anomalies'] else 'None',
                'sum_anomalies': ', '.join(sum_result['anomalies']) if sum_result['anomalies'] else 'None',
                'doc_improvement_score': doc_result['improvement_score'],
                'sum_improvement_score': sum_result['improvement_score'],
                'doc_cleaning_method': doc_result['cleaning_method'],
                'sum_cleaning_method': sum_result['cleaning_method'],
                'quality_status': 'OK' if not doc_result['anomalies'] and not sum_result['anomalies'] else 'WARNING'
            })
    
    # 4. Créer le DataFrame de résultats
    results_df = pd.DataFrame(results)
    
    # 5. Afficher les statistiques
    print("\n" + "=" * 90)
    print("📊 STATISTIQUES DU NETTOYAGE")
    print("=" * 90)
    
    print(f"\n✅ Exemples traités avec succès: {len(results_df)}/{len(df)}")
    print(f"📈 Taux de succès: {len(results_df)/len(df)*100:.1f}%")
    
    print(f"\n🔍 Méthodes de nettoyage utilisées:")
    cleaning_methods = results_df['doc_cleaning_method'].value_counts()
    for method, count in cleaning_methods.items():
        print(f"   • {method}: {count} exemples")
    
    print(f"\n⚠️  Anomalies détectées:")
    anomalies_count = len(results_df[results_df['quality_status'] == 'WARNING'])
    print(f"   • Exemples avec warnings: {anomalies_count}")
    print(f"   • Exemples OK: {len(results_df) - anomalies_count}")
    
    print(f"\n📊 Scores d'amélioration moyens:")
    print(f"   • Documents: {results_df['doc_improvement_score'].mean():.1f}/100")
    print(f"   • Résumés: {results_df['sum_improvement_score'].mean():.1f}/100")
    
    # 6. Sauvegarder les résultats
    Path(output_dir).mkdir(exist_ok=True)
    
    output_csv = Path(output_dir) / 'llm_cleaned_dataset.csv'
    results_df.to_csv(output_csv, index=False, encoding='utf-8')
    print(f"\n✅ Dataset nettoyé sauvegardé: {output_csv}")
    
    # Sauvegarder aussi un fichier simplifié pour l'entraînement
    training_df = results_df[['id', 'llm_cleaned_document', 'llm_cleaned_summary', 
                               'doc_improvement_score', 'quality_status']]
    training_csv = Path(output_dir) / 'llm_cleaned_for_training.csv'
    training_df.to_csv(training_csv, index=False, encoding='utf-8')
    print(f"✅ Dataset pour entraînement: {training_csv}")
    
    # Sauvegarder les statistiques
    stats_file = Path(output_dir) / 'cleaning_statistics.json'
    stats = {
        'total_processed': len(df),
        'successfully_cleaned': len(results_df),
        'success_rate': len(results_df)/len(df)*100,
        'anomalies_detected': anomalies_count,
        'avg_doc_improvement': float(results_df['doc_improvement_score'].mean()),
        'avg_sum_improvement': float(results_df['sum_improvement_score'].mean()),
        'cleaning_methods': cleaning_methods.to_dict(),
        'llm_applied': apply_llm,
        'model_type': config.MODEL_TYPE
    }
    
    with open(stats_file, 'w', encoding='utf-8') as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)
    print(f"✅ Statistiques: {stats_file}")
    
    # 7. Créer un rapport HTML
    create_html_report(results_df, output_dir)
    
    print("\n" + "=" * 90)
    print("✅ NETTOYAGE TERMINÉ AVEC SUCCÈS!")
    print("=" * 90)


def create_html_report(df, output_dir):
    """Crée un rapport HTML interactif"""
    html_content = f"""
    <!DOCTYPE html>
    <html>
    <head>
        <meta charset="utf-8">
        <title>Rapport de Nettoyage LLM</title>
        <style>
            body {{ font-family: Arial, sans-serif; margin: 20px; background: #f5f5f5; }}
            .container {{ max-width: 1200px; margin: 0 auto; background: white; padding: 30px; border-radius: 10px; }}
            h1 {{ color: #2c3e50; border-bottom: 3px solid #3498db; padding-bottom: 10px; }}
            h2 {{ color: #34495e; margin-top: 30px; }}
            .stats {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(250px, 1fr)); gap: 20px; margin: 20px 0; }}
            .stat-card {{ background: #ecf0f1; padding: 20px; border-radius: 8px; border-left: 4px solid #3498db; }}
            .stat-value {{ font-size: 2em; font-weight: bold; color: #2c3e50; }}
            .stat-label {{ color: #7f8c8d; margin-top: 5px; }}
            .example {{ border: 1px solid #ddd; padding: 15px; margin: 10px 0; border-radius: 5px; }}
            .original {{ background: #fff3cd; }}
            .cleaned {{ background: #d4edda; }}
            .warning {{ background: #f8d7da; }}
            .ok {{ background: #d4edda; }}
            table {{ width: 100%; border-collapse: collapse; margin: 20px 0; }}
            th, td {{ padding: 12px; text-align: left; border-bottom: 1px solid #ddd; }}
            th {{ background: #3498db; color: white; }}
            tr:hover {{ background: #f5f5f5; }}
        </style>
    </head>
    <body>
        <div class="container">
            <h1>🧠 Rapport de Nettoyage avec LLM</h1>
            
            <div class="stats">
                <div class="stat-card">
                    <div class="stat-value">{len(df)}</div>
                    <div class="stat-label">Exemples nettoyés</div>
                </div>
                <div class="stat-card">
                    <div class="stat-value">{len(df[df['quality_status']=='OK'])}</div>
                    <div class="stat-label">Exemples OK</div>
                </div>
                <div class="stat-card">
                    <div class="stat-value">{df['doc_improvement_score'].mean():.1f}/100</div>
                    <div class="stat-label">Score moyen documents</div>
                </div>
                <div class="stat-card">
                    <div class="stat-value">{df['sum_improvement_score'].mean():.1f}/100</div>
                    <div class="stat-label">Score moyen résumés</div>
                </div>
            </div>
            
            <h2>📊 Distribution des Méthodes de Nettoyage</h2>
            <table>
                <tr>
                    <th>Méthode</th>
                    <th>Nombre d'exemples</th>
                    <th>Pourcentage</th>
                </tr>
                {''.join(f'<tr><td>{method}</td><td>{count}</td><td>{count/len(df)*100:.1f}%</td></tr>' 
                         for method, count in df['doc_cleaning_method'].value_counts().items())}
            </table>
            
            <h2>🔍 Exemples de Nettoyage (5 premiers)</h2>
    """
    
    for idx, row in df.head(5).iterrows():
        status_class = 'ok' if row['quality_status'] == 'OK' else 'warning'
        html_content += f"""
            <div class="example {status_class}">
                <h3>Exemple {row['id']} - Status: {row['quality_status']}</h3>
                <p><strong>Document original ({len(row['original_document'])} chars):</strong><br>
                {row['original_document'][:200]}...</p>
                <p><strong>Document nettoyé LLM ({len(row['llm_cleaned_document'])} chars):</strong><br>
                {row['llm_cleaned_document'][:200]}...</p>
                <p><strong>Score d'amélioration:</strong> {row['doc_improvement_score']:.1f}/100</p>
                <p><strong>Anomalies:</strong> {row['doc_anomalies']}</p>
                <hr>
                <p><strong>Résumé original:</strong><br>{row['original_summary'][:150]}...</p>
                <p><strong>Résumé nettoyé LLM:</strong><br>{row['llm_cleaned_summary'][:150]}...</p>
            </div>
        """
    
    html_content += """
        </div>
    </body>
    </html>
    """
    
    report_path = Path(output_dir) / 'cleaning_report.html'
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write(html_content)
    
    print(f"✅ Rapport HTML: {report_path}")


# ============================================================================
# 🚀 FONCTION PRINCIPALE
# ============================================================================

def main():
    """Fonction principale"""
    print("\n" + "=" * 90)
    print("🧠 NETTOYAGE INTELLIGENT DE DATASET AVEC LLM")
    print("=" * 90)
    print("\nCe script va:")
    print("  1️⃣  Supprimer les caractères indésirables (URLs, HTML, etc.)")
    print("  2️⃣  Uniformiser le style et corriger les fautes")
    print("  3️⃣  Détecter les anomalies et textes incohérents")
    print("  4️⃣  Générer un rapport complet de nettoyage")
    
    print("\n" + "=" * 90)
    print("⚙️  CONFIGURATION")
    print("=" * 90)
    
    # Configuration par défaut
    config = LLMCleaningConfig()
    
    print(f"\n📋 Configuration actuelle:")
    print(f"  • Type de modèle: {config.MODEL_TYPE}")
    print(f"  • Modèle local: {config.LOCAL_MODEL_NAME}")
    print(f"  • Taille des batchs: {config.BATCH_SIZE}")
    print(f"  • Température: {config.TEMPERATURE}")
    
    # Demander confirmation
    print("\n💡 IMPORTANT:")
    print("  • Le traitement avec LLM peut être LENT (plusieurs minutes)")
    print("  • Pour tester rapidement, utilisez sample_size=10 dans le code")
    print("  • Le modèle sera téléchargé la première fois (~700MB)")
    
    user_input = input("\n▶️  Continuer? (y/n): ")
    
    if user_input.lower() != 'y':
        print("\n❌ Opération annulée.")
        return
    
    # Traiter le dataset
    process_dataset(
        input_csv='preprocessed_sample.csv',
        output_dir='llm_cleaned_dataset',
        sample_size=100,  # 🔹 Changez cette valeur (None = tous les exemples)
        apply_llm=True     # 🔹 False = nettoyage de base uniquement (rapide)
    )


if __name__ == "__main__":
    main()
