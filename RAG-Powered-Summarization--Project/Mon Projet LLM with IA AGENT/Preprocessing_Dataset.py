"""
Dataset Preprocessing Pipeline for Multi-News Dataset
======================================================
Ce script effectue le preprocessing complet du dataset multi_news avec:
- Tokenization
- Data Cleaning
- Stemming
- Lemmatization
- Part-of-Speech Tagging
- Named Entity Recognition
"""

import pandas as pd
import nltk
import spacy
import re
from datasets import load_dataset
from nltk.tokenize import word_tokenize, sent_tokenize
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer, SnowballStemmer
from nltk.stem import WordNetLemmatizer
from nltk import pos_tag
from tqdm import tqdm
import json

# ============================================================================
# 1. TÉLÉCHARGEMENT DES RESSOURCES NÉCESSAIRES
# ============================================================================

def download_required_resources():
    """Télécharge toutes les ressources NLTK et spaCy nécessaires"""
    print("=" * 70)
    print("TÉLÉCHARGEMENT DES RESSOURCES NÉCESSAIRES")
    print("=" * 70)
    
    # Ressources NLTK
    nltk_resources = [
        'punkt',
        'punkt_tab',
        'stopwords',
        'averaged_perceptron_tagger',
        'averaged_perceptron_tagger_eng',
        'wordnet',
        'omw-1.4',
        'maxent_ne_chunker',
        'words'
    ]
    
    print("\n📥 Téléchargement des ressources NLTK...")
    for resource in nltk_resources:
        try:
            nltk.download(resource, quiet=True)
            print(f"  ✓ {resource}")
        except Exception as e:
            print(f"  ✗ {resource}: {e}")
    
    # Ressources spaCy
    print("\n📥 Chargement du modèle spaCy...")
    print("  Note: Si le modèle n'est pas installé, exécutez:")
    print("  python -m spacy download en_core_web_sm")
    
    try:
        nlp = spacy.load("en_core_web_sm")
        print("  ✓ Modèle spaCy 'en_core_web_sm' chargé avec succès")
        return nlp
    except OSError:
        print("  ✗ Modèle spaCy non trouvé. Installation en cours...")
        import subprocess
        subprocess.run(["python", "-m", "spacy", "download", "en_core_web_sm"])
        nlp = spacy.load("en_core_web_sm")
        return nlp


# ============================================================================
# 2. CHARGEMENT DU DATASET
# ============================================================================

def load_multi_news_dataset():
    """Charge le dataset multi_news depuis HuggingFace"""
    print("\n" + "=" * 70)
    print("CHARGEMENT DU DATASET MULTI_NEWS")
    print("=" * 70)
    
    dataset = load_dataset("alexfabbri/multi_news", trust_remote_code=True)
    
    train_data = dataset["train"]
    validation_data = dataset["validation"]
    test_data = dataset["test"]
    
    print(f"\n✓ Train: {len(train_data)} exemples")
    print(f"✓ Validation: {len(validation_data)} exemples")
    print(f"✓ Test: {len(test_data)} exemples")
    
    return train_data, validation_data, test_data


# ============================================================================
# 3. DÉTECTION DE LANGUE
# ============================================================================

def detect_language(text):
    """
    Détecte la langue du texte
    Retourne True si le texte est en anglais, False sinon
    """
    try:
        from langdetect import detect, LangDetectException
        try:
            # Prendre un échantillon si le texte est trop long
            sample = text[:1000] if len(text) > 1000 else text
            lang = detect(sample)
            return lang == 'en'
        except LangDetectException:
            # Si la détection échoue, on considère que c'est de l'anglais
            return True
    except ImportError:
        # Si langdetect n'est pas installé, on accepte tous les textes
        print("⚠️  Module 'langdetect' non installé. Installation recommandée: pip install langdetect")
        return True


# ============================================================================
# 4. DATA CLEANING
# ============================================================================

def clean_text(text):
    """
    Nettoie le texte en profondeur:
    - Correction des problèmes d'encodage (UTF-8, HTML entities)
    - Suppression des balises HTML
    - Suppression des URLs et emails
    - Suppression des caractères spéciaux
    - Normalisation des espaces et ponctuation
    - Détection et suppression de séparateurs spéciaux
    """
    import html
    import unicodedata
    
    # 1. Décoder les entités HTML
    text = html.unescape(text)
    
    # 2. Corriger les problèmes d'encodage UTF-8 courants
    # â€œ -> " (guillemets)
    text = text.replace('â€œ', '"').replace('â€', '"')
    # â€™ -> ' (apostrophe)
    text = text.replace('â€™', "'").replace("â€˜", "'")
    # â€" -> - (tiret)
    text = text.replace('â€"', '-').replace('â€"', '-')
    # Autres problèmes courants
    text = text.replace('Â', ' ').replace('â', 'a')
    text = text.replace('Ã©', 'é').replace('Ã¨', 'è')
    text = text.replace('Ã', 'à').replace('Ã§', 'ç')
    
    # 3. Supprimer les balises HTML et XML
    text = re.sub(r'<[^>]+>', '', text)
    
    # 4. Supprimer les séparateurs spéciaux (comme |||||)
    text = re.sub(r'\|{2,}', ' ', text)
    text = re.sub(r'={3,}', ' ', text)
    text = re.sub(r'-{3,}', ' ', text)
    text = re.sub(r'\*{3,}', ' ', text)
    
    # 5. Supprimer les URLs
    text = re.sub(r'http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\\(\\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+', '', text)
    text = re.sub(r'www\.[a-zA-Z0-9-]+\.[a-zA-Z]+', '', text)
    
    # 6. Supprimer les emails
    text = re.sub(r'\S+@\S+', '', text)
    
    # 7. Supprimer les mentions @username et hashtags
    text = re.sub(r'@\w+', '', text)
    text = re.sub(r'#\w+', '', text)
    
    # 8. Supprimer les codes et identifiants (ex: GTK! RWN!)
    text = re.sub(r'\b[A-Z]{2,}!\s*[A-Z]{2,}!\b', '', text)
    
    # 9. Normaliser les guillemets et apostrophes
    text = text.replace('"', '"').replace('"', '"')
    text = text.replace("'", "'").replace("'", "'")
    text = text.replace('«', '"').replace('»', '"')
    
    # 10. Supprimer les caractères de contrôle et invisibles
    text = ''.join(char for char in text if unicodedata.category(char)[0] != 'C' or char in '\n\t ')
    
    # 11. Normaliser les espaces et la ponctuation
    # Ajouter des espaces avant la ponctuation si nécessaire
    text = re.sub(r'([.!?,:;])', r' \1', text)
    text = re.sub(r'\s+([.!?,:;])', r'\1', text)
    
    # 12. Supprimer les caractères spéciaux tout en gardant la ponctuation de base
    text = re.sub(r'[^\w\s.,!?;:\'\"-]', ' ', text)
    
    # 13. Supprimer les nombres isolés optionnellement (décommentez si besoin)
    # text = re.sub(r'\b\d+\b', '', text)
    
    # 14. Normaliser les espaces multiples
    text = re.sub(r'\s+', ' ', text)
    
    # 15. Supprimer les espaces avant/après la ponctuation
    text = re.sub(r'\s+([.,!?;:])', r'\1', text)
    text = re.sub(r'([.,!?;:])\s+', r'\1 ', text)
    
    # 16. Supprimer les espaces en début et fin
    text = text.strip()
    
    # 17. Supprimer les lignes très courtes ou vides
    if len(text) < 10:
        return ""
    
    # 18. Convertir en minuscules
    text = text.lower()
    
    return text


# ============================================================================
# 4. TOKENIZATION
# ============================================================================

def tokenize_text(text):
    """
    Tokenize le texte en phrases et en mots
    Retourne: {
        'sentences': liste de phrases,
        'words': liste de mots,
        'num_sentences': nombre de phrases,
        'num_words': nombre de mots
    }
    """
    # Tokenization en phrases
    sentences = sent_tokenize(text)
    
    # Tokenization en mots
    words = word_tokenize(text)
    
    # Supprimer les stopwords (optionnel)
    stop_words = set(stopwords.words('english'))
    words_filtered = [word for word in words if word.lower() not in stop_words and word.isalnum()]
    
    return {
        'sentences': sentences,
        'words': words,
        'words_filtered': words_filtered,
        'num_sentences': len(sentences),
        'num_words': len(words),
        'num_words_filtered': len(words_filtered)
    }


# ============================================================================
# 5. STEMMING
# ============================================================================

def stem_text(words):
    """
    Applique le stemming aux mots
    Utilise PorterStemmer et SnowballStemmer
    """
    porter = PorterStemmer()
    snowball = SnowballStemmer('english')
    
    stemmed_porter = [porter.stem(word) for word in words]
    stemmed_snowball = [snowball.stem(word) for word in words]
    
    return {
        'porter_stemmed': stemmed_porter,
        'snowball_stemmed': stemmed_snowball
    }


# ============================================================================
# 6. LEMMATIZATION
# ============================================================================

def lemmatize_text(words):
    """
    Applique la lemmatization aux mots
    """
    lemmatizer = WordNetLemmatizer()
    
    # Lemmatization avec différentes parties du discours
    lemmatized = [lemmatizer.lemmatize(word) for word in words]
    lemmatized_verb = [lemmatizer.lemmatize(word, pos='v') for word in words]
    
    return {
        'lemmatized': lemmatized,
        'lemmatized_verb': lemmatized_verb
    }


# ============================================================================
# 7. PART-OF-SPEECH TAGGING
# ============================================================================

def pos_tagging(words):
    """
    Effectue le Part-of-Speech tagging
    Retourne les mots avec leurs tags POS
    """
    pos_tags = pos_tag(words)
    
    # Statistiques par type de POS
    pos_counts = {}
    for word, tag in pos_tags:
        pos_counts[tag] = pos_counts.get(tag, 0) + 1
    
    return {
        'pos_tags': pos_tags,
        'pos_counts': pos_counts
    }


# ============================================================================
# 8. NAMED ENTITY RECOGNITION (NER)
# ============================================================================

def named_entity_recognition(text, nlp):
    """
    Effectue la reconnaissance d'entités nommées avec spaCy
    """
    doc = nlp(text)
    
    entities = []
    for ent in doc.ents:
        entities.append({
            'text': ent.text,
            'label': ent.label_,
            'start': ent.start_char,
            'end': ent.end_char
        })
    
    # Statistiques par type d'entité
    entity_counts = {}
    for ent in entities:
        entity_counts[ent['label']] = entity_counts.get(ent['label'], 0) + 1
    
    return {
        'entities': entities,
        'entity_counts': entity_counts,
        'num_entities': len(entities)
    }


# ============================================================================
# 9. PIPELINE COMPLET DE PREPROCESSING
# ============================================================================

def preprocess_example(example, nlp, include_full_analysis=False, check_language=False):
    """
    Applique tout le pipeline de preprocessing à un exemple
    
    Args:
        example: dictionnaire avec 'document' et 'summary'
        nlp: modèle spaCy
        include_full_analysis: si True, inclut toutes les analyses détaillées
        check_language: si True, vérifie que le texte est en anglais
    
    Returns:
        dictionnaire avec toutes les informations preprocessées
        ou None si le texte n'est pas valide
    """
    document = example['document']
    summary = example['summary']
    
    # 0. Vérification de la langue (optionnel)
    if check_language:
        if not detect_language(document) or not detect_language(summary):
            return None  # Texte non-anglais, on le rejette
    
    # 1. Data Cleaning
    doc_cleaned = clean_text(document)
    sum_cleaned = clean_text(summary)
    
    # Vérifier que le nettoyage a produit du texte valide
    if not doc_cleaned or not sum_cleaned or len(doc_cleaned) < 10 or len(sum_cleaned) < 10:
        return None  # Texte trop court après nettoyage
    
    # 2. Tokenization
    doc_tokens = tokenize_text(doc_cleaned)
    sum_tokens = tokenize_text(sum_cleaned)
    
    result = {
        'original_document': document,
        'original_summary': summary,
        'cleaned_document': doc_cleaned,
        'cleaned_summary': sum_cleaned,
        'doc_num_sentences': doc_tokens['num_sentences'],
        'doc_num_words': doc_tokens['num_words'],
        'sum_num_sentences': sum_tokens['num_sentences'],
        'sum_num_words': sum_tokens['num_words'],
    }
    
    # Si analyse complète demandée
    if include_full_analysis:
        # 3. Stemming
        doc_stemmed = stem_text(doc_tokens['words_filtered'])
        sum_stemmed = stem_text(sum_tokens['words_filtered'])
        
        # 4. Lemmatization
        doc_lemmatized = lemmatize_text(doc_tokens['words_filtered'])
        sum_lemmatized = lemmatize_text(sum_tokens['words_filtered'])
        
        # 5. POS Tagging
        doc_pos = pos_tagging(doc_tokens['words_filtered'][:100])  # Limité aux 100 premiers mots
        sum_pos = pos_tagging(sum_tokens['words_filtered'])
        
        # 6. Named Entity Recognition
        doc_ner = named_entity_recognition(doc_cleaned[:1000], nlp)  # Limité aux 1000 premiers caractères
        sum_ner = named_entity_recognition(sum_cleaned, nlp)
        
        result.update({
            'doc_tokens': doc_tokens,
            'sum_tokens': sum_tokens,
            'doc_stemmed': doc_stemmed,
            'sum_stemmed': sum_stemmed,
            'doc_lemmatized': doc_lemmatized,
            'sum_lemmatized': sum_lemmatized,
            'doc_pos': doc_pos,
            'sum_pos': sum_pos,
            'doc_ner': doc_ner,
            'sum_ner': sum_ner
        })
    
    return result


# ============================================================================
# 10. FONCTION PRINCIPALE
# ============================================================================

def main():
    """Fonction principale pour exécuter le preprocessing"""
    
    # 1. Télécharger les ressources
    nlp = download_required_resources()
    
    # 2. Charger le dataset
    train_data, validation_data, test_data = load_multi_news_dataset()
    
    # 3. Exemple de preprocessing sur le premier exemple
    print("\n" + "=" * 70)
    print("EXEMPLE DE PREPROCESSING COMPLET")
    print("=" * 70)
    
    example = train_data[0]
    preprocessed = preprocess_example(example, nlp, include_full_analysis=True)
    
    # Afficher les résultats
    print("\n📊 STATISTIQUES DU DOCUMENT:")
    print(f"  - Phrases: {preprocessed['doc_num_sentences']}")
    print(f"  - Mots: {preprocessed['doc_num_words']}")
    print(f"  - Entités nommées: {preprocessed['doc_ner']['num_entities']}")
    
    print("\n📊 STATISTIQUES DU RÉSUMÉ:")
    print(f"  - Phrases: {preprocessed['sum_num_sentences']}")
    print(f"  - Mots: {preprocessed['sum_num_words']}")
    print(f"  - Entités nommées: {preprocessed['sum_ner']['num_entities']}")
    
    print("\n🏷️ ENTITÉS NOMMÉES TROUVÉES DANS LE RÉSUMÉ:")
    for ent in preprocessed['sum_ner']['entities'][:10]:
        print(f"  - {ent['text']:20s} → {ent['label']}")
    
    print("\n🏷️ PART-OF-SPEECH TAGS (10 premiers mots du résumé):")
    for word, tag in preprocessed['sum_pos']['pos_tags'][:10]:
        print(f"  - {word:15s} → {tag}")
    
    print("\n🔤 EXEMPLE DE STEMMING (5 premiers mots du résumé):")
    words = preprocessed['sum_tokens']['words_filtered'][:5]
    porter = preprocessed['sum_stemmed']['porter_stemmed'][:5]
    for w, s in zip(words, porter):
        print(f"  - {w:15s} → {s}")
    
    print("\n🔤 EXEMPLE DE LEMMATIZATION (5 premiers mots du résumé):")
    lemmas = preprocessed['sum_lemmatized']['lemmatized'][:5]
    for w, l in zip(words, lemmas):
        print(f"  - {w:15s} → {l}")
    
    # 4. Preprocessing d'un échantillon plus large
    print("\n" + "=" * 70)
    print("PREPROCESSING D'UN ÉCHANTILLON (10,000 exemples)")
    print("=" * 70)
    
    sample_size = 10000
    preprocessed_samples = []
    skipped_count = 0
    
    for i in tqdm(range(sample_size), desc="Preprocessing"):
        preprocessed = preprocess_example(train_data[i], nlp, include_full_analysis=False, check_language=False)
        if preprocessed is not None:
            preprocessed_samples.append(preprocessed)
        else:
            skipped_count += 1
    
    print(f"\n✅ {len(preprocessed_samples)} exemples preprocessés avec succès")
    print(f"⚠️  {skipped_count} exemples ignorés (texte invalide ou trop court)")
    
    # 5. Sauvegarder les résultats
    print("\n💾 Sauvegarde des résultats...")
    
    # Convertir en DataFrame pour une meilleure visualisation
    df = pd.DataFrame(preprocessed_samples)
    df.to_csv('preprocessed_sample.csv', index=False, encoding='utf-8')
    print(f"  ✓ Résultats sauvegardés dans 'preprocessed_sample.csv'")
    
    # Sauvegarder aussi en JSON pour plus de détails
    with open('preprocessed_sample.json', 'w', encoding='utf-8') as f:
        json.dump(preprocessed_samples[:50], f, indent=2, ensure_ascii=False)
    print(f"  ✓ 50 exemples détaillés sauvegardés dans 'preprocessed_sample.json'")
    
    # 6. Statistiques globales
    print("\n" + "=" * 70)
    print("STATISTIQUES GLOBALES")
    print("=" * 70)
    
    print(f"\n📈 Statistiques sur {sample_size} exemples:")
    print(f"  - Moyenne de phrases par document: {df['doc_num_sentences'].mean():.2f}")
    print(f"  - Moyenne de mots par document: {df['doc_num_words'].mean():.2f}")
    print(f"  - Moyenne de phrases par résumé: {df['sum_num_sentences'].mean():.2f}")
    print(f"  - Moyenne de mots par résumé: {df['sum_num_words'].mean():.2f}")
    print(f"  - Ratio de compression: {df['doc_num_words'].mean() / df['sum_num_words'].mean():.2f}x")
    
    print("\n✅ Preprocessing terminé avec succès!")
    print("\n" + "=" * 70)
    
    return preprocessed_samples, df


# ============================================================================
# 11. FONCTIONS UTILITAIRES POUR PREPROCESSING PERSONNALISÉ
# ============================================================================

def preprocess_full_dataset(train_data, validation_data, test_data, nlp, output_dir='preprocessed_data'):
    """
    Preprocess l'intégralité du dataset et sauvegarde les résultats
    ATTENTION: Peut prendre beaucoup de temps!
    """
    import os
    os.makedirs(output_dir, exist_ok=True)
    
    datasets = {
        'train': train_data,
        'validation': validation_data,
        'test': test_data
    }
    
    for split_name, data in datasets.items():
        print(f"\n📊 Preprocessing {split_name} split ({len(data)} exemples)...")
        
        preprocessed = []
        for i in tqdm(range(len(data)), desc=f"Processing {split_name}"):
            preprocessed.append(preprocess_example(data[i], nlp, include_full_analysis=False))
        
        # Sauvegarder
        df = pd.DataFrame(preprocessed)
        output_path = os.path.join(output_dir, f'{split_name}_preprocessed.csv')
        df.to_csv(output_path, index=False, encoding='utf-8')
        print(f"  ✓ Sauvegardé dans '{output_path}'")
    
    print("\n✅ Tous les splits ont été preprocessés!")


if __name__ == "__main__":
    # Exécuter le preprocessing
    preprocessed_samples, df = main()
    
    # Pour preprocesser l'intégralité du dataset (décommentez):
    # nlp = spacy.load("en_core_web_sm")
    # train_data, validation_data, test_data = load_multi_news_dataset()
    # preprocess_full_dataset(train_data, validation_data, test_data, nlp)
