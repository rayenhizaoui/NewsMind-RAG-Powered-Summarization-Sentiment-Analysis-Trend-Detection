"""
Analyse Approfondie et Restructuration du Dataset Preprocessé
=============================================================
Ce script:
1. Analyse les 100 premières lignes du CSV
2. Identifie les patterns et la structure
3. Crée un nouveau CSV optimisé et bien structuré
"""

import pandas as pd
import numpy as np
from pathlib import Path
import json
import re
from collections import Counter

# ============================================================================
# 1. ANALYSE DES 100 PREMIÈRES LIGNES
# ============================================================================

def analyze_sample(df_sample):
    """Analyse en profondeur les 100 premières lignes"""
    print("=" * 90)
    print("📊 ANALYSE APPROFONDIE DES 100 PREMIÈRES LIGNES")
    print("=" * 90)
    
    # 1. Informations générales
    print("\n1️⃣  INFORMATIONS GÉNÉRALES")
    print("-" * 90)
    print(f"Nombre d'exemples: {len(df_sample)}")
    print(f"Nombre de colonnes: {len(df_sample.columns)}")
    print(f"Colonnes: {list(df_sample.columns)}")
    print(f"Types de données:\n{df_sample.dtypes}")
    
    # 2. Analyse des valeurs manquantes
    print("\n2️⃣  VALEURS MANQUANTES")
    print("-" * 90)
    missing = df_sample.isnull().sum()
    if missing.sum() > 0:
        print("⚠️  Valeurs manquantes détectées:")
        for col, count in missing.items():
            if count > 0:
                print(f"   • {col}: {count} ({count/len(df_sample)*100:.1f}%)")
    else:
        print("✅ Aucune valeur manquante")
    
    # 3. Analyse des longueurs
    print("\n3️⃣  ANALYSE DES LONGUEURS")
    print("-" * 90)
    
    # Documents
    print("\n📄 DOCUMENTS ORIGINAUX:")
    doc_lengths = df_sample['original_document'].str.len()
    print(f"   • Longueur moyenne: {doc_lengths.mean():.0f} caractères")
    print(f"   • Longueur min: {doc_lengths.min():.0f} caractères")
    print(f"   • Longueur max: {doc_lengths.max():.0f} caractères")
    print(f"   • Médiane: {doc_lengths.median():.0f} caractères")
    
    print("\n📄 DOCUMENTS NETTOYÉS:")
    doc_clean_lengths = df_sample['cleaned_document'].str.len()
    print(f"   • Longueur moyenne: {doc_clean_lengths.mean():.0f} caractères")
    print(f"   • Réduction moyenne: {((doc_lengths.mean() - doc_clean_lengths.mean()) / doc_lengths.mean() * 100):.1f}%")
    
    # Résumés
    print("\n📝 RÉSUMÉS ORIGINAUX:")
    sum_lengths = df_sample['original_summary'].str.len()
    print(f"   • Longueur moyenne: {sum_lengths.mean():.0f} caractères")
    print(f"   • Longueur min: {sum_lengths.min():.0f} caractères")
    print(f"   • Longueur max: {sum_lengths.max():.0f} caractères")
    
    print("\n📝 RÉSUMÉS NETTOYÉS:")
    sum_clean_lengths = df_sample['cleaned_summary'].str.len()
    print(f"   • Longueur moyenne: {sum_clean_lengths.mean():.0f} caractères")
    print(f"   • Réduction moyenne: {((sum_lengths.mean() - sum_clean_lengths.mean()) / sum_lengths.mean() * 100):.1f}%")
    
    # 4. Analyse du ratio de compression
    print("\n4️⃣  RATIO DE COMPRESSION")
    print("-" * 90)
    compression_ratio = df_sample['doc_num_words'] / df_sample['sum_num_words']
    print(f"   • Ratio moyen: {compression_ratio.mean():.2f}x")
    print(f"   • Ratio min: {compression_ratio.min():.2f}x")
    print(f"   • Ratio max: {compression_ratio.max():.2f}x")
    print(f"   • Médiane: {compression_ratio.median():.2f}x")
    
    # 5. Distribution des mots
    print("\n5️⃣  DISTRIBUTION DES MOTS")
    print("-" * 90)
    print("\n📊 Documents:")
    print(f"   • Q1 (25%): {df_sample['doc_num_words'].quantile(0.25):.0f} mots")
    print(f"   • Q2 (50%): {df_sample['doc_num_words'].quantile(0.50):.0f} mots")
    print(f"   • Q3 (75%): {df_sample['doc_num_words'].quantile(0.75):.0f} mots")
    
    print("\n📊 Résumés:")
    print(f"   • Q1 (25%): {df_sample['sum_num_words'].quantile(0.25):.0f} mots")
    print(f"   • Q2 (50%): {df_sample['sum_num_words'].quantile(0.50):.0f} mots")
    print(f"   • Q3 (75%): {df_sample['sum_num_words'].quantile(0.75):.0f} mots")
    
    # 6. Exemples de textes
    print("\n6️⃣  EXEMPLES DE TEXTES (3 premiers)")
    print("-" * 90)
    for i in range(min(3, len(df_sample))):
        print(f"\n📌 EXEMPLE {i+1}:")
        print(f"   Document original ({len(df_sample.iloc[i]['original_document'])} chars):")
        print(f"   {df_sample.iloc[i]['original_document'][:100]}...")
        print(f"   \n   Document nettoyé ({len(df_sample.iloc[i]['cleaned_document'])} chars):")
        print(f"   {df_sample.iloc[i]['cleaned_document'][:100]}...")
        print(f"   \n   Résumé original ({len(df_sample.iloc[i]['original_summary'])} chars):")
        print(f"   {df_sample.iloc[i]['original_summary'][:100]}...")
        print(f"   \n   Résumé nettoyé ({len(df_sample.iloc[i]['cleaned_summary'])} chars):")
        print(f"   {df_sample.iloc[i]['cleaned_summary'][:100]}...")
        print(f"   \n   Statistiques: {df_sample.iloc[i]['doc_num_words']} mots doc, {df_sample.iloc[i]['sum_num_words']} mots résumé")
    
    # 7. Détection de problèmes potentiels
    print("\n7️⃣  DÉTECTION DE PROBLÈMES")
    print("-" * 90)
    
    problems = []
    
    # Textes vides ou très courts
    short_docs = df_sample[df_sample['cleaned_document'].str.len() < 50]
    if len(short_docs) > 0:
        problems.append(f"⚠️  {len(short_docs)} documents nettoyés très courts (<50 chars)")
    
    short_sums = df_sample[df_sample['cleaned_summary'].str.len() < 20]
    if len(short_sums) > 0:
        problems.append(f"⚠️  {len(short_sums)} résumés nettoyés très courts (<20 chars)")
    
    # Ratio de compression anormal
    abnormal_ratio = df_sample[(compression_ratio < 2) | (compression_ratio > 20)]
    if len(abnormal_ratio) > 0:
        problems.append(f"⚠️  {len(abnormal_ratio)} ratios de compression anormaux (<2x ou >20x)")
    
    # Différence importante après nettoyage
    big_change_docs = df_sample[doc_lengths - doc_clean_lengths > doc_lengths * 0.5]
    if len(big_change_docs) > 0:
        problems.append(f"⚠️  {len(big_change_docs)} documents perdent >50% de leur contenu au nettoyage")
    
    if problems:
        for problem in problems:
            print(f"   {problem}")
    else:
        print("   ✅ Aucun problème majeur détecté")
    
    return {
        'doc_lengths_stats': doc_lengths.describe(),
        'sum_lengths_stats': sum_lengths.describe(),
        'compression_ratio_stats': compression_ratio.describe(),
        'problems': problems
    }


# ============================================================================
# 2. CRÉATION DE LA STRUCTURE OPTIMISÉE
# ============================================================================

def create_optimized_structure(df):
    """Crée une structure de données optimisée"""
    print("\n" + "=" * 90)
    print("🔨 CRÉATION DE LA STRUCTURE OPTIMISÉE")
    print("=" * 90)
    
    # Créer un nouveau DataFrame avec une structure claire
    optimized_df = pd.DataFrame()
    
    # 1. ID unique pour chaque exemple
    optimized_df['id'] = range(1, len(df) + 1)
    
    # 2. Textes originaux (pour référence)
    optimized_df['source_document'] = df['original_document']
    optimized_df['source_summary'] = df['original_summary']
    
    # 3. Textes nettoyés (pour l'entraînement)
    optimized_df['input_text'] = df['cleaned_document']
    optimized_df['target_text'] = df['cleaned_summary']
    
    # 4. Métadonnées numériques
    optimized_df['input_length_chars'] = df['cleaned_document'].str.len()
    optimized_df['input_length_words'] = df['doc_num_words']
    optimized_df['input_length_sentences'] = df['doc_num_sentences']
    
    optimized_df['target_length_chars'] = df['cleaned_summary'].str.len()
    optimized_df['target_length_words'] = df['sum_num_words']
    optimized_df['target_length_sentences'] = df['sum_num_sentences']
    
    # 5. Ratio de compression
    optimized_df['compression_ratio'] = (df['doc_num_words'] / df['sum_num_words']).round(2)
    
    # 6. Catégorie de longueur (pour stratification)
    optimized_df['input_category'] = pd.cut(
        df['doc_num_words'],
        bins=[0, 500, 1000, 2000, 5000, 100000],
        labels=['très_court', 'court', 'moyen', 'long', 'très_long']
    )
    
    # 7. Qualité du nettoyage (% de texte conservé)
    original_doc_len = df['original_document'].str.len()
    cleaned_doc_len = df['cleaned_document'].str.len()
    optimized_df['cleaning_retention_rate'] = (cleaned_doc_len / original_doc_len * 100).round(1)
    
    # 8. Indicateur de qualité
    optimized_df['quality_flag'] = 'OK'
    
    # Marquer les exemples problématiques
    optimized_df.loc[optimized_df['input_length_chars'] < 50, 'quality_flag'] = 'SHORT_INPUT'
    optimized_df.loc[optimized_df['target_length_chars'] < 20, 'quality_flag'] = 'SHORT_TARGET'
    optimized_df.loc[optimized_df['compression_ratio'] < 2, 'quality_flag'] = 'LOW_COMPRESSION'
    optimized_df.loc[optimized_df['compression_ratio'] > 20, 'quality_flag'] = 'HIGH_COMPRESSION'
    optimized_df.loc[optimized_df['cleaning_retention_rate'] < 50, 'quality_flag'] = 'EXCESSIVE_CLEANING'
    
    # 9. Split suggestion (pour train/val/test)
    np.random.seed(42)
    splits = np.random.choice(['train', 'validation', 'test'], 
                              size=len(optimized_df),
                              p=[0.8, 0.1, 0.1])
    optimized_df['suggested_split'] = splits
    
    print(f"\n✅ Structure optimisée créée avec {len(optimized_df)} exemples")
    print(f"\n📋 Nouvelles colonnes:")
    for col in optimized_df.columns:
        print(f"   • {col:30s} - {optimized_df[col].dtype}")
    
    return optimized_df


# ============================================================================
# 3. STATISTIQUES DE LA NOUVELLE STRUCTURE
# ============================================================================

def display_optimized_statistics(optimized_df):
    """Affiche les statistiques de la structure optimisée"""
    print("\n" + "=" * 90)
    print("📊 STATISTIQUES DE LA STRUCTURE OPTIMISÉE")
    print("=" * 90)
    
    # 1. Distribution par catégorie de longueur
    print("\n1️⃣  DISTRIBUTION PAR CATÉGORIE")
    print("-" * 90)
    category_dist = optimized_df['input_category'].value_counts().sort_index()
    for cat, count in category_dist.items():
        pct = count / len(optimized_df) * 100
        print(f"   • {cat:15s}: {count:5d} exemples ({pct:5.1f}%)")
    
    # 2. Distribution par qualité
    print("\n2️⃣  DISTRIBUTION PAR QUALITÉ")
    print("-" * 90)
    quality_dist = optimized_df['quality_flag'].value_counts()
    for flag, count in quality_dist.items():
        pct = count / len(optimized_df) * 100
        status = "✅" if flag == "OK" else "⚠️"
        print(f"   {status} {flag:20s}: {count:5d} exemples ({pct:5.1f}%)")
    
    # 3. Distribution par split
    print("\n3️⃣  DISTRIBUTION PAR SPLIT")
    print("-" * 90)
    split_dist = optimized_df['suggested_split'].value_counts()
    for split, count in split_dist.items():
        pct = count / len(optimized_df) * 100
        print(f"   • {split:15s}: {count:5d} exemples ({pct:5.1f}%)")
    
    # 4. Statistiques de longueur
    print("\n4️⃣  STATISTIQUES DE LONGUEUR")
    print("-" * 90)
    print(f"\n📊 Input (documents):")
    print(f"   • Caractères (moy): {optimized_df['input_length_chars'].mean():.0f}")
    print(f"   • Mots (moy):       {optimized_df['input_length_words'].mean():.0f}")
    print(f"   • Phrases (moy):    {optimized_df['input_length_sentences'].mean():.1f}")
    
    print(f"\n📊 Target (résumés):")
    print(f"   • Caractères (moy): {optimized_df['target_length_chars'].mean():.0f}")
    print(f"   • Mots (moy):       {optimized_df['target_length_words'].mean():.0f}")
    print(f"   • Phrases (moy):    {optimized_df['target_length_sentences'].mean():.1f}")
    
    # 5. Taux de rétention après nettoyage
    print("\n5️⃣  TAUX DE RÉTENTION APRÈS NETTOYAGE")
    print("-" * 90)
    print(f"   • Moyenne: {optimized_df['cleaning_retention_rate'].mean():.1f}%")
    print(f"   • Min:     {optimized_df['cleaning_retention_rate'].min():.1f}%")
    print(f"   • Max:     {optimized_df['cleaning_retention_rate'].max():.1f}%")
    
    retention_categories = pd.cut(
        optimized_df['cleaning_retention_rate'],
        bins=[0, 50, 70, 85, 95, 100],
        labels=['<50% (beaucoup perdu)', '50-70%', '70-85%', '85-95%', '95-100% (excellent)']
    ).value_counts().sort_index()
    
    print("\n   Distribution:")
    for cat, count in retention_categories.items():
        pct = count / len(optimized_df) * 100
        print(f"   • {cat:25s}: {count:5d} ({pct:5.1f}%)")


# ============================================================================
# 4. SAUVEGARDE ET EXPORT
# ============================================================================

def save_optimized_dataset(optimized_df, output_dir='optimized_dataset'):
    """Sauvegarde le dataset optimisé dans différents formats"""
    import os
    
    print("\n" + "=" * 90)
    print("💾 SAUVEGARDE DU DATASET OPTIMISÉ")
    print("=" * 90)
    
    # Créer le dossier de sortie
    os.makedirs(output_dir, exist_ok=True)
    
    # 1. CSV complet
    full_path = os.path.join(output_dir, 'dataset_optimized_full.csv')
    optimized_df.to_csv(full_path, index=False, encoding='utf-8')
    print(f"\n✅ CSV complet sauvegardé: {full_path}")
    print(f"   Taille: {os.path.getsize(full_path) / (1024*1024):.2f} MB")
    
    # 2. CSV pour entraînement (seulement colonnes nécessaires)
    training_cols = ['id', 'input_text', 'target_text', 'input_length_words', 
                     'target_length_words', 'compression_ratio', 'quality_flag']
    training_df = optimized_df[training_cols]
    training_path = os.path.join(output_dir, 'dataset_for_training.csv')
    training_df.to_csv(training_path, index=False, encoding='utf-8')
    print(f"\n✅ CSV pour entraînement sauvegardé: {training_path}")
    print(f"   Taille: {os.path.getsize(training_path) / (1024*1024):.2f} MB")
    
    # 3. CSV par split
    for split in ['train', 'validation', 'test']:
        split_df = optimized_df[optimized_df['suggested_split'] == split]
        split_path = os.path.join(output_dir, f'dataset_{split}.csv')
        split_df.to_csv(split_path, index=False, encoding='utf-8')
        print(f"\n✅ CSV {split} sauvegardé: {split_path}")
        print(f"   Taille: {os.path.getsize(split_path) / (1024*1024):.2f} MB")
        print(f"   Exemples: {len(split_df)}")
    
    # 4. JSON avec métadonnées
    metadata = {
        'total_examples': len(optimized_df),
        'columns': list(optimized_df.columns),
        'statistics': {
            'avg_input_words': float(optimized_df['input_length_words'].mean()),
            'avg_target_words': float(optimized_df['target_length_words'].mean()),
            'avg_compression_ratio': float(optimized_df['compression_ratio'].mean()),
            'quality_distribution': optimized_df['quality_flag'].value_counts().to_dict(),
            'category_distribution': optimized_df['input_category'].value_counts().to_dict(),
            'split_distribution': optimized_df['suggested_split'].value_counts().to_dict()
        },
        'created_date': pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')
    }
    
    metadata_path = os.path.join(output_dir, 'dataset_metadata.json')
    with open(metadata_path, 'w', encoding='utf-8') as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)
    print(f"\n✅ Métadonnées sauvegardées: {metadata_path}")
    
    # 5. Rapport texte
    report_path = os.path.join(output_dir, 'dataset_report.txt')
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("=" * 90 + "\n")
        f.write("RAPPORT DU DATASET OPTIMISÉ\n")
        f.write("=" * 90 + "\n\n")
        f.write(f"Date de création: {metadata['created_date']}\n")
        f.write(f"Nombre total d'exemples: {metadata['total_examples']}\n\n")
        f.write("Distribution par split:\n")
        for split, count in metadata['statistics']['split_distribution'].items():
            f.write(f"  • {split}: {count}\n")
        f.write("\nDistribution par qualité:\n")
        for flag, count in metadata['statistics']['quality_distribution'].items():
            f.write(f"  • {flag}: {count}\n")
        f.write(f"\nStatistiques:\n")
        f.write(f"  • Mots moyens (input): {metadata['statistics']['avg_input_words']:.0f}\n")
        f.write(f"  • Mots moyens (target): {metadata['statistics']['avg_target_words']:.0f}\n")
        f.write(f"  • Ratio compression moyen: {metadata['statistics']['avg_compression_ratio']:.2f}x\n")
    
    print(f"✅ Rapport sauvegardé: {report_path}")
    
    print("\n" + "=" * 90)
    print("✅ TOUS LES FICHIERS SAUVEGARDÉS AVEC SUCCÈS!")
    print("=" * 90)


# ============================================================================
# 5. FONCTION PRINCIPALE
# ============================================================================

def main():
    """Fonction principale"""
    print("\n" + "=" * 90)
    print("🚀 ANALYSE ET RESTRUCTURATION DU DATASET")
    print("=" * 90)
    
    # 1. Charger le CSV
    csv_path = 'preprocessed_sample.csv'
    if not Path(csv_path).exists():
        print(f"\n❌ Fichier '{csv_path}' non trouvé!")
        print("Veuillez d'abord exécuter: python Preprocessing_Dataset.py")
        return
    
    print(f"\n📥 Chargement de '{csv_path}'...")
    df = pd.read_csv(csv_path)
    print(f"✅ {len(df)} exemples chargés")
    
    # 2. Analyser les 100 premières lignes
    df_sample = df.head(100)
    analysis_results = analyze_sample(df_sample)
    
    # 3. Créer la structure optimisée sur tout le dataset
    optimized_df = create_optimized_structure(df)
    
    # 4. Afficher les statistiques
    display_optimized_statistics(optimized_df)
    
    # 5. Sauvegarder
    save_optimized_dataset(optimized_df)
    
    # 6. Résumé final
    print("\n" + "=" * 90)
    print("🎉 ANALYSE ET RESTRUCTURATION TERMINÉES!")
    print("=" * 90)
    print("\n📁 Fichiers générés dans le dossier 'optimized_dataset/':")
    print("   • dataset_optimized_full.csv  - Dataset complet optimisé")
    print("   • dataset_for_training.csv    - Dataset prêt pour l'entraînement")
    print("   • dataset_train.csv           - Split d'entraînement")
    print("   • dataset_validation.csv      - Split de validation")
    print("   • dataset_test.csv            - Split de test")
    print("   • dataset_metadata.json       - Métadonnées du dataset")
    print("   • dataset_report.txt          - Rapport détaillé")
    
    print("\n💡 Recommandations:")
    ok_count = len(optimized_df[optimized_df['quality_flag'] == 'OK'])
    ok_pct = ok_count / len(optimized_df) * 100
    print(f"   • {ok_count} exemples de qualité OK ({ok_pct:.1f}%)")
    
    if ok_pct < 90:
        print("   ⚠️  Moins de 90% d'exemples OK - Envisager un nettoyage supplémentaire")
    else:
        print("   ✅ Bon taux de qualité - Dataset prêt pour l'entraînement")
    
    print("\n" + "=" * 90)


if __name__ == "__main__":
    main()
