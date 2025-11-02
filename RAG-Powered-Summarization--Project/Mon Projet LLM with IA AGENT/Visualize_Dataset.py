"""
Visualisation et Analyse du Dataset Multi-News Preprocessé
===========================================================
Ce script génère des visualisations complètes pour analyser:
- Distribution des longueurs de documents et résumés
- Mots les plus fréquents
- Ratio de compression
- Analyse statistique complète
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter
from wordcloud import WordCloud
import json
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# Configuration du style des graphiques
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

# ============================================================================
# 1. CHARGEMENT DES DONNÉES
# ============================================================================

def load_preprocessed_data():
    """Charge les données preprocessées"""
    print("=" * 80)
    print("📊 CHARGEMENT DES DONNÉES PREPROCESSÉES")
    print("=" * 80)
    
    csv_file = Path('preprocessed_sample.csv')
    if not csv_file.exists():
        print("\n❌ Fichier 'preprocessed_sample.csv' non trouvé!")
        print("Veuillez d'abord exécuter: python Preprocessing_Dataset.py")
        return None
    
    df = pd.read_csv(csv_file)
    print(f"\n✅ {len(df)} exemples chargés avec succès!")
    print(f"📋 Colonnes: {list(df.columns)}")
    
    return df


# ============================================================================
# 2. STATISTIQUES DESCRIPTIVES
# ============================================================================

def display_statistics(df):
    """Affiche les statistiques descriptives complètes"""
    print("\n" + "=" * 80)
    print("📈 STATISTIQUES DESCRIPTIVES COMPLÈTES")
    print("=" * 80)
    
    # Statistiques pour les documents
    print("\n📄 DOCUMENTS:")
    doc_stats = df['doc_num_words'].describe()
    print(f"   • Nombre de mots:")
    print(f"      - Moyenne:  {doc_stats['mean']:.2f}")
    print(f"      - Médiane:  {doc_stats['50%']:.2f}")
    print(f"      - Min:      {doc_stats['min']:.0f}")
    print(f"      - Max:      {doc_stats['max']:.0f}")
    print(f"      - Écart-type: {doc_stats['std']:.2f}")
    
    doc_sent_stats = df['doc_num_sentences'].describe()
    print(f"   • Nombre de phrases:")
    print(f"      - Moyenne:  {doc_sent_stats['mean']:.2f}")
    print(f"      - Médiane:  {doc_sent_stats['50%']:.2f}")
    print(f"      - Min:      {doc_sent_stats['min']:.0f}")
    print(f"      - Max:      {doc_sent_stats['max']:.0f}")
    
    # Statistiques pour les résumés
    print("\n📝 RÉSUMÉS:")
    sum_stats = df['sum_num_words'].describe()
    print(f"   • Nombre de mots:")
    print(f"      - Moyenne:  {sum_stats['mean']:.2f}")
    print(f"      - Médiane:  {sum_stats['50%']:.2f}")
    print(f"      - Min:      {sum_stats['min']:.0f}")
    print(f"      - Max:      {sum_stats['max']:.0f}")
    print(f"      - Écart-type: {sum_stats['std']:.2f}")
    
    sum_sent_stats = df['sum_num_sentences'].describe()
    print(f"   • Nombre de phrases:")
    print(f"      - Moyenne:  {sum_sent_stats['mean']:.2f}")
    print(f"      - Médiane:  {sum_sent_stats['50%']:.2f}")
    print(f"      - Min:      {sum_sent_stats['min']:.0f}")
    print(f"      - Max:      {sum_sent_stats['max']:.0f}")
    
    # Ratio de compression
    df['compression_ratio'] = df['doc_num_words'] / df['sum_num_words']
    print("\n📉 RATIO DE COMPRESSION:")
    comp_stats = df['compression_ratio'].describe()
    print(f"   • Moyenne:  {comp_stats['mean']:.2f}x")
    print(f"   • Médiane:  {comp_stats['50%']:.2f}x")
    print(f"   • Min:      {comp_stats['min']:.2f}x")
    print(f"   • Max:      {comp_stats['max']:.2f}x")
    
    return df


# ============================================================================
# 3. VISUALISATION DE LA DISTRIBUTION DES LONGUEURS
# ============================================================================

def plot_length_distributions(df):
    """Crée des graphiques de distribution des longueurs"""
    print("\n" + "=" * 80)
    print("📊 GÉNÉRATION DES GRAPHIQUES DE DISTRIBUTION")
    print("=" * 80)
    
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    fig.suptitle('Distribution des Longueurs - Dataset Multi-News', fontsize=16, fontweight='bold')
    
    # 1. Distribution des mots dans les documents
    axes[0, 0].hist(df['doc_num_words'], bins=50, color='steelblue', edgecolor='black', alpha=0.7)
    axes[0, 0].set_xlabel('Nombre de mots', fontsize=10)
    axes[0, 0].set_ylabel('Fréquence', fontsize=10)
    axes[0, 0].set_title('Distribution: Mots dans les Documents', fontweight='bold')
    axes[0, 0].axvline(df['doc_num_words'].mean(), color='red', linestyle='--', 
                       label=f'Moyenne: {df["doc_num_words"].mean():.0f}')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # 2. Distribution des mots dans les résumés
    axes[0, 1].hist(df['sum_num_words'], bins=50, color='coral', edgecolor='black', alpha=0.7)
    axes[0, 1].set_xlabel('Nombre de mots', fontsize=10)
    axes[0, 1].set_ylabel('Fréquence', fontsize=10)
    axes[0, 1].set_title('Distribution: Mots dans les Résumés', fontweight='bold')
    axes[0, 1].axvline(df['sum_num_words'].mean(), color='red', linestyle='--',
                       label=f'Moyenne: {df["sum_num_words"].mean():.0f}')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    # 3. Distribution du ratio de compression
    axes[0, 2].hist(df['compression_ratio'], bins=50, color='green', edgecolor='black', alpha=0.7)
    axes[0, 2].set_xlabel('Ratio de compression', fontsize=10)
    axes[0, 2].set_ylabel('Fréquence', fontsize=10)
    axes[0, 2].set_title('Distribution: Ratio de Compression', fontweight='bold')
    axes[0, 2].axvline(df['compression_ratio'].mean(), color='red', linestyle='--',
                       label=f'Moyenne: {df["compression_ratio"].mean():.2f}x')
    axes[0, 2].legend()
    axes[0, 2].grid(True, alpha=0.3)
    
    # 4. Boxplot des mots (documents vs résumés)
    data_to_plot = [df['doc_num_words'], df['sum_num_words']]
    bp = axes[1, 0].boxplot(data_to_plot, labels=['Documents', 'Résumés'], patch_artist=True)
    bp['boxes'][0].set_facecolor('steelblue')
    bp['boxes'][1].set_facecolor('coral')
    axes[1, 0].set_ylabel('Nombre de mots', fontsize=10)
    axes[1, 0].set_title('Comparaison: Boxplot des Longueurs', fontweight='bold')
    axes[1, 0].grid(True, alpha=0.3)
    
    # 5. Distribution des phrases dans les documents
    axes[1, 1].hist(df['doc_num_sentences'], bins=50, color='purple', edgecolor='black', alpha=0.7)
    axes[1, 1].set_xlabel('Nombre de phrases', fontsize=10)
    axes[1, 1].set_ylabel('Fréquence', fontsize=10)
    axes[1, 1].set_title('Distribution: Phrases dans les Documents', fontweight='bold')
    axes[1, 1].axvline(df['doc_num_sentences'].mean(), color='red', linestyle='--',
                       label=f'Moyenne: {df["doc_num_sentences"].mean():.0f}')
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)
    
    # 6. Distribution des phrases dans les résumés
    axes[1, 2].hist(df['sum_num_sentences'], bins=30, color='orange', edgecolor='black', alpha=0.7)
    axes[1, 2].set_xlabel('Nombre de phrases', fontsize=10)
    axes[1, 2].set_ylabel('Fréquence', fontsize=10)
    axes[1, 2].set_title('Distribution: Phrases dans les Résumés', fontweight='bold')
    axes[1, 2].axvline(df['sum_num_sentences'].mean(), color='red', linestyle='--',
                       label=f'Moyenne: {df["sum_num_sentences"].mean():.0f}')
    axes[1, 2].legend()
    axes[1, 2].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('distribution_lengths.png', dpi=300, bbox_inches='tight')
    print("\n✅ Graphique sauvegardé: distribution_lengths.png")
    plt.close()


# ============================================================================
# 4. ANALYSE DES MOTS LES PLUS FRÉQUENTS
# ============================================================================

def analyze_word_frequency(df, top_n=30):
    """Analyse et visualise les mots les plus fréquents"""
    from nltk.corpus import stopwords
    
    print("\n" + "=" * 80)
    print("🔤 ANALYSE DES MOTS LES PLUS FRÉQUENTS")
    print("=" * 80)
    
    # Combiner tous les documents nettoyés
    all_docs_text = ' '.join(df['cleaned_document'].astype(str))
    all_sums_text = ' '.join(df['cleaned_summary'].astype(str))
    
    # Compter les mots
    doc_words = all_docs_text.split()
    sum_words = all_sums_text.split()
    
    doc_word_freq = Counter(doc_words)
    sum_word_freq = Counter(sum_words)
    
    # Stopwords
    stop_words = set(stopwords.words('english'))
    
    # Filtrer les stopwords pour obtenir les mots significatifs
    doc_words_filtered = [w for w in doc_words if w.lower() not in stop_words and len(w) > 2]
    sum_words_filtered = [w for w in sum_words if w.lower() not in stop_words and len(w) > 2]
    
    doc_word_freq_filtered = Counter(doc_words_filtered)
    sum_word_freq_filtered = Counter(sum_words_filtered)
    
    # ============= AFFICHAGE AVEC STOPWORDS =============
    print(f"\n📄 TOP {top_n} MOTS DANS LES DOCUMENTS (AVEC STOPWORDS):")
    for word, count in doc_word_freq.most_common(top_n):
        is_stopword = "🔴" if word.lower() in stop_words else "🟢"
        print(f"   {is_stopword} {word:20s} : {count:7,d} occurrences")
    
    print(f"\n📝 TOP {top_n} MOTS DANS LES RÉSUMÉS (AVEC STOPWORDS):")
    for word, count in sum_word_freq.most_common(top_n):
        is_stopword = "🔴" if word.lower() in stop_words else "🟢"
        print(f"   {is_stopword} {word:20s} : {count:7,d} occurrences")
    
    # ============= AFFICHAGE SANS STOPWORDS =============
    print("\n" + "=" * 80)
    print("🟢 MOTS SIGNIFICATIFS (SANS STOPWORDS)")
    print("=" * 80)
    
    print(f"\n📄 TOP {top_n} MOTS SIGNIFICATIFS DANS LES DOCUMENTS:")
    for word, count in doc_word_freq_filtered.most_common(top_n):
        print(f"   {word:20s} : {count:7,d} occurrences")
    
    print(f"\n📝 TOP {top_n} MOTS SIGNIFICATIFS DANS LES RÉSUMÉS:")
    for word, count in sum_word_freq_filtered.most_common(top_n):
        print(f"   {word:20s} : {count:7,d} occurrences")
    
    # ============= GRAPHIQUES =============
    # Créer 4 graphiques: avec et sans stopwords pour docs et résumés
    fig, axes = plt.subplots(2, 2, figsize=(18, 12))
    fig.suptitle('Analyse Comparative des Mots les Plus Fréquents', fontsize=16, fontweight='bold')
    
    # 1. Documents avec stopwords
    doc_top = doc_word_freq.most_common(top_n)
    words_doc = [w[0] for w in doc_top]
    counts_doc = [w[1] for w in doc_top]
    colors_doc = ['red' if w.lower() in stop_words else 'steelblue' for w in words_doc]
    
    axes[0, 0].barh(range(len(words_doc)), counts_doc, color=colors_doc, alpha=0.7)
    axes[0, 0].set_yticks(range(len(words_doc)))
    axes[0, 0].set_yticklabels(words_doc)
    axes[0, 0].set_xlabel('Fréquence', fontsize=10)
    axes[0, 0].set_title(f'Documents - Tous les Mots\n(Rouge = Stopwords, Bleu = Significatifs)', fontweight='bold')
    axes[0, 0].invert_yaxis()
    axes[0, 0].grid(True, alpha=0.3, axis='x')
    
    # 2. Documents sans stopwords
    doc_top_filtered = doc_word_freq_filtered.most_common(top_n)
    words_doc_filtered = [w[0] for w in doc_top_filtered]
    counts_doc_filtered = [w[1] for w in doc_top_filtered]
    
    axes[0, 1].barh(range(len(words_doc_filtered)), counts_doc_filtered, color='steelblue', alpha=0.7)
    axes[0, 1].set_yticks(range(len(words_doc_filtered)))
    axes[0, 1].set_yticklabels(words_doc_filtered)
    axes[0, 1].set_xlabel('Fréquence', fontsize=10)
    axes[0, 1].set_title(f'Documents - Mots Significatifs Uniquement', fontweight='bold')
    axes[0, 1].invert_yaxis()
    axes[0, 1].grid(True, alpha=0.3, axis='x')
    
    # 3. Résumés avec stopwords
    sum_top = sum_word_freq.most_common(top_n)
    words_sum = [w[0] for w in sum_top]
    counts_sum = [w[1] for w in sum_top]
    colors_sum = ['red' if w.lower() in stop_words else 'coral' for w in words_sum]
    
    axes[1, 0].barh(range(len(words_sum)), counts_sum, color=colors_sum, alpha=0.7)
    axes[1, 0].set_yticks(range(len(words_sum)))
    axes[1, 0].set_yticklabels(words_sum)
    axes[1, 0].set_xlabel('Fréquence', fontsize=10)
    axes[1, 0].set_title(f'Résumés - Tous les Mots\n(Rouge = Stopwords, Coral = Significatifs)', fontweight='bold')
    axes[1, 0].invert_yaxis()
    axes[1, 0].grid(True, alpha=0.3, axis='x')
    axes[1, 0].set_xlabel('Fréquence', fontsize=10)
    axes[1, 0].set_title(f'Résumés - Tous les Mots\n(Rouge = Stopwords, Coral = Significatifs)', fontweight='bold')
    axes[1, 0].invert_yaxis()
    axes[1, 0].grid(True, alpha=0.3, axis='x')
    
    # 4. Résumés sans stopwords
    sum_top_filtered = sum_word_freq_filtered.most_common(top_n)
    words_sum_filtered = [w[0] for w in sum_top_filtered]
    counts_sum_filtered = [w[1] for w in sum_top_filtered]
    
    axes[1, 1].barh(range(len(words_sum_filtered)), counts_sum_filtered, color='coral', alpha=0.7)
    axes[1, 1].set_yticks(range(len(words_sum_filtered)))
    axes[1, 1].set_yticklabels(words_sum_filtered)
    axes[1, 1].set_xlabel('Fréquence', fontsize=10)
    axes[1, 1].set_title(f'Résumés - Mots Significatifs Uniquement', fontweight='bold')
    axes[1, 1].invert_yaxis()
    axes[1, 1].grid(True, alpha=0.3, axis='x')
    
    plt.tight_layout()
    plt.savefig('word_frequency_comparison.png', dpi=300, bbox_inches='tight')
    print("\n✅ Graphique sauvegardé: word_frequency_comparison.png")
    plt.close()
    
    return doc_word_freq, sum_word_freq, doc_word_freq_filtered, sum_word_freq_filtered


# ============================================================================
# 5. NUAGES DE MOTS (WORD CLOUDS)
# ============================================================================

def create_wordclouds(df):
    """Crée des nuages de mots pour documents et résumés (avec et sans stopwords)"""
    from nltk.corpus import stopwords
    
    print("\n" + "=" * 80)
    print("☁️  GÉNÉRATION DES NUAGES DE MOTS")
    print("=" * 80)
    
    # Combiner les textes
    all_docs_text = ' '.join(df['cleaned_document'].astype(str))
    all_sums_text = ' '.join(df['cleaned_summary'].astype(str))
    
    # Stopwords
    stop_words = set(stopwords.words('english'))
    
    # Créer les nuages de mots (2x2: avec et sans stopwords)
    fig, axes = plt.subplots(2, 2, figsize=(20, 16))
    fig.suptitle('Nuages de Mots - Comparaison Avec/Sans Stopwords', fontsize=16, fontweight='bold')
    
    # 1. Documents avec stopwords
    wordcloud_doc = WordCloud(width=800, height=400, 
                               background_color='white',
                               colormap='Blues',
                               max_words=100,
                               relative_scaling=0.5).generate(all_docs_text)
    
    axes[0, 0].imshow(wordcloud_doc, interpolation='bilinear')
    axes[0, 0].set_title('Documents - Avec Stopwords', fontsize=14, fontweight='bold')
    axes[0, 0].axis('off')
    
    # 2. Documents sans stopwords
    wordcloud_doc_filtered = WordCloud(width=800, height=400,
                                       background_color='white',
                                       colormap='Blues',
                                       max_words=100,
                                       stopwords=stop_words,
                                       relative_scaling=0.5).generate(all_docs_text)
    
    axes[0, 1].imshow(wordcloud_doc_filtered, interpolation='bilinear')
    axes[0, 1].set_title('Documents - Sans Stopwords (Mots Significatifs)', fontsize=14, fontweight='bold')
    axes[0, 1].axis('off')
    
    # 3. Résumés avec stopwords
    wordcloud_sum = WordCloud(width=800, height=400,
                              background_color='white',
                              colormap='Reds',
                              max_words=100,
                              relative_scaling=0.5).generate(all_sums_text)
    
    axes[1, 0].imshow(wordcloud_sum, interpolation='bilinear')
    axes[1, 0].set_title('Résumés - Avec Stopwords', fontsize=14, fontweight='bold')
    axes[1, 0].axis('off')
    
    # 4. Résumés sans stopwords
    wordcloud_sum_filtered = WordCloud(width=800, height=400,
                                       background_color='white',
                                       colormap='Reds',
                                       max_words=100,
                                       stopwords=stop_words,
                                       relative_scaling=0.5).generate(all_sums_text)
    
    axes[1, 1].imshow(wordcloud_sum_filtered, interpolation='bilinear')
    axes[1, 1].set_title('Résumés - Sans Stopwords (Mots Significatifs)', fontsize=14, fontweight='bold')
    axes[1, 1].axis('off')
    
    plt.tight_layout()
    plt.savefig('wordclouds_comparison.png', dpi=300, bbox_inches='tight')
    print("\n✅ Nuages de mots sauvegardés: wordclouds_comparison.png")
    plt.close()


# ============================================================================
# 6. CORRÉLATIONS ET RELATIONS
# ============================================================================

def plot_correlations(df):
    """Visualise les corrélations entre variables"""
    print("\n" + "=" * 80)
    print("🔗 ANALYSE DES CORRÉLATIONS")
    print("=" * 80)
    
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    fig.suptitle('Relations entre Variables - Dataset Multi-News', fontsize=16, fontweight='bold')
    
    # 1. Scatter plot: Mots documents vs mots résumés
    axes[0].scatter(df['doc_num_words'], df['sum_num_words'], alpha=0.5, color='steelblue', s=30)
    axes[0].set_xlabel('Nombre de mots dans le document', fontsize=10)
    axes[0].set_ylabel('Nombre de mots dans le résumé', fontsize=10)
    axes[0].set_title('Relation: Longueur Document vs Résumé', fontweight='bold')
    axes[0].grid(True, alpha=0.3)
    
    # Ligne de régression
    z = np.polyfit(df['doc_num_words'], df['sum_num_words'], 1)
    p = np.poly1d(z)
    axes[0].plot(df['doc_num_words'], p(df['doc_num_words']), "r--", alpha=0.8, linewidth=2)
    
    # Corrélation
    corr = df['doc_num_words'].corr(df['sum_num_words'])
    axes[0].text(0.05, 0.95, f'Corrélation: {corr:.3f}', 
                 transform=axes[0].transAxes, fontsize=10,
                 verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    # 2. Ratio de compression vs longueur document
    axes[1].scatter(df['doc_num_words'], df['compression_ratio'], alpha=0.5, color='coral', s=30)
    axes[1].set_xlabel('Nombre de mots dans le document', fontsize=10)
    axes[1].set_ylabel('Ratio de compression', fontsize=10)
    axes[1].set_title('Relation: Longueur Document vs Ratio Compression', fontweight='bold')
    axes[1].grid(True, alpha=0.3)
    
    # Ligne de régression
    z2 = np.polyfit(df['doc_num_words'], df['compression_ratio'], 1)
    p2 = np.poly1d(z2)
    axes[1].plot(df['doc_num_words'], p2(df['doc_num_words']), "r--", alpha=0.8, linewidth=2)
    
    # Corrélation
    corr2 = df['doc_num_words'].corr(df['compression_ratio'])
    axes[1].text(0.05, 0.95, f'Corrélation: {corr2:.3f}',
                 transform=axes[1].transAxes, fontsize=10,
                 verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    plt.tight_layout()
    plt.savefig('correlations.png', dpi=300, bbox_inches='tight')
    print("\n✅ Graphique sauvegardé: correlations.png")
    plt.close()
    
    # Matrice de corrélation
    print("\n📊 MATRICE DE CORRÉLATION:")
    corr_matrix = df[['doc_num_words', 'doc_num_sentences', 
                      'sum_num_words', 'sum_num_sentences', 
                      'compression_ratio']].corr()
    print(corr_matrix.round(3))


# ============================================================================
# 7. STATISTIQUES PAR QUANTILES
# ============================================================================

def plot_quantile_analysis(df):
    """Analyse par quantiles"""
    print("\n" + "=" * 80)
    print("📊 ANALYSE PAR QUANTILES")
    print("=" * 80)
    
    # Créer des catégories basées sur la longueur du document
    df['doc_length_category'] = pd.cut(df['doc_num_words'], 
                                        bins=[0, 1000, 2000, 3000, 100000],
                                        labels=['Court (<1000)', 'Moyen (1000-2000)', 
                                               'Long (2000-3000)', 'Très long (>3000)'])
    
    # Statistiques par catégorie
    print("\n📈 STATISTIQUES PAR LONGUEUR DE DOCUMENT:")
    for category in df['doc_length_category'].cat.categories:
        subset = df[df['doc_length_category'] == category]
        if len(subset) > 0:
            print(f"\n   {category}:")
            print(f"      - Nombre d'exemples: {len(subset)}")
            print(f"      - Mots résumé (moy): {subset['sum_num_words'].mean():.2f}")
            print(f"      - Ratio compression: {subset['compression_ratio'].mean():.2f}x")
    
    # Graphique
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    fig.suptitle('Analyse par Catégories de Longueur', fontsize=16, fontweight='bold')
    
    # Boxplot par catégorie
    df.boxplot(column='sum_num_words', by='doc_length_category', ax=axes[0], patch_artist=True)
    axes[0].set_xlabel('Catégorie de longueur', fontsize=10)
    axes[0].set_ylabel('Nombre de mots dans le résumé', fontsize=10)
    axes[0].set_title('Longueur des Résumés par Catégorie de Document', fontweight='bold')
    axes[0].get_figure().suptitle('')
    
    # Ratio de compression par catégorie
    df.boxplot(column='compression_ratio', by='doc_length_category', ax=axes[1], patch_artist=True)
    axes[1].set_xlabel('Catégorie de longueur', fontsize=10)
    axes[1].set_ylabel('Ratio de compression', fontsize=10)
    axes[1].set_title('Ratio de Compression par Catégorie', fontweight='bold')
    axes[1].get_figure().suptitle('')
    
    plt.tight_layout()
    plt.savefig('quantile_analysis.png', dpi=300, bbox_inches='tight')
    print("\n✅ Graphique sauvegardé: quantile_analysis.png")
    plt.close()


# ============================================================================
# 8. RAPPORT COMPLET EN HTML
# ============================================================================

def generate_html_report(df, doc_word_freq, sum_word_freq, doc_word_freq_filtered, sum_word_freq_filtered):
    """Génère un rapport HTML complet"""
    print("\n" + "=" * 80)
    print("📄 GÉNÉRATION DU RAPPORT HTML")
    print("=" * 80)
    
    html_content = f"""
    <!DOCTYPE html>
    <html lang="fr">
    <head>
        <meta charset="UTF-8">
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
        <title>Rapport d'Analyse - Dataset Multi-News</title>
        <style>
            body {{
                font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
                max-width: 1200px;
                margin: 0 auto;
                padding: 20px;
                background-color: #f5f5f5;
            }}
            h1 {{
                color: #2c3e50;
                text-align: center;
                border-bottom: 3px solid #3498db;
                padding-bottom: 10px;
            }}
            h2 {{
                color: #34495e;
                margin-top: 30px;
                border-left: 5px solid #3498db;
                padding-left: 10px;
            }}
            .stat-card {{
                background: white;
                border-radius: 8px;
                padding: 20px;
                margin: 15px 0;
                box-shadow: 0 2px 4px rgba(0,0,0,0.1);
            }}
            .stat-grid {{
                display: grid;
                grid-template-columns: repeat(auto-fit, minmax(250px, 1fr));
                gap: 15px;
                margin: 20px 0;
            }}
            .stat-item {{
                background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                color: white;
                padding: 15px;
                border-radius: 8px;
                text-align: center;
            }}
            .stat-value {{
                font-size: 2em;
                font-weight: bold;
                margin: 10px 0;
            }}
            .stat-label {{
                font-size: 0.9em;
                opacity: 0.9;
            }}
            table {{
                width: 100%;
                border-collapse: collapse;
                margin: 20px 0;
                background: white;
            }}
            th, td {{
                padding: 12px;
                text-align: left;
                border-bottom: 1px solid #ddd;
            }}
            th {{
                background-color: #3498db;
                color: white;
            }}
            tr:hover {{
                background-color: #f5f5f5;
            }}
            img {{
                max-width: 100%;
                height: auto;
                margin: 20px 0;
                border-radius: 8px;
                box-shadow: 0 4px 6px rgba(0,0,0,0.1);
            }}
            .image-container {{
                background: white;
                padding: 20px;
                border-radius: 8px;
                margin: 20px 0;
            }}
        </style>
    </head>
    <body>
        <h1>📊 Rapport d'Analyse Complet - Dataset Multi-News</h1>
        
        <div class="stat-card">
            <h2>📈 Vue d'Ensemble</h2>
            <div class="stat-grid">
                <div class="stat-item">
                    <div class="stat-label">Nombre d'Exemples</div>
                    <div class="stat-value">{len(df):,}</div>
                </div>
                <div class="stat-item">
                    <div class="stat-label">Mots Moy. Documents</div>
                    <div class="stat-value">{df['doc_num_words'].mean():.0f}</div>
                </div>
                <div class="stat-item">
                    <div class="stat-label">Mots Moy. Résumés</div>
                    <div class="stat-value">{df['sum_num_words'].mean():.0f}</div>
                </div>
                <div class="stat-item">
                    <div class="stat-label">Ratio Compression</div>
                    <div class="stat-value">{df['compression_ratio'].mean():.2f}x</div>
                </div>
            </div>
        </div>
        
        <div class="stat-card">
            <h2>📊 Statistiques Détaillées - Documents</h2>
            <table>
                <tr>
                    <th>Métrique</th>
                    <th>Nombre de Mots</th>
                    <th>Nombre de Phrases</th>
                </tr>
                <tr>
                    <td>Moyenne</td>
                    <td>{df['doc_num_words'].mean():.2f}</td>
                    <td>{df['doc_num_sentences'].mean():.2f}</td>
                </tr>
                <tr>
                    <td>Médiane</td>
                    <td>{df['doc_num_words'].median():.2f}</td>
                    <td>{df['doc_num_sentences'].median():.2f}</td>
                </tr>
                <tr>
                    <td>Minimum</td>
                    <td>{df['doc_num_words'].min():.0f}</td>
                    <td>{df['doc_num_sentences'].min():.0f}</td>
                </tr>
                <tr>
                    <td>Maximum</td>
                    <td>{df['doc_num_words'].max():.0f}</td>
                    <td>{df['doc_num_sentences'].max():.0f}</td>
                </tr>
                <tr>
                    <td>Écart-type</td>
                    <td>{df['doc_num_words'].std():.2f}</td>
                    <td>{df['doc_num_sentences'].std():.2f}</td>
                </tr>
            </table>
        </div>
        
        <div class="stat-card">
            <h2>📝 Statistiques Détaillées - Résumés</h2>
            <table>
                <tr>
                    <th>Métrique</th>
                    <th>Nombre de Mots</th>
                    <th>Nombre de Phrases</th>
                </tr>
                <tr>
                    <td>Moyenne</td>
                    <td>{df['sum_num_words'].mean():.2f}</td>
                    <td>{df['sum_num_sentences'].mean():.2f}</td>
                </tr>
                <tr>
                    <td>Médiane</td>
                    <td>{df['sum_num_words'].median():.2f}</td>
                    <td>{df['sum_num_sentences'].median():.2f}</td>
                </tr>
                <tr>
                    <td>Minimum</td>
                    <td>{df['sum_num_words'].min():.0f}</td>
                    <td>{df['sum_num_sentences'].min():.0f}</td>
                </tr>
                <tr>
                    <td>Maximum</td>
                    <td>{df['sum_num_words'].max():.0f}</td>
                    <td>{df['sum_num_sentences'].max():.0f}</td>
                </tr>
                <tr>
                    <td>Écart-type</td>
                    <td>{df['sum_num_words'].std():.2f}</td>
                    <td>{df['sum_num_sentences'].std():.2f}</td>
                </tr>
            </table>
        </div>
        
        <div class="stat-card">
            <h2>🔤 Top 20 Mots les Plus Fréquents (TOUS)</h2>
            <p style="color: #e74c3c;"><strong>Rouge = Stopwords</strong> | <strong style="color: #3498db;">Bleu = Mots significatifs</strong></p>
            <table>
                <tr>
                    <th>Rang</th>
                    <th>Mot (Documents)</th>
                    <th>Fréquence</th>
                    <th>Mot (Résumés)</th>
                    <th>Fréquence</th>
                </tr>
    """
    
    from nltk.corpus import stopwords
    stop_words = set(stopwords.words('english'))
    
    doc_top20 = doc_word_freq.most_common(20)
    sum_top20 = sum_word_freq.most_common(20)
    
    for i in range(20):
        doc_color = '#e74c3c' if doc_top20[i][0].lower() in stop_words else '#3498db'
        sum_color = '#e74c3c' if sum_top20[i][0].lower() in stop_words else '#3498db'
        
        html_content += f"""
                <tr>
                    <td>{i+1}</td>
                    <td style="color: {doc_color}; font-weight: bold;">{doc_top20[i][0]}</td>
                    <td>{doc_top20[i][1]:,}</td>
                    <td style="color: {sum_color}; font-weight: bold;">{sum_top20[i][0]}</td>
                    <td>{sum_top20[i][1]:,}</td>
                </tr>
        """
    
    html_content += """
            </table>
        </div>
        
        <div class="stat-card">
            <h2>🟢 Top 20 Mots Significatifs (SANS STOPWORDS)</h2>
            <table>
                <tr>
                    <th>Rang</th>
                    <th>Mot (Documents)</th>
                    <th>Fréquence</th>
                    <th>Mot (Résumés)</th>
                    <th>Fréquence</th>
                </tr>
    """
    
    doc_top20_filtered = doc_word_freq_filtered.most_common(20)
    sum_top20_filtered = sum_word_freq_filtered.most_common(20)
    
    for i in range(20):
        html_content += f"""
                <tr>
                    <td>{i+1}</td>
                    <td style="color: #27ae60; font-weight: bold;">{doc_top20_filtered[i][0]}</td>
                    <td>{doc_top20_filtered[i][1]:,}</td>
                    <td style="color: #27ae60; font-weight: bold;">{sum_top20_filtered[i][0]}</td>
                    <td>{sum_top20_filtered[i][1]:,}</td>
                </tr>
        """
    
    html_content += """
            </table>
        </div>
        
        <div class="image-container">
            <h2>📊 Visualisations</h2>
            <h3>Distribution des Longueurs</h3>
            <img src="distribution_lengths.png" alt="Distribution des longueurs">
            
            <h3>Comparaison: Mots les Plus Fréquents (Avec/Sans Stopwords)</h3>
            <img src="word_frequency_comparison.png" alt="Fréquence des mots">
            
            <h3>Nuages de Mots (Comparaison Avec/Sans Stopwords)</h3>
            <img src="wordclouds_comparison.png" alt="Nuages de mots">
            
            <h3>Corrélations</h3>
            <img src="correlations.png" alt="Corrélations">
            
            <h3>Analyse par Quantiles</h3>
            <img src="quantile_analysis.png" alt="Analyse par quantiles">
        </div>
        
        <div class="stat-card">
            <h2>💡 Conclusions et Recommandations</h2>
            <ul>
                <li><strong>Dataset bien équilibré</strong>: Les documents et résumés suivent des distributions cohérentes</li>
                <li><strong>Ratio de compression stable</strong>: ~{df['compression_ratio'].mean():.2f}x en moyenne</li>
                <li><strong>Longueur cible pour le modèle</strong>: 
                    <ul>
                        <li>Documents: max_length ~2500 tokens</li>
                        <li>Résumés: max_length ~300 tokens</li>
                    </ul>
                </li>
                <li><strong>Vocabulaire riche</strong>: {len(doc_word_freq):,} mots uniques dans les documents</li>
                <li><strong>Prêt pour l'entraînement</strong>: Les données sont nettoyées et bien structurées</li>
            </ul>
        </div>
        
        <footer style="text-align: center; margin-top: 50px; padding: 20px; color: #7f8c8d;">
            <p>Rapport généré le {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}</p>
            <p>Dataset: Multi-News | Nombre d'exemples analysés: {len(df):,}</p>
        </footer>
    </body>
    </html>
    """
    
    with open('dataset_analysis_report.html', 'w', encoding='utf-8') as f:
        f.write(html_content)
    
    print("\n✅ Rapport HTML généré: dataset_analysis_report.html")


# ============================================================================
# 9. FONCTION PRINCIPALE
# ============================================================================

def main():
    """Fonction principale d'exécution"""
    print("\n" + "=" * 80)
    print("🎨 VISUALISATION ET ANALYSE DU DATASET MULTI-NEWS")
    print("=" * 80)
    
    # 1. Charger les données
    df = load_preprocessed_data()
    if df is None:
        return
    
    # 2. Statistiques descriptives
    df = display_statistics(df)
    
    # 3. Distribution des longueurs
    plot_length_distributions(df)
    
    # 4. Analyse des mots fréquents
    doc_word_freq, sum_word_freq, doc_word_freq_filtered, sum_word_freq_filtered = analyze_word_frequency(df, top_n=30)
    
    # 5. Nuages de mots
    create_wordclouds(df)
    
    # 6. Corrélations
    plot_correlations(df)
    
    # 7. Analyse par quantiles
    plot_quantile_analysis(df)
    
    # 8. Rapport HTML
    generate_html_report(df, doc_word_freq, sum_word_freq, doc_word_freq_filtered, sum_word_freq_filtered)
    
    # Résumé final
    print("\n" + "=" * 80)
    print("✅ ANALYSE COMPLÈTE TERMINÉE!")
    print("=" * 80)
    print("\n📁 Fichiers générés:")
    print("   • distribution_lengths.png           - Distributions des longueurs")
    print("   • word_frequency_comparison.png      - Comparaison mots avec/sans stopwords")
    print("   • wordclouds_comparison.png          - Nuages de mots avec/sans stopwords")
    print("   • correlations.png                   - Corrélations entre variables")
    print("   • quantile_analysis.png              - Analyse par quantiles")
    print("   • dataset_analysis_report.html       - Rapport complet interactif")
    print("\n💡 Ouvrez 'dataset_analysis_report.html' dans votre navigateur pour voir le rapport complet!")
    print("\n" + "=" * 80)


if __name__ == "__main__":
    main()
