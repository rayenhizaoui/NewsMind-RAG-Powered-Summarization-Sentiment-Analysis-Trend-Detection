from datasets import load_dataset
import os
from pathlib import Path

dataset = load_dataset("alexfabbri/multi_news", trust_remote_code=True)

# Trouver l'emplacement du cache HuggingFace
print("=" * 70)
print("EMPLACEMENT DU DATASET SUR VOTRE PC")
print("=" * 70)

# Méthode 1: Via la variable d'environnement
hf_home = os.environ.get('HF_HOME')
if hf_home:
    print(f"\nHF_HOME: {hf_home}")

# Méthode 2: Emplacement par défaut du cache
default_cache = Path.home() / ".cache" / "huggingface" / "datasets"
print(f"\nEmplacement par défaut du cache HuggingFace:")
print(f"  {default_cache}")
print(f"  Existe: {default_cache.exists()}")

# Méthode 3: Trouver le dossier spécifique du dataset
dataset_cache = default_cache / "alexfabbri___multi_news"
if not dataset_cache.exists():
    dataset_cache = default_cache / "multi_news"
    
print(f"\nEmplacement du dataset 'multi_news':")
print(f"  {dataset_cache}")
print(f"  Existe: {dataset_cache.exists()}")

if dataset_cache.exists():
    print(f"\n📁 Contenu du dossier:")
    for item in dataset_cache.rglob("*"):
        if item.is_file():
            size_mb = item.stat().st_size / (1024 * 1024)
            print(f"  - {item.relative_to(dataset_cache)} ({size_mb:.2f} MB)")

# Méthode 4: Vérifier aussi dans le dossier downloads
downloads_cache = default_cache / ".." / "hub" / "datasets--alexfabbri--multi_news"
downloads_cache = downloads_cache.resolve()
print(f"\nEmplacement alternatif (hub):")
print(f"  {downloads_cache}")
print(f"  Existe: {downloads_cache.exists()}")

if downloads_cache.exists():
    total_size = 0
    file_count = 0
    print(f"\n📁 Fichiers téléchargés:")
    for item in downloads_cache.rglob("*"):
        if item.is_file():
            size_mb = item.stat().st_size / (1024 * 1024)
            total_size += size_mb
            file_count += 1
            if size_mb > 1:  # Afficher seulement les fichiers > 1MB
                print(f"  - {item.name} ({size_mb:.2f} MB)")
    print(f"\n  Total: {file_count} fichiers, {total_size:.2f} MB")

print("\n" + "=" * 70)
print("INFORMATIONS SUR LE DATASET")
print("=" * 70)
print(f"\nSplits disponibles: {list(dataset.keys())}")
print(f"\nNombre d'exemples par split:")
for split_name, split_data in dataset.items():
    print(f"  - {split_name}: {len(split_data)} exemples")
