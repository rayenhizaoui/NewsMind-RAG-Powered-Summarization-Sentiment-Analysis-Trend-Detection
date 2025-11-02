# Export du Modèle Fine-Tuné vers Ollama

## 📦 Modèle fine-tuné
- **Modèle de base**: google/flan-t5-base
- **Adapteurs LoRA**: ./fine_tuned_small_model
- **Date**: 2025-10-17 04:09

## 🔧 Étapes d'export

### Option 1: Conversion directe (RECOMMANDÉ)

1. **Installer llama.cpp**:
```bash
git clone https://github.com/ggerganov/llama.cpp
cd llama.cpp
make
```

2. **Convertir le modèle**:
```bash
python convert-hf-to-gguf.py ./fine_tuned_small_model --outtype f16
```

3. **Quantifier** (optionnel, pour réduire la taille):
```bash
./quantize ./fine_tuned_small_model/ggml-model-f16.gguf ./fine_tuned_small_model/ggml-model-q4_0.gguf q4_0
```

4. **Créer Modelfile pour Ollama**:
```
FROM ./fine_tuned_small_model/ggml-model-q4_0.gguf

TEMPLATE """### Instruction:
{{ .Prompt }}

### Résumé:
"""

PARAMETER temperature 0.7
PARAMETER top_p 0.9
