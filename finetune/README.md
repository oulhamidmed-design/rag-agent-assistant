# Fine-tuning LoRA / QLoRA

Objectif : apprendre au modèle le **style de réponse attendu** (français, concis, source citée, « je ne sais pas » quand l'information manque) et le **vocabulaire métier**. Les faits eux-mêmes viennent du RAG : le fine-tuning ne remplace pas la recherche documentaire, il la complète.

## Étapes

| Étape | Commande | Où |
|---|---|---|
| 1. Paires écrites à la main (35) | `finetune/data/qa_pairs.jsonl` | — |
| 2. Paires synthétiques générées par le LLM, puis relues | `python -m finetune.generate_dataset` | PC (Ollama) |
| 3. Entraînement QLoRA 4 bits | `python finetune/train_lora.py --qlora` | GPU (Colab, VM GCP) |
| 4. Fusion de l'adaptateur | `python finetune/merge_lora.py --base-model …` | GPU ou CPU |
| 5. Conversion GGUF + quantification Q4_K_M | `llama.cpp/convert_hf_to_gguf.py` puis `llama-quantize` | CPU |
| 6. Import dans Ollama | `ollama create nordline-llama -f finetune/Modelfile` | serveur |
| 7. Comparaison base vs fine-tuné | `python -m eval.run_eval --models llama3.2:3b nordline-llama` | PC / LangSmith |

```bash
pip install -r requirements-finetune.txt

# 5. GGUF
git clone https://github.com/ggml-org/llama.cpp
python llama.cpp/convert_hf_to_gguf.py finetune/output/merged --outfile finetune/output/nordline-llama-f16.gguf
llama.cpp/build/bin/llama-quantize finetune/output/nordline-llama-f16.gguf finetune/output/nordline-llama-q4_k_m.gguf Q4_K_M
```

## Hyperparamètres

| Paramètre | Valeur | Pourquoi |
|---|---|---|
| Rang LoRA `r` | 16 | assez de capacité pour un style et un vocabulaire, peu de paramètres entraînés (~0,8 % du modèle 3B) |
| `lora_alpha` | 32 | facteur d'échelle = alpha / r = 2, valeur courante |
| Modules ciblés | q, k, v, o, gate, up, down | attention + MLP : meilleurs résultats que l'attention seule |
| Quantification | NF4, double quantification, calcul en bfloat16 | le modèle 3B tient dans ~3 Go de VRAM (QLoRA) |
| Learning rate | 2e-4, cosine, warmup 5 % | valeurs standard pour LoRA |
| Masquage | perte calculée uniquement sur la réponse | le modèle apprend à répondre, pas à recopier la question |

## Test rapide sur CPU

Le script a été vérifié de bout en bout sur CPU avec un petit modèle (SmolLM2-135M, 5 pas) :

```bash
python finetune/train_lora.py --base-model HuggingFaceTB/SmolLM2-135M-Instruct --max-steps 5 --output /tmp/lora-test
```
