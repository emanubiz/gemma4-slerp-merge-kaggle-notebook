# Gemma 4 E4B SLERP Merge — Kaggle Notebook

Kaggle notebook to merge two Gemma 4 E4B fine-tunes using SLERP interpolation.

## What this does

Merges two Gemma 4 E4B models using [mergekit](https://github.com/arcee-ai/mergekit):
- [Jackrong/Gemopus-4-E4B-it](https://huggingface.co/Jackrong/Gemopus-4-E4B-it) (weight 0.6) —Instruction tuned preference alignment fine-tune
- [Jiunsong/supergemma4-e4b-abliterated](https://huggingface.co/Jiunsong/supergemma4-e4b-abliterated) (weight 0.4) — abliterated variant

Output: [emanubiz/super-gemopus-4-e4b-abl-chimera](https://huggingface.co/emanubiz/super-gemopus-4-e4b-abl-chimera)

## Requirements

- Kaggle notebook with T4 x2 GPU
- ~57GB disk (models download to `/tmp`, output goes to `/`)
- HuggingFace token with write permissions

## Usage

1. Open a new Kaggle notebook with GPU T4 x2
2. Paste `merge.py` content into a cell
3. Set your `HF_TOKEN`
4. Run

## Notes

- SLERP t=0.4 means closer to Gemopus (0.6) than SuperGemma (0.4)
- Output is BF16 ~31GB
- MLX 4bit conversion done separately on Apple Silicon with mlx_vlm
