!pip install --upgrade transformers mergekit -q

import os
import shutil
import torch
from mergekit.architecture import ConfiguredModuleArchitecture, ConfiguredModelArchitecture
ConfiguredModuleArchitecture.model_rebuild()
ConfiguredModelArchitecture.model_rebuild()

os.environ["HF_HOME"] = "/tmp/hf_cache"
os.environ["HF_TOKEN"] = "YOUR_HF_TOKEN"  # replace with your token

if os.path.exists("/merged_model"):
    shutil.rmtree("/merged_model")

from mergekit.config import MergeConfiguration
from mergekit.merge import run_merge, MergeOptions

config = {
    "models": [
        {"model": "Jackrong/Gemopus-4-E4B-it", "parameters": {"weight": 0.6}},
        {"model": "Jiunsong/supergemma4-e4b-abliterated", "parameters": {"weight": 0.4}}
    ],
    "merge_method": "slerp",
    "base_model": "Jackrong/Gemopus-4-E4B-it",
    "parameters": {"t": 0.4},
    "dtype": "bfloat16"
}

merge_config = MergeConfiguration.model_validate(config)
run_merge(
    merge_config,
    "/merged_model",
    MergeOptions(cuda=True, trust_remote_code=True, out_shard_size=2_000_000_000)
)

from huggingface_hub import HfApi, login
login(token=os.environ["HF_TOKEN"])
api = HfApi(token=os.environ["HF_TOKEN"])

REPO_ID = "YOUR_HF_USERNAME/super-gemopus-4-e4b-abl-chimera"
api.create_repo(repo_id=REPO_ID, repo_type="model", exist_ok=True)

readme = """---
license: gemma
base_model:
- Jackrong/Gemopus-4-E4B-it
- Jiunsong/supergemma4-e4b-abliterated
tags:
- merge
- slerp
- gemma4
---

# super-gemopus-4-e4b-abl-chimera

Simple SLERP merge (t=0.4) of:
- [Jackrong/Gemopus-4-E4B-it](https://huggingface.co/Jackrong/Gemopus-4-E4B-it) (weight 0.6)
- [Jiunsong/supergemma4-e4b-abliterated](https://huggingface.co/Jiunsong/supergemma4-e4b-abliterated) (weight 0.4)

Base: Gemma 4 E4B. Nothing special, just an experiment.

## Merge details
- Method: SLERP (t=0.4)
- Merge tool: [mergekit](https://github.com/arcee-ai/mergekit)
- Notebook: [emanubiz/gemma4-slerp-merge-kaggle-notebook](https://github.com/emanubiz/gemma4-slerp-merge-kaggle-notebook)

## MLX 4bit version
[emanubiz/super-gemopus-4-e4b-abl-chimera-mlx-4bit](https://huggingface.co/emanubiz/super-gemopus-4-e4b-abl-chimera-mlx-4bit)
"""

with open("/merged_model/README.md", "w") as f:
    f.write(readme)

api.upload_folder(
    folder_path="/merged_model",
    repo_id=REPO_ID,
    repo_type="model"
)
print(f"✅ Done: https://huggingface.co/{REPO_ID}")
