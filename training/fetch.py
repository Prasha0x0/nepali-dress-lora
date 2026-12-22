"""Download the models of one kind of run. python fetch.py klein|klein-light|sd15"""
import sys

from huggingface_hub import snapshot_download as s

PARTS = ["*.json", "*.txt", "*.jinja", "*/*.json", "*/*.txt", "*/*.jinja", "*/*.safetensors"]
if sys.argv[1] == "klein-light":                       # the cache is complete: no text encoder
    s("black-forest-labs/FLUX.2-klein-base-4B", allow_patterns=["transformer/*", "scheduler/*", "vae/*", "model_index.json"],
      revision="a3b4f4849157f664bdbc776fd7453c2783562f4d")
elif sys.argv[1] == "klein":
    s("black-forest-labs/FLUX.2-klein-base-4B", allow_patterns=PARTS, revision="a3b4f4849157f664bdbc776fd7453c2783562f4d")
else:
    s("stable-diffusion-v1-5/stable-diffusion-v1-5", revision="451f4fe16113bff5a5d2269ed5ad43b0592e9a14",
      allow_patterns=PARTS[:-1] + ["unet/diffusion_pytorch_model.safetensors", "vae/diffusion_pytorch_model.safetensors",
                                   "text_encoder/model.safetensors"])
print("models ready")
