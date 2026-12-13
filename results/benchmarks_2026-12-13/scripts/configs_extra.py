# Extra benchmark configs (exec'd by bench.py; torch, REPO, neg_for are given).
import os


def cfg_sd15_v2_hyper8():
    """SD 1.5 + v2 LoRA + Hyper-SD 8-step CFG LoRA (speed test)."""
    from diffusers import StableDiffusionPipeline, DDIMScheduler
    from huggingface_hub import hf_hub_download
    pipe = StableDiffusionPipeline.from_pretrained(
        "stable-diffusion-v1-5/stable-diffusion-v1-5", revision="451f4fe16113bff5a5d2269ed5ad43b0592e9a14",
        torch_dtype=torch.float16, safety_checker=None, requires_safety_checker=False)
    pipe.load_lora_weights(str(REPO / "results/finetuned_lora_v2"), adapter_name="v2")
    pipe.load_lora_weights(hf_hub_download("ByteDance/Hyper-SD", "Hyper-SD15-8steps-CFG-lora.safetensors"),
                           adapter_name="hyper")
    pipe.set_adapters(["v2", "hyper"], [1.0, 1.0])
    pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config, timestep_spacing="trailing")
    pipe.to("cuda")
    return pipe, lambda k: dict(negative_prompt=neg_for(k), num_inference_steps=8, guidance_scale=5.0,
                                height=768, width=512)


def cfg_klein4b():
    """FLUX.2 klein 4B (distilled), zero-shot, fp16 like a T4, model CPU offload to fit 15 GiB."""
    from diffusers import Flux2KleinPipeline
    pipe = Flux2KleinPipeline.from_pretrained("black-forest-labs/FLUX.2-klein-4B", torch_dtype=torch.float16)
    pipe.enable_model_cpu_offload()
    return pipe, lambda k: dict(num_inference_steps=4, guidance_scale=1.0, height=1152, width=768)


def cfg_zimage_turbo():
    """Z-Image Turbo, zero-shot. bf16 (fp16 is reported to give NaN); a T4 has no fast bf16."""
    from diffusers import ZImagePipeline
    pipe = ZImagePipeline.from_pretrained("Tongyi-MAI/Z-Image-Turbo", torch_dtype=torch.bfloat16)
    pipe.enable_model_cpu_offload()
    return pipe, lambda k: dict(num_inference_steps=9, guidance_scale=0.0, height=1152, width=768)


def cfg_zimage_turbo_8bit():
    """Z-Image Turbo with an 8-bit transformer (bitsandbytes), to fit a 15 GB T4."""
    from diffusers import ZImagePipeline
    from diffusers.quantizers import PipelineQuantizationConfig
    q = PipelineQuantizationConfig(quant_backend="bitsandbytes_8bit", quant_kwargs={"load_in_8bit": True},
                                   components_to_quantize=["transformer"])
    pipe = ZImagePipeline.from_pretrained("Tongyi-MAI/Z-Image-Turbo", torch_dtype=torch.bfloat16,
                                          quantization_config=q)
    pipe.enable_model_cpu_offload()
    return pipe, lambda k: dict(num_inference_steps=9, guidance_scale=0.0, height=1152, width=768)


EXTRA_CONFIGS = {"zimage_turbo_8bit": cfg_zimage_turbo_8bit,"sd15_v2_hyper8": cfg_sd15_v2_hyper8, "klein4b": cfg_klein4b, "zimage_turbo": cfg_zimage_turbo}
