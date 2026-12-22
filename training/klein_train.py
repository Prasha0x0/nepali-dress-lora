"""Train a LoRA on FLUX.2 klein 4B Base on one 16 GB GPU without bf16 (Tesla T4).

The transformer stays in fp16. The LoRA weights are fp32, with autocast and a gradient scaler.
The script resumes from the newest complete checkpoint in --out. The data order depends only on the
seed and the step, so a resumed run sees the same images as an unbroken run.
"""
import argparse
import json
import math
import os
import random
import shutil
import time
from pathlib import Path

import torch
from diffusers import Flux2KleinPipeline as P
from diffusers import Flux2Transformer2DModel
from diffusers.pipelines.flux2.pipeline_flux2_klein import compute_empirical_mu
from peft import LoraConfig
from peft.utils import get_peft_model_state_dict, set_peft_model_state_dict

from klein_common import BASE, face_weight, pick_bucket, read_jsonl
from klein_prep import text_file


def args_():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--stop-at", type=int, default=0, help="stop early at this step (tests only)")
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--accum", type=int, default=1)
    ap.add_argument("--dropout", type=float, default=0.1, help="share of steps with an empty caption")
    ap.add_argument("--levels", default="lo", help="for example lo or lo:0.6,hi:0.4")
    ap.add_argument("--shares", default="", help='JSON: share of steps per group, {"gunyu_cholo": 0.35, ...}')
    ap.add_argument("--save-every", type=int, default=125)
    ap.add_argument("--keep-every", type=int, default=500)
    ap.add_argument("--no-ckpt-blocks", type=int, default=0, help="single blocks without gradient checkpointing")
    ap.add_argument("--seed", type=int, default=42)
    return ap.parse_args()


def checkpoints(out):
    return sorted(p for p in Path(out).glob("step_*") if (p / "DONE").exists())


def pack_opt(sd):
    """Optimizer state in fp16. The square root of the second moment does not underflow in fp16."""
    return {"param_groups": sd["param_groups"],
            "state": {i: {"step": s["step"], "m": s["exp_avg"].mul(2 ** 12).half(), "v": s["exp_avg_sq"].sqrt().mul(2 ** 12).half()}
                      for i, s in sd["state"].items()}}


def unpack_opt(sd):
    return {"param_groups": sd["param_groups"],
            "state": {i: {"step": s["step"], "exp_avg": s["m"].float().div(2 ** 12), "exp_avg_sq": s["v"].float().div(2 ** 12) ** 2}
                      for i, s in sd["state"].items()}}


def save(out, step, model, opt, scaler, a):
    """Write to a temporary folder, then rename it. A kill can not leave a half checkpoint."""
    tmp, final = Path(out) / "tmp_ckpt", Path(out) / f"step_{step:06d}"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    P.save_lora_weights(tmp, transformer_lora_layers={k: v.half() for k, v in
                                                       get_peft_model_state_dict(model).items()})
    torch.save({"opt": pack_opt(opt.state_dict()), "scaler": scaler.state_dict(), "step": step}, tmp / "state.pt")
    (tmp / "config.json").write_text(json.dumps(vars(a), indent=1))
    (tmp / "DONE").write_text("ok")
    shutil.rmtree(final, ignore_errors=True)
    os.replace(tmp, final)
    for p in checkpoints(out)[:-1]:              # keep the LoRA of each milestone, drop old optimizer states
        s = int(p.name[5:])
        if s % a.keep_every:
            shutil.rmtree(p)
        elif (p / "state.pt").exists():
            (p / "state.pt").unlink()
    print(f"saved {final.name}", flush=True)


def main():
    a = args_()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cache = Path(a.cache)
    rows = read_jsonl(a.manifest)
    if any("faces" not in r or "size" not in r for r in rows):
        raise SystemExit("The manifest has no face boxes. Run faces.py first.")
    groups = {}
    for r in rows:
        groups.setdefault(r.get("group", r["dress"]), []).append(r)
    shares = json.loads(a.shares) if a.shares else {g: len(v) for g, v in groups.items()}
    missing = set(groups) ^ set(shares)
    if missing:
        raise SystemExit(f"Groups and shares do not match: {missing}")
    names, w = list(shares), list(shares.values())
    levels = [(x.split(":")[0], float(x.split(":")[1]) if ":" in x else 1.0) for x in a.levels.split(",")]
    print({g: (len(groups[g]), round(shares[g] / sum(w), 3)) for g in names}, flush=True)

    tr = Flux2Transformer2DModel.from_pretrained(BASE, subfolder="transformer", torch_dtype=torch.float16).to("cuda")
    tr.requires_grad_(False)
    n_single = len(tr.single_transformer_blocks)
    targets = ["to_k", "to_q", "to_v", "to_out.0", "add_k_proj", "add_q_proj", "add_v_proj", "to_add_out",
               "to_qkv_mlp_proj"] + [f"single_transformer_blocks.{i}.attn.to_out" for i in range(n_single)]
    tr.add_adapter(LoraConfig(r=a.rank, lora_alpha=a.rank, init_lora_weights="gaussian", target_modules=targets))
    tr.enable_gradient_checkpointing()
    if not 0 <= a.no_ckpt_blocks <= n_single:
        raise SystemExit(f"--no-ckpt-blocks must be 0 to {n_single}")
    if a.no_ckpt_blocks:
        # The model calls its checkpoint function per block. These blocks keep their activations instead.
        free_blocks = set(map(id, tr.single_transformer_blocks[n_single - a.no_ckpt_blocks:]))
        inner = tr._gradient_checkpointing_func
        tr._gradient_checkpointing_func = lambda f, *x, **k: f(*x, **k) if id(f) in free_blocks else inner(f, *x, **k)
    params = [p for p in tr.parameters() if p.requires_grad]
    for p in params:
        p.data = p.data.float()
    print(f"trainable: {sum(p.numel() for p in params) / 1e6:.1f} M", flush=True)
    opt = torch.optim.AdamW(params, lr=a.lr, betas=(0.9, 0.99), weight_decay=1e-4, eps=1e-8)
    scaler = torch.amp.GradScaler("cuda", init_scale=2.0 ** 12, growth_interval=500)

    step = 0
    if checkpoints(out):
        last = next(p for p in reversed(checkpoints(out)) if (p / "state.pt").exists())
        sd = P.lora_state_dict(last)
        sd = {k.removeprefix("transformer."): v for k, v in (sd[0] if isinstance(sd, tuple) else sd).items()}
        if set(sd) != set(get_peft_model_state_dict(tr)):
            raise SystemExit("The checkpoint and the model have different LoRA tensors.")
        set_peft_model_state_dict(tr, sd)
        for p in params:
            p.data = p.data.float()
        st = torch.load(last / "state.pt", map_location="cuda", weights_only=True)
        opt.load_state_dict(unpack_opt(st["opt"]))
        scaler.load_state_dict(st["scaler"])
        step = st["step"]
        print(f"resumed from {last.name}", flush=True)

    empty = torch.load(text_file(cache, ""), weights_only=True)
    tr.train()
    end = min(a.steps, a.stop_at) if a.stop_at else a.steps
    t0, seen, t_start, skipped = time.time(), [], step, 0
    with open(out / "loss.csv", "a") as log:
        while step < end:
            lr = a.lr * min(1, (step + 1) / a.warmup) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * step / a.steps)))
            for g in opt.param_groups:
                g["lr"] = lr
            tot = 0.0
            for m in range(a.accum):
                rnd = random.Random(f"{a.seed}-{step}-{m}")
                gen = torch.Generator("cuda").manual_seed(rnd.randrange(2 ** 31))
                group = rnd.choices(names, w)[0]
                r = rnd.choice(groups[group])
                level = rnd.choices([l for l, _ in levels], [s for _, s in levels])[0]
                emb = empty if rnd.random() < a.dropout else torch.load(
                    text_file(cache, rnd.choice(r["captions"])), weights_only=True)
                emb = emb[None].cuda()
                z = torch.load(cache / f"latent_{level}" / f"{r['id']}.pt", weights_only=True)[None].cuda().float()
                # Half logit-normal, half uniform. Half of the steps use the inference shift for this size (much
                # noise: the shape of the dress), half use a shift of 2 (less noise: weave, borders, jewellery).
                s = torch.sigmoid(torch.randn(1, generator=gen, device="cuda")) if rnd.random() < 0.5 else \
                    torch.rand(1, generator=gen, device="cuda")
                shift = math.exp(compute_empirical_mu(z.shape[-1] * z.shape[-2], 50)) if rnd.random() < 0.5 else 2.0
                s = (shift * s / (1 + (shift - 1) * s)).clamp(0.001, 0.999)
                noise = torch.randn(z.shape, generator=gen, device="cuda")
                x = (1 - s) * z + s * noise
                ids = P._prepare_latent_ids(x).cuda()
                with torch.autocast("cuda", torch.float16):
                    v = tr(hidden_states=P._pack_latents(x).half(), timestep=s, guidance=None,
                           encoder_hidden_states=emb, txt_ids=P._prepare_text_ids(emb).cuda(), img_ids=ids,
                           return_dict=False)[0]
                size = (z.shape[-1] * 16, z.shape[-2] * 16)
                if size != pick_bucket(*r["size"], level):
                    raise SystemExit(f"{r['id']}: the cached latent does not have the size of this photo")
                w_face = face_weight(r["faces"], r["size"], size, 16, r.get("crop_y", 0.4)).cuda().flatten()[None, :, None]
                err = (v.float() - P._pack_latents(noise - z).float()) ** 2
                loss = (err * w_face).sum() / (w_face.sum() * err.shape[-1]).clamp(min=1)      # no weight on faces
                scaler.scale(loss / a.accum).backward()
                tot += loss.item() / a.accum
            scaler.unscale_(opt)
            gn = torch.nn.utils.clip_grad_norm_(params, 1.0).item()
            before = scaler.get_scale()
            scaler.step(opt)
            scaler.update()
            opt.zero_grad(set_to_none=True)
            if scaler.get_scale() < before:          # fp16 overflow: no update was made, so do this step again
                skipped += 1
                print(f"overflow at step {step + 1}, scale {scaler.get_scale():.0f}", flush=True)
                if skipped > 50 or not math.isfinite(tot):
                    raise SystemExit("Too many overflows, or the loss is not finite.")
                continue
            step += 1
            seen.append(tot)
            log.write(f"{step},{tot:.5f},{gn:.4f},{lr:.2e},{group},{level},{s.item():.3f}\n")
            if step % 10 == 0:
                log.flush()
                print(f"step {step} loss {sum(seen[-50:]) / len(seen[-50:]):.4f} gn {gn:.3f} scale {scaler.get_scale():.0f} "
                      f"{(time.time() - t0) / (step - t_start):.2f} s/step peak "
                      f"{torch.cuda.max_memory_allocated() / 2 ** 30:.2f} GiB", flush=True)
            if step % a.save_every == 0 or step % a.keep_every == 0 or step == end:
                save(out, step, tr, opt, scaler, a)
    print("TRAIN_DONE" if step >= a.steps else "STOPPED_EARLY", step, flush=True)


if __name__ == "__main__":
    main()
