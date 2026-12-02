#!/usr/bin/env python3
"""
Local Image Generation & Multi-Reference Editing Worker
Model: black-forest-labs/FLUX.2-klein-4B (Apache 2.0, 4-step distilled)
Tuned for 12 GB VRAM GPUs using sequential/model CPU offload and thermal pauses.
"""

import argparse
import gc
import json
import os
import time
from pathlib import Path

os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")
os.environ.setdefault("HF_HOME", "/home/kenneth/models/hf-cache")
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")

import torch
from PIL import Image, ImageOps
from diffusers import Flux2KleinPipeline

torch.set_num_threads(4)


def fit_reference_image(img_path: str, width: int, height: int) -> Image.Image:
    img = Image.open(img_path).convert("RGB")
    return ImageOps.fit(img, (width, height), method=Image.Resampling.LANCZOS)


def snap_multiple(val: int, mult: int = 16) -> int:
    return max(mult, int(round(val / mult)) * mult)


def main():
    parser = argparse.ArgumentParser(description="FLUX.2-klein-4B batch worker")
    parser.add_argument("--jobs", required=True, help="Path to JSON file containing image jobs")
    parser.add_argument("--model", default="black-forest-labs/FLUX.2-klein-4B")
    parser.add_argument("--cache-dir", default="/home/kenneth/models/hf-cache")
    parser.add_argument("--cooldown-sec", type=float, default=6.0, help="Thermal pause between generations")
    parser.add_argument("--step-sleep-sec", type=float, default=0.25, help="Sleep after each denoising step")
    args = parser.parse_args()

    with open(args.jobs, "r", encoding="utf-8") as f:
        payload = json.load(f)

    jobs = payload if isinstance(payload, list) else payload.get("jobs", [])
    if not jobs:
        print("[FLUX.2-klein] No jobs to run.")
        return

    os.makedirs(args.cache_dir, exist_ok=True)
    print(f"[FLUX.2-klein] Loading {args.model} (bfloat16 + model CPU offload for 12 GB VRAM)...", flush=True)
    t0 = time.time()
    pipe = Flux2KleinPipeline.from_pretrained(
        args.model,
        torch_dtype=torch.bfloat16,
        cache_dir=args.cache_dir,
    )
    pipe.enable_model_cpu_offload()
    if hasattr(pipe, "vae") and pipe.vae is not None:
        if hasattr(pipe.vae, "enable_slicing"):
            pipe.vae.enable_slicing()
        if hasattr(pipe.vae, "enable_tiling"):
            pipe.vae.enable_tiling()
    print(f"[FLUX.2-klein] Model ready in {time.time() - t0:.1f}s. Running {len(jobs)} job(s)...", flush=True)

    for idx, job in enumerate(jobs):
        out_path = Path(job["outPath"])
        if not job.get("force", False) and out_path.exists() and out_path.stat().st_size > 0:
            print(f"  [Skip {idx + 1}/{len(jobs)}] Cached -> {out_path.name}", flush=True)
            continue

        out_path.parent.mkdir(parents=True, exist_ok=True)
        width = snap_multiple(int(job.get("width", 768)), 16)
        height = snap_multiple(int(job.get("height", 1344)), 16)
        steps = int(job.get("steps", 4))
        guidance = float(job.get("guidanceScale", 1.0))
        seed = int(job.get("seed", 1000 + idx))
        prompt = job["prompt"]

        ref_paths = [p for p in (job.get("referenceImages") or []) if p and os.path.exists(p)]
        ref_imgs = [fit_reference_image(p, width, height) for p in ref_paths]

        print(
            f"  [Gen {idx + 1}/{len(jobs)}] {width}x{height} ({steps} steps, refs={len(ref_imgs)}) -> {out_path.name}...",
            flush=True,
        )
        jt0 = time.time()
        gen = torch.Generator(device="cpu").manual_seed(seed)

        def _step_cb(_pipe, _step, _t, cb_kwargs):
            if args.step_sleep_sec > 0:
                torch.cuda.synchronize()
                time.sleep(args.step_sleep_sec)
            return cb_kwargs

        call_kwargs = dict(
            prompt=prompt,
            width=width,
            height=height,
            num_inference_steps=steps,
            guidance_scale=guidance,
            generator=gen,
            callback_on_step_end=_step_cb,
        )
        if ref_imgs:
            call_kwargs["image"] = ref_imgs[0] if len(ref_imgs) == 1 else ref_imgs

        with torch.inference_mode():
            img = pipe(**call_kwargs).images[0]

        tmp_out = out_path.with_suffix(".tmp.png")
        img.save(tmp_out, format="PNG")
        tmp_out.replace(out_path)
        print(f"  ✓ [{idx + 1}/{len(jobs)}] Saved {out_path.name} in {time.time() - jt0:.1f}s", flush=True)

        torch.cuda.empty_cache()
        if idx + 1 < len(jobs) and args.cooldown_sec > 0:
            time.sleep(args.cooldown_sec)

    del pipe
    gc.collect()
    torch.cuda.empty_cache()
    print("[FLUX.2-klein] Batch complete, VRAM released.", flush=True)


if __name__ == "__main__":
    main()
