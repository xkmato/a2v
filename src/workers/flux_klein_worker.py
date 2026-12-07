#!/usr/bin/env python3
"""
Local Image Generation & Multi-Reference Editing Worker
Model: black-forest-labs/FLUX.2-klein-4B (Apache 2.0, 4-step distilled)
Tuned for 12 GB VRAM GPUs using sequential/model CPU offload, per-job text_encoder
offload guard, and thermal pauses.
"""

import argparse
import gc
import json
import os
import subprocess
import time
from pathlib import Path

os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")
os.environ.setdefault("HF_HOME", os.path.expanduser("~/models/hf-cache"))
os.environ.setdefault("CUDA_MODULE_LOADING", "LAZY")
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")
try:
    os.nice(10)
except OSError:
    pass

import torch
from PIL import Image, ImageOps
from diffusers import Flux2KleinPipeline

torch.set_num_threads(4)


def fit_reference_image(img_path: str, width: int, height: int) -> Image.Image:
    img = Image.open(img_path).convert("RGB")
    return ImageOps.fit(img, (width, height), method=Image.Resampling.LANCZOS)


def snap_multiple(val: int, mult: int = 16) -> int:
    return max(mult, int(round(val / mult)) * mult)


def wait_for_gpu_cool(max_temp_c: int = 58, max_wait_sec: float = 90.0) -> None:
    if max_temp_c <= 0:
        return
    t_start = time.time()
    while (time.time() - t_start) < max_wait_sec:
        try:
            out = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader,nounits"],
                text=True,
                timeout=3.0,
            )
            temp = int(out.strip().splitlines()[0])
            if temp <= max_temp_c:
                return
            print(f"  [FLUX-Thermal] GPU {temp}°C > {max_temp_c}°C — cooling 4s...", flush=True)
            time.sleep(4.0)
        except Exception:
            return


def attach_te_offload_guard(pipe) -> None:
    # Ensure text_encoder is offloaded before VAE or Transformer runs; re-apply per job
    # because maybe_free_model_hooks() can reset component hooks between calls.
    for comp_name in ("vae", "transformer"):
        comp = getattr(pipe, comp_name, None)
        hook = getattr(comp, "_hf_hook", None)
        if hook is not None and hasattr(hook, "pre_forward") and not getattr(hook, "_te_offload_guarded", False):
            def _make_offload_te_pre(fn):
                def _pre(module, *a, **kw):
                    te = getattr(pipe, "text_encoder", None)
                    if te is not None:
                        try:
                            if next(te.parameters()).device.type != "cpu":
                                te.to("cpu")
                                torch.cuda.empty_cache()
                        except StopIteration:
                            pass
                    return fn(module, *a, **kw)
                return _pre
            hook.pre_forward = _make_offload_te_pre(hook.pre_forward)
            hook._te_offload_guarded = True


def main():
    parser = argparse.ArgumentParser(description="FLUX.2-klein-4B batch worker")
    parser.add_argument("--jobs", required=True, help="Path to JSON file containing image jobs")
    parser.add_argument("--model", default="black-forest-labs/FLUX.2-klein-4B")
    parser.add_argument("--cache-dir", default=os.path.expanduser("~/models/hf-cache"))
    parser.add_argument("--cooldown-sec", type=float, default=6.0, help="Thermal pause between generations")
    parser.add_argument("--step-sleep-sec", type=float, default=0.25, help="Sleep after each denoising step")
    parser.add_argument("--block-sleep-ms", type=float, default=18.0, help="Per-block PWM sleep in ms")
    parser.add_argument("--block-sleep-every", type=int, default=2, help="Yield every N transformer blocks")
    parser.add_argument("--max-temp-c", type=int, default=58, help="Wait between slides until GPU <= this °C")
    args = parser.parse_args()

    with open(args.jobs, "r", encoding="utf-8") as f:
        payload = json.load(f)

    jobs = payload if isinstance(payload, list) else payload.get("jobs", [])
    if not jobs:
        print("[FLUX.2-klein] No jobs to run.")
        return

    os.makedirs(args.cache_dir, exist_ok=True)
    if torch.cuda.is_available():
        frac = float(os.environ.get("FEED_VIDEO_VRAM_FRACTION", "0.94"))
        if 0.4 <= frac < 1.0:
            torch.cuda.set_per_process_memory_fraction(frac, 0)
    print(f"[FLUX.2-klein] Loading {args.model} (bfloat16 + model CPU offload for 12 GB VRAM)...", flush=True)
    t0 = time.time()
    pipe = Flux2KleinPipeline.from_pretrained(
        args.model,
        torch_dtype=torch.bfloat16,
        cache_dir=args.cache_dir,
    )
    pipe.enable_model_cpu_offload()
    attach_te_offload_guard(pipe)
    if hasattr(pipe, "vae") and pipe.vae is not None:
        if hasattr(pipe.vae, "enable_slicing"):
            pipe.vae.enable_slicing()
        if hasattr(pipe.vae, "enable_tiling"):
            pipe.vae.enable_tiling()

    if args.block_sleep_ms > 0 and hasattr(pipe, "transformer"):
        _sleep_sec = args.block_sleep_ms / 1000.0
        _every = max(1, int(args.block_sleep_every))

        def _make_pwm_hook():
            def _hook(_mod, _inp, _out):
                torch.cuda.synchronize()
                time.sleep(_sleep_sec)
            return _hook

        hooked = 0
        for attr in ("transformer_blocks", "single_transformer_blocks"):
            blks = getattr(pipe.transformer, attr, None)
            if blks is not None:
                for b_idx, blk in enumerate(blks):
                    if (b_idx + 1) % _every == 0:
                        blk.register_forward_hook(_make_pwm_hook())
                        hooked += 1
        if hooked > 0:
            print(f"[FLUX.2-klein] Attached block-level GPU PWM ({args.block_sleep_ms:.0f}ms every {_every} blocks, {hooked} hooks).", flush=True)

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
        seed = int(job["seed"] if job.get("seed") is not None else 1000 + idx)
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

        attach_te_offload_guard(pipe)
        with torch.inference_mode():
            img = pipe(**call_kwargs).images[0]

        tmp_out = out_path.with_suffix(".tmp.png")
        img.save(tmp_out, format="PNG")
        tmp_out.replace(out_path)
        print(f"  ✓ [{idx + 1}/{len(jobs)}] Saved {out_path.name} in {time.time() - jt0:.1f}s", flush=True)

        gc.collect()
        torch.cuda.empty_cache()
        if idx + 1 < len(jobs):
            if args.cooldown_sec > 0:
                time.sleep(args.cooldown_sec)
            wait_for_gpu_cool(args.max_temp_c)

    del pipe
    gc.collect()
    torch.cuda.empty_cache()
    print("[FLUX.2-klein] Batch complete, VRAM released.", flush=True)


if __name__ == "__main__":
    main()
