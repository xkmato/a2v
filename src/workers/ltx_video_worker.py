#!/usr/bin/env python3
"""
Local Image-to-Video Hero Clip Worker
Model: Lightricks/LTX-Video (ltxv-2b-0.9.8-distilled, 2B DiT, tuned for 12 GB VRAM GPUs)
Uses LTXConditionPipeline with model CPU offload, per-clip text_encoder offload guard,
VAE tiling/slicing, and thermal cooldowns.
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
from diffusers import (
    AutoencoderKLLTXVideo,
    FlowMatchEulerDiscreteScheduler,
    LTXConditionPipeline,
    LTXImageToVideoPipeline,
    LTXVideoTransformer3DModel,
)
from diffusers.pipelines.ltx.pipeline_ltx_condition import LTXVideoCondition
from diffusers.utils import export_to_video

torch.set_num_threads(4)

DISTILLED_098_TIMESTEPS = [1000.0, 993.75, 987.5, 981.25, 975.0, 909.375, 725.0, 421.875]


def snap32(val: int) -> int:
    return max(64, int(round(val / 32)) * 32)


def snap_ltx_frames(frames: int) -> int:
    # LTX-Video requires num_frames = 8 * k + 1
    k = max(3, int(round((frames - 1) / 8)))
    return 8 * k + 1


def wait_for_gpu_cool(max_temp_c: int = 56, max_wait_sec: float = 90.0) -> None:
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
            print(f"  [LTX-Thermal] GPU {temp}°C > {max_temp_c}°C — cooling 4s...", flush=True)
            time.sleep(4.0)
        except Exception:
            return


def attach_te_offload_guard(pipe) -> None:
    # Ensure text_encoder is offloaded before VAE or Transformer runs (diffusers/accelerate only
    # offloads the immediate previous hook in model_cpu_offload_seq, leaving text_encoder on CUDA
    # during prepare_latents/vae.encode and spiking VRAM > 11.2 GB). Re-apply per clip because
    # maybe_free_model_hooks() resets component hooks at the end of each call.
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
    parser = argparse.ArgumentParser(description="LTX-Video 2B Image-to-Video batch worker")
    parser.add_argument("--jobs", required=True, help="Path to JSON file containing I2V jobs")
    parser.add_argument(
        "--ckpt",
        default="https://huggingface.co/Lightricks/LTX-Video/blob/main/ltxv-2b-0.9.8-distilled.safetensors",
    )
    parser.add_argument("--base-repo", default="Lightricks/LTX-Video")
    parser.add_argument("--cooldown-sec", type=float, default=25.0, help="Thermal pause between video clips")
    parser.add_argument("--step-sleep-sec", type=float, default=0.35, help="Sleep after each denoising step")
    parser.add_argument("--block-sleep-ms", type=float, default=28.0, help="Per-block PWM sleep in ms (caps peak GPU wattage)")
    parser.add_argument("--block-sleep-every", type=int, default=2, help="Yield every N transformer blocks")
    parser.add_argument("--max-temp-c", type=int, default=56, help="Wait between clips until GPU <= this °C")
    args = parser.parse_args()

    with open(args.jobs, "r", encoding="utf-8") as f:
        payload = json.load(f)

    jobs = payload if isinstance(payload, list) else payload.get("jobs", [])
    if not jobs:
        print("[LTX-Video] No jobs to run.")
        return

    is_distilled = "distilled" in args.ckpt.lower()
    use_condition_pipe = True

    if torch.cuda.is_available():
        frac = float(os.environ.get("FEED_VIDEO_VRAM_FRACTION", "0.94"))
        if 0.4 <= frac < 1.0:
            torch.cuda.set_per_process_memory_fraction(frac, 0)

    print(f"[LTX-Video] Loading 2B distilled transformer & VAE + T5 ({args.base_repo})...", flush=True)
    t0 = time.time()
    try:
        transformer = LTXVideoTransformer3DModel.from_single_file(
            args.ckpt,
            torch_dtype=torch.bfloat16,
        )
        vae = AutoencoderKLLTXVideo.from_single_file(
            args.ckpt,
            torch_dtype=torch.bfloat16,
        )
        scheduler = FlowMatchEulerDiscreteScheduler(use_dynamic_shifting=False)
        pipe = LTXConditionPipeline.from_pretrained(
            args.base_repo,
            transformer=transformer,
            vae=vae,
            scheduler=scheduler,
            torch_dtype=torch.bfloat16,
        )
    except Exception as e:
        print(f"[LTX-Video] Single-file 0.9.8 load fallback to LTXImageToVideoPipeline ({e})...", flush=True)
        use_condition_pipe = False
        is_distilled = False
        pipe = LTXImageToVideoPipeline.from_pretrained(
            args.base_repo,
            torch_dtype=torch.bfloat16,
        )

    pipe.enable_model_cpu_offload()
    attach_te_offload_guard(pipe)
    if hasattr(pipe, "vae") and pipe.vae is not None:
        if hasattr(pipe.vae, "enable_slicing"):
            pipe.vae.enable_slicing()
        if hasattr(pipe.vae, "enable_tiling"):
            pipe.vae.enable_tiling()

    # Block-level GPU PWM hook: keeps peak laptop GPU draw ~45-65W instead of 175W transient spikes
    if args.block_sleep_ms > 0 and hasattr(pipe, "transformer") and hasattr(pipe.transformer, "transformer_blocks"):
        _sleep_sec = args.block_sleep_ms / 1000.0
        _every = max(1, int(args.block_sleep_every))

        def _make_pwm_hook():
            def _hook(_mod, _inp, _out):
                torch.cuda.synchronize()
                time.sleep(_sleep_sec)
            return _hook

        hooked = 0
        for b_idx, blk in enumerate(pipe.transformer.transformer_blocks):
            if (b_idx + 1) % _every == 0:
                blk.register_forward_hook(_make_pwm_hook())
                hooked += 1
        # Also pace 3D VAE decoder resnets/upsamplers (case-insensitive: LTXVideoResnetBlock3d / LTXVideoUpBlock3d)
        vae_hooked = 0
        if hasattr(pipe, "vae") and pipe.vae is not None and hasattr(pipe.vae, "decoder"):
            for mod in pipe.vae.decoder.modules():
                cname = mod.__class__.__name__.lower()
                if cname.endswith(("resnetblock3d", "upblock3d", "upsampler3d")):
                    mod.register_forward_hook(_make_pwm_hook())
                    vae_hooked += 1
        print(
            f"[LTX-Video] Attached block-level GPU PWM ({args.block_sleep_ms:.0f}ms every {_every} blocks, {hooked} DiT + {vae_hooked} VAE hooks).",
            flush=True,
        )

    print(f"[LTX-Video] Model ready in {time.time() - t0:.1f}s. Animating {len(jobs)} clip(s)...", flush=True)

    neg_default = "worst quality, inconsistent motion, blurry, jittery, distorted, watermark, text, letters, subtitles"

    for idx, job in enumerate(jobs):
        out_path = Path(job["outPath"])
        if not job.get("force", False) and out_path.exists() and out_path.stat().st_size > 0:
            print(f"  [Skip {idx + 1}/{len(jobs)}] Cached -> {out_path.name}", flush=True)
            continue

        out_path.parent.mkdir(parents=True, exist_ok=True)
        width = snap32(int(job.get("width", 512)))
        height = snap32(int(job.get("height", 896)))
        fps = int(job.get("fps", 24))
        dur_sec = float(job.get("durationSec", 4.0))
        capped_dur = min(4.0, max(3.0, dur_sec))
        num_frames = snap_ltx_frames(int(round(capped_dur * fps)) + 1)

        steps = int(job.get("steps", 8 if is_distilled else 24))
        guidance = float(job.get("guidanceScale", 1.0 if is_distilled else 3.0))
        seed = int(job["seed"] if job.get("seed") is not None else 2000 + idx)

        src_img = Image.open(job["imagePath"]).convert("RGB")
        src_img = ImageOps.fit(src_img, (width, height), method=Image.Resampling.LANCZOS)
        prompt = job["prompt"]

        print(
            f"  [I2V {idx + 1}/{len(jobs)}] {width}x{height}, {num_frames} frames @ {fps}fps ({steps} steps) -> {out_path.name}...",
            flush=True,
        )
        jt0 = time.time()
        gen = torch.Generator(device="cpu").manual_seed(seed)

        def _step_cb(_pipe, _step, _t, cb_kwargs):
            if args.step_sleep_sec > 0:
                torch.cuda.synchronize()
                time.sleep(args.step_sleep_sec)
            return cb_kwargs

        attach_te_offload_guard(pipe)
        with torch.inference_mode():
            if use_condition_pipe:
                cond = LTXVideoCondition(image=src_img, frame_index=0)
                call_kwargs = dict(
                    conditions=[cond],
                    prompt=prompt,
                    negative_prompt=job.get("negativePrompt", neg_default),
                    width=width,
                    height=height,
                    num_frames=num_frames,
                    frame_rate=fps,
                    num_inference_steps=steps,
                    guidance_scale=guidance,
                    generator=gen,
                    callback_on_step_end=_step_cb,
                )
                if is_distilled and steps == 8:
                    call_kwargs["image_cond_noise_scale"] = 0.025
                frames = pipe(**call_kwargs).frames[0]
            else:
                frames = pipe(
                    image=src_img,
                    prompt=prompt,
                    negative_prompt=job.get("negativePrompt", neg_default),
                    width=width,
                    height=height,
                    num_frames=num_frames,
                    frame_rate=fps,
                    num_inference_steps=steps,
                    guidance_scale=guidance,
                    generator=gen,
                    callback_on_step_end=_step_cb,
                ).frames[0]

        tmp_mp4 = out_path.with_suffix(".tmp.mp4")
        export_to_video(frames, str(tmp_mp4), fps=fps)
        tmp_mp4.replace(out_path)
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
    print("[LTX-Video] Batch complete, VRAM released.", flush=True)


if __name__ == "__main__":
    main()
