#!/usr/bin/env python3
"""
Local Instrumental Music Worker
Model: ACE-Step 1.5 (acestep-v15-turbo + acestep-5Hz-lm-0.6B, MIT License)
Generates full-length coherent instrumental underscores in <15s under 6 GB VRAM.
"""

import argparse
import gc
import os
import shutil
import subprocess
import time
from pathlib import Path

os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")
os.environ.setdefault("CUDA_MODULE_LOADING", "LAZY")
try:
    os.nice(10)
except OSError:
    pass

import torch
from acestep.handler import AceStepHandler
from acestep.inference import GenerationConfig, GenerationParams, generate_music
from acestep.llm_inference import LLMHandler


def main():
    parser = argparse.ArgumentParser(description="ACE-Step 1.5 local instrumental underscore worker")
    parser.add_argument("--prompt", required=True, help="Instrumental style/mood description")
    parser.add_argument("--out", required=True, help="Output audio file (.mp3 or .wav)")
    parser.add_argument("--duration", type=float, default=180.0, help="Target duration in seconds (10..600)")
    parser.add_argument("--bpm", type=int, default=None, help="Optional BPM")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--project-root", default=os.path.expanduser("~/models/ACE-Step-1.5"))
    parser.add_argument("--dit-config", default="acestep-v15-turbo")
    parser.add_argument("--lm-model", default="acestep-5Hz-lm-0.6B")
    parser.add_argument("--ffmpeg", default="/usr/local/bin/ffmpeg")
    args = parser.parse_args()

    out_path = Path(args.out).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_dir = out_path.parent / "_acestep_tmp"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    project_root = os.path.abspath(args.project_root)
    ckpt_dir = os.path.join(project_root, "checkpoints")
    os.makedirs(ckpt_dir, exist_ok=True)

    if torch.cuda.is_available():
        frac = float(os.environ.get("FEED_VIDEO_VRAM_FRACTION", "0.94"))
        if 0.4 <= frac < 1.0:
            torch.cuda.set_per_process_memory_fraction(frac, 0)

    print(f"[ACE-Step 1.5] Initializing DiT ({args.dit_config}) & LM ({args.lm_model}, pt backend)...", flush=True)
    t0 = time.time()

    dit_handler = AceStepHandler()
    dit_msg, dit_ok = dit_handler.initialize_service(
        project_root=project_root,
        config_path=args.dit_config,
        device="cuda",
        use_flash_attention=True,
        compile_model=False,
        offload_to_cpu=True,
    )
    if not dit_ok:
        raise RuntimeError(f"ACE-Step DiT init failed: {dit_msg}")

    llm_handler = LLMHandler()
    use_thinking = True
    llm_msg, llm_ok = llm_handler.initialize(
        checkpoint_dir=ckpt_dir,
        lm_model_path=args.lm_model,
        backend="pt",
        device="cuda",
        offload_to_cpu=True,
    )
    if not llm_ok:
        print(f"[ACE-Step 1.5] Warning: LM init returned ({llm_msg}); running DiT-only mode.", flush=True)
        use_thinking = False

    duration_sec = max(15.0, min(600.0, float(args.duration)))
    print(f"[ACE-Step 1.5] Ready in {time.time() - t0:.1f}s. Generating {duration_sec:.0f}s instrumental...", flush=True)

    gt0 = time.time()
    params = GenerationParams(
        task_type="text2music",
        caption=args.prompt,
        lyrics="[Instrumental]",
        instrumental=True,
        bpm=args.bpm,
        duration=duration_sec,
        inference_steps=8 if "turbo" in args.dit_config else 32,
        seed=args.seed,
        thinking=use_thinking,
        use_cot_lyrics=False,
    )
    config = GenerationConfig(
        batch_size=1,
        use_random_seed=False,
        seeds=[args.seed],
        audio_format="wav",
    )

    result = generate_music(
        dit_handler,
        llm_handler if use_thinking else None,
        params,
        config,
        save_dir=str(tmp_dir),
    )
    if not getattr(result, "success", False) or not getattr(result, "audios", None):
        raise RuntimeError(f"ACE-Step generation failed: {getattr(result, 'error', result)}")

    raw_audio = Path(result.audios[0]["path"])
    if not raw_audio.exists():
        raise FileNotFoundError(f"Expected generated audio at {raw_audio}")

    # Convert cleanly to target format (48kHz stereo MP3 or WAV)
    ffmpeg_bin = args.ffmpeg if os.path.exists(args.ffmpeg) else "ffmpeg"
    if out_path.suffix.lower() == ".mp3":
        cmd = [ffmpeg_bin, "-y", "-i", str(raw_audio), "-ar", "48000", "-ac", "2", "-b:a", "192k", str(out_path)]
    else:
        cmd = [ffmpeg_bin, "-y", "-i", str(raw_audio), "-ar", "48000", "-ac", "2", str(out_path)]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)

    shutil.rmtree(tmp_dir, ignore_errors=True)
    print(f"[ACE-Step 1.5] ✓ Saved {duration_sec:.0f}s instrumental -> {out_path} in {time.time() - gt0:.1f}s", flush=True)

    del dit_handler, llm_handler
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
