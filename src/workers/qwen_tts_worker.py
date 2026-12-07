#!/usr/bin/env python3
"""
Local Zero-Shot Voice Cloning TTS Worker
Model: Qwen/Qwen3-TTS-12Hz-1.7B-Base (Apache 2.0)
Clones XKMato's voice locally on 12 GB VRAM from a short reference WAV + transcript.
"""

import argparse
import gc
import json
import os
import time
from pathlib import Path

os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")
os.environ.setdefault("CUDA_MODULE_LOADING", "LAZY")
try:
    os.nice(10)
except OSError:
    pass

import soundfile as sf
import torch
from huggingface_hub import snapshot_download
from qwen_tts import Qwen3TTSModel


def ensure_local_model_dir(model_id_or_path: str, base_dir: str) -> str:
    if os.path.isdir(model_id_or_path) and os.path.exists(os.path.join(model_id_or_path, "model.safetensors")):
        return model_id_or_path
    safe_name = model_id_or_path.split("/")[-1]
    local_dir = os.path.join(base_dir, safe_name)
    marker = os.path.join(local_dir, "speech_tokenizer", "config.json")
    if not os.path.exists(marker):
        print(f"[Qwen3-TTS] Downloading {model_id_or_path} -> {local_dir}...", flush=True)
        snapshot_download(repo_id=model_id_or_path, local_dir=local_dir)
    return local_dir


def main():
    parser = argparse.ArgumentParser(description="Qwen3-TTS batch voice-cloning worker")
    parser.add_argument("--jobs", required=True, help="Path to JSON file containing TTS jobs")
    parser.add_argument("--model", default="Qwen/Qwen3-TTS-12Hz-1.7B-Base")
    parser.add_argument("--models-dir", default=os.path.expanduser("~/models/qwen3-tts/checkpoints"))
    parser.add_argument("--ref-audio", required=True, help="Reference WAV path for zero-shot voice cloning")
    parser.add_argument("--ref-text", required=True, help="Exact transcript of the reference WAV")
    parser.add_argument("--language", default="English")
    parser.add_argument("--cooldown-sec", type=float, default=0.4)
    args = parser.parse_args()

    with open(args.jobs, "r", encoding="utf-8") as f:
        payload = json.load(f)

    jobs = payload if isinstance(payload, list) else payload.get("jobs", [])
    if not jobs:
        print("[Qwen3-TTS] No jobs to run.")
        return

    os.makedirs(args.models_dir, exist_ok=True)
    if torch.cuda.is_available():
        frac = float(os.environ.get("FEED_VIDEO_VRAM_FRACTION", "0.94"))
        if 0.4 <= frac < 1.0:
            torch.cuda.set_per_process_memory_fraction(frac, 0)
    local_model_path = ensure_local_model_dir(args.model, args.models_dir)

    print(f"[Qwen3-TTS] Loading {local_model_path} on CUDA (bfloat16)...", flush=True)
    t0 = time.time()
    model = Qwen3TTSModel.from_pretrained(
        local_model_path,
        device_map="cuda:0",
        dtype=torch.bfloat16,
    )
    print(f"[Qwen3-TTS] Model ready in {time.time() - t0:.1f}s. Synthesizing {len(jobs)} beat(s)...", flush=True)

    voice_clone_prompt = None
    if hasattr(model, "create_voice_clone_prompt"):
        try:
            voice_clone_prompt = model.create_voice_clone_prompt(
                ref_audio=args.ref_audio,
                ref_text=args.ref_text,
            )
            print("[Qwen3-TTS] Cached speaker voice-clone prompt embedding.", flush=True)
        except Exception as e:
            print(f"[Qwen3-TTS] Note: falling back to per-call ref_audio ({e})", flush=True)

    for idx, job in enumerate(jobs):
        out_path = Path(job["outPath"])
        if not job.get("force", False) and out_path.exists() and out_path.stat().st_size > 0:
            print(f"  [Skip {idx + 1}/{len(jobs)}] Cached -> {out_path.name}", flush=True)
            continue

        out_path.parent.mkdir(parents=True, exist_ok=True)
        text = job["text"]
        lang = job.get("language") or args.language
        jt0 = time.time()

        print(f"  [TTS {idx + 1}/{len(jobs)}] {len(text.split())} words -> {out_path.name}...", flush=True)
        with torch.inference_mode():
            if voice_clone_prompt is not None:
                wavs, sr = model.generate_voice_clone(
                    text=text,
                    language=lang,
                    voice_clone_prompt=voice_clone_prompt,
                )
            else:
                wavs, sr = model.generate_voice_clone(
                    text=text,
                    language=lang,
                    ref_audio=args.ref_audio,
                    ref_text=args.ref_text,
                )

        tmp_out = out_path.with_suffix(".tmp.wav")
        sf.write(str(tmp_out), wavs[0], sr)
        tmp_out.replace(out_path)
        dur = len(wavs[0]) / float(sr)
        print(f"  ✓ [{idx + 1}/{len(jobs)}] {dur:.2f}s audio in {time.time() - jt0:.1f}s -> {out_path.name}", flush=True)

        torch.cuda.empty_cache()
        if idx + 1 < len(jobs) and args.cooldown_sec > 0:
            time.sleep(args.cooldown_sec)

    del model
    gc.collect()
    torch.cuda.empty_cache()
    print("[Qwen3-TTS] Batch complete, VRAM released.", flush=True)


if __name__ == "__main__":
    main()
