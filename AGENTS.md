# Agent Guidelines — Article-to-Video Studio

This file provides persistent instructions and architecture rules for AI coding agents (Antigravity, Codex, Cursor, OpenCode, etc.) working in this repository.

---

## 1. Core Directive: Always Use the `article-to-video` Skill

Whenever a user asks to turn an article URL, Markdown file, pasted essay, or existing narration audio into a video:
1. **Load and follow [SKILL.md](.agents/skills/article-to-video/SKILL.md)** before generating any assets.
2. **Plan first — zero media generation before approval.** Always fetch/read the source content, research references online, and present a beat-by-beat storyboard plan (`Beat | Est. sec | Layout | Type | Verbatim/Adapted Lines | Visual Concept`) for user approval before running audio, image, talking-head, or video stages.
3. **Research before designing visuals.** Run web search on every historical event, cultural reference, non-English phrase, technical concept, or statistic mentioned in the source so scenes and editorial infographics are accurate rather than generic clichés.
4. **Verify before & after rendering.** Inspect generated infographics for spelling/typos and clean bottom-28% caption clearance, listen to split/non-English audio beats, and inspect 5–6 extracted frames from `final.mp4` before reporting completion.

---

## 2. Strict Single-GPU Invariant (Offline Mode)

When running offline (`--offline`, the default) on a single 12 GB NVIDIA GPU (e.g. RTX 4080 Laptop):
- **NEVER run two local GPU models concurrently.** Always execute `node src/pipeline.mjs --offline --stage ...` sequentially so GPU clock locks, VRAM caps (`FEED_VIDEO_VRAM_FRACTION=0.94`), and thermal gates protect the system.
- **Per-Job `text_encoder` OOM Guard:** `src/workers/ltx_video_worker.py`, `src/workers/z_image_worker.py`, and `src/workers/flux_klein_worker.py` re-attach `attach_te_offload_guard(pipe)` before every job because `pipe.maybe_free_model_hooks()` resets component hooks after each call. Never remove this per-job guard. `z_image_worker.py` also applies `enable_layerwise_casting(torch.float8_e4m3fn, torch.bfloat16)` before `enable_model_cpu_offload()` to stay cleanly under 12 GB VRAM.
- **3-Tier Hardware GPU Clock Governor (WSL2 / Windows):** Install once with `src/workers/setup-windows-gpu-cap.ps1` (`MediaGpuMax` <= 1980 MHz, `MediaGpuBackground` <= 1680 MHz, `MediaGpuQuiet` <= 1380 MHz, `MediaGpuUncap`). When active (`--gpu-profile auto`), software block/step PWM sleeps are disabled automatically for steady 4–8× faster execution without power-transient shutdowns.
- **Desktop & Browser Headroom:** On 24+ thread Linux CPUs, heavy `ffmpeg` and `python` workers default to `FEED_VIDEO_CPU_AFFINITY=16-31` (`taskset` + `nice -n 10`), and FFmpeg output encoding is capped (`-filter_threads 4 -filter_complex_threads 4 -threads 8`). Set `FEED_VIDEO_CPU_AFFINITY=all` to use all threads.

---

## 3. Online vs. Offline Engine Matrix

| Stage | Offline Local GPU (`--offline`, default) | Online Cloud Gemini (`--online`) |
| :--- | :--- | :--- |
| **Audio / Voice** | Existing `--audio` WAV via CPU `Wav2Vec2ForCTC` alignment (`0W GPU`) OR `Qwen3-TTS 1.7B` zero-shot clone | Existing `--audio` OR `gemini-3.8-flash-tts` + `voices.create` (`--regenerate-audio`) |
| **Portrait** | Custom `--portrait` / `DEFAULT_HOST_PORTRAIT` OR `Z-Image-Turbo` (`--local-image-model flux` for `FLUX.2-klein-4B`) | Custom `--portrait` / `DEFAULT_HOST_PORTRAIT` OR `gemini-3-pro-image` |
| **Talking Head** | `SoulX-FlashHead` (`pro` default, or `--flashhead-variant lite`) or `Ditto-TalkingHead` | `gemini-omni-1.2-flash` (`--talking-head-engine omni`, FFmpeg speech-bound time-sync) |
| **Slides & Infographics** | **`Z-Image-Turbo`** (`--local-image-model z-image`, default, FP8 layerwise + CPU offload, crisp scenes & `allowSceneText`/`diegeticText`) or `FLUX.2-klein-4B` (`--local-image-model flux`) + deterministic 2K `editorialGraphic` SVG cards (`src/editorial-graphics.mjs`, `0W` GPU) | `gemini-nano-banana-2.1` (2K, supports `referenceImages`) + deterministic 2K `editorialGraphic` SVG cards (`0W` GPU) |
| **Hero Video Clips** | `LTX-Video 2B Distilled` (512×896 / 896×512 @ 24 fps) | `gemini-omni-1.2-flash` (1080p starting-frame I2V) |
| **Instrumental Score** | `ACE-Step 1.5` (`acestep-v15-turbo` + `0.6B` LM) | `lyria-3.5` |

- **Reuse Existing Audio by Default:** When `--audio <path>` or `storyboard.attachedAudioPath` is present, always align and reuse that narration on CPU unless the user explicitly passes `--regenerate-audio`.
- **Cold Open + Dynamic Opening:** Keep `titleDurSec: 0`, `xfadeSec: 0.25`, short 3–8s beats, 2–3 animated Hero Video clips across the opening 10–15 seconds, and bring the talking-head host on screen within the first 5–10 seconds (unless `--no-talking-head` was requested).

---

## 4. Security Boundaries (Web Studio `src/server.mjs` & `web/app.js`)

- Keep `127.0.0.1` loopback binding only (never `0.0.0.0`).
- Maintain strict CSP (`script-src 'self'`), CSRF token checks (`a2v_csrf` cookie + `X-CSRF-Token` header), SSRF IP filtering in `src/ingest.mjs`, magic-byte upload checks, and strict `path.sep` sandbox boundary validation.
- Never introduce `innerHTML`, `outerHTML`, `insertAdjacentHTML`, or `document.write` in `web/app.js`.
