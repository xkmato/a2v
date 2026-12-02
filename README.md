# Article-to-Video Studio

Open-source **Article-to-Video** generator & live browser pipeline visualizer with **100% offline local GPU support** (12 GB VRAM friendly).

Turn any **article URL**, **Markdown (`.md`) file**, or **plain text** into a mastered **9:16 vertical** (Reels / Shorts / TikTok) or **16:9 widescreen** video featuring:
- **Zero-API-Key Offline Storyboarding** (verbatim script chunking, dynamic `visual_only` / `Rounded Cinema PiP` / `Centered Hero Host` choreography)
- **Existing Audio Reuse (`--audio`)**: CPU-only `Wav2Vec2ForCTC` forced alignment (`0W GPU`) slices pre-recorded narration cleanly at natural sentence pauses and produces word-level captions
- **Local Offline GPU Stack**:
  - `Qwen3-TTS 1.7B` — zero-shot voice cloning (when no pre-recorded narration is provided)
  - `SoulX-FlashHead lite` or `Ditto-TalkingHead` — per-beat talking head with `uint8` disk streaming
  - `FLUX.2-klein-4B` — 4-step editorial slides & studio portraits
  - `LTX-Video 2B Distilled` — animated hero B-roll clips
  - `ACE-Step 1.5` — instrumental film-essay underscore
  - `FFmpeg` (`libass`, `xfade`, `sidechaincompress`, `loudnorm`) — cinema mastering at `-15 LUFS`
- **Laptop-Safe GPU Power Throttling**: Built-in **block-level GPU PWM** inside `SoulX-FlashHead` and `LTX-Video` keeps RTX 4080 laptop power draw around ~45–65W instead of 175W transient spikes.
- **Browser UI + Live Pipeline Visualizer**: Interactive 8-stage DAG, real-time `nvidia-smi` power/temp/VRAM gauges, live beat asset previews, SSE console log streaming, and built-in MP4 player.

---

## Quick Start

```bash
npm install
cp .env.example .env
npm run ui
```

Open **`http://127.0.0.1:4173`** in your browser.

---

## CLI Usage

```bash
# From an article URL (100% offline local GPU):
node src/pipeline.mjs --url https://example.com/article --offline --stage all

# From a local Markdown file + existing narration WAV (reuses audio via CPU forced alignment):
node src/pipeline.mjs --file ./essay.md --audio ./narration.wav --offline --stage all

# From plain text, 16:9 widescreen, without talking head:
node src/pipeline.mjs --title "My Essay" --text "Paragraph one..." --aspect 16:9 --no-talking-head --stage all

# Run individual stages on an existing project:
node src/pipeline.mjs --dir ./output/<project-id> --stage images
node src/pipeline.mjs --dir ./output/<project-id> --stage render
```

---

## Security Architecture (Localhost Studio)
- Binds strictly to `127.0.0.1` (never `0.0.0.0`).
- Enforces strict Content-Security-Policy (`script-src 'self'`, `style-src 'self'`, `frame-ancestors 'none'`), `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, per-boot `HttpOnly; SameSite=Strict` CSRF protection, and sliding-window rate limiting.
- SSRF protection on article URL ingestion (blocks loopback, private RFC1918/ULA, and link-local/metadata IPs before and after redirects).
- Magic-byte file upload validation and strict directory boundary enforcement on all project/asset paths.

## License
MIT
