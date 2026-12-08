# Article-to-Video Studio

Open-source **Article-to-Video** generator & live browser pipeline visualizer supporting both **100% offline local GPU execution** (12 GB VRAM friendly) and **online Gemini cloud APIs**.

Turn any **article URL**, **Markdown (`.md`) file**, or **plain text** into a mastered **9:16 vertical** (Reels / Shorts / TikTok) or **16:9 widescreen** video featuring:
- **Cold-Open High-Retention Pacing**: Instant visual hook (`titleDurSec: 0`, `xfadeSec: 0.25`), 2–3 animated Hero Video clips in the opening 10–15 seconds, and talking-head host entry by Beat `02`.
- **Dynamic Choreography**: `visual_only` unobstructed editorial infographics & cold open, `Rounded Cinema PiP` commentary, and `Centered Hero Host` punchline cards with afro-safe headroom framing.
- **Zero-GPU Audio Reuse (`--audio`)**: CPU-only `Wav2Vec2ForCTC` forced alignment slices pre-recorded narration cleanly at natural sentence pauses (`0W GPU`) and emits word-level caption timings.
- **Hybrid Local Offline + Online Cloud Engines**:
  - **Talking Head:** `SoulX-FlashHead` (**`pro` default** or `--flashhead-variant lite`), `Ditto-TalkingHead`, or online `Gemini Omni 1.2 Flash` (`--talking-head-engine omni`)
  - **Voice / TTS:** Local `Qwen3-TTS 1.7B` zero-shot cloning OR online `Gemini 3.8 Flash TTS` + `Voices API`
  - **Slides & Infographics:** Local **`Z-Image-Turbo`** (FP8 default, strong diegetic text) or `FLUX.2-klein-4B` (`--local-image-model flux`) OR online `Gemini Nano Banana 2.1` (2K) + deterministic 2K SVG `editorialGraphic` cards (`0W` GPU, zero typos)
  - **Hero Video Clips:** Local `LTX-Video 2B Distilled` (with per-clip `text_encoder` offload guard) OR online `Gemini Omni 1.2 Flash` (1080p)
  - **Underscore:** Local `ACE-Step 1.5` OR online `Lyria 3.5`
- **3-Tier Hardware GPU Clock Governor & Desktop Headroom**: Automatic `MediaGpuMax` / `MediaGpuBackground` / `MediaGpuQuiet` clock locks via `nvidia-smi -lgc` (WSL2/Windows), 250ms telemetry logging, CPU affinity reservation (`FEED_VIDEO_CPU_AFFINITY`), and VRAM headroom (`FEED_VIDEO_VRAM_FRACTION=0.94`).
- **Browser UI + Live Pipeline Visualizer**: Interactive 8-stage DAG, real-time `nvidia-smi` gauges, beat previews, SSE console streaming, and built-in MP4 player.

---

## Best Results: Run This Repo Inside an AI Coding Agent

While you can run `npm run ui` or the CLI standalone, **you will get dramatically better videos by opening this repository inside an AI coding agent** (such as **Antigravity**, **Claude Code**, **Cursor**, **Codex**, or **Gemini CLI**).

Standalone deterministic ingestion splits text mechanically and writes generic scene prompts. Running inside an agent activates the built-in [**`article-to-video`** skill](.agents/skills/article-to-video/SKILL.md) and [`AGENTS.md`](AGENTS.md) rules so the agent acts as your research director and editor:
1. **Web Research Before Storyboarding**: Verifies historical, cultural, linguistic, technical, and statistical references in your article so visuals are accurate rather than clichés.
2. **Bespoke Visuals & Editorial Infographics**: Designs crisp single-idea charts/diagrams framed strictly in the caption-safe upper 14%–68% zone, plus custom `motionPrompt` camera direction for Hero Video clips.
3. **Plan-First Approval**: Presents a compact beat-by-beat table for your review and tweaks **before** spending GPU cycles or API calls.
4. **Automated Audio & Visual QC**: Inspects generated infographic PNGs for spelling/typos and bottom-third caption clearance, listens to split/non-English audio beats, and re-runs individual flawed beats before mastering.
5. **Final Frame Verification**: Extracts and inspects frames from `final.mp4` (cold open, PiP, unobstructed infographic, centered Hero Host, and end card) to catch clipped titles or overlaps.

### Suggested Agent Prompts

Copy-paste any of these prompts after opening the repository in your agent:

- **1. Fully Offline from an Article URL (12 GB Local GPU):**
  > Turn `https://example.com/my-article` into a 9:16 vertical video using fully offline local GPU mode. Research the references first and show me the beat-by-beat plan for approval before generating anything.

- **2. Offline from a Local Markdown Essay + Existing Narration WAV (Zero TTS Cost):**
  > Turn `./essay.md` into a 9:16 video. Use fully offline mode and reuse `./narration.wav` via CPU forced alignment instead of generating new TTS. Use `./host.png` as the talking-head portrait.

- **3. Fully Online Cloud Gemini Mode (macOS / Laptops Without CUDA GPU):**
  > Turn `./essay.md` into a 9:16 vertical video. Use fully online Gemini mode (`--online --talking-head-engine omni`) with a designed narrator voice and editorial infographics. Show me the beat plan first.

- **4. Hybrid Mode (Cloud Infographics + Offline Talking Head & Clips):**
  > Turn `./post.txt` into a video using `--offline` for talking-head, clips, and music, but `--image-backend gemini` for crisp 2K infographics (`Nano Banana 2.1`). Present the storyboard plan before running.

- **5. 16:9 Widescreen Explainer Without Talking Head:**
  > Turn `https://example.com/deep-dive` into a 16:9 widescreen visual essay with `--no-talking-head`, focusing on animated hero clips and clean data infographics. Present a 3-minute spoken adaptation plan first.

- **6. Fast Visual Iteration After Reviewing `final.mp4`:**
  > Beat 04's infographic text looks cramped and the end-card headline clipped. Simplify Beat 04's prompt, shorten `endHeadline` in `storyboard.json`, regenerate only Beat 04 (`--stage images --only 04 --force`), and re-render `final.mp4`.

### Included Agent Customizations

| File | Purpose |
| :--- | :--- |
| [`AGENTS.md`](AGENTS.md) | Persistent workspace rules (single-GPU invariant, engine matrix, thermal safety, web security) for Antigravity, Codex, Cursor, and OpenCode |
| [`CLAUDE.md`](CLAUDE.md) | Workspace entry point and workflow pointer for Claude Code |
| [`.agents/skills/article-to-video/SKILL.md`](.agents/skills/article-to-video/SKILL.md) | 3-phase progressive-disclosure skill: Plan & Research → Build & QC → Frame Verification |
| [`.agents/skills/article-to-video/references/storyboard-guide.md`](.agents/skills/article-to-video/references/storyboard-guide.md) | Complete `storyboard.json` schema, caption-safe prompting rules, and online/offline CLI cheat-sheet |
| [`.agents/skills/article-to-video/scripts/split-paired-beats.mjs`](.agents/skills/article-to-video/scripts/split-paired-beats.mjs) | Seamless mid-sentence comma-split TTS helper for online `gemini-3.8-flash-tts` rapid cuts |

---

## Quick Start (Standalone UI & CLI)

```bash
npm install
cp .env.example .env
npm run ui
```

Open **`http://127.0.0.1:4173`** in your browser.

### Optional: Laptop 3-Tier GPU Clock Governor (WSL2 / Windows RTX 4080)

To prevent laptop boost-transient power shutdowns and run local models 4–8× faster without software PWM sleep pauses, install the scheduled clock tasks once from an **elevated (Admin) PowerShell** on Windows:

```powershell
powershell -ExecutionPolicy Bypass -File .\src\workers\setup-windows-gpu-cap.ps1
```

`src/pipeline.mjs` automatically switches between `MediaGpuMax` (`<= 1980 MHz`), `MediaGpuBackground` (`<= 1680 MHz`), and `MediaGpuQuiet` (`<= 1380 MHz`) based on real-time temperature/wattage and resets clocks via `MediaGpuUncap` on exit.

---

## CLI Usage

```bash
# 1) Ingest only (recommended first step when planning with an agent):
node src/pipeline.mjs --url https://example.com/article --stage ingest

# 2) Run 100% offline local GPU pipeline (FlashHead Pro + Z-Image-Turbo FP8 + adaptive GPU clock governor):
node src/pipeline.mjs --url https://example.com/article --offline --stage all

# Or switch local slide model to FLUX.2-klein-4B:
node src/pipeline.mjs --url https://example.com/article --offline --local-image-model flux --stage all

# 3) Reuse pre-recorded narration WAV + custom portrait in offline mode:
node src/pipeline.mjs --file ./essay.md --audio ./narration.wav --portrait ./host.png --offline --stage all

# 4) Run 100% online via Gemini cloud APIs (requires GEMINI_API_KEY in .env):
node src/pipeline.mjs --file ./essay.md --online --talking-head-engine omni --stage all

# 5) 16:9 widescreen without talking head, or rerun a single beat/stage:
node src/pipeline.mjs --title "My Essay" --text "Paragraph one..." --aspect 16:9 --no-talking-head --stage all
node src/pipeline.mjs --dir ./output/<project-id> --offline --stage images --only 04 --force
node src/pipeline.mjs --dir ./output/<project-id> --offline --stage render
```

---

## Security Architecture (Localhost Studio)
- Binds strictly to `127.0.0.1` (never `0.0.0.0`).
- Enforces strict Content-Security-Policy (`script-src 'self'`, `style-src 'self'`, `frame-ancestors 'none'`), `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, per-boot `HttpOnly; SameSite=Strict` CSRF protection, and sliding-window rate limiting.
- SSRF protection on article URL ingestion (blocks loopback, private RFC1918/ULA, and link-local/metadata IPs before and after redirects).
- Magic-byte file upload validation, strict allow-lists on CLI stage/engine/profile flags, and directory boundary enforcement (`path.sep`) on all project/asset paths.

## License
MIT
