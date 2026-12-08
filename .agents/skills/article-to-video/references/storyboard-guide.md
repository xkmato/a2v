# Storyboard & Mode Reference (`article-to-video`)

## 1. Storyboard Schema (`storyboard.json`)

```json
{
  "projectId": "my-essay-abc123",
  "title": "Short Punchy Title",
  "subtitle": "5-8 word deck subtitle",
  "kicker": "EDITORIAL VIDEO ESSAY",
  "endHeadline": "SHORT CLOSING.",
  "endMeta": "THREE SHORT PILLARS  •  SEPARATED  •  BY DOTS",
  "endTagline": "Sharp closing thesis line from the article.",
  "brandName": "STUDIO",
  "accentColor": "#D4A657",
  "aspectRatio": "9:16",
  "width": 1080,
  "height": 1920,
  "fps": 30,
  "titleDurSec": 0,
  "endDurSec": 3.6,
  "xfadeSec": 0.25,
  "offline": true,
  "talkingHeadEngine": "flashhead",
  "flashheadVariant": "pro",
  "ttsModel": "gemini-3.8-flash-tts",
  "voiceDesign": {
    "displayName": "Editorial Cultural Critic",
    "gender": "male",
    "languageCode": "en-US",
    "prompt": "A sharp, articulate cultural critic and essayist in his early 30s with a rich grounded baritone voice, crisp articulation, and tight documentary pacing."
  },
  "fallbackVoice": "Charon",
  "portraitModel": "gemini-3-pro-image",
  "imageModel": "gemini-nano-banana-2.1",
  "videoModel": "gemini-omni-1.2-flash",
  "musicModel": "lyria-3.5",
  "styleBible": "Prestige vertical 9:16 editorial visual essay art direction: moody 35mm Kodak Vision3 film texture, rich natural light, deliberate focal composition in the upper two-thirds of the frame so the bottom quarter stays dark, uncluttered, and safe for subtitles.",
  "musicPrompt": "Minimalist instrumental documentary underscore, strictly no vocals and no lyrics...",
  "beats": []
}
```

### Critical Prompting Rules
- **Clean `styleBible`:** Do **NOT** put percentages (`"14% to 68%"`), the word `"diagrams"`, or a blanket `"strictly NO text"` inside `styleBible` — diffusion models leak numbers or schematic lines onto empty scenes when `styleBible` mentions them. `src/editorial-graphics.mjs` (`buildBeatDiffusionPrompt`) automatically appends anti-text guardrails to pure photographic beats and diegetic-text phrasing when `allowSceneText: true` / `diegeticText` is set.
- **Deterministic Editorial Infographics (`editorialGraphic`):** Use `"editorialGraphic"` on `visual_only` beats (`cameraMotion: "static"`, `graphicOverlay: null`) instead of asking a diffusion model to draw charts or multi-word layouts. Rendered at 2K via [src/editorial-graphics.mjs](../../../src/editorial-graphics.mjs) strictly inside the upper safe zone (`13.5%–65.4%`) so bottom subtitles never collide.
  - Supported `type` archetypes:
    - `"comparison"`: `{ "type": "comparison", "eyebrow": "...", "title": "...", "left": { "label": "...", "sublabel": "...", "icon": "triangle-down", "tone": "crimson" }, "right": { "label": "...", "sublabel": "...", "icon": "sun", "tone": "gold" } }`
    - `"flow"`: `{ "type": "flow", "direction": "horizontal|vertical", "nodes": [{ "label": "...", "sublabel": "...", "icon": "cracked-lock|halo|check", "tone": "crimson|slate|gold" }] }` (2–4 nodes)
    - `"hierarchy"`: `{ "type": "hierarchy", "direction": "up|down", "tiers": [{ "label": "...", "sublabel": "...", "icon": "...", "tone": "slate|gold" }] }` (base at index `0`, apex at end)
    - `"taxonomy"`: `{ "type": "taxonomy", "pillars": [{ "label": "...", "sublabel": "...", "icon": "pillars|compass|shield" }], "unifier": { "label": "...", "sublabel": "..." } }`
    - `"stat"`: `{ "type": "stat", "value": "85%", "label": "...", "sublabel": "..." }`
    - `"thesis"`: `{ "type": "thesis", "eyebrow": "...", "headline": "...", "sublabel": "..." }`
  - Available vector icons: `lock`, `unlock`, `cracked-lock`, `halo`, `sun`, `triangle-down`, `triangle-up`, `arrow-up`, `shield`, `scale`, `compass`, `ban`, `check`, `pillars`, `spark`, `circle`.
- **Diegetic In-Scene Text (`Z-Image-Turbo` / `Nano Banana 2.1`):** For photographic beats featuring real-world text (a protest placard, street banner, newspaper headline, book cover), set `"allowSceneText": true` and `"diegeticText": "EXACT SHORT TEXT"` (1–5 words).
- **End-Card Headline Length:** Keep `endHeadline` concise (**<= 18 characters**, e.g. `"POWER OUTLIVES."`) so 1-line serif titles never clip at the left/right margins on 1080px vertical frames.
- **Dynamic Cold Open:** Set `titleDurSec: 0`, keep Beat `01` ultra-short (`2.5–5s`) with `heroVideo: true`, animate 2–3 consecutive clips in the first 15 seconds, and bring the talking-head host on screen (`pip` or `hero_host`) by Beat `02` (within the first 5–10s).
- **Beat Length & Cultural Clarity:** Target **3–7 seconds per beat** (never >10–12s). Split long sentences on natural commas so visuals cut rapidly while speech stays continuous, and give distinct cultural examples their own dedicated beats.

---

## 2. Mode Matrix: Offline Local GPU vs. Online Cloud Gemini

| Stage | Offline Local GPU (`--offline`, default) | Online Cloud Gemini (`--online`) |
| :--- | :--- | :--- |
| **Audio / Voice** | Reused `--audio` WAV via CPU `Wav2Vec2ForCTC` alignment (`0W GPU`) OR `Qwen3-TTS 1.7B` | Reused `--audio` OR `gemini-3.8-flash-tts` + `voices.create` (`--regenerate-audio`) |
| **Portrait** | Custom `--portrait` / `DEFAULT_HOST_PORTRAIT` OR `Z-Image-Turbo` (`FLUX.2-klein-4B` via `--local-image-model flux`) | Custom `--portrait` / `DEFAULT_HOST_PORTRAIT` OR `gemini-3-pro-image` |
| **Talking Head** | `SoulX-FlashHead` (`pro` default, or `lite`) / `Ditto-TalkingHead` | `gemini-omni-1.2-flash` (`--talking-head-engine omni`, concurrency 3) |
| **Slides & Infographics** | **`Z-Image-Turbo`** (`--local-image-model z-image`, default, FP8 layerwise + CPU offload, great for scenes + diegetic text) or `FLUX.2-klein-4B` (`--local-image-model flux`) + deterministic `editorialGraphic` SVG cards (`0W` GPU) | `gemini-nano-banana-2.1` (2K, concurrency 3, supports `referenceImages`) + deterministic `editorialGraphic` SVG cards (`0W` GPU) |
| **Hero Video Clips** | `LTX-Video 2B Distilled` (batches of 3, per-clip `text_encoder` offload guard) | `gemini-omni-1.2-flash` (1080p, concurrency 2) |
| **Music Underscore** | `ACE-Step 1.5` (local GPU) | `lyria-3.5` (cloud) |
| **Parallelism Rule** | **NEVER run two local GPU models concurrently.** Always run `src/pipeline.mjs --offline` sequentially. | **Safe to run in parallel:** Voice → (Audio + Images + Music) → (Hero Clips + Omni Talking Head) → Render |

---

## 3. Command Cheat-Sheet

### Offline Local GPU (Single Sequential GPU-Safe Run)
```bash
# Step 1: Ingest article without generating media
node src/pipeline.mjs --url https://example.com/essay --stage ingest

# Step 2 (after approval & editing storyboard.json): Align/generate audio + slides first for QC
node src/pipeline.mjs --dir output/<project-id> --offline --stage audio
node src/pipeline.mjs --dir output/<project-id> --offline --stage images

# Step 3 (after inspecting infographics): Finish talking-head, hero clips, music, and render
node src/pipeline.mjs --dir output/<project-id> --offline --stage all
```

### Online Gemini Cloud (Fast Parallel Execution, Mac/Linux)
```bash
# 1. Create custom voice
node src/pipeline.mjs --dir output/<project-id> --online --stage voice

# 2. Run in parallel:
node src/pipeline.mjs --dir output/<project-id> --online --stage audio --regenerate-audio --only 01,02,05
node .agents/skills/article-to-video/scripts/split-paired-beats.mjs --dir output/<project-id> --pairs 03:04,07:08
node src/pipeline.mjs --dir output/<project-id> --online --stage images
node src/pipeline.mjs --dir output/<project-id> --online --stage music

# 3. Rebuild durations.json + portrait, then animate clips + Omni talking head, then render
node src/pipeline.mjs --dir output/<project-id> --online --stage audio
node src/pipeline.mjs --dir output/<project-id> --online --stage portrait
node src/pipeline.mjs --dir output/<project-id> --online --stage clips
node src/pipeline.mjs --dir output/<project-id> --online --stage talking-head --talking-head-engine omni
node src/pipeline.mjs --dir output/<project-id> --online --stage render
```
