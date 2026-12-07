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
  "styleBible": "Prestige vertical 9:16 editorial visual essay art direction... primary focal subject or diagram strictly inside the upper 14% to 68% of the vertical frame so the bottom 28% stays dark, uncluttered, and safe for subtitles.",
  "musicPrompt": "Minimalist instrumental documentary underscore, strictly no vocals and no lyrics...",
  "beats": []
}
```

### Critical Prompting Rules
- **Do NOT put `"strictly NO text"` in `styleBible`** when using infographics — put `"Strictly NO text, NO letters, NO logos, NO watermarks."` individually on photographic/cinematic beats, and specify crisp dark-mode editorial typography (`Vox` / `The Economist` aesthetic) on infographic beats.
- **Infographic Safe Zone:** Every infographic prompt MUST frame all diagrams, charts, and labels strictly inside the **upper 14% to 68%** of the 9:16 frame, leaving the **bottom 28% dark and empty** so `CaptionFull` subtitles never collide with graphics.
- **Infographic Layout & Section Header:** Always set `layout: "visual_only"`, `graphicOverlay: null`, and `section: null` (or avoid tall top titles) on infographic beats so PiP cards and top stamps never obscure diagrams.
- **Offline Infographic Typography (`FLUX.2-klein-4B`):** Local 4-step `FLUX.2-klein-4B` renders ultra-short bold 1–3 word labels (e.g. `"RIGGED"`, `"$160B TRUST"`, `"3 KIDS"`, `"99% PLEDGE"`) reliably, whereas dense small paragraphs can misspell. Always inspect infographic PNGs via `read_file` before proceeding.
- **End-Card Headline Length:** Keep `endHeadline` concise (**<= 18 characters**, e.g. `"POWER OUTLIVES."`) so 1-line serif titles never clip at the left/right margins on 1080px vertical frames.
- **Dynamic Cold Open:** Set `titleDurSec: 0`, keep Beat `01` ultra-short (`2.5–5s`) with `heroVideo: true`, animate 2–3 consecutive clips in the first 15 seconds, and bring the talking-head host on screen (`pip` or `hero_host`) by Beat `02` (within the first 5–10s).
- **Beat Length:** Target **3–8 seconds per beat** (never >10–12s). Split long sentences on natural commas so visuals cut rapidly while speech stays continuous.

---

## 2. Mode Matrix: Offline Local GPU vs. Online Cloud Gemini

| Stage | Offline Local GPU (`--offline`, default) | Online Cloud Gemini (`--online`) |
| :--- | :--- | :--- |
| **Audio / Voice** | Reused `--audio` WAV via CPU `Wav2Vec2ForCTC` alignment (`0W GPU`) OR `Qwen3-TTS 1.7B` | Reused `--audio` OR `gemini-3.8-flash-tts` + `voices.create` (`--regenerate-audio`) |
| **Portrait** | Custom `--portrait` / `DEFAULT_HOST_PORTRAIT` OR `FLUX.2-klein-4B` | Custom `--portrait` / `DEFAULT_HOST_PORTRAIT` OR `gemini-3-pro-image` |
| **Talking Head** | `SoulX-FlashHead` (`pro` default, or `lite`) / `Ditto-TalkingHead` | `gemini-omni-1.2-flash` (`--talking-head-engine omni`, concurrency 3) |
| **Slides & Infographics** | `FLUX.2-klein-4B` (batches of 12, per-job `text_encoder` offload guard) | `gemini-nano-banana-2.1` (2K, concurrency 3, supports `referenceImages`) |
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
