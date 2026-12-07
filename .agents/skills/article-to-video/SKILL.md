---
name: article-to-video
description: >-
  Turns any article URL, Markdown (.md) file, or plain text (with optional pre-recorded
  narration audio and host portrait) into a high-retention 9:16 vertical or 16:9 widescreen
  video with researched visuals, editorial infographics, animated hero video clips,
  talking-head host, underscore, and burned captions—supporting both 100% offline local GPU
  execution and online Gemini cloud execution. Always activates when the user asks to turn
  an article, essay, URL, or script into a video, and ALWAYS presents a researched
  beat-by-beat plan for approval before generating any media.
---

# Article-to-Video Production Workflow

Turns any article URL, `.md` file, or plain text into a mastered video (`output/<project-id>/final.mp4`) using [src/pipeline.mjs](../../../src/pipeline.mjs).

## Non-Negotiable Rules

1. **PLAN FIRST — ZERO GENERATION BEFORE APPROVAL.** Never generate audio, images, clips, talking heads, or music until the user explicitly approves the beat-by-beat plan.
2. **RESEARCH BEFORE DESIGNING VISUALS.** Always run web search on cultural, historical, technical, statistical, or regional references in the article so scenes and editorial infographics are accurate and specific—never generic clichés.
3. **SHORT, HIGH-RETENTION BEATS + ALIVE OPENING.** Keep beats short (**~3–8 seconds each**), use a cold open (`titleDurSec: 0`, `xfadeSec: 0.25`), front-load **2–3 animated Hero Video clips across the opening 10–15 seconds**, and bring the talking-head host on screen within the first **5–10 seconds** (e.g. Beat `02` PiP).
4. **INCLUDE THE TALKING HEAD** unless the user explicitly asks for `--no-talking-head`:
   - **Offline Local GPU:** `SoulX-FlashHead` (`pro` default, or `--flashhead-variant lite`) or `Ditto-TalkingHead`.
   - **Online Gemini Cloud:** `--online --talking-head-engine omni` (Gemini Omni 1.2 Flash animating the host portrait, speech-bound time-synced to beat WAVs).
   - Keep **infographic beats and Beat `01` cold open** as `visual_only` so diagrams stay 100% unobstructed; use `pip` (~55%) and `hero_host` (~15–20%) on commentary and punchline beats.
5. **VERIFY MEDIA BEFORE & AFTER RENDERING.** Inspect generated infographics for typos and clean bottom-28% caption space, listen to split/non-English audio beats, and inspect 5–6 extracted frames from `final.mp4` before reporting completion.

---

## Phase 1: Ingest, Research & Present Plan (Read-Only)

1. **Ingest the source into a project directory** (without generating media):
   ```bash
   node src/pipeline.mjs --url <url> --stage ingest
   # Or: node src/pipeline.mjs --file <path.md> [--audio <narration.wav>] [--portrait <host.png>] --stage ingest
   # Or: node src/pipeline.mjs --title "Title" --text "..." --stage ingest
   ```
   Read `source-article.json` in the created `output/<project-id>/` directory (or read the user's file directly first).

2. **Detect mode & environment:**
   - Honor the user's explicit mode (`--offline` vs. `--online`, or mixed `--*-backend`).
   - Check local GPU availability (`nvidia-smi` / `$HOME/models/`) and whether `GEMINI_API_KEY` is configured in `.env`.
   - If the user asks for offline mode on macOS or without a CUDA GPU, warn them immediately and offer `--online` (`--talking-head-engine omni`) instead.
   - If pre-recorded narration (`--audio`) is provided:
     - Default to reusing it via CPU `Wav2Vec2ForCTC` forced alignment unless the user asks to regenerate audio (`--regenerate-audio`).

3. **Do targeted web research:**
   - Verify factual claims, dates, names, locations, technical terms, and cultural context.
   - Identify **3–6 concepts that shine as crisp single-idea editorial infographics** (readable in 3–5 seconds each, framed strictly in the upper 14%–68% of the frame).

4. **Present the plan and STOP for approval:**
   - Summarize: execution mode (`offline` / `online` / hybrid), aspect ratio (`9:16` / `16:9`), talking-head engine (`flashhead:pro` / `ditto` / `omni` / `none`), audio source (`reused --audio` / `Qwen3-TTS` / `Gemini 3.8 Flash TTS`), visual/music direction, and key research findings.
   - Show a compact **beat-by-beat table** (`Beat | Est. sec | Layout (pip/hero_host/visual_only) | Type (Hero Video / Infographic / Scene) | Spoken Line(s) | Visual Concept`).
   - For **short texts (<600 words)**, preserve **100% of the text verbatim**. For **long articles (>600 words)**, propose a tight 2–4 min spoken adaptation preserving the author's thesis and voice (unless the user asked for full-length coverage).
   - Ask for approval (and any tweaks) before generating media.

---

## Phase 2: Build & Master (Only After User Approval)

Read [references/storyboard-guide.md](./references/storyboard-guide.md) for the exact `storyboard.json` schema, prompting rules, and mode commands.

1. **Write the researched `storyboard.json`** inside `output/<project-id>/`:
   - Set `titleDurSec: 0`, `xfadeSec: 0.25`, `endDurSec: 3.6`, `offline` (`true`/`false`), `talkingHeadEngine` (`"flashhead"` / `"omni"` / `"ditto"` / `"none"`), and `flashheadVariant: "pro"`.
   - Keep `"Strictly NO text, NO letters, NO logos, NO watermarks."` on photographic/cinematic beats, and never put `"strictly NO text"` in `styleBible` when infographics are present.

2. **Execute generation stages:**
   - **Offline Local GPU Path** (RTX 4080 / 12 GB VRAM — **NEVER run two local GPU models concurrently**):
     1. Run `--stage audio` first and verify `audio/durations.json` (positive durations, clean splits).
     2. Run `--stage images` and visually inspect all infographics and hero starting frames (`read_file`); fix any typos or cramped layouts with `--stage images --only <id> --force`.
     3. Run the remaining stages sequentially in one command:
        ```bash
        node src/pipeline.mjs --dir output/<project-id> --offline --stage all
        ```
   - **Online Gemini Cloud Path** (fast parallel execution):
     1. Run `--stage voice --online` to create/cache `voice/voice.json`.
     2. Run in parallel:
        - `node src/pipeline.mjs --dir output/<project-id> --online --stage audio --regenerate-audio --only <singleBeats>`
        - `node .agents/skills/article-to-video/scripts/split-paired-beats.mjs --dir output/<project-id> --pairs 03:04,...` (for any mid-sentence comma-split pairs)
        - `node src/pipeline.mjs --dir output/<project-id> --online --stage images`
        - `node src/pipeline.mjs --dir output/<project-id> --online --stage music`
     3. Run `node src/pipeline.mjs --dir output/<project-id> --online --stage audio` (cached) to rebuild `durations.json` + inspect infographics (`read_file`).
     4. Run `--stage portrait --online`, `--stage clips --online`, `--stage talking-head --online --talking-head-engine omni`, then `--stage render`.

---

## Phase 3: Final Verification & Delivery

1. Probe `final.mp4` with `ffprobe` (`1080x1920` or `1920x1080`, `30 fps`, stereo AAC audio, expected duration).
2. Extract 5–6 verification frames from `final.mp4` covering the cold open, Rounded Cinema PiP, Centered Hero Host card, an unobstructed infographic, and the closing end card:
   ```bash
   ffmpeg -y -ss <timestamp> -i output/<project-id>/final.mp4 -vframes 1 /tmp/verify_<n>.jpg
   ```
3. Visually inspect all extracted frames (`read_file`) to confirm:
   - Zero subtitle overlap on infographics or PiP cards
   - Full head/hair framing in PiP and `hero_host` cards (no clipping)
   - Crisp unclipped end-card typography
4. Reply concisely with clickable `file://` links to `final.mp4` and `storyboard.json`, plus a brief breakdown of runtime, beats, infographics, hero clips, and talking-head layouts.
