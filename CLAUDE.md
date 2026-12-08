# CLAUDE.md — Article-to-Video Studio

This repository turns article URLs, Markdown files, or plain text into mastered 9:16 or 16:9 narrated talking-head videos using either a **100% offline local GPU stack** or **online Gemini cloud APIs**.

## Required Workflow
- Before running any generation stage on a user's article/video request, read and follow [`.agents/skills/article-to-video/SKILL.md`](.agents/skills/article-to-video/SKILL.md) and [`.agents/skills/article-to-video/references/storyboard-guide.md`](.agents/skills/article-to-video/references/storyboard-guide.md).
- Always research references online, design a researched beat-by-beat `storyboard.json` plan, and **wait for user approval before generating media**.
- In `--offline` mode on a single GPU, **never run two local GPU models concurrently** — run stages sequentially via `node src/pipeline.mjs`. Offline image generation defaults to `Z-Image-Turbo` (FP8, `--local-image-model flux` for `FLUX.2-klein-4B`) paired with deterministic 2K SVG `editorialGraphic` cards (`src/editorial-graphics.mjs`).
- See [`AGENTS.md`](AGENTS.md) for the full engine matrix, GPU clock governor setup (`src/workers/setup-windows-gpu-cap.ps1`), and security invariants for `src/server.mjs` and `web/app.js`.
