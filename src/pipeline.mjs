#!/usr/bin/env node
/**
 * Article-to-Video Studio — Hybrid Offline & Cloud Pipeline Engine
 *
 * Converts an article URL, Markdown (.md) file, or plain text into a polished
 * 9:16 vertical or 16:9 horizontal video with both 100% offline local GPU
 * execution and optional Gemini cloud API backends:
 *   - Ingestion: URL (SSRF-safe readability), .md, or plain text -> storyboard.json
 *   - Audio: Reuses existing narration (--audio) via CPU Wav2Vec2 CTC forced alignment
 *            OR synthesizes locally (Qwen3-TTS 1.7B) / cloud (Gemini 3.8 Flash TTS)
 *   - Portrait: Custom (--portrait / DEFAULT_HOST_PORTRAIT), FLUX.2-klein-4B, or Gemini 3 Pro Image
 *   - Talking Head: SoulX-FlashHead (Pro default / Lite), Ditto-TalkingHead, or Gemini Omni 1.2 Flash
 *   - Slides: FLUX.2-klein-4B (local) or Gemini Nano Banana 2.1 (2K cloud)
 *   - Hero Clips: LTX-Video 2B Distilled (local) or Gemini Omni 1.2 Flash (1080p cloud)
 *   - Music: ACE-Step 1.5 (local) or Lyria 3.5 (cloud)
 *   - Mastering: FFmpeg Rounded Cinema PiP + Centered Hero Host + afro-safe crop +
 *                libass word-aligned captions + sidechain ducking + EBU R128 -15 LUFS
 *   - Thermal/Power Safety: 3-tier hardware GPU clock governor (WSL2) + CPU affinity headroom
 *
 * Emits structured `@@EVENT {...}` lines on stdout for live browser UI visualization.
 */

import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { spawn } from 'node:child_process';
import { fileURLToPath } from 'node:url';
import dotenv from 'dotenv';
import sharp from 'sharp';
import ffmpegInstaller from '@ffmpeg-installer/ffmpeg';
import ffprobeInstaller from '@ffprobe-installer/ffprobe';
import {
  buildOfflineStoryboard,
  fetchArticleFromUrl,
  parseMarkdownArticle,
  parsePlainTextArticle,
} from './ingest.mjs';
import {
  acquireScopedGpuCap,
  isHardwareCapped,
  releaseScopedGpuCap,
  waitForGpuCooldown,
  workerThrottleArgs,
} from './gpu-governor.mjs';
import {
  buildBeatDiffusionPrompt,
  isEditorialGraphicBeat,
  renderEditorialGraphicPng,
} from './editorial-graphics.mjs';
import {
  ensureGeminiVoice,
  generateBeatImageGemini,
  generateHeroClipGemini,
  generateMusicGemini,
  generatePortraitGemini,
  mapPool,
  runTalkingHeadOmni,
  synthesizeBeatAudioGemini,
} from './gemini-cloud.mjs';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const ROOT_DIR = path.resolve(__dirname, '..');
const WORKERS_DIR = path.join(__dirname, 'workers');

dotenv.config({ path: path.join(ROOT_DIR, '.env') });

function pickBinary(candidates, fallback) {
  for (const p of candidates) {
    if (p && fs.existsSync(p)) return p;
  }
  return fallback;
}

const FFMPEG_BIN = pickBinary(
  [process.env.FFMPEG_PATH, '/usr/local/bin/ffmpeg', '/opt/homebrew/bin/ffmpeg', '/usr/bin/ffmpeg'],
  ffmpegInstaller.path
);
const FFPROBE_BIN = pickBinary(
  [process.env.FFPROBE_PATH, '/usr/local/bin/ffprobe', '/opt/homebrew/bin/ffprobe', '/usr/bin/ffprobe'],
  ffprobeInstaller.path
);
const FFMPEG_ASS = fs.existsSync('/usr/local/bin/ffmpeg') ? '/usr/local/bin/ffmpeg' : ffmpegInstaller.path;

function emitEvent(type, data = {}) {
  console.log(`@@EVENT ${JSON.stringify({ ts: Date.now(), type, ...data })}`);
}

function escapeXml(str) {
  return String(str || '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&apos;');
}

function wrapTextLines(text, maxChars) {
  const words = String(text || '').trim().split(/\s+/).filter(Boolean);
  const lines = [];
  let cur = '';
  for (const w of words) {
    const next = cur ? `${cur} ${w}` : w;
    if (next.length > maxChars && cur) {
      lines.push(cur);
      cur = w;
    } else {
      cur = next;
    }
  }
  if (cur) lines.push(cur);
  return lines;
}

function defaultModelsPath(sub) {
  return path.join(os.homedir(), 'models', sub);
}

function beatSeed(beat, idx, offset) {
  const num = Number(beat?.id);
  return Number.isFinite(num) ? offset + num : offset + idx;
}

function normalizeLocalImageModel(value) {
  if (!value) return null;
  const v = String(value).trim().toLowerCase();
  if (v === 'z-image' || v === 'zimage' || v === 'z-image-turbo' || v === 'z_image') return 'z-image';
  if (v === 'flux' || v === 'flux2' || v === 'flux-klein' || v === 'flux.2-klein') return 'flux';
  throw new Error(`Unknown local image model "${value}". Expected "z-image" or "flux".`);
}

function resolveLocalImageModel(beat, storyboard, opts) {
  const explicit =
    beat?.localImageModel ||
    opts?.localImageModel ||
    storyboard?.localImageModel ||
    process.env.LOCAL_IMAGE_MODEL;
  return explicit ? normalizeLocalImageModel(explicit) : 'z-image';
}

function parseArgs(argv) {
  const args = {
    dir: null,
    url: null,
    file: null,
    text: null,
    title: null,
    audio: null,
    portrait: null,
    refAudio: process.env.DEFAULT_REF_AUDIO || null,
    refText: process.env.DEFAULT_REF_TEXT || null,
    stage: 'all',
    only: null,
    force: false,
    offline: true,
    online: false,
    regenerateAudio: false,
    regeneratePortrait: false,
    portraitBackend: null,
    ttsBackend: null,
    imageBackend: null,
    localImageModel: normalizeLocalImageModel(process.env.LOCAL_IMAGE_MODEL),
    videoBackend: null,
    musicBackend: null,
    aspect: '9:16',
    beats: 10,
    talkingHeadEngine: null, // 'flashhead' | 'ditto' | 'omni' | 'none'
    flashheadVariant: null, // defaults to 'pro' | 'lite'
    gpuProfile: process.env.FEED_VIDEO_GPU_PROFILE || 'auto',
    noTalkingHead: false,
    noClips: false,
    noMusic: false,
    flashheadDir: process.env.FLASHHEAD_DIR || defaultModelsPath('SoulX-FlashHead'),
    dittoDir: process.env.DITTO_DIR || defaultModelsPath('ditto-talkinghead'),
    localDiffusionDir: process.env.LOCAL_DIFFUSION_DIR || defaultModelsPath('local-diffusion'),
    qwenTtsDir: process.env.QWEN_TTS_DIR || defaultModelsPath('qwen3-tts'),
    acestepDir: process.env.ACESTEP_DIR || defaultModelsPath('ACE-Step-1.5'),
  };
  for (let i = 2; i < argv.length; i++) {
    const a = argv[i];
    if (a === '--dir' && argv[i + 1]) args.dir = path.resolve(argv[++i]);
    else if (a === '--url' && argv[i + 1]) args.url = argv[++i];
    else if (a === '--file' && argv[i + 1]) args.file = path.resolve(argv[++i]);
    else if (a === '--text' && argv[i + 1]) args.text = argv[++i];
    else if (a === '--title' && argv[i + 1]) args.title = argv[++i];
    else if (a === '--audio' && argv[i + 1]) args.audio = path.resolve(argv[++i]);
    else if (a === '--portrait' && argv[i + 1]) args.portrait = path.resolve(argv[++i]);
    else if (a === '--ref-audio' && argv[i + 1]) args.refAudio = path.resolve(argv[++i]);
    else if (a === '--ref-text' && argv[i + 1]) args.refText = argv[++i];
    else if (a === '--stage' && argv[i + 1]) args.stage = argv[++i];
    else if (a === '--only' && argv[i + 1]) args.only = new Set(argv[++i].split(',').map((s) => s.trim()));
    else if (a === '--force') args.force = true;
    else if (a === '--offline') { args.offline = true; args.online = false; }
    else if (a === '--online') { args.online = true; args.offline = false; }
    else if (a === '--regenerate-audio') args.regenerateAudio = true;
    else if (a === '--regenerate-portrait') args.regeneratePortrait = true;
    else if (a === '--portrait-backend' && argv[i + 1]) args.portraitBackend = argv[++i].toLowerCase();
    else if (a === '--tts-backend' && argv[i + 1]) args.ttsBackend = argv[++i].toLowerCase();
    else if (a === '--image-backend' && argv[i + 1]) args.imageBackend = argv[++i].toLowerCase();
    else if (a === '--local-image-model' && argv[i + 1]) args.localImageModel = normalizeLocalImageModel(argv[++i]);
    else if (a === '--video-backend' && argv[i + 1]) args.videoBackend = argv[++i].toLowerCase();
    else if (a === '--music-backend' && argv[i + 1]) args.musicBackend = argv[++i].toLowerCase();
    else if (a === '--aspect' && argv[i + 1]) args.aspect = argv[++i];
    else if (a === '--beats' && argv[i + 1]) args.beats = Number(argv[++i]) || 10;
    else if (a === '--talking-head-engine' && argv[i + 1]) args.talkingHeadEngine = argv[++i].toLowerCase();
    else if (a === '--flashhead-variant' && argv[i + 1]) args.flashheadVariant = argv[++i].toLowerCase();
    else if (a === '--gpu-profile' && argv[i + 1]) args.gpuProfile = argv[++i].toLowerCase();
    else if (a === '--no-talking-head') args.noTalkingHead = true;
    else if (a === '--no-clips') args.noClips = true;
    else if (a === '--no-music') args.noMusic = true;
    else if (a === '--flashhead-dir' && argv[i + 1]) args.flashheadDir = path.resolve(argv[++i]);
    else if (a === '--ditto-dir' && argv[i + 1]) args.dittoDir = path.resolve(argv[++i]);
    else if (a === '--local-diffusion-dir' && argv[i + 1]) args.localDiffusionDir = path.resolve(argv[++i]);
    else if (a === '--qwen-tts-dir' && argv[i + 1]) args.qwenTtsDir = path.resolve(argv[++i]);
    else if (a === '--acestep-dir' && argv[i + 1]) args.acestepDir = path.resolve(argv[++i]);
  }
  return args;
}

function resolveBackend(kind, storyboard, opts) {
  const explicit = opts[`${kind}Backend`] || storyboard?.[`${kind}Backend`];
  if (explicit) return explicit.toLowerCase();
  if (opts.online) return 'gemini';
  if (opts.offline) return 'local';
  return storyboard?.offline === false ? 'gemini' : 'local';
}

function resolveTalkingHeadEngine(storyboard, opts) {
  if (opts.noTalkingHead) return 'none';
  const requested = opts.talkingHeadEngine || storyboard?.talkingHeadEngine;
  if (requested) return requested.toLowerCase();
  return opts.online ? 'omni' : 'flashhead';
}

function withFfmpegThreadCaps(args) {
  const lastInIdx = args.lastIndexOf('-i');
  if (lastInIdx === -1 || args.length <= lastInIdx + 2) return args;
  if (args.slice(lastInIdx + 1).includes('-threads')) return args;
  const head = args.slice(0, -1);
  const outArg = args[args.length - 1];
  return [...head, '-filter_threads', '4', '-filter_complex_threads', '4', '-threads', '8', outArg];
}

function runBin(bin, args, { cwd, env, streamLogs = false } = {}) {
  const baseName = path.basename(bin);
  const isFfmpeg = baseName.startsWith('ffmpeg');
  const isHeavyWorker = isFfmpeg || baseName.startsWith('python');
  const finalArgs = isFfmpeg ? withFfmpegThreadCaps(args) : args;
  const safeEnv = {
    ...process.env,
    OMP_NUM_THREADS: process.env.OMP_NUM_THREADS || '4',
    MKL_NUM_THREADS: process.env.MKL_NUM_THREADS || '4',
    CUDA_MODULE_LOADING: process.env.CUDA_MODULE_LOADING || 'LAZY',
    FEED_VIDEO_VRAM_FRACTION: process.env.FEED_VIDEO_VRAM_FRACTION || '0.94',
    ...(env || {}),
  };

  let spawnBin = bin;
  let spawnArgs = finalArgs;
  if (isHeavyWorker && process.platform === 'linux') {
    const rawAff = process.env.FEED_VIDEO_CPU_AFFINITY;
    const cpuAffinity = (rawAff !== undefined ? rawAff : (os.cpus().length >= 24 ? '16-31' : 'all')).trim();
    const prefix = [];
    if (cpuAffinity && cpuAffinity.toLowerCase() !== 'all' && fs.existsSync('/usr/bin/taskset')) {
      prefix.push('/usr/bin/taskset', '-c', cpuAffinity);
    }
    if (fs.existsSync('/usr/bin/nice')) {
      prefix.push('/usr/bin/nice', '-n', '10');
    }
    if (prefix.length > 0) {
      spawnBin = prefix[0];
      spawnArgs = [...prefix.slice(1), bin, ...finalArgs];
    }
  }

  return new Promise((resolve, reject) => {
    const child = spawn(spawnBin, spawnArgs, {
      cwd,
      env: safeEnv,
      stdio: ['ignore', 'pipe', 'pipe'],
    });
    let stdout = '';
    let stderr = '';
    child.stdout.on('data', (d) => {
      const s = d.toString();
      stdout += s;
      if (streamLogs) process.stdout.write(s);
    });
    child.stderr.on('data', (d) => {
      const s = d.toString();
      stderr += s;
      if (streamLogs) process.stderr.write(s);
    });
    child.on('error', reject);
    child.on('close', (code) => {
      if (code === 0) resolve({ stdout, stderr });
      else {
        const tail = (stderr || stdout).split('\n').slice(-25).join('\n');
        reject(new Error(`${path.basename(bin)} exited with code ${code}:\n${tail}`));
      }
    });
  });
}

async function probeMedia(filePath) {
  const { stdout } = await runBin(FFPROBE_BIN, [
    '-v', 'error', '-print_format', 'json', '-show_format', '-show_streams', filePath,
  ]);
  const info = JSON.parse(stdout);
  const vStream = (info.streams || []).find((s) => s.codec_type === 'video');
  const aStream = (info.streams || []).find((s) => s.codec_type === 'audio');
  return {
    duration: Number(info.format?.duration || 0),
    width: vStream?.width || 0,
    height: vStream?.height || 0,
    hasAudio: Boolean(aStream),
    hasVideo: Boolean(vStream),
  };
}

// ---------------------------------------------------------------------------
// Stage 0: Ingest Article (URL / .md / Plain Text) -> storyboard.json
// ---------------------------------------------------------------------------
async function runStageIngest(opts) {
  emitEvent('stage', { stage: 'ingest', status: 'running' });
  let article;
  if (opts.url) {
    console.log(`[Ingest] Fetching article from URL: ${opts.url}`);
    article = await fetchArticleFromUrl(opts.url);
  } else if (opts.file) {
    console.log(`[Ingest] Reading article file: ${opts.file}`);
    const raw = fs.readFileSync(opts.file, 'utf8');
    article = opts.file.toLowerCase().endsWith('.md')
      ? parseMarkdownArticle(raw, path.basename(opts.file))
      : parsePlainTextArticle(raw, opts.title || '', path.basename(opts.file));
  } else if (opts.text) {
    article = parsePlainTextArticle(opts.text, opts.title || '', 'inline-text');
  } else {
    throw new Error('Provide --url <url>, --file <path>, --text "<content>", or --dir <project-dir>.');
  }

  const slug = article.title
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, '-')
    .replace(/^-+|-+$/g, '')
    .slice(0, 40) || 'article';
  const projectId = `${slug}-${Date.now().toString(36)}`;
  const projectDir = opts.dir || path.join(ROOT_DIR, 'output', projectId);
  fs.mkdirSync(projectDir, { recursive: true });

  const storyboard = buildOfflineStoryboard(article, {
    projectId: path.basename(projectDir),
    aspectRatio: opts.aspect,
    maxBeats: opts.beats,
    offline: opts.offline && !opts.online,
    talkingHeadEngine: resolveTalkingHeadEngine(null, opts),
    flashheadVariant: opts.flashheadVariant || process.env.FLASHHEAD_VARIANT || 'pro',
  });

  if (opts.audio && fs.existsSync(opts.audio)) {
    const audioDir = path.join(projectDir, 'audio');
    fs.mkdirSync(audioDir, { recursive: true });
    const ext = path.extname(opts.audio) || '.wav';
    const copied = path.join(audioDir, `_attached_source${ext}`);
    fs.copyFileSync(opts.audio, copied);
    storyboard.attachedAudioPath = copied;
  }

  if (opts.portrait && fs.existsSync(opts.portrait)) {
    const portraitDir = path.join(projectDir, 'portrait');
    fs.mkdirSync(portraitDir, { recursive: true });
    await sharp(opts.portrait).png().toFile(path.join(portraitDir, 'host-portrait.png'));
  }

  fs.writeFileSync(path.join(projectDir, 'source-article.json'), JSON.stringify(article, null, 2));
  fs.writeFileSync(path.join(projectDir, 'storyboard.json'), JSON.stringify(storyboard, null, 2));

  console.log(`  ✓ Created project ${projectDir} (${storyboard.beats.length} beats)`);
  emitEvent('stage', { stage: 'ingest', status: 'done', projectDir, beats: storyboard.beats.length });
  return projectDir;
}

// ---------------------------------------------------------------------------
// Stage 0.5: Voice Selection / Design (Local Qwen3-TTS OR Gemini 3.8 Voices)
// ---------------------------------------------------------------------------
async function ensureVoice(projectDir, storyboard, opts) {
  const ttsBackend = resolveBackend('tts', storyboard, opts);
  const voiceDir = path.join(projectDir, 'voice');
  fs.mkdirSync(voiceDir, { recursive: true });
  const voiceMetaPath = path.join(voiceDir, 'voice.json');

  if (ttsBackend === 'local') {
    const voiceId = 'local-qwen3-clone';
    fs.writeFileSync(voiceMetaPath, JSON.stringify({ voiceId, source: 'local-qwen3-tts' }, null, 2));
    console.log(`  [Voice] Local zero-shot clone -> ${voiceId}`);
    return voiceId;
  }

  return await ensureGeminiVoice(projectDir, storyboard, opts);
}

// ---------------------------------------------------------------------------
// Stage 1: Studio Host Portrait (Custom / DEFAULT_HOST_PORTRAIT / FLUX / Gemini)
// ---------------------------------------------------------------------------
async function runStagePortrait(projectDir, storyboard, opts) {
  if (opts.noTalkingHead || storyboard.talkingHeadEngine === 'none') {
    emitEvent('stage', { stage: 'portrait', status: 'skipped' });
    return null;
  }
  const backend = resolveBackend('portrait', storyboard, opts);
  emitEvent('stage', { stage: 'portrait', status: 'running', backend });
  const portraitDir = path.join(projectDir, 'portrait');
  fs.mkdirSync(portraitDir, { recursive: true });
  const outPng = path.join(portraitDir, 'host-portrait.png');

  if (opts.portrait && fs.existsSync(opts.portrait)) {
    await sharp(opts.portrait).png({ compressionLevel: 6 }).toFile(outPng);
    const m = await sharp(outPng).metadata();
    console.log(`  ✓ [Portrait] Copied custom portrait (${m.width}x${m.height})`);
    emitEvent('stage', { stage: 'portrait', status: 'done', width: m.width, height: m.height });
    return outPng;
  }
  if (!opts.force && fs.existsSync(outPng) && fs.statSync(outPng).size > 0) {
    const m = await sharp(outPng).metadata();
    console.log(`  [Portrait] Cached (${m.width}x${m.height})`);
    emitEvent('stage', { stage: 'portrait', status: 'done', width: m.width, height: m.height });
    return outPng;
  }

  const defaultPortrait = process.env.DEFAULT_HOST_PORTRAIT
    ? path.resolve(ROOT_DIR, process.env.DEFAULT_HOST_PORTRAIT)
    : null;
  if (!opts.regeneratePortrait && defaultPortrait && fs.existsSync(defaultPortrait)) {
    await sharp(defaultPortrait).png({ compressionLevel: 6 }).toFile(outPng);
    const m = await sharp(outPng).metadata();
    console.log(`  ✓ [Portrait] Using DEFAULT_HOST_PORTRAIT (${m.width}x${m.height})`);
    emitEvent('stage', { stage: 'portrait', status: 'done', width: m.width, height: m.height });
    return outPng;
  }

  if (backend === 'local') {
    const pyBin = path.join(opts.localDiffusionDir, '.venv', 'bin', 'python');
    const isZImage = resolveLocalImageModel(null, storyboard, opts) === 'z-image';
    const workerScript = path.join(WORKERS_DIR, isZImage ? 'z_image_worker.py' : 'flux_klein_worker.py');
    const jobsPath = path.join(portraitDir, '_portrait_job.json');
    fs.writeFileSync(jobsPath, JSON.stringify([{
      id: 'portrait',
      prompt: storyboard.portraitPrompt,
      width: 896,
      height: 1152,
      steps: isZImage ? 8 : 4,
      guidanceScale: isZImage ? 0.0 : 1.0,
      seed: 777,
      outPath: outPng,
      force: true,
    }], null, 2));

    await runBin(pyBin, [workerScript, '--jobs', jobsPath, ...workerThrottleArgs()], { streamLogs: true });
    if (fs.existsSync(jobsPath)) fs.unlinkSync(jobsPath);
  } else {
    await generatePortraitGemini(storyboard, portraitDir, outPng);
  }

  const m = await sharp(outPng).metadata();
  console.log(`  ✓ [Portrait:${backend}] Generated ${m.width}x${m.height}`);
  emitEvent('stage', { stage: 'portrait', status: 'done', width: m.width, height: m.height });
  return outPng;
}

// ---------------------------------------------------------------------------
// Stage 2: Audio (Reuse Attached Audio via CPU Forced Alignment OR Qwen3/Gemini TTS)
// ---------------------------------------------------------------------------
async function finalizeBeatWav(rawPath, beat, outWav, metaPath) {
  const pauseSec = Number(beat.pauseAfterSec ?? 0.4);
  const rawProbe = await probeMedia(rawPath);
  const speechDur = rawProbe.duration;
  const totalDur = speechDur + pauseSec;
  await runBin(FFMPEG_BIN, [
    '-y', '-i', rawPath,
    '-af', `apad=pad_dur=${pauseSec.toFixed(3)}`,
    '-t', totalDur.toFixed(3),
    '-ar', '48000', '-ac', '1', '-c:a', 'pcm_s16le',
    outWav,
  ]);
  if (fs.existsSync(rawPath)) fs.unlinkSync(rawPath);

  const words = beat.spokenText.trim().split(/\s+/).length;
  const meta = {
    id: beat.id,
    speechDurationSec: Number(speechDur.toFixed(3)),
    pauseAfterSec: Number(pauseSec.toFixed(3)),
    totalDurationSec: Number(totalDur.toFixed(3)),
    words,
    wpm: Math.round((words / Math.max(0.1, speechDur)) * 60),
  };
  fs.writeFileSync(metaPath, JSON.stringify(meta, null, 2));
  return meta;
}

async function runStageAudio(projectDir, storyboard, opts) {
  const backend = resolveBackend('tts', storyboard, opts);
  emitEvent('stage', { stage: 'audio', status: 'running', total: storyboard.beats.length, backend });
  const audioDir = path.join(projectDir, 'audio');
  fs.mkdirSync(audioDir, { recursive: true });

  const targets = storyboard.beats.filter((b) => !opts.only || opts.only.has(b.id));
  const allCached = !opts.force && targets.every((b) =>
    fs.existsSync(path.join(audioDir, `beat-${b.id}.wav`)) &&
    fs.existsSync(path.join(audioDir, `beat-${b.id}.json`))
  );

  const attachedAudio = !opts.regenerateAudio && !opts.only
    ? (opts.audio || storyboard.attachedAudioPath || null)
    : null;

  if (allCached) {
    console.log(`  [Audio] All ${targets.length} beat audio files cached.`);
  } else if (attachedAudio && fs.existsSync(attachedAudio)) {
    console.log(`  [Audio:Reuse] Aligning attached audio on CPU (0W GPU): ${attachedAudio}`);
    const sourceArticlePath = path.join(projectDir, 'source-article.json');
    let rawContent = '';
    if (fs.existsSync(sourceArticlePath)) {
      try { rawContent = JSON.parse(fs.readFileSync(sourceArticlePath, 'utf8')).rawContent || ''; } catch {}
    }
    const payloadPath = path.join(audioDir, '_align_payload.json');
    fs.writeFileSync(payloadPath, JSON.stringify({ beats: storyboard.beats, rawContent }, null, 2));

    const pyBin = path.join(opts.flashheadDir, '.venv', 'bin', 'python');
    const alignScript = path.join(WORKERS_DIR, 'align_audio_worker.py');
    const wav2vecDir = path.join(opts.flashheadDir, 'models', 'wav2vec2-base-960h');
    await runBin(pyBin, [
      alignScript, '--audio', attachedAudio, '--beats-json', payloadPath,
      '--out-dir', audioDir, '--wav2vec-dir', wav2vecDir, '--ffmpeg', FFMPEG_BIN,
    ], { streamLogs: true });
    if (fs.existsSync(payloadPath)) fs.unlinkSync(payloadPath);
  } else if (backend === 'local') {
    if (!opts.refAudio || !fs.existsSync(opts.refAudio)) {
      throw new Error(
        'Local Qwen3-TTS voice cloning requires a reference WAV (--ref-audio / DEFAULT_REF_AUDIO), pre-recorded narration (--audio), or --tts-backend gemini.'
      );
    }
    const pyBin = path.join(opts.qwenTtsDir, '.venv', 'bin', 'python');
    const workerScript = path.join(WORKERS_DIR, 'qwen_tts_worker.py');
    const uncached = targets.filter((b) =>
      opts.force || !fs.existsSync(path.join(audioDir, `beat-${b.id}.wav`))
    );
    if (uncached.length > 0) {
      const jobsPath = path.join(audioDir, '_qwen_tts_jobs.json');
      fs.writeFileSync(jobsPath, JSON.stringify(uncached.map((b) => ({
        id: b.id,
        text: b.spokenText,
        outPath: path.join(audioDir, `_tmp_${b.id}_raw.wav`),
        force: true,
      })), null, 2));
      await runBin(pyBin, [
        workerScript, '--jobs', jobsPath,
        '--ref-audio', opts.refAudio,
        '--ref-text', opts.refText || 'Hello, this is my natural speaking voice for video narration.',
      ], { streamLogs: true });
      if (fs.existsSync(jobsPath)) fs.unlinkSync(jobsPath);

      for (const beat of uncached) {
        const meta = await finalizeBeatWav(
          path.join(audioDir, `_tmp_${beat.id}_raw.wav`),
          beat,
          path.join(audioDir, `beat-${beat.id}.wav`),
          path.join(audioDir, `beat-${beat.id}.json`)
        );
        emitEvent('beat', { stage: 'audio', beatId: beat.id, status: 'done', durationSec: meta.totalDurationSec });
      }
    }
  } else {
    const voiceId = await ensureVoice(projectDir, storyboard, opts);
    await mapPool(targets, 4, async (beat) => {
      const meta = await synthesizeBeatAudioGemini(storyboard, beat, voiceId, audioDir, {
        force: opts.force,
        runBin,
        probeMedia,
        ffmpegBin: FFMPEG_BIN,
      });
      emitEvent('beat', { stage: 'audio', beatId: beat.id, status: 'done', durationSec: meta.totalDurationSec });
    });
  }

  // Concatenate continuous speech WAV + durations.json when all beats exist
  const allExist = storyboard.beats.every((b) =>
    fs.existsSync(path.join(audioDir, `beat-${b.id}.wav`)) &&
    fs.existsSync(path.join(audioDir, `beat-${b.id}.json`))
  );
  if (allExist) {
    let offsetSec = 0;
    const durations = [];
    const concatEntries = [];
    for (const b of storyboard.beats) {
      const mp = path.join(audioDir, `beat-${b.id}.json`);
      const wp = path.join(audioDir, `beat-${b.id}.wav`);
      const m = JSON.parse(fs.readFileSync(mp, 'utf8'));
      durations.push({ ...m, offsetSec: Number(offsetSec.toFixed(3)) });
      offsetSec += m.totalDurationSec;
      concatEntries.push(`file '${wp.replace(/'/g, "'\\''")}'`);
    }
    const concatList = path.join(audioDir, 'speech-concat.txt');
    fs.writeFileSync(concatList, concatEntries.join('\n') + '\n');
    const continuousWav = path.join(audioDir, 'voice-speech-continuous.wav');
    await runBin(FFMPEG_BIN, [
      '-y', '-f', 'concat', '-safe', '0', '-i', concatList,
      '-ar', '48000', '-ac', '1', '-c:a', 'pcm_s16le', continuousWav,
    ]);
    await runBin(FFMPEG_BIN, [
      '-y', '-i', continuousWav, '-ar', '16000', '-ac', '1', '-c:a', 'pcm_s16le',
      path.join(audioDir, 'voice-speech-16k.wav'),
    ]);
    fs.writeFileSync(path.join(audioDir, 'durations.json'), JSON.stringify({
      totalSpeechWithPausesSec: Number(offsetSec.toFixed(3)),
      beats: durations,
    }, null, 2));
    console.log(`  ✓ Speech track ready: ${(offsetSec / 60).toFixed(2)} min (${offsetSec.toFixed(1)}s)`);
    emitEvent('stage', { stage: 'audio', status: 'done', durationSec: Number(offsetSec.toFixed(2)) });
  } else {
    emitEvent('stage', { stage: 'audio', status: 'done' });
  }
}

// ---------------------------------------------------------------------------
// Stage 3: Talking Head (SoulX-FlashHead Pro/Lite, Ditto, or Gemini Omni 1.2 Flash)
// ---------------------------------------------------------------------------
async function runStageTalkingHead(projectDir, storyboard, opts) {
  const engine = resolveTalkingHeadEngine(storyboard, opts);
  const hostBeats = storyboard.beats.filter(
    (b) => (b.layout || 'pip') !== 'visual_only' && (!opts.only || opts.only.has(b.id))
  );
  if (engine === 'none' || hostBeats.length === 0) {
    emitEvent('stage', { stage: 'talking-head', status: 'skipped' });
    return null;
  }

  emitEvent('stage', { stage: 'talking-head', status: 'running', engine });
  const thDir = path.join(projectDir, 'talking-head');
  fs.mkdirSync(thDir, { recursive: true });
  const portraitPath = path.join(projectDir, 'portrait', 'host-portrait.png');

  if (engine === 'omni') {
    await runTalkingHeadOmni(projectDir, storyboard, hostBeats, portraitPath, thDir, opts, {
      runBin,
      probeMedia,
      ffmpegBin: FFMPEG_BIN,
      emitEvent,
    });
  } else if (engine === 'flashhead') {
    const fhDir = opts.flashheadDir;
    const pythonBin = path.join(fhDir, '.venv', 'bin', 'python');
    const genScript = path.join(fhDir, 'generate_video.py');
    const ckptDir = path.join(fhDir, 'models', 'SoulX-FlashHead-1_3B');
    const wav2vecDir = path.join(fhDir, 'models', 'wav2vec2-base-960h');
    const variant = (opts.flashheadVariant || storyboard.flashheadVariant || process.env.FLASHHEAD_VARIANT || 'pro').toLowerCase() === 'lite'
      ? 'lite'
      : 'pro';
    const fhInputPng = path.join(thDir, 'host-portrait-flashhead.png');
    await sharp(portraitPath).resize(768, 768, { fit: 'cover', position: 'top' }).png().toFile(fhInputPng);

    const hwCapped = isHardwareCapped();
    const isPro = variant === 'pro';
    const fhEnv = {
      PATH: `/usr/local/bin:${process.env.PATH}`,
      CUDA_VISIBLE_DEVICES: '0',
      OMP_NUM_THREADS: '4',
      MKL_NUM_THREADS: '4',
      FLASHHEAD_BLOCK_SLEEP_MS: process.env.FLASHHEAD_BLOCK_SLEEP_MS ?? (hwCapped ? '0' : isPro ? '36' : '25'),
      FLASHHEAD_BLOCK_SLEEP_EVERY: process.env.FLASHHEAD_BLOCK_SLEEP_EVERY ?? (isPro ? '2' : '3'),
      FLASHHEAD_STEP_SLEEP_SEC: process.env.FLASHHEAD_STEP_SLEEP_SEC ?? (hwCapped ? '0' : isPro ? '0.45' : '0.30'),
      FLASHHEAD_COOLDOWN_EVERY: process.env.FLASHHEAD_COOLDOWN_EVERY ?? (hwCapped ? '0' : isPro ? '3' : '4'),
      FLASHHEAD_COOLDOWN_SEC: process.env.FLASHHEAD_COOLDOWN_SEC ?? (hwCapped ? '0' : isPro ? '2.5' : '1.5'),
    };
    const cooldownSec = Number(process.env.FLASHHEAD_BEAT_COOLDOWN_SEC || (hwCapped ? 0 : isPro ? 25 : 18));

    console.log(
      `  [Talking Head] SoulX-FlashHead (${variant}) 1 beat at a time (${hostBeats.length} beats, ${hwCapped ? 'hardware clock-governed' : 'PWM throttled'})`
    );

    for (let i = 0; i < hostBeats.length; i++) {
      const beat = hostBeats[i];
      const beatMp4 = path.join(thDir, `beat-${beat.id}.mp4`);
      if (!opts.force && fs.existsSync(beatMp4) && fs.statSync(beatMp4).size > 10000) {
        emitEvent('beat', { stage: 'talking-head', beatId: beat.id, status: 'cached', index: i + 1, total: hostBeats.length });
        continue;
      }
      emitEvent('beat', { stage: 'talking-head', beatId: beat.id, status: 'running', index: i + 1, total: hostBeats.length });
      const beat16k = path.join(thDir, `_in_beat-${beat.id}_16k.wav`);
      await runBin(FFMPEG_BIN, [
        '-y', '-i', path.join(projectDir, 'audio', `beat-${beat.id}.wav`),
        '-af', 'apad=pad_dur=0.55', '-ar', '16000', '-ac', '1', '-c:a', 'pcm_s16le', beat16k,
      ]);
      await runBin(pythonBin, [
        genScript, '--ckpt_dir', ckptDir, '--wav2vec_dir', wav2vecDir,
        '--model_type', variant, '--cond_image', fhInputPng,
        '--audio_path', beat16k, '--audio_encode_mode', 'stream', '--save_file', beatMp4,
      ], { cwd: fhDir, env: fhEnv, streamLogs: true });
      if (fs.existsSync(beat16k)) fs.unlinkSync(beat16k);
      emitEvent('beat', { stage: 'talking-head', beatId: beat.id, status: 'done', index: i + 1, total: hostBeats.length });

      if (i + 1 < hostBeats.length) {
        await waitForGpuCooldown(`talking-head beat ${beat.id}`, {
          minPauseSec: cooldownSec,
          targetTempC: 62,
          onEvent: emitEvent,
        });
      }
    }
  } else if (engine === 'ditto') {
    const outMp4 = path.join(thDir, 'host-continuous.mp4');
    if (opts.force || !fs.existsSync(outMp4)) {
      const dittoDir = opts.dittoDir;
      const dittoInput = path.join(thDir, 'host-portrait-input.png');
      await sharp(portraitPath).resize(1024, 1365, { fit: 'cover' }).png().toFile(dittoInput);
      await runBin(path.join(dittoDir, '.venv', 'bin', 'python'), [
        path.join(dittoDir, 'inference.py'),
        '--data_root', path.join(dittoDir, 'checkpoints', 'ditto_pytorch'),
        '--cfg_pkl', path.join(dittoDir, 'checkpoints', 'ditto_cfg', 'v0.4_hubert_cfg_pytorch.pkl'),
        '--audio_path', path.join(projectDir, 'audio', 'voice-speech-16k.wav'),
        '--source_path', dittoInput, '--output_path', outMp4,
      ], { cwd: dittoDir, streamLogs: true });
    }
  } else {
    throw new Error(`Unknown talking-head engine "${engine}". Expected "flashhead", "ditto", "omni", or "none".`);
  }
  emitEvent('stage', { stage: 'talking-head', status: 'done' });
}

// ---------------------------------------------------------------------------
// Stage 4: Editorial Slides (FLUX.2-klein-4B OR Gemini Nano Banana 2.1)
// ---------------------------------------------------------------------------
async function applyEditorialStamp(imagePath, stampText, accentColor = '#D4A657') {
  if (!stampText) return;
  const meta = await sharp(imagePath).metadata();
  const w = meta.width || 768;
  const h = meta.height || 1344;
  const scale = w / 1536;
  const cleanText = stampText.toUpperCase().slice(0, 42);
  const baseFont = cleanText.length > 30 ? 34 : cleanText.length > 22 ? 40 : 46;
  const fontSize = Math.max(18, Math.round(baseFont * scale));
  const letterSpacing = Math.max(1.2, Number((3.2 * scale).toFixed(1)));
  const charW = fontSize * 0.68 + letterSpacing;
  const boxW = Math.min(Math.round(w * 0.9), Math.max(Math.round(w * 0.48), Math.round(cleanText.length * charW + 76 * scale)));
  const boxH = Math.round(108 * scale);
  const boxX = Math.round((w - boxW) / 2);
  const boxY = Math.round(h * 0.12);
  const rx = Math.round(16 * scale);
  const strokeW = Math.max(2, Number((4 * scale).toFixed(1)));

  const stampSvg = Buffer.from(`
    <svg width="${w}" height="${h}" xmlns="http://www.w3.org/2000/svg">
      <rect x="${boxX}" y="${boxY}" width="${boxW}" height="${boxH}" rx="${rx}" fill="#0B0F1A" fill-opacity="0.86" stroke="${accentColor}" stroke-width="${strokeW}"/>
      <text x="${w / 2}" y="${boxY + Math.round(boxH / 2 + fontSize * 0.35)}" text-anchor="middle" font-family="DejaVu Sans, Arial, sans-serif" font-size="${fontSize}" font-weight="800" fill="#FDF8EE" letter-spacing="${letterSpacing}">${escapeXml(cleanText)}</text>
    </svg>
  `);
  const tmpOut = `${imagePath}.stamped.png`;
  await sharp(imagePath).composite([{ input: stampSvg, top: 0, left: 0 }]).png({ compressionLevel: 6 }).toFile(tmpOut);
  fs.renameSync(tmpOut, imagePath);
}

async function runStageImages(projectDir, storyboard, opts) {
  const backend = resolveBackend('image', storyboard, opts);
  emitEvent('stage', { stage: 'images', status: 'running', total: storyboard.beats.length, backend });
  const imagesDir = path.join(projectDir, 'images');
  fs.mkdirSync(imagesDir, { recursive: true });
  const isLandscape = storyboard.aspectRatio === '16:9';
  const width = isLandscape ? 1344 : 768;
  const height = isLandscape ? 768 : 1344;
  const egW = isLandscape ? 2752 : 1536;
  const egH = isLandscape ? 1536 : 2752;

  const targets = storyboard.beats.filter((b) => !opts.only || opts.only.has(b.id));
  const uncached = targets.filter((b) =>
    opts.force || !fs.existsSync(path.join(imagesDir, `beat-${b.id}.png`))
  );

  if (uncached.length > 0) {
    const diffusionBeats = [];
    for (const beat of uncached) {
      const outPng = path.join(imagesDir, `beat-${beat.id}.png`);
      if (isEditorialGraphicBeat(beat)) {
        await renderEditorialGraphicPng(beat.editorialGraphic, storyboard, {
          width: egW,
          height: egH,
          outPath: outPng,
        });
        console.log(`  ✓ [Image ${beat.id}] Rendered deterministic 2K editorial graphic (${beat.editorialGraphic.type || 'thesis'}) -> beat-${beat.id}.png`);
        emitEvent('beat', { stage: 'images', beatId: beat.id, status: 'done' });
        continue;
      }
      diffusionBeats.push(beat);
    }

    if (diffusionBeats.length > 0) {
      if (backend === 'local') {
        const pyBin = path.join(opts.localDiffusionDir, '.venv', 'bin', 'python');
        const grouped = { 'z-image': [], flux: [] };
        for (const beat of diffusionBeats) {
          grouped[resolveLocalImageModel(beat, storyboard, opts)].push(beat);
        }

        for (const modelKey of ['z-image', 'flux']) {
          const modelBeats = grouped[modelKey];
          if (!modelBeats || modelBeats.length === 0) continue;

          const isZImage = modelKey === 'z-image';
          const workerScript = path.join(WORKERS_DIR, isZImage ? 'z_image_worker.py' : 'flux_klein_worker.py');
          const jobsPath = path.join(imagesDir, `_${modelKey}_jobs.json`);
          const jobs = modelBeats.map((beat, idx) => ({
            id: beat.id,
            prompt: buildBeatDiffusionPrompt(storyboard, beat),
            negativePrompt: beat.negativePrompt || null,
            referenceImages: (beat.referenceImages || [])
              .map((r) => (path.isAbsolute(r) ? r : path.join(projectDir, r)))
              .filter((p) => fs.existsSync(p)),
            width,
            height,
            steps: beat.steps || (isZImage ? 8 : 4),
            guidanceScale: beat.guidanceScale !== undefined ? beat.guidanceScale : (isZImage ? 0.0 : 1.0),
            strength: beat.strength !== undefined ? beat.strength : 0.68,
            seed: beatSeed(beat, idx, 1000),
            outPath: path.join(imagesDir, `beat-${beat.id}.png`),
            force: true,
          }));
          const batchSize = Math.max(
            1,
            Number(
              isZImage
                ? (process.env.FEED_VIDEO_ZIMAGE_BATCH_SIZE || 12)
                : (process.env.FEED_VIDEO_FLUX_BATCH_SIZE || 12)
            )
          );
          const cooldownArg = isZImage
            ? (process.env.ZIMAGE_COOLDOWN_SEC || '6.0')
            : (process.env.FLUX_COOLDOWN_SEC || '6.0');

          for (let bStart = 0; bStart < jobs.length; bStart += batchSize) {
            const chunk = jobs.slice(bStart, bStart + batchSize);
            await waitForGpuCooldown(`${modelKey} batch ${Math.floor(bStart / batchSize) + 1}`, {
              minPauseSec: bStart === 0 ? 0 : 20,
              targetTempC: 56,
              maxWaitSec: 120,
              onEvent: emitEvent,
            });
            fs.writeFileSync(jobsPath, JSON.stringify(chunk, null, 2));
            await runBin(pyBin, [
              workerScript, '--jobs', jobsPath,
              '--cooldown-sec', cooldownArg,
              ...workerThrottleArgs(),
            ], { streamLogs: true });
            if (fs.existsSync(jobsPath)) fs.unlinkSync(jobsPath);
          }
        }
      } else {
        await mapPool(diffusionBeats, 3, (beat) => generateBeatImageGemini(projectDir, storyboard, beat, imagesDir, opts));
      }

      for (const beat of diffusionBeats) {
        const outPng = path.join(imagesDir, `beat-${beat.id}.png`);
        if (beat.graphicOverlay && !beat.heroVideo && beat.layout !== 'hero_host') {
          await applyEditorialStamp(outPng, beat.graphicOverlay, beat.stampColor || storyboard.accentColor || '#D4A657');
        }
        emitEvent('beat', { stage: 'images', beatId: beat.id, status: 'done' });
      }
    }
  }
  emitEvent('stage', { stage: 'images', status: 'done' });
}

// ---------------------------------------------------------------------------
// Stage 5: Hero Video Clips (LTX-Video 2B Distilled OR Gemini Omni 1.2 Flash)
// ---------------------------------------------------------------------------
async function runStageClips(projectDir, storyboard, opts) {
  if (opts.noClips) {
    emitEvent('stage', { stage: 'clips', status: 'skipped' });
    return;
  }
  const heroes = storyboard.beats.filter((b) => b.heroVideo && (!opts.only || opts.only.has(b.id)));
  if (heroes.length === 0) {
    emitEvent('stage', { stage: 'clips', status: 'skipped' });
    return;
  }
  const backend = resolveBackend('video', storyboard, opts);
  emitEvent('stage', { stage: 'clips', status: 'running', total: heroes.length, backend });
  const clipsDir = path.join(projectDir, 'clips');
  fs.mkdirSync(clipsDir, { recursive: true });
  const width = storyboard.aspectRatio === '16:9' ? 896 : 512;
  const height = storyboard.aspectRatio === '16:9' ? 512 : 896;

  const uncached = heroes.filter((b) => opts.force || !fs.existsSync(path.join(clipsDir, `beat-${b.id}.mp4`)));
  if (uncached.length > 0) {
    if (backend === 'local') {
      const pyBin = path.join(opts.localDiffusionDir, '.venv', 'bin', 'python');
      const workerScript = path.join(WORKERS_DIR, 'ltx_video_worker.py');
      const jobsPath = path.join(clipsDir, '_ltx_jobs.json');
      const jobs = uncached.map((beat, idx) => ({
        id: beat.id,
        imagePath: path.join(projectDir, 'images', `beat-${beat.id}.png`),
        prompt: `${beat.motionPrompt || beat.visualPrompt} Smooth continuous documentary camera movement, natural motion.`,
        width,
        height,
        fps: 24,
        durationSec: 4.0,
        seed: beatSeed(beat, idx, 2000),
        outPath: path.join(clipsDir, `beat-${beat.id}.mp4`),
        force: true,
      }));
      const batchSize = Math.max(1, Number(process.env.FEED_VIDEO_LTX_BATCH_SIZE || 3));
      for (let bStart = 0; bStart < jobs.length; bStart += batchSize) {
        const chunk = jobs.slice(bStart, bStart + batchSize);
        await waitForGpuCooldown(`ltx batch ${Math.floor(bStart / batchSize) + 1}`, {
          minPauseSec: bStart === 0 ? 0 : 25,
          targetTempC: 55,
          maxWaitSec: 150,
          onEvent: emitEvent,
        });
        fs.writeFileSync(jobsPath, JSON.stringify(chunk, null, 2));
        await runBin(pyBin, [
          workerScript, '--jobs', jobsPath,
          '--block-sleep-ms', process.env.LTX_BLOCK_SLEEP_MS || '28',
          '--cooldown-sec', process.env.LTX_COOLDOWN_SEC || '25',
          ...workerThrottleArgs(),
        ], { streamLogs: true });
        if (fs.existsSync(jobsPath)) fs.unlinkSync(jobsPath);
      }
      for (const b of uncached) emitEvent('beat', { stage: 'clips', beatId: b.id, status: 'done' });
    } else {
      await mapPool(uncached, 2, async (beat) => {
        await generateHeroClipGemini(projectDir, storyboard, beat, clipsDir, { force: opts.force, probeMedia });
        emitEvent('beat', { stage: 'clips', beatId: beat.id, status: 'done' });
      });
    }
  }
  emitEvent('stage', { stage: 'clips', status: 'done' });
}

// ---------------------------------------------------------------------------
// Stage 6: Instrumental Music Underscore (ACE-Step 1.5 OR Lyria 3.5)
// ---------------------------------------------------------------------------
async function runStageMusic(projectDir, storyboard, opts) {
  if (opts.noMusic) {
    emitEvent('stage', { stage: 'music', status: 'skipped' });
    return;
  }
  const backend = resolveBackend('music', storyboard, opts);
  emitEvent('stage', { stage: 'music', status: 'running', backend });
  const musicDir = path.join(projectDir, 'music');
  fs.mkdirSync(musicDir, { recursive: true });
  const outAudio = path.join(musicDir, 'underscore.mp3');

  if (!opts.force && fs.existsSync(outAudio) && fs.statSync(outAudio).size > 0) {
    emitEvent('stage', { stage: 'music', status: 'done', cached: true });
    return;
  }

  if (backend === 'local') {
    let targetDur = 180;
    const durPath = path.join(projectDir, 'audio', 'durations.json');
    if (fs.existsSync(durPath)) {
      const dj = JSON.parse(fs.readFileSync(durPath, 'utf8'));
      if (dj.totalSpeechWithPausesSec) targetDur = Math.min(420, Math.max(60, Math.ceil(dj.totalSpeechWithPausesSec + 10)));
    }
    await runBin(path.join(opts.acestepDir, '.venv', 'bin', 'python'), [
      path.join(WORKERS_DIR, 'acestep_music_worker.py'),
      '--prompt', storyboard.musicPrompt || 'Minimalist cinematic documentary instrumental underscore, warm piano and strings, no vocals',
      '--duration', String(targetDur),
      '--project-root', opts.acestepDir,
      '--ffmpeg', FFMPEG_BIN,
      '--out', outAudio,
    ], { cwd: opts.acestepDir, streamLogs: true });
  } else {
    await generateMusicGemini(storyboard, musicDir, outAudio, { runBin, probeMedia, ffmpegBin: FFMPEG_BIN });
  }
  emitEvent('stage', { stage: 'music', status: 'done' });
}

// ---------------------------------------------------------------------------
// Stage 7: FFmpeg Cinema Mastering (9:16 or 16:9 + PiP + Captions + Audio Master)
// ---------------------------------------------------------------------------
function formatAssTime(sec) {
  const s = Math.max(0, sec);
  const h = Math.floor(s / 3600);
  const m = Math.floor((s % 3600) / 60);
  const rem = s % 60;
  const whole = Math.floor(rem);
  const cs = Math.min(99, Math.round((rem - whole) * 100));
  return `${h}:${String(m).padStart(2, '0')}:${String(whole).padStart(2, '0')}.${String(cs).padStart(2, '0')}`;
}

function splitIntoCaptionChunks(text, maxChars = 34) {
  const sentences = text.replace(/—/g, ' — ').split(/(?<=[.!?—:;])\s+/).map((s) => s.trim()).filter(Boolean);
  const chunks = [];
  for (const sent of sentences) {
    if (sent.length <= maxChars * 1.65) { chunks.push(sent); continue; }
    const words = sent.split(/\s+/);
    const numParts = Math.ceil(sent.length / (maxChars * 1.45));
    const perPart = Math.ceil(words.length / numParts);
    for (let i = 0; i < words.length; i += perPart) chunks.push(words.slice(i, i + perPart).join(' '));
  }
  return chunks;
}

function buildAssSubtitles(beatTimings, width, height) {
  const isLandscape = width > height;
  const pipMarginV = isLandscape ? 80 : 775;
  const heroMarginV = isLandscape ? 80 : 470;
  const fullMarginV = isLandscape ? 80 : 315;
  const header = `[Script Info]
ScriptType: v4.00+
PlayResX: ${width}
PlayResY: ${height}
WrapStyle: 2
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: CaptionPip,DejaVu Sans,46,&H00F8F4EA,&H000000FF,&H000A0C12,&H88000000,1,0,0,0,100,100,0.4,0,1,3.2,2.2,2,74,74,${pipMarginV},1
Style: CaptionHero,DejaVu Sans,48,&H00F8F4EA,&H000000FF,&H000A0C12,&H88000000,1,0,0,0,100,100,0.4,0,1,3.2,2.2,2,76,76,${heroMarginV},1
Style: CaptionFull,DejaVu Sans,48,&H00F8F4EA,&H000000FF,&H000A0C12,&H88000000,1,0,0,0,100,100,0.4,0,1,3.2,2.2,2,78,78,${fullMarginV},1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
`;
  const events = [];
  for (const item of beatTimings) {
    const { beat, startSec, speechDurationSec, wordTimings } = item;
    const styleName = beat.layout === 'pip' ? 'CaptionPip' : beat.layout === 'hero_host' ? 'CaptionHero' : 'CaptionFull';
    const chunks = splitIntoCaptionChunks(beat.spokenText, isLandscape ? 46 : 34);
    if (Array.isArray(wordTimings) && wordTimings.length > 0) {
      let wIdx = 0;
      for (let i = 0; i < chunks.length; i++) {
        const wc = chunks[i].trim().split(/\s+/).filter(Boolean).length;
        const firstW = wordTimings[Math.min(wIdx, wordTimings.length - 1)];
        const lastIdx = i === chunks.length - 1 ? wordTimings.length - 1 : Math.min(wordTimings.length - 1, wIdx + Math.max(1, wc) - 1);
        const lastW = wordTimings[lastIdx];
        wIdx = lastIdx + 1;
        const cStart = startSec + firstW.startSec;
        const cEnd = Math.max(cStart + 0.15, startSec + lastW.endSec);
        const formatted = wrapTextLines(chunks[i], isLandscape ? 44 : 32).join('\\N');
        events.push(`Dialogue: 0,${formatAssTime(cStart)},${formatAssTime(cEnd)},${styleName},,0,0,0,,{\\fad(90,90)}${formatted}`);
      }
    } else {
      const weights = chunks.map((c) => Math.max(8, c.replace(/[^a-zA-Z0-9]/g, '').length));
      const totalW = weights.reduce((a, b) => a + b, 0);
      let cursor = startSec;
      for (let i = 0; i < chunks.length; i++) {
        const cStart = cursor;
        const cEnd = i === chunks.length - 1 ? startSec + speechDurationSec : cursor + (weights[i] / totalW) * speechDurationSec;
        cursor = cEnd;
        const formatted = wrapTextLines(chunks[i], isLandscape ? 44 : 32).join('\\N');
        events.push(`Dialogue: 0,${formatAssTime(cStart)},${formatAssTime(cEnd)},${styleName},,0,0,0,,{\\fad(90,90)}${formatted}`);
      }
    }
  }
  return header + events.join('\n') + '\n';
}

async function createTitleOrEndCard(bgImagePath, { kicker, headline, subtitle, accentColor, width, height }, outPath) {
  const bg = await sharp(bgImagePath).resize(width, height, { fit: 'cover' }).blur(14).modulate({ brightness: 0.34, saturation: 0.85 }).toBuffer();
  const titleLines = wrapTextLines(headline, width > height ? 28 : 18).slice(0, 3);
  const subLines = wrapTextLines(subtitle, width > height ? 46 : 34).slice(0, 3);
  const cy = Math.round(height * 0.45);
  const titleSvg = titleLines.map((l, i) => `<text x="${width / 2}" y="${cy + i * 76}" text-anchor="middle" font-family="DejaVu Serif, Georgia, serif" font-size="62" font-weight="700" fill="#FAF7F0">${escapeXml(l)}</text>`).join('');
  const subY = cy + titleLines.length * 76 + 38;
  const subSvg = subLines.map((l, i) => `<text x="${width / 2}" y="${subY + i * 44}" text-anchor="middle" font-family="DejaVu Sans, Arial, sans-serif" font-size="32" fill="#E8DFCE">${escapeXml(l)}</text>`).join('');
  const svg = Buffer.from(`
    <svg width="${width}" height="${height}" xmlns="http://www.w3.org/2000/svg">
      <text x="${width / 2}" y="${cy - 86}" text-anchor="middle" font-family="DejaVu Sans, Arial, sans-serif" font-size="24" font-weight="700" fill="${accentColor}" letter-spacing="6">${escapeXml(kicker)}</text>
      ${titleSvg}
      <line x1="${width / 2 - 110}" y1="${subY - 38}" x2="${width / 2 + 110}" y2="${subY - 38}" stroke="${accentColor}" stroke-width="3"/>
      ${subSvg}
    </svg>
  `);
  await sharp(bg).composite([{ input: svg, top: 0, left: 0 }]).png({ compressionLevel: 6 }).toFile(outPath);
}

async function createCardAssets(renderDir, prefix, width, height, cardW, cardH, cardX, cardY, radius, borderColor) {
  const maskPath = path.join(renderDir, `${prefix}-mask.png`);
  const framePath = path.join(renderDir, `${prefix}-frame.png`);
  await sharp(Buffer.from(`<svg width="${cardW}" height="${cardH}" xmlns="http://www.w3.org/2000/svg"><rect x="0" y="0" width="${cardW}" height="${cardH}" rx="${radius}" ry="${radius}" fill="white"/></svg>`)).png().toFile(maskPath);
  await sharp(Buffer.from(`<svg width="${width}" height="${height}" xmlns="http://www.w3.org/2000/svg"><rect x="${cardX}" y="${cardY}" width="${cardW}" height="${cardH}" rx="${radius}" ry="${radius}" fill="none" stroke="${borderColor}" stroke-width="3.5" stroke-opacity="0.9"/></svg>`)).png().toFile(framePath);
  return { maskPath, framePath, cardW, cardH, cardX, cardY };
}

async function renderStillSegment(imagePath, outPath, durationSec, motion, width, height, fps) {
  const frames = Math.max(1, Math.round(durationSec * fps));
  if (motion === 'static' || motion === 'none') {
    const extraLoops = Math.max(0, frames - 1);
    const vf = `scale=${width}:${height}:force_original_aspect_ratio=increase,crop=${width}:${height},setsar=1,loop=loop=${extraLoops}:size=1:start=0,setpts=N/(${fps}*TB),format=yuv420p`;
    await runBin(FFMPEG_BIN, [
      '-y', '-i', imagePath, '-vf', vf, '-t', durationSec.toFixed(3), '-r', String(fps),
      '-video_track_timescale', '30000', '-c:v', 'libx264', '-preset', 'medium', '-crf', '18', '-pix_fmt', 'yuv420p', '-an', outPath,
    ]);
    return;
  }
  const upW = width * 2;
  const upH = height * 2;
  const step = (0.10 / frames).toFixed(7);
  const zExpr = motion === 'pull_back' ? `max(1.10-${step}*on,1.0)` : `min(zoom+${step},1.10)`;
  const kb = `scale=${upW}:${upH}:force_original_aspect_ratio=increase,crop=${upW}:${upH},zoompan=z='${zExpr}':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':d=${frames}:s=${width}x${height}:fps=${fps},setsar=1,vignette=angle=PI/5,format=yuv420p`;
  await runBin(FFMPEG_BIN, [
    '-y', '-i', imagePath, '-vf', kb, '-t', durationSec.toFixed(3), '-r', String(fps),
    '-video_track_timescale', '30000', '-c:v', 'libx264', '-preset', 'medium', '-crf', '18', '-pix_fmt', 'yuv420p', '-an', outPath,
  ]);
}

async function renderHeroBgSegment(clipPath, outPath, targetDur, width, height, fps) {
  const clipDur = (await probeMedia(clipPath)).duration || 4;
  const slowFactor = 1.22;
  const partADur = Math.min(targetDur, clipDur * slowFactor);
  if (partADur >= targetDur - 0.1) {
    await runBin(FFMPEG_BIN, [
      '-y', '-i', clipPath,
      '-vf', `scale=${width}:${height}:force_original_aspect_ratio=increase:flags=lanczos,crop=${width}:${height},unsharp=3:3:0.35:3:3:0.0,setsar=1,setpts=${(targetDur / clipDur).toFixed(5)}*PTS,fps=${fps},vignette=angle=PI/5,format=yuv420p`,
      '-t', targetDur.toFixed(3), '-r', String(fps), '-video_track_timescale', '30000',
      '-c:v', 'libx264', '-preset', 'medium', '-crf', '18', '-pix_fmt', 'yuv420p', '-an', outPath,
    ]);
    return;
  }
  const tmpA = outPath.replace(/\.mp4$/, '_a.mp4');
  const tmpLast = outPath.replace(/\.mp4$/, '_last.png');
  const tmpB = outPath.replace(/\.mp4$/, '_b.mp4');
  const xfade = 0.45;
  await runBin(FFMPEG_BIN, [
    '-y', '-i', clipPath,
    '-vf', `scale=${width}:${height}:force_original_aspect_ratio=increase:flags=lanczos,crop=${width}:${height},unsharp=3:3:0.35:3:3:0.0,setsar=1,setpts=${slowFactor}*PTS,fps=${fps},vignette=angle=PI/5,format=yuv420p`,
    '-t', partADur.toFixed(3), '-r', String(fps), '-video_track_timescale', '30000',
    '-c:v', 'libx264', '-preset', 'medium', '-crf', '18', '-pix_fmt', 'yuv420p', '-an', tmpA,
  ]);
  await runBin(FFMPEG_BIN, ['-y', '-sseof', '-0.1', '-i', clipPath, '-vframes', '1', tmpLast]);
  await renderStillSegment(tmpLast, tmpB, Math.max(1, targetDur - partADur + xfade), 'push_in', width, height, fps);
  await xfadeBatch([tmpA, tmpB], outPath, xfade, fps);
  for (const f of [tmpA, tmpLast, tmpB]) if (fs.existsSync(f)) fs.unlinkSync(f);
}

async function overlayCard(bgMp4, hostMp4, card, outPath, hostStartSec, durSec, fps) {
  // Afro-safe top-biased crop (/12) keeps headroom clean in both 1:1 and 3:4 talking-head cards
  const filter = [
    `[1:v]fps=${fps},scale=${card.cardW}:${card.cardH}:force_original_aspect_ratio=increase,crop=${card.cardW}:${card.cardH}:(iw-${card.cardW})/2:max(0\\,(ih-${card.cardH})/12),setsar=1,unsharp=3:3:0.35:3:3:0.0,format=rgba[hr]`,
    `[2:v]format=gray[m]`,
    `[hr][m]alphamerge[hround]`,
    `[0:v][hround]overlay=${card.cardX}:${card.cardY}:shortest=0:eof_action=repeat[wc]`,
    `[wc][3:v]overlay=0:0:eof_action=repeat,format=yuv420p[v]`,
  ].join(';');
  await runBin(FFMPEG_BIN, [
    '-y', '-i', bgMp4, '-ss', hostStartSec.toFixed(3), '-i', hostMp4,
    '-loop', '1', '-i', card.maskPath, '-i', card.framePath,
    '-filter_complex', filter, '-map', '[v]', '-t', durSec.toFixed(3), '-r', String(fps),
    '-video_track_timescale', '30000', '-c:v', 'libx264', '-preset', 'medium', '-crf', '18', '-pix_fmt', 'yuv420p', '-an', outPath,
  ]);
}

async function xfadeBatch(segPaths, outPath, xfadeSec, fps) {
  if (segPaths.length === 1) { fs.copyFileSync(segPaths[0], outPath); return; }
  const durs = [];
  for (const p of segPaths) durs.push((await probeMedia(p)).duration);
  const args = ['-y'];
  for (const p of segPaths) args.push('-i', p);
  const parts = segPaths.map((_, i) => `[${i}:v]settb=1/30000,fps=${fps}[in${i}]`);
  let prev = '[in0]';
  let cum = durs[0];
  for (let i = 1; i < segPaths.length; i++) {
    const off = Math.max(0.05, cum - xfadeSec);
    const out = i === segPaths.length - 1 ? '[vout]' : `[vx${i}]`;
    parts.push(`${prev}[in${i}]xfade=transition=fade:duration=${xfadeSec.toFixed(3)}:offset=${off.toFixed(3)}${out}`);
    prev = out;
    cum = off + durs[i];
  }
  args.push('-filter_complex', parts.join(';'), '-map', '[vout]', '-r', String(fps), '-video_track_timescale', '30000',
    '-c:v', 'libx264', '-preset', 'medium', '-crf', '18', '-pix_fmt', 'yuv420p', '-an', outPath);
  await runBin(FFMPEG_BIN, args);
}

async function runStageRender(projectDir, storyboard, opts) {
  emitEvent('stage', { stage: 'render', status: 'running' });
  const width = storyboard.width || 1080;
  const height = storyboard.height || 1920;
  const fps = storyboard.fps || 30;
  const xfadeSec = storyboard.xfadeSec !== undefined ? Number(storyboard.xfadeSec) : 0.25;
  const titleDurSec = storyboard.titleDurSec !== undefined ? Math.max(0, Number(storyboard.titleDurSec)) : 0;
  const endDurSec = storyboard.endDurSec !== undefined ? Math.max(0.5, Number(storyboard.endDurSec)) : 3.6;

  const renderDir = path.join(projectDir, 'render');
  const segDir = path.join(renderDir, 'segments');
  fs.mkdirSync(segDir, { recursive: true });
  const thDir = path.join(projectDir, 'talking-head');
  const contHost = path.join(thDir, 'host-continuous.mp4');

  const beatTimings = [];
  let cursor = titleDurSec;
  let speechOff = 0;
  for (const beat of storyboard.beats) {
    const meta = JSON.parse(fs.readFileSync(path.join(projectDir, 'audio', `beat-${beat.id}.json`), 'utf8'));
    const clipPath = path.join(projectDir, 'clips', `beat-${beat.id}.mp4`);
    const perBeatHost = path.join(thDir, `beat-${beat.id}.mp4`);
    const hasPerBeat = fs.existsSync(perBeatHost);
    const hasAnyHost = hasPerBeat || fs.existsSync(contHost);
    beatTimings.push({
      beat,
      imgPath: path.join(projectDir, 'images', `beat-${beat.id}.png`),
      clipPath: beat.heroVideo && fs.existsSync(clipPath) ? clipPath : null,
      hostMp4: hasPerBeat ? perBeatHost : (fs.existsSync(contHost) ? contHost : null),
      hostStartSec: hasPerBeat ? 0 : speechOff,
      hasHost: hasAnyHost && !opts.noTalkingHead && storyboard.talkingHeadEngine !== 'none',
      startSec: cursor,
      speechDurationSec: meta.speechDurationSec,
      totalDurationSec: meta.totalDurationSec,
      wordTimings: meta.wordTimings || null,
    });
    cursor += meta.totalDurationSec;
    speechOff += meta.totalDurationSec;
  }

  const accent = storyboard.accentColor || '#D4A657';
  const endPng = path.join(renderDir, 'end.png');
  await createTitleOrEndCard(beatTimings[beatTimings.length - 1].imgPath, {
    kicker: storyboard.endMeta || 'ARTICLE-TO-VIDEO', headline: storyboard.endHeadline || 'STAY CURIOUS.', subtitle: storyboard.endTagline || '', accentColor: accent, width, height,
  }, endPng);

  const isLandscape = width > height;
  const pipCard = await createCardAssets(renderDir, 'pip', width, height, isLandscape ? 320 : 380, isLandscape ? 360 : 475, 58, isLandscape ? height - 420 : 1190, 28, accent);
  const heroCard = await createCardAssets(renderDir, 'hero', width, height, isLandscape ? 640 : 820, isLandscape ? 640 : 820, Math.round((width - (isLandscape ? 640 : 820)) / 2), isLandscape ? 180 : 390, 36, accent);

  const allSegs = [];
  if (titleDurSec > 0) {
    const titlePng = path.join(renderDir, 'title.png');
    await createTitleOrEndCard(beatTimings[0].imgPath, {
      kicker: storyboard.kicker || 'VIDEO ESSAY', headline: storyboard.title, subtitle: storyboard.subtitle || '', accentColor: accent, width, height,
    }, titlePng);
    const titleSeg = path.join(segDir, 'seg-00-title.mp4');
    await renderStillSegment(titlePng, titleSeg, titleDurSec + xfadeSec, 'push_in', width, height, fps);
    allSegs.push(titleSeg);
  }

  for (const item of beatTimings) {
    const segPath = path.join(segDir, `seg-${item.beat.id}.mp4`);
    const segDur = item.totalDurationSec + xfadeSec;
    const layout = item.hasHost ? (item.beat.layout || 'pip') : 'visual_only';
    const bgTmp = path.join(segDir, `_bg-${item.beat.id}.mp4`);

    if (layout === 'visual_only') {
      const motion = item.beat.cameraMotion || (isEditorialGraphicBeat(item.beat) ? 'static' : 'push_in');
      if (item.clipPath) await renderHeroBgSegment(item.clipPath, segPath, segDur, width, height, fps);
      else await renderStillSegment(item.imgPath, segPath, segDur, motion, width, height, fps);
    } else if (layout === 'hero_host') {
      await renderStillSegment(item.imgPath, bgTmp, segDur, 'push_in', width, height, fps);
      await overlayCard(bgTmp, item.hostMp4, heroCard, segPath, item.hostStartSec, segDur, fps);
      if (fs.existsSync(bgTmp)) fs.unlinkSync(bgTmp);
    } else {
      if (item.clipPath) await renderHeroBgSegment(item.clipPath, bgTmp, segDur, width, height, fps);
      else await renderStillSegment(item.imgPath, bgTmp, segDur, item.beat.cameraMotion || 'push_in', width, height, fps);
      await overlayCard(bgTmp, item.hostMp4, pipCard, segPath, item.hostStartSec, segDur, fps);
      if (fs.existsSync(bgTmp)) fs.unlinkSync(bgTmp);
    }
    allSegs.push(segPath);
    emitEvent('beat', { stage: 'render', beatId: item.beat.id, status: 'done' });
  }

  const endSeg = path.join(segDir, 'seg-99-end.mp4');
  await renderStillSegment(endPng, endSeg, endDurSec, 'pull_back', width, height, fps);
  allSegs.push(endSeg);

  const stitchedSilent = path.join(renderDir, 'stitched-silent.mp4');
  const batches = [];
  for (let i = 0; i < allSegs.length; i += 6) {
    const bp = path.join(renderDir, `batch-${batches.length}.mp4`);
    await xfadeBatch(allSegs.slice(i, i + 6), bp, xfadeSec, fps);
    batches.push(bp);
  }
  await xfadeBatch(batches, stitchedSilent, xfadeSec, fps);

  const assPath = path.join(renderDir, 'captions.ass');
  fs.writeFileSync(assPath, buildAssSubtitles(beatTimings, width, height));

  const voiceCont = path.join(projectDir, 'audio', 'voice-speech-continuous.wav');
  const voiceDelayed = path.join(renderDir, 'voice-delayed.wav');
  const totalDur = (await probeMedia(stitchedSilent)).duration;
  const delayMs = Math.round(titleDurSec * 1000);
  const voiceFilter = delayMs > 0
    ? `adelay=${delayMs}|${delayMs},apad=whole_dur=${totalDur.toFixed(3)}`
    : `apad=whole_dur=${totalDur.toFixed(3)}`;
  await runBin(FFMPEG_BIN, [
    '-y', '-i', voiceCont,
    '-af', voiceFilter,
    '-ar', '48000', '-ac', '2', '-c:a', 'pcm_s16le', voiceDelayed,
  ]);

  const musicFile = path.join(projectDir, 'music', 'underscore.mp3');
  const masteredAudio = path.join(renderDir, 'master-audio.m4a');
  if (!opts.noMusic && fs.existsSync(musicFile)) {
    const fadeOut = Math.max(1, totalDur - 2.4);
    await runBin(FFMPEG_BIN, [
      '-y', '-i', voiceDelayed, '-stream_loop', '-1', '-i', musicFile,
      '-filter_complex', [
        '[0:a]asplit=2[vmain][vsc]',
        `[1:a]atrim=0:${totalDur.toFixed(3)},highpass=f=45,lowpass=f=8500,volume=0.20,afade=t=in:st=0:d=1.8,afade=t=out:st=${fadeOut.toFixed(3)}:d=2.4[mpre]`,
        '[mpre][vsc]sidechaincompress=threshold=0.022:ratio=6.5:attack=35:release=380:makeup=1[mduck]',
        '[vmain][mduck]amix=inputs=2:duration=first:dropout_transition=2:normalize=0,loudnorm=I=-15:TP=-1.5:LRA=11[aout]',
      ].join(';'),
      '-map', '[aout]', '-c:a', 'aac', '-b:a', '192k', '-ar', '48000', masteredAudio,
    ]);
  } else {
    await runBin(FFMPEG_BIN, [
      '-y', '-i', voiceDelayed, '-af', 'loudnorm=I=-15:TP=-1.5:LRA=11',
      '-c:a', 'aac', '-b:a', '192k', '-ar', '48000', masteredAudio,
    ]);
  }

  const finalMp4 = path.join(projectDir, 'final.mp4');
  const escapedAss = assPath.replace(/\\/g, '/').replace(/:/g, '\\:').replace(/'/g, "\\'");
  const fadeInDur = titleDurSec > 0 ? 0.45 : 0.2;
  await runBin(FFMPEG_ASS, [
    '-y', '-i', stitchedSilent, '-i', masteredAudio,
    '-vf', `fade=t=in:st=0:d=${fadeInDur},ass='${escapedAss}'`,
    '-map', '0:v:0', '-map', '1:a:0',
    '-c:v', 'libx264', '-preset', 'medium', '-crf', '18', '-pix_fmt', 'yuv420p',
    '-c:a', 'copy', '-movflags', '+faststart', '-shortest', finalMp4,
  ]);

  const fp = await probeMedia(finalMp4);
  const sizeMb = Number((fs.statSync(finalMp4).size / (1024 * 1024)).toFixed(1));
  console.log(`\n🎉 FINAL VIDEO READY: ${finalMp4} (${fp.width}x${fp.height}, ${fp.duration.toFixed(1)}s, ${sizeMb} MB)`);
  emitEvent('stage', { stage: 'render', status: 'done', finalMp4, width: fp.width, height: fp.height, durationSec: fp.duration, sizeMb });
}

async function main() {
  const opts = parseArgs(process.argv);
  let projectDir = opts.dir;
  if (opts.url || opts.file || opts.text || opts.stage === 'ingest') {
    projectDir = await runStageIngest(opts);
    if (opts.stage === 'ingest') return;
  }
  if (!projectDir) {
    throw new Error('Provide --url <url>, --file <path>, --text "<text>", or --dir <project-dir>');
  }
  const storyboard = JSON.parse(fs.readFileSync(path.join(projectDir, 'storyboard.json'), 'utf8'));
  const validStages = ['ingest', 'voice', 'portrait', 'audio', 'talking-head', 'images', 'clips', 'music', 'render', 'all'];
  if (!validStages.includes(opts.stage)) {
    throw new Error(`Invalid --stage "${opts.stage}". Expected one of: ${validStages.join(', ')}`);
  }

  const run = (s) => opts.stage === 'all' || opts.stage === s;
  const hasAttachedAudio = !opts.regenerateAudio && Boolean(opts.audio || (storyboard.attachedAudioPath && fs.existsSync(storyboard.attachedAudioPath)));
  const usesLocalGpu =
    (run('portrait') && resolveBackend('portrait', storyboard, opts) === 'local') ||
    (run('audio') && resolveBackend('tts', storyboard, opts) === 'local' && !hasAttachedAudio) ||
    (run('talking-head') && ['flashhead', 'ditto'].includes(resolveTalkingHeadEngine(storyboard, opts))) ||
    (run('images') && resolveBackend('image', storyboard, opts) === 'local') ||
    (run('clips') && !opts.noClips && resolveBackend('video', storyboard, opts) === 'local') ||
    (run('music') && !opts.noMusic && resolveBackend('music', storyboard, opts) === 'local');

  if (run('voice')) await ensureVoice(projectDir, storyboard, opts);

  if (usesLocalGpu) {
    await acquireScopedGpuCap(projectDir, { gpuProfile: opts.gpuProfile, workersDir: WORKERS_DIR });
  }
  try {
    if (run('portrait')) await runStagePortrait(projectDir, storyboard, opts);
    if (run('audio')) {
      await runStageAudio(projectDir, storyboard, opts);
      if (usesLocalGpu && opts.stage === 'all') {
        await waitForGpuCooldown('audio', { minPauseSec: 8, targetTempC: 56, onEvent: emitEvent });
      }
    }
    if (run('talking-head')) {
      await runStageTalkingHead(projectDir, storyboard, opts);
      if (usesLocalGpu && opts.stage === 'all') {
        await waitForGpuCooldown('talking-head', { minPauseSec: 25, targetTempC: 55, onEvent: emitEvent });
      }
    }
    if (run('images')) {
      await runStageImages(projectDir, storyboard, opts);
      if (usesLocalGpu && opts.stage === 'all') {
        await waitForGpuCooldown('images', { minPauseSec: 25, targetTempC: 55, onEvent: emitEvent });
      }
    }
    if (run('clips')) {
      await runStageClips(projectDir, storyboard, opts);
      if (usesLocalGpu && opts.stage === 'all') {
        await waitForGpuCooldown('clips', { minPauseSec: 25, targetTempC: 55, onEvent: emitEvent });
      }
    }
    if (run('music')) await runStageMusic(projectDir, storyboard, opts);
  } finally {
    await releaseScopedGpuCap();
  }

  if (run('render')) await runStageRender(projectDir, storyboard, opts);
}

main().catch((err) => {
  emitEvent('error', { message: err?.message || String(err) });
  console.error('\n✗ Pipeline failed:', err);
  process.exit(1);
});
