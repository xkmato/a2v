#!/usr/bin/env node
/**
 * Article-to-Video Studio — Standalone Open-Source Pipeline Engine
 *
 * Converts an article URL, Markdown (.md) file, or plain text into a polished
 * 9:16 vertical or 16:9 horizontal video with 100% offline local GPU support:
 *   - Ingestion: URL (SSRF-safe readability), .md, or plain text -> storyboard.json
 *   - Audio: Reuses existing audio (--audio) via CPU Wav2Vec2 CTC forced alignment
 *            OR synthesizes locally via Qwen3-TTS 1.7B voice cloning
 *   - Portrait: Custom portrait (--portrait) OR FLUX.2-klein-4B studio portrait
 *   - Talking Head: SoulX-FlashHead lite (per-beat, block-level GPU PWM) or Ditto
 *   - Slides: FLUX.2-klein-4B 4-step editorial slides (proportional pill stamps)
 *   - Hero Clips: LTX-Video 2B Distilled I2V (DiT + VAE block-level GPU PWM)
 *   - Music: ACE-Step 1.5 local instrumental underscore
 *   - Mastering: FFmpeg 4-thread Rounded Cinema PiP + Centered Hero Host + libass
 *                word-aligned captions + sidechain ducking + EBU R128 -15 LUFS
 *
 * Emits structured `@@EVENT {...}` lines on stdout for live browser UI visualization.
 */

import fs from 'node:fs';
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
    aspect: '9:16',
    beats: 10,
    talkingHeadEngine: 'flashhead', // 'flashhead' | 'ditto' | 'none'
    noTalkingHead: false,
    noClips: false,
    noMusic: false,
    flashheadDir: process.env.FLASHHEAD_DIR || '/home/kenneth/models/SoulX-FlashHead',
    dittoDir: process.env.DITTO_DIR || '/home/kenneth/models/ditto-talkinghead',
    localDiffusionDir: process.env.LOCAL_DIFFUSION_DIR || '/home/kenneth/models/local-diffusion',
    qwenTtsDir: process.env.QWEN_TTS_DIR || '/home/kenneth/models/qwen3-tts',
    acestepDir: process.env.ACESTEP_DIR || '/home/kenneth/models/ACE-Step-1.5',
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
    else if (a === '--offline') args.offline = true;
    else if (a === '--aspect' && argv[i + 1]) args.aspect = argv[++i];
    else if (a === '--beats' && argv[i + 1]) args.beats = Number(argv[++i]) || 10;
    else if (a === '--talking-head-engine' && argv[i + 1]) args.talkingHeadEngine = argv[++i].toLowerCase();
    else if (a === '--no-talking-head') args.noTalkingHead = true;
    else if (a === '--no-clips') args.noClips = true;
    else if (a === '--no-music') args.noMusic = true;
  }
  return args;
}

function runBin(bin, args, { cwd, env, streamLogs = false } = {}) {
  const isFfmpeg = path.basename(bin).startsWith('ffmpeg');
  const finalArgs = isFfmpeg && !args.includes('-threads') ? ['-threads', '4', ...args] : args;
  const safeEnv = {
    ...process.env,
    OMP_NUM_THREADS: process.env.OMP_NUM_THREADS || '4',
    MKL_NUM_THREADS: process.env.MKL_NUM_THREADS || '4',
    ...(env || {}),
  };
  return new Promise((resolve, reject) => {
    const child = spawn(bin, finalArgs, {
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

async function waitForGpuCooldown(label, { minPauseSec = 8, targetTempC = 68, maxWaitSec = 60 } = {}) {
  emitEvent('thermal', { label, status: 'cooling', minPauseSec, targetTempC });
  const start = Date.now();
  await new Promise((r) => setTimeout(r, minPauseSec * 1000));
  while ((Date.now() - start) / 1000 < maxWaitSec) {
    try {
      const { stdout } = await runBin('nvidia-smi', ['--query-gpu=temperature.gpu', '--format=csv,noheader,nounits']);
      const temp = parseInt(stdout.trim().split('\n')[0], 10);
      if (!Number.isFinite(temp) || temp <= targetTempC) {
        console.log(`  [Thermal] GPU ready after ${label} (${Number.isFinite(temp) ? `${temp}°C` : 'ok'})`);
        emitEvent('thermal', { label, status: 'ready', tempC: temp });
        return;
      }
      console.log(`  [Thermal] Cooling GPU after ${label} (${temp}°C > ${targetTempC}°C)...`);
      await new Promise((r) => setTimeout(r, 4000));
    } catch {
      return;
    }
  }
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
    offline: opts.offline,
    talkingHeadEngine: opts.noTalkingHead ? 'none' : opts.talkingHeadEngine,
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
// Stage 1: Studio Host Portrait (Custom or FLUX.2-klein-4B)
// ---------------------------------------------------------------------------
async function runStagePortrait(projectDir, storyboard, opts) {
  if (opts.noTalkingHead || storyboard.talkingHeadEngine === 'none') {
    emitEvent('stage', { stage: 'portrait', status: 'skipped' });
    return null;
  }
  emitEvent('stage', { stage: 'portrait', status: 'running' });
  const portraitDir = path.join(projectDir, 'portrait');
  fs.mkdirSync(portraitDir, { recursive: true });
  const outPng = path.join(portraitDir, 'host-portrait.png');

  if (opts.portrait && fs.existsSync(opts.portrait)) {
    await sharp(opts.portrait).png().toFile(outPng);
  }
  if (!opts.force && fs.existsSync(outPng) && fs.statSync(outPng).size > 0) {
    const m = await sharp(outPng).metadata();
    console.log(`  [Portrait] Cached (${m.width}x${m.height})`);
    emitEvent('stage', { stage: 'portrait', status: 'done', width: m.width, height: m.height });
    return outPng;
  }

  const pyBin = path.join(opts.localDiffusionDir, '.venv', 'bin', 'python');
  const workerScript = path.join(WORKERS_DIR, 'flux_klein_worker.py');
  const jobsPath = path.join(portraitDir, '_portrait_job.json');
  fs.writeFileSync(jobsPath, JSON.stringify([{
    id: 'portrait',
    prompt: storyboard.portraitPrompt,
    width: 768,
    height: 1024,
    steps: 4,
    guidanceScale: 1.0,
    seed: 777,
    outPath: outPng,
    force: true,
  }], null, 2));

  await runBin(pyBin, [workerScript, '--jobs', jobsPath], { streamLogs: true });
  if (fs.existsSync(jobsPath)) fs.unlinkSync(jobsPath);

  const m = await sharp(outPng).metadata();
  console.log(`  ✓ [Portrait] Generated ${m.width}x${m.height}`);
  emitEvent('stage', { stage: 'portrait', status: 'done', width: m.width, height: m.height });
  return outPng;
}

// ---------------------------------------------------------------------------
// Stage 2: Audio (Reuse Attached Audio via CPU Forced Alignment OR Qwen3-TTS)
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
  emitEvent('stage', { stage: 'audio', status: 'running', total: storyboard.beats.length });
  const audioDir = path.join(projectDir, 'audio');
  fs.mkdirSync(audioDir, { recursive: true });

  const allCached = !opts.force && storyboard.beats.every((b) =>
    fs.existsSync(path.join(audioDir, `beat-${b.id}.wav`)) &&
    fs.existsSync(path.join(audioDir, `beat-${b.id}.json`))
  );

  const attachedAudio = opts.audio || storyboard.attachedAudioPath || null;

  if (allCached) {
    console.log(`  [Audio] All ${storyboard.beats.length} beat audio files cached.`);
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
  } else {
    if (!opts.refAudio || !fs.existsSync(opts.refAudio)) {
      throw new Error(
        'Qwen3-TTS voice cloning requires a reference audio WAV (--ref-audio / DEFAULT_REF_AUDIO) or provide pre-recorded narration via --audio.'
      );
    }
    const pyBin = path.join(opts.qwenTtsDir, '.venv', 'bin', 'python');
    const workerScript = path.join(WORKERS_DIR, 'qwen_tts_worker.py');
    const uncached = storyboard.beats.filter((b) =>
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
  }

  // Concatenate continuous speech WAV + durations.json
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
}

// ---------------------------------------------------------------------------
// Stage 3: Per-Beat Talking Head (SoulX-FlashHead lite w/ Block PWM or Ditto)
// ---------------------------------------------------------------------------
async function runStageTalkingHead(projectDir, storyboard, opts) {
  const engine = opts.noTalkingHead ? 'none' : (opts.talkingHeadEngine || storyboard.talkingHeadEngine || 'flashhead');
  if (engine === 'none') {
    emitEvent('stage', { stage: 'talking-head', status: 'skipped' });
    return null;
  }
  emitEvent('stage', { stage: 'talking-head', status: 'running', engine });
  const thDir = path.join(projectDir, 'talking-head');
  fs.mkdirSync(thDir, { recursive: true });
  const portraitPath = path.join(projectDir, 'portrait', 'host-portrait.png');

  const hostBeats = storyboard.beats.filter(
    (b) => (b.layout || 'pip') !== 'visual_only' && (!opts.only || opts.only.has(b.id))
  );

  if (engine === 'flashhead') {
    const fhDir = opts.flashheadDir;
    const pythonBin = path.join(fhDir, '.venv', 'bin', 'python');
    const genScript = path.join(fhDir, 'generate_video.py');
    const ckptDir = path.join(fhDir, 'models', 'SoulX-FlashHead-1_3B');
    const wav2vecDir = path.join(fhDir, 'models', 'wav2vec2-base-960h');
    const fhInputPng = path.join(thDir, 'host-portrait-flashhead.png');
    await sharp(portraitPath).resize(768, 768, { fit: 'cover', position: 'top' }).png().toFile(fhInputPng);

    const fhEnv = {
      PATH: `/usr/local/bin:${process.env.PATH}`,
      CUDA_VISIBLE_DEVICES: '0',
      OMP_NUM_THREADS: '4',
      MKL_NUM_THREADS: '4',
      FLASHHEAD_BLOCK_SLEEP_MS: process.env.FLASHHEAD_BLOCK_SLEEP_MS || '25',
      FLASHHEAD_BLOCK_SLEEP_EVERY: process.env.FLASHHEAD_BLOCK_SLEEP_EVERY || '3',
      FLASHHEAD_STEP_SLEEP_SEC: process.env.FLASHHEAD_STEP_SLEEP_SEC || '0.30',
      FLASHHEAD_COOLDOWN_EVERY: '4',
      FLASHHEAD_COOLDOWN_SEC: '1.5',
    };
    const cooldownSec = Number(process.env.FLASHHEAD_BEAT_COOLDOWN_SEC || 18);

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
        '--model_type', 'lite', '--cond_image', fhInputPng,
        '--audio_path', beat16k, '--audio_encode_mode', 'stream', '--save_file', beatMp4,
      ], { cwd: fhDir, env: fhEnv, streamLogs: true });
      if (fs.existsSync(beat16k)) fs.unlinkSync(beat16k);
      emitEvent('beat', { stage: 'talking-head', beatId: beat.id, status: 'done', index: i + 1, total: hostBeats.length });

      if (i + 1 < hostBeats.length) {
        await waitForGpuCooldown(`talking-head beat ${beat.id}`, { minPauseSec: cooldownSec, targetTempC: 62 });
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
  }
  emitEvent('stage', { stage: 'talking-head', status: 'done' });
}

// ---------------------------------------------------------------------------
// Stage 4: Editorial Slides (FLUX.2-klein-4B + Proportionally Scaled Pill Stamps)
// ---------------------------------------------------------------------------
async function applyEditorialStamp(imagePath, stampText, accentColor = '#D97706') {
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
  emitEvent('stage', { stage: 'images', status: 'running', total: storyboard.beats.length });
  const imagesDir = path.join(projectDir, 'images');
  fs.mkdirSync(imagesDir, { recursive: true });
  const width = storyboard.aspectRatio === '16:9' ? 1344 : 768;
  const height = storyboard.aspectRatio === '16:9' ? 768 : 1344;

  const uncached = storyboard.beats.filter((b) =>
    (!opts.only || opts.only.has(b.id)) &&
    (opts.force || !fs.existsSync(path.join(imagesDir, `beat-${b.id}.png`)))
  );

  if (uncached.length > 0) {
    const pyBin = path.join(opts.localDiffusionDir, '.venv', 'bin', 'python');
    const workerScript = path.join(WORKERS_DIR, 'flux_klein_worker.py');
    const jobsPath = path.join(imagesDir, '_flux_jobs.json');
    fs.writeFileSync(jobsPath, JSON.stringify(uncached.map((beat, idx) => ({
      id: beat.id,
      prompt: `${storyboard.styleBible}\n\nScene: ${beat.visualPrompt}`,
      referenceImages: (beat.referenceImages || [])
        .map((r) => (path.isAbsolute(r) ? r : path.join(projectDir, r)))
        .filter((p) => fs.existsSync(p)),
      width,
      height,
      steps: 4,
      guidanceScale: 1.0,
      seed: 1000 + Number(beat.id || idx),
      outPath: path.join(imagesDir, `beat-${beat.id}.png`),
      force: true,
    })), null, 2));

    await runBin(pyBin, [
      workerScript, '--jobs', jobsPath,
      '--cooldown-sec', process.env.FLUX_COOLDOWN_SEC || '6.0',
    ], { streamLogs: true });
    if (fs.existsSync(jobsPath)) fs.unlinkSync(jobsPath);

    for (const beat of uncached) {
      const outPng = path.join(imagesDir, `beat-${beat.id}.png`);
      if (beat.graphicOverlay && !beat.heroVideo && beat.layout !== 'hero_host') {
        await applyEditorialStamp(outPng, beat.graphicOverlay, beat.stampColor || storyboard.accentColor || '#D97706');
      }
      emitEvent('beat', { stage: 'images', beatId: beat.id, status: 'done' });
    }
  }
  emitEvent('stage', { stage: 'images', status: 'done' });
}

// ---------------------------------------------------------------------------
// Stage 5: Hero Video Clips (LTX-Video 2B Distilled w/ DiT + VAE Block PWM)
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
  emitEvent('stage', { stage: 'clips', status: 'running', total: heroes.length });
  const clipsDir = path.join(projectDir, 'clips');
  fs.mkdirSync(clipsDir, { recursive: true });
  const width = storyboard.aspectRatio === '16:9' ? 896 : 512;
  const height = storyboard.aspectRatio === '16:9' ? 512 : 896;

  const uncached = heroes.filter((b) => opts.force || !fs.existsSync(path.join(clipsDir, `beat-${b.id}.mp4`)));
  if (uncached.length > 0) {
    const pyBin = path.join(opts.localDiffusionDir, '.venv', 'bin', 'python');
    const workerScript = path.join(WORKERS_DIR, 'ltx_video_worker.py');
    const jobsPath = path.join(clipsDir, '_ltx_jobs.json');
    fs.writeFileSync(jobsPath, JSON.stringify(uncached.map((beat, idx) => ({
      id: beat.id,
      imagePath: path.join(projectDir, 'images', `beat-${beat.id}.png`),
      prompt: `${beat.motionPrompt || beat.visualPrompt} Smooth continuous documentary camera movement, natural motion.`,
      width,
      height,
      fps: 24,
      durationSec: 4.0,
      seed: 2000 + Number(beat.id || idx),
      outPath: path.join(clipsDir, `beat-${beat.id}.mp4`),
      force: true,
    })), null, 2));

    await runBin(pyBin, [
      workerScript, '--jobs', jobsPath,
      '--block-sleep-ms', process.env.LTX_BLOCK_SLEEP_MS || '28',
      '--cooldown-sec', process.env.LTX_COOLDOWN_SEC || '25',
    ], { streamLogs: true });
    if (fs.existsSync(jobsPath)) fs.unlinkSync(jobsPath);
    for (const b of uncached) emitEvent('beat', { stage: 'clips', beatId: b.id, status: 'done' });
  }
  emitEvent('stage', { stage: 'clips', status: 'done' });
}

// ---------------------------------------------------------------------------
// Stage 6: Instrumental Music Underscore (ACE-Step 1.5)
// ---------------------------------------------------------------------------
async function runStageMusic(projectDir, storyboard, opts) {
  if (opts.noMusic) {
    emitEvent('stage', { stage: 'music', status: 'skipped' });
    return;
  }
  emitEvent('stage', { stage: 'music', status: 'running' });
  const musicDir = path.join(projectDir, 'music');
  fs.mkdirSync(musicDir, { recursive: true });
  const outAudio = path.join(musicDir, 'underscore.mp3');

  if (!opts.force && fs.existsSync(outAudio) && fs.statSync(outAudio).size > 0) {
    emitEvent('stage', { stage: 'music', status: 'done', cached: true });
    return;
  }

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
  const titleLines = wrapTextLines(headline, width > height ? 28 : 20).slice(0, 3);
  const subLines = wrapTextLines(subtitle, width > height ? 46 : 34).slice(0, 3);
  const cy = Math.round(height * 0.45);
  const titleSvg = titleLines.map((l, i) => `<text x="${width / 2}" y="${cy + i * 76}" text-anchor="middle" font-family="DejaVu Serif, Georgia, serif" font-size="64" font-weight="700" fill="#FAF7F0">${escapeXml(l)}</text>`).join('');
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
  const filter = [
    `[1:v]fps=${fps},scale=${card.cardW}:${card.cardH}:force_original_aspect_ratio=increase,crop=${card.cardW}:${card.cardH}:(iw-${card.cardW})/2:max(0\\,(ih-${card.cardH})/4),setsar=1,unsharp=3:3:0.35:3:3:0.0,format=rgba[hr]`,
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
  const xfadeSec = 0.45;
  const titleDurSec = 2.6;
  const endDurSec = 3.6;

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

  const accent = storyboard.accentColor || '#D97706';
  const titlePng = path.join(renderDir, 'title.png');
  const endPng = path.join(renderDir, 'end.png');
  await createTitleOrEndCard(beatTimings[0].imgPath, {
    kicker: storyboard.kicker || 'VIDEO ESSAY', headline: storyboard.title, subtitle: storyboard.subtitle || '', accentColor: accent, width, height,
  }, titlePng);
  await createTitleOrEndCard(beatTimings[beatTimings.length - 1].imgPath, {
    kicker: storyboard.endMeta || 'ARTICLE-TO-VIDEO', headline: storyboard.endHeadline || 'THANKS FOR WATCHING', subtitle: storyboard.endTagline || '', accentColor: accent, width, height,
  }, endPng);

  const isLandscape = width > height;
  const pipCard = await createCardAssets(renderDir, 'pip', width, height, isLandscape ? 320 : 380, isLandscape ? 360 : 475, 58, isLandscape ? height - 420 : 1190, 28, accent);
  const heroCard = await createCardAssets(renderDir, 'hero', width, height, isLandscape ? 640 : 820, isLandscape ? 640 : 820, Math.round((width - (isLandscape ? 640 : 820)) / 2), isLandscape ? 180 : 390, 36, accent);

  const allSegs = [];
  const titleSeg = path.join(segDir, 'seg-00-title.mp4');
  await renderStillSegment(titlePng, titleSeg, titleDurSec + xfadeSec, 'push_in', width, height, fps);
  allSegs.push(titleSeg);

  for (const item of beatTimings) {
    const segPath = path.join(segDir, `seg-${item.beat.id}.mp4`);
    const segDur = item.totalDurationSec + xfadeSec;
    const layout = item.hasHost ? (item.beat.layout || 'pip') : 'visual_only';
    const bgTmp = path.join(segDir, `_bg-${item.beat.id}.mp4`);

    if (layout === 'visual_only') {
      if (item.clipPath) await renderHeroBgSegment(item.clipPath, segPath, segDur, width, height, fps);
      else await renderStillSegment(item.imgPath, segPath, segDur, item.beat.cameraMotion || 'push_in', width, height, fps);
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
  await runBin(FFMPEG_BIN, [
    '-y', '-i', voiceCont,
    '-af', `adelay=${Math.round(titleDurSec * 1000)}|${Math.round(titleDurSec * 1000)},apad=whole_dur=${totalDur.toFixed(3)}`,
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
  await runBin(FFMPEG_ASS, [
    '-y', '-i', stitchedSilent, '-i', masteredAudio,
    '-vf', `fade=t=in:st=0:d=0.45,ass='${escapedAss}'`,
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
  const run = (s) => opts.stage === 'all' || opts.stage === s;

  if (run('portrait')) await runStagePortrait(projectDir, storyboard, opts);
  if (run('audio')) {
    await runStageAudio(projectDir, storyboard, opts);
    if (opts.stage === 'all') await waitForGpuCooldown('audio');
  }
  if (run('talking-head')) {
    await runStageTalkingHead(projectDir, storyboard, opts);
    if (opts.stage === 'all') await waitForGpuCooldown('talking-head');
  }
  if (run('images')) {
    await runStageImages(projectDir, storyboard, opts);
    if (opts.stage === 'all') await waitForGpuCooldown('images');
  }
  if (run('clips')) {
    await runStageClips(projectDir, storyboard, opts);
    if (opts.stage === 'all') await waitForGpuCooldown('clips');
  }
  if (run('music')) await runStageMusic(projectDir, storyboard, opts);
  if (run('render')) await runStageRender(projectDir, storyboard, opts);
}

main().catch((err) => {
  emitEvent('error', { message: err?.message || String(err) });
  console.error('\n✗ Pipeline failed:', err);
  process.exit(1);
});
