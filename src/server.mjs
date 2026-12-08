#!/usr/bin/env node
/**
 * Article-to-Video Studio — Localhost Web UI & Live Pipeline Visualizer Server
 *
 * Security notes:
 * - Strictly binds to 127.0.0.1 (never 0.0.0.0).
 * - Strict CSP (no unsafe-inline / unsafe-eval), X-Frame-Options: DENY, nosniff.
 * - Allow-listed HTTP methods (GET, POST only), per-boot CSRF token validation,
 *   sliding-window rate limiting, strict path-traversal sandbox enforcement,
 *   and magic-byte validation on uploaded media files.
 * - TODO(security): This is a single-user local studio tool bound to 127.0.0.1;
 *   multi-user OAuth/MFA/RBAC and antivirus upload scanning are intentionally
 *   omitted for local offline use and must be added before any network deployment.
 */

import crypto from 'node:crypto';
import fs from 'node:fs';
import http from 'node:http';
import os from 'node:os';
import path from 'node:path';
import { spawn } from 'node:child_process';
import { fileURLToPath } from 'node:url';
import dotenv from 'dotenv';
import {
  buildOfflineStoryboard,
  fetchArticleFromUrl,
  parseMarkdownArticle,
  parsePlainTextArticle,
} from './ingest.mjs';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const ROOT_DIR = path.resolve(__dirname, '..');
const WEB_DIR = path.join(ROOT_DIR, 'web');
const OUTPUT_DIR = path.join(ROOT_DIR, 'output');
const PIPELINE_SCRIPT = path.join(__dirname, 'pipeline.mjs');

dotenv.config({ path: path.join(ROOT_DIR, '.env') });
fs.mkdirSync(OUTPUT_DIR, { recursive: true });

const HOST = '127.0.0.1';
const PORT = Math.min(65535, Math.max(1024, Number(process.env.PORT) || 4173));
const CSRF_SECRET = crypto.randomBytes(32).toString('hex');
const VALID_PROJECT_ID = /^[a-z0-9][a-z0-9_-]{1,63}$/;
const ALLOWED_ASSET_FOLDERS = new Set(['images', 'clips', 'audio', 'talking-head', 'portrait', 'music', 'render']);
const ALLOWED_STAGES = new Set(['all', 'voice', 'portrait', 'audio', 'talking-head', 'images', 'clips', 'music', 'render']);
const ALLOWED_TALKING_HEAD = new Set(['flashhead', 'ditto', 'omni', 'none']);
const ALLOWED_VARIANTS = new Set(['pro', 'lite']);
const ALLOWED_GPU_PROFILES = new Set(['auto', 'max', 'background', 'quiet']);
const ALLOWED_EXEC_MODES = new Set(['offline', 'online']);
const ALLOWED_LOCAL_IMAGE_MODELS = new Set(['z-image', 'flux']);
const MAX_JSON_BYTES = 18 * 1024 * 1024; // Allows optional base64 audio/portrait up to ~12 MB

// Active single-GPU job state (enforces strictly 1 GPU pipeline at a time)
let activeJob = null; // { projectId, stage, child, startedAt, logs: [], events: [], clients: Set<res> }
const rateBuckets = new Map();

function checkRateLimit(ip) {
  const now = Date.now();
  const windowMs = 60_000;
  const maxReqs = 180;
  const list = (rateBuckets.get(ip) || []).filter((t) => now - t < windowMs);
  list.push(now);
  rateBuckets.set(ip, list);
  return list.length <= maxReqs;
}

function setSecurityHeaders(res, { isApi = false } = {}) {
  res.setHeader(
    'Content-Security-Policy',
    "default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' blob:; media-src 'self' blob:; connect-src 'self'; object-src 'none'; frame-ancestors 'none'; base-uri 'self'; form-action 'self'"
  );
  res.setHeader('X-Content-Type-Options', 'nosniff');
  res.setHeader('X-Frame-Options', 'DENY');
  res.setHeader('Referrer-Policy', 'no-referrer');
  res.setHeader('Permissions-Policy', 'camera=(), microphone=(), geolocation=()');
  if (isApi) {
    res.setHeader('Cache-Control', 'no-store');
  }
}

function sendJson(res, status, data) {
  setSecurityHeaders(res, { isApi: true });
  res.writeHead(status, { 'Content-Type': 'application/json; charset=utf-8' });
  res.end(JSON.stringify(data));
}

function parseCookies(req) {
  const out = {};
  const raw = req.headers.cookie || '';
  for (const part of raw.split(';')) {
    const idx = part.indexOf('=');
    if (idx > 0) {
      out[part.slice(0, idx).trim()] = decodeURIComponent(part.slice(idx + 1).trim());
    }
  }
  return out;
}

function verifyCsrf(req) {
  const headerToken = String(req.headers['x-csrf-token'] || '');
  const cookieToken = String(parseCookies(req)['a2v_csrf'] || '');
  if (!headerToken || !cookieToken) return false;
  const a = Buffer.from(headerToken);
  const b = Buffer.from(CSRF_SECRET);
  const c = Buffer.from(cookieToken);
  if (a.length !== b.length || c.length !== b.length) return false;
  return crypto.timingSafeEqual(a, b) && crypto.timingSafeEqual(c, b);
}

function resolveProjectDir(projectId) {
  if (!VALID_PROJECT_ID.test(projectId)) {
    throw new Error('Invalid project ID.');
  }
  const resolved = path.resolve(OUTPUT_DIR, projectId);
  if (!resolved.startsWith(OUTPUT_DIR + path.sep)) {
    throw new Error('Path boundary violation.');
  }
  return resolved;
}

function readJsonBody(req) {
  return new Promise((resolve, reject) => {
    const chunks = [];
    let total = 0;
    req.on('data', (chunk) => {
      total += chunk.length;
      if (total > MAX_JSON_BYTES) {
        req.destroy();
        reject(new Error('Request payload too large.'));
        return;
      }
      chunks.push(chunk);
    });
    req.on('end', () => {
      try {
        const raw = Buffer.concat(chunks).toString('utf8');
        resolve(raw ? JSON.parse(raw) : {});
      } catch {
        reject(new Error('Invalid JSON payload.'));
      }
    });
    req.on('error', reject);
  });
}

function detectImageExtByMagic(buf) {
  if (buf.length < 12) return null;
  if (buf[0] === 0x89 && buf[1] === 0x50 && buf[2] === 0x4e && buf[3] === 0x47) return '.png';
  if (buf[0] === 0xff && buf[1] === 0xd8 && buf[2] === 0xff) return '.jpg';
  if (buf.toString('ascii', 0, 4) === 'RIFF' && buf.toString('ascii', 8, 12) === 'WEBP') return '.webp';
  return null;
}

function detectAudioExtByMagic(buf) {
  if (buf.length < 12) return null;
  if (buf.toString('ascii', 0, 4) === 'RIFF' && buf.toString('ascii', 8, 12) === 'WAVE') return '.wav';
  if (buf.toString('ascii', 0, 3) === 'ID3' || (buf[0] === 0xff && (buf[1] & 0xe0) === 0xe0)) return '.mp3';
  if (buf.toString('ascii', 4, 8) === 'ftyp') return '.m4a';
  if (buf.toString('ascii', 0, 4) === 'OggS') return '.ogg';
  return null;
}

function detectLocalEngines() {
  const modelsRoot = path.join(os.homedir(), 'models');
  const fhDir = process.env.FLASHHEAD_DIR || path.join(modelsRoot, 'SoulX-FlashHead');
  const dittoDir = process.env.DITTO_DIR || path.join(modelsRoot, 'ditto-talkinghead');
  const diffDir = process.env.LOCAL_DIFFUSION_DIR || path.join(modelsRoot, 'local-diffusion');
  const ttsDir = process.env.QWEN_TTS_DIR || path.join(modelsRoot, 'qwen3-tts');
  const aceDir = process.env.ACESTEP_DIR || path.join(modelsRoot, 'ACE-Step-1.5');
  return {
    flashhead: fs.existsSync(path.join(fhDir, 'models', 'SoulX-FlashHead-1_3B')),
    ditto: fs.existsSync(path.join(dittoDir, 'checkpoints', 'ditto_pytorch')),
    zImage: fs.existsSync(path.join(diffDir, '.venv', 'bin', 'python')),
    fluxKlein: fs.existsSync(path.join(diffDir, '.venv', 'bin', 'python')),
    editorialGraphics: true,
    ltxVideo: fs.existsSync(path.join(diffDir, '.venv', 'bin', 'python')),
    qwenTts: fs.existsSync(path.join(ttsDir, '.venv', 'bin', 'python')),
    aceStep: fs.existsSync(path.join(aceDir, '.venv', 'bin', 'python')),
    aligner: fs.existsSync(path.join(fhDir, 'models', 'wav2vec2-base-960h')),
    geminiApi: Boolean(process.env.GEMINI_API_KEY && process.env.GEMINI_API_KEY.trim()),
  };
}

function queryGpuTelemetry() {
  return new Promise((resolve) => {
    const proc = spawn('nvidia-smi', [
      '--query-gpu=name,temperature.gpu,power.draw,power.limit,memory.used,memory.total,clocks.sm',
      '--format=csv,noheader,nounits',
    ]);
    let out = '';
    proc.stdout.on('data', (d) => { out += d.toString(); });
    proc.on('error', () => resolve({ available: false }));
    proc.on('close', (code) => {
      if (code !== 0 || !out.trim()) return resolve({ available: false });
      const parts = out.trim().split('\n')[0].split(',').map((s) => s.trim());
      resolve({
        available: true,
        name: parts[0] || 'NVIDIA GPU',
        tempC: Number(parts[1]) || 0,
        powerW: Number(parts[2]) || 0,
        powerLimitW: Number(parts[3]) || 0,
        vramUsedMb: Number(parts[4]) || 0,
        vramTotalMb: Number(parts[5]) || 0,
        smClockMhz: Number(parts[6]) || 0,
      });
    });
  });
}

function inspectProject(projectId) {
  const dir = resolveProjectDir(projectId);
  const sbPath = path.join(dir, 'storyboard.json');
  if (!fs.existsSync(sbPath)) return null;
  const storyboard = JSON.parse(fs.readFileSync(sbPath, 'utf8'));
  const beats = (storyboard.beats || []).map((b) => {
    const audioExists = fs.existsSync(path.join(dir, 'audio', `beat-${b.id}.wav`));
    const audioMetaPath = path.join(dir, 'audio', `beat-${b.id}.json`);
    const audioMeta = fs.existsSync(audioMetaPath) ? JSON.parse(fs.readFileSync(audioMetaPath, 'utf8')) : null;
    const thExists = fs.existsSync(path.join(dir, 'talking-head', `beat-${b.id}.mp4`));
    const imgExists = fs.existsSync(path.join(dir, 'images', `beat-${b.id}.png`));
    const clipExists = fs.existsSync(path.join(dir, 'clips', `beat-${b.id}.mp4`));
    return {
      ...b,
      assets: {
        audio: audioExists ? `/api/projects/${projectId}/asset/audio/beat-${b.id}.wav` : null,
        durationSec: audioMeta?.totalDurationSec || null,
        talkingHead: thExists ? `/api/projects/${projectId}/asset/talking-head/beat-${b.id}.mp4` : null,
        image: imgExists ? `/api/projects/${projectId}/asset/images/beat-${b.id}.png` : null,
        clip: clipExists ? `/api/projects/${projectId}/asset/clips/beat-${b.id}.mp4` : null,
      },
    };
  });

  const portraitExists = fs.existsSync(path.join(dir, 'portrait', 'host-portrait.png'));
  const musicExists = fs.existsSync(path.join(dir, 'music', 'underscore.mp3'));
  const finalExists = fs.existsSync(path.join(dir, 'final.mp4'));
  const hostBeats = beats.filter((b) => (b.layout || 'pip') !== 'visual_only');
  const heroBeats = beats.filter((b) => b.heroVideo);

  const stages = {
    ingest: { status: 'done', completed: 1, total: 1 },
    portrait: {
      status: storyboard.talkingHeadEngine === 'none' ? 'skipped' : portraitExists ? 'done' : 'pending',
      completed: portraitExists ? 1 : 0,
      total: 1,
    },
    audio: {
      status: beats.length > 0 && beats.every((b) => b.assets.audio) ? 'done' : beats.some((b) => b.assets.audio) ? 'partial' : 'pending',
      completed: beats.filter((b) => b.assets.audio).length,
      total: beats.length,
    },
    'talking-head': {
      status: storyboard.talkingHeadEngine === 'none'
        ? 'skipped'
        : hostBeats.every((b) => b.assets.talkingHead)
          ? 'done'
          : hostBeats.some((b) => b.assets.talkingHead)
            ? 'partial'
            : 'pending',
      completed: hostBeats.filter((b) => b.assets.talkingHead).length,
      total: hostBeats.length,
    },
    images: {
      status: beats.length > 0 && beats.every((b) => b.assets.image) ? 'done' : beats.some((b) => b.assets.image) ? 'partial' : 'pending',
      completed: beats.filter((b) => b.assets.image).length,
      total: beats.length,
    },
    clips: {
      status: heroBeats.length === 0 ? 'skipped' : heroBeats.every((b) => b.assets.clip) ? 'done' : heroBeats.some((b) => b.assets.clip) ? 'partial' : 'pending',
      completed: heroBeats.filter((b) => b.assets.clip).length,
      total: heroBeats.length,
    },
    music: {
      status: musicExists ? 'done' : 'pending',
      completed: musicExists ? 1 : 0,
      total: 1,
    },
    render: {
      status: finalExists ? 'done' : 'pending',
      completed: finalExists ? 1 : 0,
      total: 1,
    },
  };

  const isActive = activeJob && activeJob.projectId === projectId;
  return {
    projectId,
    title: storyboard.title,
    subtitle: storyboard.subtitle,
    aspectRatio: storyboard.aspectRatio || '9:16',
    talkingHeadEngine: storyboard.talkingHeadEngine || 'flashhead',
    flashheadVariant: storyboard.flashheadVariant || 'pro',
    localImageModel: storyboard.localImageModel || 'z-image',
    executionMode: storyboard.offline === false ? 'online' : 'offline',
    gpuProfile: storyboard.gpuProfile || 'auto',
    sourceUrl: storyboard.sourceUrl || null,
    hasAttachedAudio: Boolean(storyboard.attachedAudioPath),
    portraitUrl: portraitExists ? `/api/projects/${projectId}/asset/portrait/host-portrait.png` : null,
    musicUrl: musicExists ? `/api/projects/${projectId}/asset/music/underscore.mp3` : null,
    finalVideoUrl: finalExists ? `/api/projects/${projectId}/asset/root/final.mp4` : null,
    stages,
    beats,
    running: Boolean(isActive),
    activeStage: isActive ? activeJob.stage : null,
    logs: isActive ? activeJob.logs.slice(-120) : [],
  };
}

function broadcastSse(job, eventName, payload) {
  const msg = `event: ${eventName}\ndata: ${JSON.stringify(payload)}\n\n`;
  for (const client of job.clients) {
    try { client.write(msg); } catch {}
  }
}

function startPipelineJob(projectId, stage, opts = {}) {
  if (activeJob) {
    throw new Error(`Another job (${activeJob.projectId}) is currently running on the GPU. Wait or stop it first.`);
  }
  const projectDir = resolveProjectDir(projectId);
  const sbPath = path.join(projectDir, 'storyboard.json');
  if (!fs.existsSync(sbPath)) {
    throw new Error('Project not found.');
  }
  if (!ALLOWED_STAGES.has(stage)) {
    throw new Error('Invalid pipeline stage.');
  }

  let sb = {};
  try { sb = JSON.parse(fs.readFileSync(sbPath, 'utf8')); } catch {}
  const execMode = ALLOWED_EXEC_MODES.has(opts.executionMode)
    ? opts.executionMode
    : (sb.offline === false ? 'online' : 'offline');
  const gpuProfile = ALLOWED_GPU_PROFILES.has(opts.gpuProfile)
    ? opts.gpuProfile
    : (ALLOWED_GPU_PROFILES.has(sb.gpuProfile) ? sb.gpuProfile : 'auto');
  const variant = ALLOWED_VARIANTS.has(opts.flashheadVariant)
    ? opts.flashheadVariant
    : (ALLOWED_VARIANTS.has(sb.flashheadVariant) ? sb.flashheadVariant : 'pro');
  const localImageModel = ALLOWED_LOCAL_IMAGE_MODELS.has(opts.localImageModel)
    ? opts.localImageModel
    : (ALLOWED_LOCAL_IMAGE_MODELS.has(sb.localImageModel) ? sb.localImageModel : 'z-image');

  const cliArgs = [
    PIPELINE_SCRIPT,
    '--dir', projectDir,
    execMode === 'online' ? '--online' : '--offline',
    '--gpu-profile', gpuProfile,
    '--flashhead-variant', variant,
    ...(execMode !== 'online' ? ['--local-image-model', localImageModel] : []),
    '--stage', stage,
  ];
  if (opts.noClips) cliArgs.push('--no-clips');
  if (opts.noMusic) cliArgs.push('--no-music');
  if (opts.noTalkingHead) cliArgs.push('--no-talking-head');
  if (opts.force) cliArgs.push('--force');

  const env = {
    ...process.env,
    FEED_VIDEO_GPU_PROFILE: gpuProfile,
    FLASHHEAD_VARIANT: variant,
  };

  const child = spawn(process.execPath, cliArgs, { cwd: ROOT_DIR, env, stdio: ['ignore', 'pipe', 'pipe'] });
  const job = {
    projectId,
    stage,
    child,
    startedAt: Date.now(),
    logs: [],
    clients: new Set(),
  };
  activeJob = job;

  const pushLine = (line) => {
    const trimmed = line.replace(/\r/g, '');
    if (!trimmed) return;
    if (trimmed.startsWith('@@EVENT ')) {
      try {
        const evt = JSON.parse(trimmed.slice(8));
        if (evt.type === 'stage' && evt.status === 'running') job.stage = evt.stage;
        broadcastSse(job, 'pipeline', { ...evt, project: inspectProject(projectId) });
        return;
      } catch {}
    }
    job.logs.push(trimmed);
    if (job.logs.length > 400) job.logs.shift();
    broadcastSse(job, 'log', { line: trimmed });
  };

  let outBuf = '';
  child.stdout.on('data', (d) => {
    outBuf += d.toString();
    const lines = outBuf.split('\n');
    outBuf = lines.pop() || '';
    for (const l of lines) pushLine(l);
  });
  let errBuf = '';
  child.stderr.on('data', (d) => {
    errBuf += d.toString();
    const lines = errBuf.split('\n');
    errBuf = lines.pop() || '';
    for (const l of lines) pushLine(l);
  });

  child.on('close', (code) => {
    if (outBuf) pushLine(outBuf);
    if (errBuf) pushLine(errBuf);
    broadcastSse(job, 'done', { code, project: inspectProject(projectId) });
    for (const client of job.clients) {
      try { client.end(); } catch {}
    }
    activeJob = null;
  });

  return job;
}

const MIME_MAP = {
  '.html': 'text/html; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.js': 'application/javascript; charset=utf-8',
  '.png': 'image/png',
  '.jpg': 'image/jpeg',
  '.jpeg': 'image/jpeg',
  '.webp': 'image/webp',
  '.mp4': 'video/mp4',
  '.wav': 'audio/wav',
  '.mp3': 'audio/mpeg',
  '.json': 'application/json; charset=utf-8',
};

function serveFileWithRange(req, res, filePath, { download = false } = {}) {
  const stat = fs.statSync(filePath);
  const ext = path.extname(filePath).toLowerCase();
  const contentType = MIME_MAP[ext] || 'application/octet-stream';
  setSecurityHeaders(res);
  res.setHeader('Accept-Ranges', 'bytes');
  if (download) {
    res.setHeader('Content-Disposition', `attachment; filename="${path.basename(filePath)}"`);
  }

  const range = req.headers.range;
  if (range) {
    const m = /^bytes=(\d+)-(\d*)$/.exec(range);
    if (!m) {
      res.writeHead(416);
      res.end();
      return;
    }
    const start = Number(m[1]);
    const end = m[2] ? Math.min(stat.size - 1, Number(m[2])) : stat.size - 1;
    if (start > end || start >= stat.size) {
      res.writeHead(416);
      res.end();
      return;
    }
    res.writeHead(206, {
      'Content-Range': `bytes ${start}-${end}/${stat.size}`,
      'Content-Length': end - start + 1,
      'Content-Type': contentType,
    });
    fs.createReadStream(filePath, { start, end }).pipe(res);
  } else {
    res.writeHead(200, { 'Content-Length': stat.size, 'Content-Type': contentType });
    fs.createReadStream(filePath).pipe(res);
  }
}

const server = http.createServer(async (req, res) => {
  try {
    if (req.method !== 'GET' && req.method !== 'POST') {
      res.writeHead(405, { Allow: 'GET, POST' });
      res.end('Method Not Allowed');
      return;
    }

    const url = new URL(req.url || '/', `http://${HOST}:${PORT}`);
    const pathname = url.pathname;
    const clientIp = req.socket.remoteAddress || '127.0.0.1';

    if (pathname.startsWith('/api/')) {
      if (!checkRateLimit(clientIp)) {
        sendJson(res, 429, { error: 'Rate limit exceeded. Slow down.' });
        return;
      }
      if (req.method === 'POST' && !verifyCsrf(req)) {
        sendJson(res, 403, { error: 'Invalid or missing CSRF token.' });
        return;
      }
    }

    // --- Static Web UI ---
    if (req.method === 'GET' && (pathname === '/' || pathname === '/styles.css' || pathname === '/app.js')) {
      const targetName = pathname === '/' ? 'index.html' : pathname.slice(1);
      const safePath = path.resolve(WEB_DIR, path.basename(targetName));
      if (!safePath.startsWith(WEB_DIR + path.sep) || !fs.existsSync(safePath)) {
        res.writeHead(404);
        res.end('Not found');
        return;
      }
      res.setHeader('Set-Cookie', `a2v_csrf=${encodeURIComponent(CSRF_SECRET)}; HttpOnly; SameSite=Strict; Path=/`);
      serveFileWithRange(req, res, safePath);
      return;
    }

    // --- API: Session & Local Engines ---
    if (req.method === 'GET' && pathname === '/api/session') {
      res.setHeader('Set-Cookie', `a2v_csrf=${encodeURIComponent(CSRF_SECRET)}; HttpOnly; SameSite=Strict; Path=/`);
      sendJson(res, 200, {
        csrfToken: CSRF_SECRET,
        engines: detectLocalEngines(),
        activeJob: activeJob ? { projectId: activeJob.projectId, stage: activeJob.stage } : null,
      });
      return;
    }

    // --- API: Live GPU Telemetry ---
    if (req.method === 'GET' && pathname === '/api/gpu') {
      const gpu = await queryGpuTelemetry();
      sendJson(res, 200, gpu);
      return;
    }

    // --- API: List Projects ---
    if (req.method === 'GET' && pathname === '/api/projects') {
      const entries = fs.readdirSync(OUTPUT_DIR, { withFileTypes: true })
        .filter((d) => d.isDirectory() && VALID_PROJECT_ID.test(d.name))
        .map((d) => inspectProject(d.name))
        .filter(Boolean)
        .reverse();
      sendJson(res, 200, { projects: entries });
      return;
    }

    // --- API: Create Project (URL, Markdown, or Plain Text + Optional Audio/Portrait) ---
    if (req.method === 'POST' && pathname === '/api/projects') {
      const body = await readJsonBody(req);
      const mode = String(body.mode || 'text');
      let article;
      if (mode === 'url') {
        if (!body.url) return sendJson(res, 400, { error: 'Article URL is required.' });
        article = await fetchArticleFromUrl(String(body.url));
      } else if (mode === 'markdown') {
        if (!body.content) return sendJson(res, 400, { error: 'Markdown content is required.' });
        article = parseMarkdownArticle(String(body.content), String(body.filename || 'upload.md'));
      } else {
        if (!body.content) return sendJson(res, 400, { error: 'Article text is required.' });
        article = parsePlainTextArticle(String(body.content), String(body.title || ''), 'pasted-text');
      }

      if (body.title && String(body.title).trim()) {
        article.title = String(body.title).trim().slice(0, 140);
      }

      const slug = article.title.toLowerCase().replace(/[^a-z0-9]+/g, '-').replace(/^-+|-+$/g, '').slice(0, 32) || 'article';
      const projectId = `${slug}-${crypto.randomBytes(3).toString('hex')}`;
      const projectDir = resolveProjectDir(projectId);
      fs.mkdirSync(projectDir, { recursive: true });

      const executionMode = ALLOWED_EXEC_MODES.has(body.executionMode) ? body.executionMode : 'offline';
      const localImageModel = ALLOWED_LOCAL_IMAGE_MODELS.has(body.localImageModel) ? body.localImageModel : 'z-image';
      const talkingHeadEngine = ALLOWED_TALKING_HEAD.has(body.talkingHeadEngine) ? body.talkingHeadEngine : (executionMode === 'online' ? 'omni' : 'flashhead');
      const flashheadVariant = ALLOWED_VARIANTS.has(body.flashheadVariant) ? body.flashheadVariant : 'pro';
      const gpuProfile = ALLOWED_GPU_PROFILES.has(body.gpuProfile) ? body.gpuProfile : 'auto';

      const storyboard = buildOfflineStoryboard(article, {
        projectId,
        aspectRatio: body.aspectRatio === '16:9' ? '16:9' : '9:16',
        maxBeats: Math.min(18, Math.max(3, Number(body.maxBeats) || 10)),
        offline: executionMode !== 'online',
        localImageModel,
        talkingHeadEngine,
        flashheadVariant,
      });
      storyboard.gpuProfile = gpuProfile;

      // Optional uploaded pre-recorded narration audio (magic-byte validated)
      if (body.audioBase64) {
        const audioBuf = Buffer.from(String(body.audioBase64), 'base64');
        const ext = detectAudioExtByMagic(audioBuf);
        if (!ext) return sendJson(res, 400, { error: 'Unsupported audio file format. Upload WAV, MP3, M4A, or OGG.' });
        const audioDir = path.join(projectDir, 'audio');
        fs.mkdirSync(audioDir, { recursive: true });
        const savedAudio = path.join(audioDir, `_attached_${crypto.randomBytes(6).toString('hex')}${ext}`);
        fs.writeFileSync(savedAudio, audioBuf, { mode: 0o600 });
        storyboard.attachedAudioPath = savedAudio;
      }

      // Optional uploaded host portrait (magic-byte validated)
      if (body.portraitBase64) {
        const imgBuf = Buffer.from(String(body.portraitBase64), 'base64');
        const ext = detectImageExtByMagic(imgBuf);
        if (!ext) return sendJson(res, 400, { error: 'Unsupported portrait format. Upload PNG, JPG, or WebP.' });
        const portraitDir = path.join(projectDir, 'portrait');
        fs.mkdirSync(portraitDir, { recursive: true });
        const sharpMod = (await import('sharp')).default;
        await sharpMod(imgBuf).png().toFile(path.join(portraitDir, 'host-portrait.png'));
      }

      fs.writeFileSync(path.join(projectDir, 'source-article.json'), JSON.stringify(article, null, 2));
      fs.writeFileSync(path.join(projectDir, 'storyboard.json'), JSON.stringify(storyboard, null, 2));

      sendJson(res, 201, { project: inspectProject(projectId) });
      return;
    }

    // --- API: Project Details ---
    const projMatch = pathname.match(/^\/api\/projects\/([a-z0-9][a-z0-9_-]{1,63})$/);
    if (req.method === 'GET' && projMatch) {
      const proj = inspectProject(projMatch[1]);
      if (!proj) return sendJson(res, 404, { error: 'Project not found.' });
      sendJson(res, 200, { project: proj });
      return;
    }

    // --- API: Run Pipeline Stage ---
    const runMatch = pathname.match(/^\/api\/projects\/([a-z0-9][a-z0-9_-]{1,63})\/run$/);
    if (req.method === 'POST' && runMatch) {
      const body = await readJsonBody(req);
      const stage = String(body.stage || 'all');
      startPipelineJob(runMatch[1], stage, {
        noClips: Boolean(body.noClips),
        noMusic: Boolean(body.noMusic),
        noTalkingHead: Boolean(body.noTalkingHead),
        force: Boolean(body.force),
        executionMode: body.executionMode,
        localImageModel: body.localImageModel,
        gpuProfile: body.gpuProfile,
        flashheadVariant: body.flashheadVariant,
      });
      sendJson(res, 200, { ok: true, project: inspectProject(runMatch[1]) });
      return;
    }

    // --- API: Stop Pipeline Job ---
    const stopMatch = pathname.match(/^\/api\/projects\/([a-z0-9][a-z0-9_-]{1,63})\/stop$/);
    if (req.method === 'POST' && stopMatch) {
      if (activeJob && activeJob.projectId === stopMatch[1]) {
        activeJob.child.kill('SIGTERM');
        sendJson(res, 200, { ok: true, stopped: true });
      } else {
        sendJson(res, 200, { ok: true, stopped: false });
      }
      return;
    }

    // --- API: SSE Live Events ---
    const sseMatch = pathname.match(/^\/api\/projects\/([a-z0-9][a-z0-9_-]{1,63})\/events$/);
    if (req.method === 'GET' && sseMatch) {
      const projectId = sseMatch[1];
      setSecurityHeaders(res, { isApi: true });
      res.writeHead(200, {
        'Content-Type': 'text/event-stream',
        Connection: 'keep-alive',
        'Cache-Control': 'no-cache',
      });
      res.write(`event: snapshot\ndata: ${JSON.stringify({ project: inspectProject(projectId) })}\n\n`);
      if (activeJob && activeJob.projectId === projectId) {
        activeJob.clients.add(res);
        req.on('close', () => {
          if (activeJob) activeJob.clients.delete(res);
        });
      } else {
        res.end();
      }
      return;
    }

    // --- API: Serve Sandboxed Project Media Assets ---
    const assetMatch = pathname.match(/^\/api\/projects\/([a-z0-9][a-z0-9_-]{1,63})\/asset\/([a-z-]+)\/([a-zA-Z0-9._-]+)$/);
    if (req.method === 'GET' && assetMatch) {
      const [, projectId, folder, filename] = assetMatch;
      const projDir = resolveProjectDir(projectId);
      const safeFile = path.basename(filename);
      let targetPath;
      if (folder === 'root' && safeFile === 'final.mp4') {
        targetPath = path.resolve(projDir, 'final.mp4');
      } else if (ALLOWED_ASSET_FOLDERS.has(folder)) {
        targetPath = path.resolve(projDir, folder, safeFile);
      } else {
        res.writeHead(403);
        res.end('Forbidden');
        return;
      }
      if (!targetPath.startsWith(projDir + path.sep) || !fs.existsSync(targetPath)) {
        res.writeHead(404);
        res.end('Not found');
        return;
      }
      serveFileWithRange(req, res, targetPath, { download: url.searchParams.get('download') === '1' });
      return;
    }

    res.writeHead(404);
    res.end('Not Found');
  } catch (err) {
    console.error('[Server Error]', err?.message || err);
    sendJson(res, 500, { error: 'Internal server error.' });
  }
});

server.listen(PORT, HOST, () => {
  console.log(`\n🎬 Article-to-Video Studio UI running at http://${HOST}:${PORT}`);
  console.log(`   Listening strictly on ${HOST} (offline local GPU studio)\n`);
});
