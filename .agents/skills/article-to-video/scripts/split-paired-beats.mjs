#!/usr/bin/env node
/**
 * Seamless paired-clause TTS synthesizer & silence-snapped splitter for fast-cut beats.
 * Synthesizes paired mid-sentence beats (e.g. 03:04, 07:08) as ONE continuous Gemini 3.8
 * Flash TTS call so prosody flows naturally, then splits cleanly on the detected comma pause.
 *
 * Usage:
 *   node .agents/skills/article-to-video/scripts/split-paired-beats.mjs \
 *     --dir output/<project-id> \
 *     --pairs 03:04,07:08
 */

import fs from 'node:fs';
import path from 'node:path';
import { spawn } from 'node:child_process';
import { fileURLToPath } from 'node:url';
import dotenv from 'dotenv';
import { GoogleGenAI } from '@google/genai';
import ffmpegInstaller from '@ffmpeg-installer/ffmpeg';
import ffprobeInstaller from '@ffprobe-installer/ffprobe';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const REPO_ROOT = path.resolve(__dirname, '../../../..');

dotenv.config({ path: path.join(REPO_ROOT, '.env') });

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

const apiKey = (process.env.GEMINI_API_KEY || '').trim();
if (!apiKey) {
  throw new Error('GEMINI_API_KEY is required in .env to run split-paired-beats.mjs');
}
const ai = new GoogleGenAI({ apiKey });
const aiBeta = new GoogleGenAI({ apiKey, httpOptions: { apiVersion: 'v1beta' } });

function parseArgs(argv) {
  const args = { dir: null, pairs: [], force: false };
  for (let i = 2; i < argv.length; i++) {
    const a = argv[i];
    if (a === '--dir' && argv[i + 1]) args.dir = path.resolve(argv[++i]);
    else if (a === '--pairs' && argv[i + 1]) {
      args.pairs = argv[++i].split(',').map((p) => p.trim().split(':').map((s) => s.trim())).filter((x) => x.length === 2);
    } else if (a === '--force') args.force = true;
  }
  if (!args.dir || args.pairs.length === 0) {
    throw new Error('Usage: split-paired-beats.mjs --dir <projectDir> --pairs 03:04,07:08 [--force]');
  }
  return args;
}

function runBin(bin, args) {
  return new Promise((resolve, reject) => {
    const child = spawn(bin, args, { stdio: ['ignore', 'pipe', 'pipe'] });
    let stdout = '';
    let stderr = '';
    child.stdout.on('data', (d) => { stdout += d.toString(); });
    child.stderr.on('data', (d) => { stderr += d.toString(); });
    child.on('error', reject);
    child.on('close', (code) => {
      if (code === 0) resolve({ stdout, stderr });
      else reject(new Error(`${path.basename(bin)} exited ${code}:\n${stderr.slice(-800)}`));
    });
  });
}

async function probeDuration(filePath) {
  const { stdout } = await runBin(FFPROBE_BIN, [
    '-v', 'error', '-print_format', 'json', '-show_format', filePath,
  ]);
  return Number(JSON.parse(stdout).format?.duration || 0);
}

function extractAudioFromInteraction(inter) {
  const direct = inter?.output_audio;
  if (direct && (direct.data || direct.uri)) return direct;
  const containers = [
    ...(inter?.outputs || []),
    ...((inter?.steps || []).flatMap((s) => s?.content || s?.outputs || [])),
  ];
  for (let i = containers.length - 1; i >= 0; i--) {
    const item = containers[i];
    if (item?.type === 'audio' && (item.data || item.uri)) return item;
    if (Array.isArray(item?.parts)) {
      const p = item.parts.find((x) => x?.type === 'audio' && (x.data || x.uri));
      if (p) return p;
    }
  }
  return null;
}

async function saveAudioObj(audioObj, outPath) {
  if (audioObj.data) {
    fs.writeFileSync(outPath, Buffer.from(audioObj.data, 'base64'));
    return;
  }
  const url = audioObj.uri.includes('?')
    ? `${audioObj.uri}&key=${encodeURIComponent(apiKey)}`
    : `${audioObj.uri}?key=${encodeURIComponent(apiKey)}`;
  const res = await fetch(url);
  if (!res.ok) throw new Error(`Download failed ${res.status}`);
  fs.writeFileSync(outPath, Buffer.from(await res.arrayBuffer()));
}

async function detectSilences(wavPath, noiseDb = -30, minDur = 0.045) {
  const { stderr } = await runBin(FFMPEG_BIN, [
    '-i', wavPath,
    '-af', `silencedetect=n=${noiseDb}dB:d=${minDur}`,
    '-f', 'null', '-',
  ]);
  const silences = [];
  let curStart = null;
  for (const line of stderr.split('\n')) {
    const sm = line.match(/silence_start:\s*([0-9.]+)/);
    if (sm) curStart = parseFloat(sm[1]);
    const em = line.match(/silence_end:\s*([0-9.]+)\s*\|\s*silence_duration:\s*([0-9.]+)/);
    if (em && curStart !== null) {
      const end = parseFloat(em[1]);
      silences.push({ start: curStart, end, mid: (curStart + end) / 2, dur: parseFloat(em[2]) });
      curStart = null;
    }
  }
  return silences;
}

async function estimateSplitWithGemini(wavPath, textA, textB, totalDur) {
  const audioB64 = fs.readFileSync(wavPath).toString('base64');
  const prompt = `Listen carefully to this ${totalDur.toFixed(2)}-second narration clip.
Part A: ${JSON.stringify(textA)}
Part B: ${JSON.stringify(textB)}

Return ONLY a JSON object with the exact timestamp in seconds (e.g. {"splitSec": 4.35}) right after the last syllable of Part A and right before the first syllable of Part B.`;

  const res = await ai.models.generateContent({
    model: 'gemini-3.5-flash-lite',
    contents: [
      { inlineData: { mimeType: 'audio/wav', data: audioB64 } },
      prompt,
    ],
    config: { responseMimeType: 'application/json' },
  });
  return Number(JSON.parse(res.text).splitSec);
}

async function processPair(storyboard, voiceId, idA, idB, audioDir, force) {
  const beatA = storyboard.beats.find((b) => b.id === idA);
  const beatB = storyboard.beats.find((b) => b.id === idB);
  if (!beatA || !beatB) throw new Error(`Beat pair ${idA}:${idB} not found in storyboard.json`);

  const outA = path.join(audioDir, `beat-${idA}.wav`);
  const outB = path.join(audioDir, `beat-${idB}.wav`);
  const metaA = path.join(audioDir, `beat-${idA}.json`);
  const metaB = path.join(audioDir, `beat-${idB}.json`);

  if (!force && fs.existsSync(outA) && fs.existsSync(outB) && fs.existsSync(metaA) && fs.existsSync(metaB)) {
    console.log(`  [Pair ${idA}+${idB}] Cached`);
    return;
  }

  const combinedText = `${beatA.spokenText} ${beatB.spokenText}`;
  console.log(`  [Pair ${idA}+${idB}] Synthesizing continuous sentence (${combinedText.split(/\s+/).length} words)...`);

  const interaction = await aiBeta.interactions.create({
    model: storyboard.ttsModel || 'gemini-3.8-flash-tts',
    input: [{
      type: 'user_input',
      content: [{
        type: 'text',
        text: combinedText,
        annotations: [{
          type: 'speech_metadata',
          style: `${beatA.ttsStyle || 'conversational commentary'}; flowing smoothly into ${beatB.ttsStyle || 'conversational commentary'}`,
        }],
      }],
    }],
    response_format: { type: 'audio' },
    generation_config: { speech_config: [{ voice: voiceId }] },
  });

  const audioObj = extractAudioFromInteraction(interaction);
  if (!audioObj) throw new Error(`No audio returned for pair ${idA}+${idB}`);

  const rawPath = path.join(audioDir, `_pair_${idA}_${idB}_raw.wav`);
  const fullPath = path.join(audioDir, `_pair_${idA}_${idB}_full.wav`);
  await saveAudioObj(audioObj, rawPath);

  const head = Buffer.alloc(12);
  const fd = fs.openSync(rawPath, 'r');
  fs.readSync(fd, head, 0, 12, 0);
  fs.closeSync(fd);
  const isRiff = head.toString('ascii', 0, 4) === 'RIFF';
  const mime = (audioObj.mime_type || '').toLowerCase();
  let inOpts = [];
  if (!isRiff && (mime.includes('l16') || mime.includes('pcm'))) {
    const rate = mime.match(/rate=(\d+)/)?.[1] || '24000';
    const ch = mime.match(/channels=(\d+)/)?.[1] || '1';
    inOpts = ['-f', 's16le', '-ar', rate, '-ac', ch];
  }

  await runBin(FFMPEG_BIN, [
    '-y', ...inOpts, '-i', rawPath,
    '-af', 'silenceremove=start_periods=1:start_duration=0.04:start_threshold=-45dB,areverse,silenceremove=start_periods=1:start_duration=0.06:start_threshold=-45dB,areverse,aresample=48000,aformat=sample_fmts=s16:channel_layouts=mono',
    fullPath,
  ]);

  const totalDur = await probeDuration(fullPath);
  const ratioEst = (beatA.spokenText.length / combinedText.length) * totalDur;
  let est = ratioEst;
  try {
    const g = await estimateSplitWithGemini(fullPath, beatA.spokenText, beatB.spokenText, totalDur);
    if (Number.isFinite(g) && g > 0.5 && g < totalDur - 0.5) est = g;
  } catch (e) {
    console.warn(`  ⚠ Gemini split estimate fallback (${(e.message || e).slice(0, 120)}), using ratio ${ratioEst.toFixed(2)}s`);
  }

  let silences = await detectSilences(fullPath, -30, 0.045);
  if (!silences.length) silences = await detectSilences(fullPath, -24, 0.035);
  const candidates = silences.filter((s) => Math.abs(s.mid - est) <= 0.9 && s.mid > 0.5 && s.mid < totalDur - 0.5);
  let splitSec = est;
  if (candidates.length) {
    candidates.sort((a, b) => (Math.abs(a.mid - est) - a.dur * 0.6) - (Math.abs(b.mid - est) - b.dur * 0.6));
    splitSec = candidates[0].mid;
  }

  console.log(`  [Pair ${idA}+${idB}] total=${totalDur.toFixed(2)}s | est=${est.toFixed(2)}s | snapped=${splitSec.toFixed(3)}s`);

  const pauseA = Number(beatA.pauseAfterSec ?? 0);
  const pauseB = Number(beatB.pauseAfterSec ?? 0.30);

  await runBin(FFMPEG_BIN, [
    '-y', '-i', fullPath, '-t', splitSec.toFixed(3),
    '-af', `afade=t=in:st=0:d=0.010,areverse,afade=t=in:st=0:d=0.008,areverse${pauseA > 0 ? `,apad=pad_dur=${pauseA.toFixed(3)}` : ''}`,
    '-ar', '48000', '-ac', '1', '-c:a', 'pcm_s16le', outA,
  ]);
  await runBin(FFMPEG_BIN, [
    '-y', '-ss', splitSec.toFixed(3), '-i', fullPath,
    '-af', `afade=t=in:st=0:d=0.008,areverse,afade=t=in:st=0:d=0.012,areverse,apad=pad_dur=${pauseB.toFixed(3)}`,
    '-ar', '48000', '-ac', '1', '-c:a', 'pcm_s16le', outB,
  ]);

  const durA = await probeDuration(outA);
  const durB = await probeDuration(outB);
  const speechA = splitSec;
  const speechB = Math.max(0.2, totalDur - splitSec);
  const wcA = beatA.spokenText.split(/\s+/).filter(Boolean).length;
  const wcB = beatB.spokenText.split(/\s+/).filter(Boolean).length;

  fs.writeFileSync(metaA, JSON.stringify({
    id: idA, words: wcA,
    speechDurationSec: Number(speechA.toFixed(3)),
    pauseAfterSec: Number((durA - speechA).toFixed(3)),
    totalDurationSec: Number(durA.toFixed(3)),
    wpm: Math.round((wcA / Math.max(0.1, speechA)) * 60),
  }, null, 2));

  fs.writeFileSync(metaB, JSON.stringify({
    id: idB, words: wcB,
    speechDurationSec: Number(speechB.toFixed(3)),
    pauseAfterSec: Number((durB - speechB).toFixed(3)),
    totalDurationSec: Number(durB.toFixed(3)),
    wpm: Math.round((wcB / Math.max(0.1, speechB)) * 60),
  }, null, 2));

  for (const f of [rawPath, fullPath]) {
    if (fs.existsSync(f)) fs.unlinkSync(f);
  }
  console.log(`  ✓ [Audio ${idA}] ${speechA.toFixed(2)}s | [Audio ${idB}] ${speechB.toFixed(2)}s (+${pauseB.toFixed(2)}s pause)`);
}

async function main() {
  const opts = parseArgs(process.argv);
  const storyboard = JSON.parse(fs.readFileSync(path.join(opts.dir, 'storyboard.json'), 'utf8'));
  const voiceMeta = JSON.parse(fs.readFileSync(path.join(opts.dir, 'voice', 'voice.json'), 'utf8'));
  const audioDir = path.join(opts.dir, 'audio');
  fs.mkdirSync(audioDir, { recursive: true });

  for (const [idA, idB] of opts.pairs) {
    await processPair(storyboard, voiceMeta.voiceId, idA, idB, audioDir, opts.force);
  }
}

main().catch((err) => {
  console.error('Paired TTS failed:', err);
  process.exit(1);
});
