/**
 * Optional Gemini Cloud Media Backends (@google/genai Interactions API)
 *
 * Lazily initialized only when GEMINI_API_KEY is configured and an online/cloud
 * backend is selected (--online, --talking-head-engine omni, or --*-backend gemini).
 * Offline local GPU mode never requires an API key.
 */

import fs from 'node:fs';
import path from 'node:path';
import sharp from 'sharp';
import { GoogleGenAI } from '@google/genai';
import { buildBeatDiffusionPrompt } from './editorial-graphics.mjs';

let cachedKey = null;
let ai = null;
let aiBeta = null;

export function hasGeminiKey() {
  return Boolean(process.env.GEMINI_API_KEY && process.env.GEMINI_API_KEY.trim());
}

export function requireGeminiClient() {
  const key = (process.env.GEMINI_API_KEY || '').trim();
  if (!key) {
    throw new Error(
      'GEMINI_API_KEY is required for online Gemini cloud stages (or run in default --offline local GPU mode).'
    );
  }
  if (!ai || cachedKey !== key) {
    cachedKey = key;
    ai = new GoogleGenAI({ apiKey: key });
    aiBeta = new GoogleGenAI({
      apiKey: key,
      httpOptions: { apiVersion: 'v1beta' },
    });
  }
  return { ai, aiBeta };
}

export async function withRetry(label, fn, retries = 3) {
  let lastErr;
  for (let attempt = 1; attempt <= retries; attempt++) {
    try {
      return await fn();
    } catch (err) {
      lastErr = err;
      const msg = err?.message || String(err);
      if (attempt < retries) {
        const waitMs = 3500 * attempt;
        console.warn(
          `  [Retry ${attempt}/${retries}] ${label} failed: ${msg.slice(0, 220)} — waiting ${(waitMs / 1000).toFixed(1)}s...`
        );
        await new Promise((r) => setTimeout(r, waitMs));
      }
    }
  }
  throw lastErr;
}

export async function mapPool(items, concurrency, worker) {
  const results = new Array(items.length);
  let idx = 0;
  async function runner() {
    while (idx < items.length) {
      const i = idx++;
      results[i] = await worker(items[i], i);
    }
  }
  const runners = Array.from({ length: Math.min(concurrency, Math.max(1, items.length)) }, () => runner());
  await Promise.all(runners);
  return results;
}

export async function waitForInteraction(client, initialInteraction, label) {
  let inter = initialInteraction;
  const start = Date.now();
  while (inter && (inter.status === 'in_progress' || inter.status === 'queued' || inter.status === 'pending')) {
    if (Date.now() - start > 12 * 60 * 1000) {
      throw new Error(`${label} timed out after 12 minutes (status=${inter.status})`);
    }
    await new Promise((r) => setTimeout(r, 5000));
    inter = await client.interactions.get(inter.id);
    process.stdout.write('.');
  }
  if (inter?.status === 'failed' || inter?.errors?.length) {
    throw new Error(`${label} failed: ${JSON.stringify(inter.errors || inter.error || inter.status)}`);
  }
  return inter;
}

export function extractMediaFromInteraction(inter, kind) {
  const direct = inter?.[`output_${kind}`];
  if (direct && (direct.data || direct.uri)) return direct;

  const containers = [
    ...(inter?.outputs || []),
    ...((inter?.steps || []).flatMap((s) => s?.content || s?.outputs || [])),
  ];
  for (let i = containers.length - 1; i >= 0; i--) {
    const item = containers[i];
    if (item?.type === kind && (item.data || item.uri)) return item;
    if (Array.isArray(item?.parts)) {
      const p = item.parts.find((x) => x?.type === kind && (x.data || x.uri));
      if (p) return p;
    }
  }
  return null;
}

export async function saveInteractionMedia(mediaObj, outPath) {
  if (mediaObj.data) {
    fs.writeFileSync(outPath, Buffer.from(mediaObj.data, 'base64'));
    return;
  }
  if (mediaObj.uri) {
    const key = (process.env.GEMINI_API_KEY || '').trim();
    const url = mediaObj.uri.includes('?')
      ? `${mediaObj.uri}&key=${encodeURIComponent(key)}`
      : `${mediaObj.uri}?key=${encodeURIComponent(key)}`;
    const res = await fetch(url);
    if (!res.ok) throw new Error(`Failed to download interaction media (${res.status} ${res.statusText})`);
    const buf = Buffer.from(await res.arrayBuffer());
    fs.writeFileSync(outPath, buf);
    return;
  }
  throw new Error('Interaction media object had neither data nor uri');
}

export async function ensureGeminiVoice(projectDir, storyboard, opts = {}) {
  const { aiBeta: beta } = requireGeminiClient();
  const voiceDir = path.join(projectDir, 'voice');
  fs.mkdirSync(voiceDir, { recursive: true });
  const voiceMetaPath = path.join(voiceDir, 'voice.json');

  if (!opts.force && fs.existsSync(voiceMetaPath)) {
    const saved = JSON.parse(fs.readFileSync(voiceMetaPath, 'utf8'));
    if (saved.source !== 'local-qwen3-tts' && saved.voiceId) {
      console.log(`  [Voice] Cached -> ${saved.voiceId} (${saved.source})`);
      return saved.voiceId;
    }
  }

  if (storyboard.voiceId) {
    fs.writeFileSync(voiceMetaPath, JSON.stringify({ voiceId: storyboard.voiceId, source: 'storyboard' }, null, 2));
    return storyboard.voiceId;
  }

  const vd = storyboard.voiceDesign;
  if (vd?.prompt && beta.voices?.create) {
    try {
      console.log(`  [Voice] Designing custom voice via Gemini 3.8 Voices API ("${vd.displayName || 'Narrator'}")...`);
      const created = await withRetry('Voice Design', async () => {
        return await beta.voices.create({
          store: true,
          voice: {
            model: storyboard.ttsModel || 'gemini-3.8-flash-tts',
            type: 'prompted',
            display_name: vd.displayName || 'Editorial Essayist',
            gender: vd.gender || 'male',
            language_code: vd.languageCode || 'en-US',
            prompted: { input: vd.prompt },
          },
        });
      }, 2);

      if (created?.id) {
        if (created.sample_audio?.data) {
          fs.writeFileSync(
            path.join(voiceDir, 'voice-preview.wav'),
            Buffer.from(created.sample_audio.data, 'base64')
          );
        }
        fs.writeFileSync(voiceMetaPath, JSON.stringify({
          voiceId: created.id,
          displayName: vd.displayName,
          source: 'voice-design',
        }, null, 2));
        console.log(`  ✓ [Voice] Created designed voice: ${created.id}`);
        return created.id;
      }
    } catch (err) {
      console.warn(`  ⚠ [Voice] Voice Design failed (${(err.message || err).slice(0, 180)}); falling back to prebuilt voice.`);
    }
  }

  const fallback = storyboard.fallbackVoice || 'Charon';
  fs.writeFileSync(voiceMetaPath, JSON.stringify({ voiceId: fallback, source: 'prebuilt' }, null, 2));
  console.log(`  [Voice] Using prebuilt voice: ${fallback}`);
  return fallback;
}

export async function synthesizeBeatAudioGemini(storyboard, beat, voiceId, audioDir, { force, runBin, probeMedia, ffmpegBin }) {
  const outWav = path.join(audioDir, `beat-${beat.id}.wav`);
  const metaPath = path.join(audioDir, `beat-${beat.id}.json`);
  if (!force && fs.existsSync(outWav) && fs.existsSync(metaPath)) {
    const meta = JSON.parse(fs.readFileSync(metaPath, 'utf8'));
    console.log(`  [Audio ${beat.id}] Cached (${meta.speechDurationSec.toFixed(2)}s speech + ${meta.pauseAfterSec.toFixed(2)}s pause)`);
    return meta;
  }

  const { aiBeta: beta } = requireGeminiClient();
  const ttsModel = storyboard.ttsModel || 'gemini-3.8-flash-tts';
  const wordCount = beat.spokenText.split(/\s+/).filter(Boolean).length;
  console.log(`  [Audio ${beat.id}] Synthesizing ${wordCount} words with ${ttsModel} (${voiceId})...`);

  const tmpBase = path.join(audioDir, `_tmp_${beat.id}`);
  return await withRetry(`TTS beat ${beat.id}`, async () => {
    const interaction = await beta.interactions.create({
      model: ttsModel,
      input: [{
        type: 'user_input',
        content: [{
          type: 'text',
          text: beat.spokenText,
          annotations: [{
            type: 'speech_metadata',
            style: beat.ttsStyle || 'sharp, conversational, articulate cultural commentary',
          }],
        }],
      }],
      response_format: { type: 'audio' },
      generation_config: {
        speech_config: [{ voice: voiceId }],
      },
    });

    const audioObj = extractMediaFromInteraction(interaction, 'audio');
    if (!audioObj) throw new Error(`No audio returned for beat ${beat.id}`);

    const rawPath = `${tmpBase}_raw.wav`;
    await saveInteractionMedia(audioObj, rawPath);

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

    const trimmedWav = `${tmpBase}_trimmed.wav`;
    await runBin(ffmpegBin, [
      '-y', ...inOpts, '-i', rawPath,
      '-af', 'silenceremove=start_periods=1:start_duration=0.04:start_threshold=-45dB,areverse,silenceremove=start_periods=1:start_duration=0.06:start_threshold=-45dB,areverse,aresample=48000,aformat=sample_fmts=s16:channel_layouts=mono',
      trimmedWav,
    ]);

    const probed = await probeMedia(trimmedWav);
    const speechDurationSec = probed.duration;
    const pauseAfterSec = Number(beat.pauseAfterSec ?? 0.4);
    await runBin(ffmpegBin, [
      '-y', '-i', trimmedWav,
      '-af', `afade=t=in:st=0:d=0.010,areverse,afade=t=in:st=0:d=0.012,areverse,apad=pad_dur=${pauseAfterSec.toFixed(3)}`,
      '-ar', '48000', '-ac', '1', '-c:a', 'pcm_s16le', outWav,
    ]);

    for (const f of [rawPath, trimmedWav]) {
      if (fs.existsSync(f)) fs.unlinkSync(f);
    }

    const finalProbe = await probeMedia(outWav);
    const meta = {
      id: beat.id,
      words: wordCount,
      speechDurationSec: Number(speechDurationSec.toFixed(3)),
      pauseAfterSec: Number((finalProbe.duration - speechDurationSec).toFixed(3)),
      totalDurationSec: Number(finalProbe.duration.toFixed(3)),
      wpm: Math.round((wordCount / Math.max(0.1, speechDurationSec)) * 60),
    };
    fs.writeFileSync(metaPath, JSON.stringify(meta, null, 2));
    console.log(`  ✓ [Audio ${beat.id}] ${meta.speechDurationSec.toFixed(2)}s speech (+${meta.pauseAfterSec.toFixed(2)}s pause) @ ${meta.wpm} WPM`);
    return meta;
  });
}

export async function generatePortraitGemini(storyboard, portraitDir, outPng) {
  const { ai: client } = requireGeminiClient();
  const model = storyboard.portraitModel || 'gemini-3-pro-image';
  console.log(`  [Portrait] Generating 3:4 2K studio portrait via ${model}...`);

  await withRetry('Host portrait', async () => {
    const inter = await client.interactions.create({
      model,
      input: storyboard.portraitPrompt,
      response_format: {
        type: 'image',
        aspect_ratio: '3:4',
        image_size: '2K',
      },
    });
    const imgObj = extractMediaFromInteraction(inter, 'image');
    if (!imgObj) throw new Error(`No image returned from ${model}`);
    const tmpPath = path.join(portraitDir, '_raw_portrait.bin');
    await saveInteractionMedia(imgObj, tmpPath);
    await sharp(tmpPath).png({ compressionLevel: 6 }).toFile(outPng);
    if (fs.existsSync(tmpPath)) fs.unlinkSync(tmpPath);
  });
}

export async function generateBeatImageGemini(projectDir, storyboard, beat, imagesDir, { force }) {
  const outPng = path.join(imagesDir, `beat-${beat.id}.png`);
  if (!force && fs.existsSync(outPng)) {
    const meta = await sharp(outPng).metadata();
    console.log(`  [Image ${beat.id}] Cached (${meta.width}x${meta.height})`);
    return outPng;
  }

  const { ai: client, aiBeta: beta } = requireGeminiClient();
  const imageModel = storyboard.imageModel || 'gemini-nano-banana-2.1';
  const aspectRatio = storyboard.aspectRatio || '9:16';
  const fullPrompt = buildBeatDiffusionPrompt(storyboard, beat);

  const refParts = [];
  if (Array.isArray(beat.referenceImages) && beat.referenceImages.length > 0) {
    for (const refSpec of beat.referenceImages) {
      const refPath = path.isAbsolute(refSpec) ? refSpec : path.join(projectDir, refSpec);
      if (fs.existsSync(refPath)) {
        const refBuf = await sharp(refPath)
          .resize(1536, 1536, { fit: 'inside', withoutEnlargement: true })
          .jpeg({ quality: 90 })
          .toBuffer();
        refParts.push({
          type: 'image',
          mime_type: 'image/jpeg',
          data: refBuf.toString('base64'),
        });
      }
    }
  }

  const inputPayload = refParts.length > 0
    ? [{ type: 'text', text: fullPrompt }, ...refParts]
    : fullPrompt;

  console.log(`  [Image ${beat.id}] Generating ${aspectRatio} 2K frame with ${imageModel}${refParts.length ? ` (${refParts.length} ref)` : ''}...`);
  const imageClient = refParts.length > 0 ? beta : client;
  await withRetry(`Image beat ${beat.id}`, async () => {
    const inter = await imageClient.interactions.create({
      model: imageModel,
      input: inputPayload,
      response_format: {
        type: 'image',
        aspect_ratio: aspectRatio,
        image_size: '2K',
      },
    });
    const imgObj = extractMediaFromInteraction(inter, 'image');
    if (!imgObj) throw new Error(`No image returned for beat ${beat.id}`);
    const tmpPath = path.join(imagesDir, `_raw_${beat.id}.bin`);
    await saveInteractionMedia(imgObj, tmpPath);
    await sharp(tmpPath).png({ compressionLevel: 6 }).toFile(outPng);
    if (fs.existsSync(tmpPath)) fs.unlinkSync(tmpPath);
  });

  const meta = await sharp(outPng).metadata();
  console.log(`  ✓ [Image ${beat.id}] Saved ${meta.width}x${meta.height} -> beat-${beat.id}.png`);
  return outPng;
}

export async function generateHeroClipGemini(projectDir, storyboard, beat, clipsDir, { force, probeMedia }) {
  const outMp4 = path.join(clipsDir, `beat-${beat.id}.mp4`);
  if (!force && fs.existsSync(outMp4)) {
    const p = await probeMedia(outMp4);
    console.log(`  [Hero Clip ${beat.id}] Cached (${p.width}x${p.height}, ${p.duration.toFixed(2)}s)`);
    return outMp4;
  }

  const imagePath = path.join(projectDir, 'images', `beat-${beat.id}.png`);
  if (!fs.existsSync(imagePath)) {
    throw new Error(`Missing source slide ${imagePath} for hero beat ${beat.id}. Run --stage images first.`);
  }

  const audioMetaPath = path.join(projectDir, 'audio', `beat-${beat.id}.json`);
  let clipDur = Number(beat.clipDurationSec || 10);
  if (fs.existsSync(audioMetaPath)) {
    const meta = JSON.parse(fs.readFileSync(audioMetaPath, 'utf8'));
    clipDur = Math.min(15, Math.max(6, Math.ceil(meta.totalDurationSec)));
  }

  const { aiBeta: beta } = requireGeminiClient();
  const videoModel = storyboard.videoModel || 'gemini-omni-1.2-flash';
  const aspectRatio = storyboard.aspectRatio || '9:16';
  const targetW = aspectRatio === '16:9' ? 1280 : 720;
  const targetH = aspectRatio === '16:9' ? 720 : 1280;

  console.log(`  [Hero Clip ${beat.id}] Animating beat-${beat.id}.png -> ${clipDur}s ${aspectRatio} via ${videoModel}...`);

  await withRetry(`Hero clip beat ${beat.id}`, async () => {
    const jpegBuf = await sharp(imagePath)
      .resize(targetW, targetH, { fit: 'cover' })
      .jpeg({ quality: 92 })
      .toBuffer();

    const motionText = `Use this image as the starting frame. ${beat.motionPrompt || beat.visualPrompt} In a single continuous unbroken shot with no scene cuts. Maintain exact visual continuity, lighting, and film grain from the starting frame. Strictly no dialogue, no text, no captions, no watermarks.`;

    let interaction;
    try {
      interaction = await beta.interactions.create({
        model: videoModel,
        input: [
          { type: 'image', data: jpegBuf.toString('base64'), mime_type: 'image/jpeg' },
          { type: 'text', text: motionText },
        ],
        response_format: {
          type: 'video',
          aspect_ratio: aspectRatio,
          duration: `${clipDur}s`,
          resolution: '1080p',
        },
      });
    } catch (e) {
      console.warn(`  [Hero Clip ${beat.id}] Inline I2V attempt failed (${(e.message || e).slice(0, 140)}); retrying via Files API...`);
      const tmpJpg = path.join(clipsDir, `_upload_${beat.id}.jpg`);
      fs.writeFileSync(tmpJpg, jpegBuf);
      try {
        const uploaded = await beta.files.upload({ file: tmpJpg, config: { mimeType: 'image/jpeg' } });
        interaction = await beta.interactions.create({
          model: videoModel,
          input: [
            { type: 'image', uri: uploaded.uri, mime_type: 'image/jpeg' },
            { type: 'text', text: motionText },
          ],
          response_format: {
            type: 'video',
            aspect_ratio: aspectRatio,
            duration: `${clipDur}s`,
          },
        });
      } finally {
        if (fs.existsSync(tmpJpg)) fs.unlinkSync(tmpJpg);
      }
    }

    interaction = await waitForInteraction(beta, interaction, `Hero clip ${beat.id}`);
    const videoObj = extractMediaFromInteraction(interaction, 'video');
    if (!videoObj) {
      throw new Error(`No video returned for beat ${beat.id} (status=${interaction?.status})`);
    }
    await saveInteractionMedia(videoObj, outMp4);
  }, 2);

  const p = await probeMedia(outMp4);
  console.log(`\n  ✓ [Hero Clip ${beat.id}] Saved ${p.width}x${p.height}, ${p.duration.toFixed(2)}s -> beat-${beat.id}.mp4`);
  return outMp4;
}

async function detectAudioSpeechBounds(mediaPath, { runBin, probeMedia, ffmpegBin }) {
  const info = await probeMedia(mediaPath);
  const totalDur = info.duration || 5;
  try {
    const { stderr } = await runBin(ffmpegBin, [
      '-i', mediaPath,
      '-af', 'silencedetect=n=-32dB:d=0.08',
      '-f', 'null', '-',
    ]);
    const silences = [];
    let curStart = null;
    for (const line of stderr.split('\n')) {
      const sm = line.match(/silence_start:\s*([0-9.]+)/);
      if (sm) curStart = parseFloat(sm[1]);
      const em = line.match(/silence_end:\s*([0-9.]+)\s*\|\s*silence_duration:\s*([0-9.]+)/);
      if (em && curStart !== null) {
        silences.push({ start: curStart, end: parseFloat(em[1]), dur: parseFloat(em[2]) });
        curStart = null;
      }
    }
    if (curStart !== null) {
      silences.push({ start: curStart, end: totalDur, dur: Math.max(0, totalDur - curStart) });
    }
    let speechStart = 0;
    if (silences.length > 0 && silences[0].start <= 0.15 && silences[0].end < totalDur * 0.5) {
      speechStart = Math.max(0, silences[0].end - 0.04);
    }
    let speechEnd = totalDur;
    const last = silences[silences.length - 1];
    if (last && last.end >= totalDur - 0.15 && last.start > speechStart + 0.5) {
      speechEnd = Math.min(totalDur, last.start + 0.06);
    }
    return { totalDur, speechStart, speechEnd, speechDur: Math.max(0.5, speechEnd - speechStart) };
  } catch {
    return { totalDur, speechStart: 0, speechEnd: totalDur, speechDur: totalDur };
  }
}

export async function runTalkingHeadOmni(
  projectDir,
  storyboard,
  hostBeats,
  portraitPath,
  thDir,
  opts,
  { runBin, probeMedia, ffmpegBin, emitEvent }
) {
  const { aiBeta: beta } = requireGeminiClient();
  const videoModel = storyboard.videoModel || 'gemini-omni-1.2-flash';
  const portraitBuf = await sharp(portraitPath)
    .resize(720, 1280, { fit: 'cover', position: 'top' })
    .jpeg({ quality: 92 })
    .toBuffer();
  const portraitB64 = portraitBuf.toString('base64');

  const t0 = Date.now();
  await mapPool(hostBeats, 3, async (beat, idx) => {
    const beatMp4 = path.join(thDir, `beat-${beat.id}.mp4`);
    if (!opts.force && fs.existsSync(beatMp4) && fs.statSync(beatMp4).size > 10000) {
      const p = await probeMedia(beatMp4);
      console.log(`  [Talking Head:omni ${beat.id}] Cached (${p.duration.toFixed(2)}s)`);
      emitEvent?.('beat', { stage: 'talking-head', beatId: beat.id, status: 'cached', index: idx + 1, total: hostBeats.length });
      return beatMp4;
    }

    emitEvent?.('beat', { stage: 'talking-head', beatId: beat.id, status: 'running', index: idx + 1, total: hostBeats.length });
    const metaPath = path.join(projectDir, 'audio', `beat-${beat.id}.json`);
    const meta = fs.existsSync(metaPath)
      ? JSON.parse(fs.readFileSync(metaPath, 'utf8'))
      : { speechDurationSec: 5.0, totalDurationSec: 5.5 };
    const targetSpeechSec = Math.max(1.2, meta.speechDurationSec || 5.0);
    const targetTotalSec = Math.max(targetSpeechSec + 0.35, (meta.totalDurationSec || targetSpeechSec) + 0.5);
    const reqDur = Math.min(15, Math.max(5, Math.ceil(targetSpeechSec + 1.5)));

    const safeSpoken = (beat.spokenText || '')
      .replace(/"/g, "'")
      .replace(/\bshit\b/gi, 'stuff')
      .replace(/\bfuck(ing|ed)?\b/gi, 'mess')
      .replace(/\bdamn\b/gi, 'darn');

    const prompt = `Use this image as the starting frame. In a single continuous unbroken static studio shot with no scene cuts and no camera movement, the host looks directly into the camera and speaks warmly with natural mouth movements, blinking eyes, subtle thoughtful head nods, and expressive eyebrows, saying: "${safeSpoken}" Strictly dry studio voice only, no background music, no sound effects. Keep the exact character, face, hair, outfit, background, and lighting completely unchanged. Strictly no text, no captions, no watermarks.`;

    const rawMp4 = path.join(thDir, `_raw_omni_${beat.id}.mp4`);
    console.log(`  [Talking Head:omni ${beat.id}] Generating ${reqDur}s clip (target speech ${targetSpeechSec.toFixed(2)}s)...`);

    await withRetry(`Omni talking-head beat ${beat.id}`, async () => {
      let inter = await beta.interactions.create({
        model: videoModel,
        input: [
          { type: 'image', data: portraitB64, mime_type: 'image/jpeg' },
          { type: 'text', text: prompt },
        ],
        response_format: {
          type: 'video',
          aspect_ratio: '9:16',
          duration: `${reqDur}s`,
          resolution: '720p',
        },
      });
      inter = await waitForInteraction(beta, inter, `Omni talking-head ${beat.id}`);
      const vidObj = extractMediaFromInteraction(inter, 'video');
      if (!vidObj) throw new Error(`No video returned for Omni talking-head beat ${beat.id}`);
      await saveInteractionMedia(vidObj, rawMp4);
    }, 2);

    const bounds = await detectAudioSpeechBounds(rawMp4, { runBin, probeMedia, ffmpegBin });
    const ptsScale = Math.min(1.45, Math.max(0.68, targetSpeechSec / bounds.speechDur));
    const syncedSpeechDur = bounds.speechDur * ptsScale;
    const tailPadSec = Math.max(0.3, targetTotalSec - syncedSpeechDur + 0.25);

    await runBin(ffmpegBin, [
      '-y',
      '-ss', bounds.speechStart.toFixed(3),
      '-t', bounds.speechDur.toFixed(3),
      '-i', rawMp4,
      '-vf', `setpts=${ptsScale.toFixed(5)}*PTS,fps=30,tpad=stop_mode=clone:stop_duration=${tailPadSec.toFixed(3)},format=yuv420p`,
      '-t', targetTotalSec.toFixed(3),
      '-r', '30',
      '-c:v', 'libx264', '-preset', 'medium', '-crf', '18', '-pix_fmt', 'yuv420p', '-an',
      beatMp4,
    ]);
    if (fs.existsSync(rawMp4)) fs.unlinkSync(rawMp4);

    const bp = await probeMedia(beatMp4);
    console.log(`\n  ✓ [Talking Head:omni ${beat.id}] Synced ${bounds.speechDur.toFixed(2)}s -> ${targetSpeechSec.toFixed(2)}s (${ptsScale.toFixed(2)}x) -> beat-${beat.id}.mp4 (${bp.duration.toFixed(2)}s)`);
    emitEvent?.('beat', { stage: 'talking-head', beatId: beat.id, status: 'done', index: idx + 1, total: hostBeats.length });
    return beatMp4;
  });

  console.log(`  ✓ [Talking Head:omni] Completed ${hostBeats.length} per-beat clip(s) in ${((Date.now() - t0) / 1000).toFixed(1)}s`);
  return thDir;
}

export async function generateMusicGemini(storyboard, musicDir, outAudio, { runBin, probeMedia, ffmpegBin }) {
  const { aiBeta: beta } = requireGeminiClient();
  const modelsToTry = [storyboard.musicModel || 'lyria-3.5', 'lyria-3-pro-preview'];
  let succeeded = false;

  for (const model of modelsToTry) {
    try {
      console.log(`  [Music] Generating underscore with ${model}...`);
      let interaction = await beta.interactions.create({
        model,
        input: storyboard.musicPrompt || 'Minimalist cinematic documentary film-essay instrumental underscore, warm piano and strings, no vocals',
      });
      interaction = await waitForInteraction(beta, interaction, `Music ${model}`);
      const audioObj = extractMediaFromInteraction(interaction, 'audio');
      if (!audioObj) throw new Error(`No audio returned from ${model}`);

      const tmpExt = (audioObj.mime_type || '').includes('wav') ? '.wav' : '.mp3';
      const tmpFile = path.join(musicDir, `_raw${tmpExt}`);
      await saveInteractionMedia(audioObj, tmpFile);

      await runBin(ffmpegBin, [
        '-y', '-i', tmpFile,
        '-ar', '48000', '-ac', '2', '-b:a', '192k',
        outAudio,
      ]);
      if (fs.existsSync(tmpFile)) fs.unlinkSync(tmpFile);

      const p = await probeMedia(outAudio);
      console.log(`\n  ✓ [Music] Generated ${p.duration.toFixed(1)}s underscore with ${model}`);
      succeeded = true;
      break;
    } catch (e) {
      console.warn(`  [Music] ${model} failed: ${(e.message || e).slice(0, 220)}`);
    }
  }

  if (!succeeded) {
    console.warn('  ⚠ Proceeding without musical underscore (voice-only master).');
  }
}
