/**
 * Article Ingestion & Offline Storyboard Builder
 * Supports:
 *   1. Article URLs (with strict SSRF protection & HTML readability extraction)
 *   2. Markdown (.md) files (with YAML frontmatter parsing)
 *   3. Plain text articles
 *   4. Zero-API-key offline storyboard drafting (plus optional Gemini text enrichment)
 */

import dns from 'node:dns/promises';
import net from 'node:net';

const MAX_FETCH_BYTES = 2 * 1024 * 1024; // 2 MB cap
const FETCH_TIMEOUT_MS = 12_000;

function isPrivateOrReservedIp(ip) {
  if (!ip) return true;
  if (net.isIPv4(ip)) {
    const parts = ip.split('.').map(Number);
    if (parts.length !== 4 || parts.some((n) => Number.isNaN(n))) return true;
    const [a, b] = parts;
    if (a === 0 || a === 10 || a === 127) return true;
    if (a === 169 && b === 254) return true; // link-local / cloud metadata
    if (a === 172 && b >= 16 && b <= 31) return true;
    if (a === 192 && b === 168) return true;
    if (a === 100 && b >= 64 && b <= 127) return true; // CGNAT
    if (a >= 224) return true; // multicast / reserved
    return false;
  }
  if (net.isIPv6(ip)) {
    const lower = ip.toLowerCase();
    if (lower === '::1' || lower === '::' || lower.startsWith('fc') || lower.startsWith('fd') || lower.startsWith('fe80')) {
      return true;
    }
    if (lower.startsWith('::ffff:')) {
      return isPrivateOrReservedIp(lower.slice(7));
    }
    return false;
  }
  return true;
}

export async function assertSafePublicUrl(rawUrl) {
  let parsed;
  try {
    parsed = new URL(String(rawUrl || '').trim());
  } catch {
    throw new Error('Invalid URL format.');
  }
  if (parsed.protocol !== 'http:' && parsed.protocol !== 'https:') {
    throw new Error('Only http:// and https:// URLs are allowed.');
  }
  const hostname = parsed.hostname.toLowerCase();
  if (hostname === 'localhost' || hostname.endsWith('.local') || hostname.endsWith('.internal')) {
    throw new Error('Local/internal hostnames are blocked for security.');
  }
  if (net.isIP(hostname)) {
    if (isPrivateOrReservedIp(hostname)) {
      throw new Error('Private or reserved IP addresses are blocked.');
    }
  } else {
    const records = await dns.lookup(hostname, { all: true });
    if (!records || records.length === 0) {
      throw new Error(`Could not resolve hostname: ${hostname}`);
    }
    for (const rec of records) {
      if (isPrivateOrReservedIp(rec.address)) {
        throw new Error('Resolved IP address is private or reserved (SSRF blocked).');
      }
    }
  }
  return parsed.toString();
}

function decodeHtmlEntities(str) {
  return String(str || '')
    .replace(/&nbsp;/gi, ' ')
    .replace(/&amp;/gi, '&')
    .replace(/&quot;/gi, '"')
    .replace(/&#39;|&apos;/gi, "'")
    .replace(/&lt;/gi, '<')
    .replace(/&gt;/gi, '>')
    .replace(/&#(\d+);/g, (_, n) => String.fromCharCode(Number(n)))
    .replace(/&#x([0-9a-f]+);/gi, (_, h) => String.fromCharCode(parseInt(h, 16)));
}

function extractMetaTag(html, attrName, attrVal) {
  const re = new RegExp(
    `<meta[^>]+${attrName}=["']${attrVal}["'][^>]+content=["']([^"']+)["']|<meta[^>]+content=["']([^"']+)["'][^>]+${attrName}=["']${attrVal}["']`,
    'i'
  );
  const m = html.match(re);
  return m ? decodeHtmlEntities((m[1] || m[2] || '').trim()) : '';
}

export function extractArticleFromHtml(html, sourceUrl = '') {
  const titleMatch = html.match(/<title[^>]*>([\s\S]*?)<\/title>/i);
  const ogTitle = extractMetaTag(html, 'property', 'og:title');
  const ogDesc = extractMetaTag(html, 'property', 'og:description') || extractMetaTag(html, 'name', 'description');
  const ogImage = extractMetaTag(html, 'property', 'og:image');

  const rawTitle = ogTitle || (titleMatch ? decodeHtmlEntities(titleMatch[1].replace(/\s+/g, ' ').trim()) : '');

  // Strip scripts, styles, nav, footer, header, aside, svg, noscript
  let body = html;
  const articleMatch = html.match(/<article\b[^>]*>([\s\S]*?)<\/article>/i) || html.match(/<main\b[^>]*>([\s\S]*?)<\/main>/i);
  if (articleMatch && articleMatch[1].length > 350) {
    body = articleMatch[1];
  } else {
    const bodyMatch = html.match(/<body\b[^>]*>([\s\S]*?)<\/body>/i);
    if (bodyMatch) body = bodyMatch[1];
  }

  body = body
    .replace(/<(script|style|noscript|svg|nav|footer|header|aside|form|button|iframe)\b[^>]*>[\s\S]*?<\/\1>/gi, '\n')
    .replace(/<!--[\s\S]*?-->/g, '')
    .replace(/<\/(p|h1|h2|h3|h4|li|blockquote|div|section)>/gi, '\n\n')
    .replace(/<br\s*\/?>/gi, '\n')
    .replace(/<[^>]+>/g, ' ');

  const text = decodeHtmlEntities(body)
    .split('\n')
    .map((line) => line.replace(/\s+/g, ' ').trim())
    .filter((line) => line.length > 0)
    .join('\n\n')
    .replace(/\n{3,}/g, '\n\n')
    .trim();

  let resolvedImage = null;
  if (ogImage) {
    try {
      resolvedImage = new URL(ogImage, sourceUrl || undefined).toString();
    } catch {
      resolvedImage = null;
    }
  }

  return {
    title: rawTitle || inferTitleFromText(text),
    subtitle: ogDesc || '',
    content: text,
    sourceUrl,
    coverImageUrl: resolvedImage,
  };
}

export async function fetchArticleFromUrl(rawUrl) {
  const safeUrl = await assertSafePublicUrl(rawUrl);
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), FETCH_TIMEOUT_MS);
  try {
    const res = await fetch(safeUrl, {
      redirect: 'follow',
      signal: controller.signal,
      headers: {
        'User-Agent': 'ArticleToVideoStudio/1.0 (+https://github.com/article-to-video)',
        Accept: 'text/html, text/markdown, text/plain;q=0.9, */*;q=0.1',
      },
    });
    if (!res.ok) {
      throw new Error(`Failed to fetch URL (HTTP ${res.status})`);
    }
    // Validate final redirected URL against SSRF as well
    if (res.url && res.url !== safeUrl) {
      await assertSafePublicUrl(res.url);
    }

    const reader = res.body?.getReader();
    if (!reader) {
      const text = await res.text();
      return parseFetchedPayload(text, res.headers.get('content-type') || '', res.url || safeUrl);
    }
    const chunks = [];
    let total = 0;
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      total += value.byteLength;
      if (total > MAX_FETCH_BYTES) {
        reader.cancel().catch(() => {});
        throw new Error('Fetched article exceeds 2 MB safety limit.');
      }
      chunks.push(value);
    }
    const raw = Buffer.concat(chunks).toString('utf8');
    return parseFetchedPayload(raw, res.headers.get('content-type') || '', res.url || safeUrl);
  } finally {
    clearTimeout(timer);
  }
}

function parseFetchedPayload(raw, contentType, url) {
  if (contentType.includes('text/markdown') || url.toLowerCase().endsWith('.md')) {
    return parseMarkdownArticle(raw, url);
  }
  if (contentType.includes('text/plain')) {
    return parsePlainTextArticle(raw, '', url);
  }
  return extractArticleFromHtml(raw, url);
}

export function parseMarkdownArticle(md, sourceLabel = '') {
  let text = String(md || '').replace(/\r\n?/g, '\n').trim();
  let title = '';
  let subtitle = '';

  // Optional YAML frontmatter
  if (text.startsWith('---\n')) {
    const endIdx = text.indexOf('\n---\n', 4);
    if (endIdx !== -1) {
      const fm = text.slice(4, endIdx);
      const tMatch = fm.match(/^title:\s*["']?(.+?)["']?\s*$/m);
      const sMatch = fm.match(/^(?:subtitle|description):\s*["']?(.+?)["']?\s*$/m);
      if (tMatch) title = tMatch[1].trim();
      if (sMatch) subtitle = sMatch[1].trim();
      text = text.slice(endIdx + 5).trim();
    }
  }

  // First H1 heading if no frontmatter title
  if (!title) {
    const h1 = text.match(/^#\s+(.+)$/m);
    if (h1) {
      title = h1[1].replace(/[*_`]/g, '').trim();
    }
  }

  const cleanContent = stripMarkdownToSpeakable(text);
  return {
    title: title || inferTitleFromText(cleanContent),
    subtitle,
    content: cleanContent,
    rawContent: text,
    sourceUrl: sourceLabel,
    coverImageUrl: null,
  };
}

export function parsePlainTextArticle(raw, titleOverride = '', sourceLabel = '') {
  const cleanContent = stripMarkdownToSpeakable(String(raw || ''));
  return {
    title: (titleOverride || '').trim() || inferTitleFromText(cleanContent),
    subtitle: '',
    content: cleanContent,
    rawContent: String(raw || ''),
    sourceUrl: sourceLabel,
    coverImageUrl: null,
  };
}

export function stripMarkdownToSpeakable(md) {
  return String(md || '')
    .replace(/```[\s\S]*?```/g, ' ')
    .replace(/!\[[^\]]*\]\([^)]*\)/g, ' ')
    .replace(/\[([^\]]+)\]\([^)]*\)/g, '$1')
    .replace(/https?:\/\/\S+/gi, '')
    .replace(/^#{1,6}\s+/gm, '')
    .replace(/\*\*(.+?)\*\*/g, '$1')
    .replace(/\*(.+?)\*/g, '$1')
    .replace(/`([^`]+)`/g, '$1')
    .replace(/^>\s?/gm, '')
    .replace(/\r\n?/g, '\n')
    .replace(/\n{3,}/g, '\n\n')
    .trim();
}

export function inferTitleFromText(text) {
  const firstLine = String(text || '').split('\n').map((l) => l.trim()).find(Boolean) || 'Untitled Video Essay';
  if (firstLine.length <= 78) return firstLine;
  return `${firstLine.slice(0, 72).replace(/\s+\S*$/, '')}...`;
}

/**
 * Splits verbatim article text into well-paced beats (target ~35-65 words per beat, up to maxBeats)
 * without ever dropping or censoring a single sentence.
 */
export function splitTextIntoBeats(cleanText, targetBeats = 10) {
  const paragraphs = String(cleanText || '')
    .split(/\n{2,}/)
    .map((p) => p.replace(/\s+/g, ' ').trim())
    .filter(Boolean);

  // Split paragraphs into sentences
  const sentences = [];
  for (const para of paragraphs) {
    const parts = para.split(/(?<=[.!?])\s+/).map((s) => s.trim()).filter(Boolean);
    for (const s of parts) sentences.push(s);
  }
  if (sentences.length === 0) return [];

  const totalWords = sentences.reduce((acc, s) => acc + s.split(/\s+/).length, 0);
  const clampedTarget = Math.max(2, Math.min(18, Number(targetBeats) || 10));
  const wordsPerBeat = Math.max(16, Math.round(totalWords / clampedTarget));

  const groups = [];
  let cur = [];
  let curWords = 0;

  for (let i = 0; i < sentences.length; i++) {
    const s = sentences[i];
    const w = s.split(/\s+/).length;
    if (cur.length > 0 && curWords + w > wordsPerBeat * 1.18 && groups.length < clampedTarget - 1) {
      groups.push(cur.join(' '));
      cur = [s];
      curWords = w;
    } else {
      cur.push(s);
      curWords += w;
    }
  }
  if (cur.length > 0) groups.push(cur.join(' '));
  return groups;
}

const CAMERA_MOTIONS = ['push_in', 'pan_right', 'pull_back', 'pan_left'];
const STAMP_PALETTE = ['#D97706', '#0284C7', '#DC2626', '#059669', '#D97706'];

/**
 * 100% offline deterministic storyboard generator (zero API keys required).
 * Produces a ready-to-render storyboard.json with dynamic layout choreography
 * (visual_only opener, Rounded Cinema PiP, Centered Hero Host cards, and hero video beats).
 */
export function buildOfflineStoryboard(article, options = {}) {
  const targetBeats = Math.max(3, Math.min(18, Number(options.maxBeats) || 10));
  const aspectRatio = options.aspectRatio === '16:9' ? '16:9' : '9:16';
  const width = aspectRatio === '16:9' ? 1920 : 1080;
  const height = aspectRatio === '16:9' ? 1080 : 1920;
  const beatTexts = splitTextIntoBeats(article.content, targetBeats);
  if (beatTexts.length === 0) {
    throw new Error('Article text is empty after cleanup.');
  }

  const heroInterval = Math.max(3, Math.floor(beatTexts.length / 3));
  const heroHostIndices = new Set();
  if (beatTexts.length >= 5) {
    heroHostIndices.add(Math.floor(beatTexts.length * 0.42));
    heroHostIndices.add(Math.floor(beatTexts.length * 0.78));
  }

  const beats = beatTexts.map((spokenText, idx) => {
    const id = String(idx + 1).padStart(2, '0');
    const isFirst = idx === 0;
    const isLast = idx === beatTexts.length - 1;
    const isOpeningHook = idx === 0 || idx === 1 || (beatTexts.length >= 4 && idx === 2);
    const isHeroHost = !isFirst && !isLast && heroHostIndices.has(idx);
    const layout = isFirst ? 'visual_only' : isHeroHost ? 'hero_host' : 'pip';
    const heroVideo = !isHeroHost && (isOpeningHook || (idx > 2 && idx % heroInterval === 0));

    const visualScene = isHeroHost
      ? 'Minimalist deep charcoal and warm amber studio backdrop plate with subtle architectural bokeh light rays, clean uncluttered upper-frame depth for centered host card overlay.'
      : `Cinematic 35mm documentary editorial scene illustrating: ${spokenText.slice(0, 220)}. Rich natural lighting, primary subject framed inside the upper two-thirds leaving the bottom quarter dark and uncluttered for captions and lower-left PiP host framing, Kodak Vision3 film grain.`;

    return {
      id,
      section: isFirst ? null : isLast ? 'CONCLUSION' : `PART ${id}`,
      layout,
      useAttachedImage: false,
      heroVideo,
      clipDurationSec: 4,
      pauseAfterSec: isLast ? 0.5 : isFirst ? 0.15 : 0.3,
      cameraMotion: CAMERA_MOTIONS[idx % CAMERA_MOTIONS.length],
      stampColor: STAMP_PALETTE[idx % STAMP_PALETTE.length],
      graphicOverlay: null,
      allowSceneText: false,
      diegeticText: null,
      editorialGraphic: null,
      ttsStyle: 'Clear, sharp, articulate cultural documentary essayist cadence',
      spokenText,
      referenceImages: [],
      visualPrompt: visualScene,
      motionPrompt: heroVideo
        ? `Smooth continuous cinematic camera glide illustrating ${spokenText.slice(0, 140)}, subtle ambient motion, single unbroken shot, no scene cuts, no text.`
        : null,
    };
  });

  return {
    projectId: options.projectId || `proj-${Date.now()}`,
    title: article.title || 'Untitled Video Essay',
    subtitle: article.subtitle || 'Narrated Visual Essay',
    kicker: (options.kicker || 'VIDEO ESSAY').toUpperCase(),
    endHeadline: (options.endHeadline || 'STAY CURIOUS.').toUpperCase(),
    endTagline: article.subtitle || article.title || 'Generated with Article-to-Video Studio',
    endMeta: (options.brandName || 'ARTICLE-TO-VIDEO STUDIO').toUpperCase(),
    brandName: options.brandName || 'ARTICLE-TO-VIDEO',
    accentColor: options.accentColor || '#D4A657',
    aspectRatio,
    width,
    height,
    fps: 30,
    titleDurSec: 0,
    endDurSec: 3.6,
    xfadeSec: 0.25,
    offline: options.offline !== false,
    localImageModel: options.localImageModel || 'z-image',
    talkingHeadEngine: options.talkingHeadEngine || 'flashhead',
    flashheadVariant: options.flashheadVariant || 'pro',
    ttsModel: 'gemini-3.8-flash-tts',
    voiceDesign: {
      displayName: 'Editorial Cultural Critic',
      gender: 'male',
      languageCode: 'en-US',
      prompt: 'A sharp, articulate cultural critic and documentary essayist in his early 30s with a rich grounded baritone voice, crisp diction, and tight documentary pacing.',
    },
    fallbackVoice: 'Charon',
    portraitModel: 'gemini-3-pro-image',
    imageModel: 'gemini-nano-banana-2.1',
    videoModel: 'gemini-omni-1.2-flash',
    musicModel: 'lyria-3.5',
    portraitPrompt:
      'Photorealistic medium close-up studio portrait of an articulate documentary essayist in their early 30s, warm intelligent eyes looking directly into the camera lens, dark textured overshirt over matte black tee, softly blurred warm mahogany study with bookshelves, warm tungsten key light, poised neutral closed-mouth expression, generous headroom above head, 85mm cinema lens, Kodak Vision3 grain, strictly no text, no logos.',
    styleBible:
      'Prestige editorial documentary visual essay art direction: moody 35mm Kodak Vision3 film texture, rich natural light, deliberate focal composition in the upper two-thirds of the canvas so the bottom quarter stays dark, uncluttered, and safe for subtitles.',
    musicPrompt:
      'Minimalist documentary film-essay instrumental score, strictly no vocals, no lyrics, 88 BPM. Warm felt piano, subtle bowed cello, muted acoustic pulse, and gentle atmospheric resolution.',
    sourceUrl: article.sourceUrl || null,
    beats,
  };
}
