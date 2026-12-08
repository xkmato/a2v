/**
 * Deterministic 2K Editorial Graphics Renderer (`sharp` + pure inline SVG)
 * and Smart Diffusion Prompt Builder.
 *
 * Renders razor-sharp dark-mode editorial diagrams, comparisons, hierarchies,
 * cultural taxonomies, stat cards, and thesis cards with 100% accurate typography
 * and strict vertical safe-zone clearance for 9:16 subtitles and section pills.
 */

import fs from 'node:fs';
import path from 'node:path';
import sharp from 'sharp';

const SERIF_FONT = "Georgia, 'DejaVu Serif', 'Liberation Serif', serif";
const SANS_FONT = "'DejaVu Sans', 'Liberation Sans', 'Ubuntu Sans', Arial, sans-serif";

/**
 * Strip ASCII control characters and escape XML special characters.
 * @param {unknown} value
 * @returns {string}
 */
export function escapeXml(value) {
  return String(value ?? '')
    .replace(/[\x00-\x08\x0B\x0C\x0E-\x1F\x7F]/g, '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&apos;');
}

/**
 * Strict hex color allowlist to prevent injection inside SVG attributes.
 * @param {unknown} val
 * @param {string} fallback
 * @returns {string}
 */
export function safeHexColor(val, fallback = '#D4A657') {
  if (typeof val === 'string' && /^#[0-9a-fA-F]{6}$/.test(val.trim())) {
    return val.trim().toUpperCase();
  }
  return fallback;
}

/**
 * @param {Record<string, any> | null | undefined} beat
 * @returns {boolean}
 */
export function isEditorialGraphicBeat(beat) {
  return Boolean(
    beat &&
      typeof beat.editorialGraphic === 'object' &&
      beat.editorialGraphic !== null &&
      !Array.isArray(beat.editorialGraphic)
  );
}

/**
 * Builds a clean diffusion prompt with automatic diegetic-text vs pure-photo guardrails.
 * @param {Record<string, any>} storyboard
 * @param {Record<string, any>} beat
 * @returns {string}
 */
export function buildBeatDiffusionPrompt(storyboard, beat) {
  const baseStyle = String(storyboard?.styleBible || '').trim();
  const scene = String(beat?.visualPrompt || '').trim();
  const parts = [];
  if (baseStyle) parts.push(baseStyle);
  if (scene) parts.push(`Scene: ${scene}`);

  const diegetic = String(beat?.diegeticText || '').trim();
  const hasQuotedSign =
    /["“”'][^"“”']{1,40}["“”']/.test(scene) &&
    /\b(sign|placard|banner|poster|headline|newspaper|chalkboard|book|label|reads|reading|titled|inscribed)\b/i.test(
      scene
    );
  const wantsSceneText = Boolean(beat?.allowSceneText || diegetic || hasQuotedSign);

  if (diegetic && !scene.includes(diegetic)) {
    parts.push(`Visible in-scene text reads "${diegetic}" in clear, legible, accurately spelled lettering.`);
  } else if (!wantsSceneText && !/no text/i.test(scene)) {
    parts.push('Pure photographic visual without any text, letters, numbers, diagrams, or watermarks.');
  }

  return parts.join('\n\n');
}

function wrapLines(text, maxChars) {
  const words = String(text ?? '').trim().split(/\s+/).filter(Boolean);
  if (words.length === 0) return [];
  const lines = [];
  let cur = '';
  for (const w of words) {
    if (!cur) {
      cur = w;
    } else if (cur.length + 1 + w.length <= maxChars) {
      cur += ` ${w}`;
    } else {
      lines.push(cur);
      cur = w;
    }
  }
  if (cur) lines.push(cur);
  return lines;
}

function fitTextBlock(text, maxBoxWidth, baseFontSize, minFontSize, maxLines = 3) {
  const clean = String(text ?? '').trim();
  if (!clean) return { lines: [], fontSize: baseFontSize };
  for (let fs = baseFontSize; fs >= minFontSize; fs -= 2) {
    const maxChars = Math.max(4, Math.floor(maxBoxWidth / (fs * 0.62)));
    const lines = wrapLines(clean, maxChars);
    if (lines.length <= maxLines) {
      return { lines, fontSize: fs };
    }
  }
  const fallbackChars = Math.max(4, Math.floor(maxBoxWidth / (minFontSize * 0.62)));
  return { lines: wrapLines(clean, fallbackChars).slice(0, maxLines), fontSize: minFontSize };
}

function resolveTone(tone, accentHex) {
  const t = String(tone || 'gold').toLowerCase();
  if (t === 'crimson' || t === 'danger' || t === 'negative' || t === 'red') {
    return {
      stroke: '#D46A6A',
      text: '#F29B9B',
      badgeText: '#F8D4D4',
      fill: '#1D1114',
      glow: '#D46A6A',
    };
  }
  if (t === 'slate' || t === 'muted' || t === 'neutral' || t === 'gray') {
    return {
      stroke: '#64728A',
      text: '#B8C2D4',
      badgeText: '#D8E0EE',
      fill: '#131722',
      glow: '#64728A',
    };
  }
  if (t === 'cream' || t === 'light' || t === 'white') {
    return {
      stroke: '#E8DFCF',
      text: '#FDF8EE',
      badgeText: '#FDF8EE',
      fill: '#181C26',
      glow: '#E8DFCF',
    };
  }
  return {
    stroke: accentHex,
    text: '#F3D28A',
    badgeText: '#FDF8EE',
    fill: '#1B1710',
    glow: accentHex,
  };
}

function renderIconSvg(name, cx, cy, size, color) {
  const icon = String(name || 'circle').toLowerCase().trim();
  const sw = Math.max(2.5, +(size * 0.068).toFixed(2));
  const r = size * 0.36;
  const strokeAttrs = `fill="none" stroke="${color}" stroke-width="${sw}" stroke-linecap="round" stroke-linejoin="round"`;

  switch (icon) {
    case 'lock':
      return `
        <rect x="${cx - r * 0.72}" y="${cy - r * 0.12}" width="${r * 1.44}" height="${r * 1.05}" rx="${r * 0.18}" ${strokeAttrs}/>
        <path d="M ${cx - r * 0.44} ${cy - r * 0.12} V ${cy - r * 0.54} A ${r * 0.44} ${r * 0.44} 0 0 1 ${cx + r * 0.44} ${cy - r * 0.54} V ${cy - r * 0.12}" ${strokeAttrs}/>
        <circle cx="${cx}" cy="${cy + r * 0.36}" r="${r * 0.12}" fill="${color}"/>
      `;
    case 'unlock':
    case 'cracked-lock':
      return `
        <rect x="${cx - r * 0.72}" y="${cy - r * 0.05}" width="${r * 1.44}" height="${r * 1.0}" rx="${r * 0.18}" ${strokeAttrs}/>
        <path d="M ${cx - r * 0.44} ${cy - r * 0.05} V ${cy - r * 0.54} A ${r * 0.44} ${r * 0.44} 0 0 1 ${cx + r * 0.42} ${cy - r * 0.62}" ${strokeAttrs}/>
        <path d="M ${cx - r * 0.06} ${cy + r * 0.15} L ${cx + r * 0.12} ${cy + r * 0.45} L ${cx - r * 0.08} ${cy + r * 0.78}" ${strokeAttrs}/>
      `;
    case 'halo':
      return `
        <circle cx="${cx}" cy="${cy}" r="${r * 0.96}" fill="none" stroke="${color}" stroke-opacity="0.32" stroke-width="${sw * 1.4}"/>
        <circle cx="${cx}" cy="${cy}" r="${r * 0.72}" ${strokeAttrs}/>
        <circle cx="${cx}" cy="${cy}" r="${r * 0.24}" fill="${color}"/>
      `;
    case 'sun': {
      const rays = [];
      for (let i = 0; i < 8; i++) {
        const ang = (i * Math.PI) / 4;
        const x1 = (cx + Math.cos(ang) * r * 0.68).toFixed(1);
        const y1 = (cy + Math.sin(ang) * r * 0.68).toFixed(1);
        const x2 = (cx + Math.cos(ang) * r * 1.05).toFixed(1);
        const y2 = (cy + Math.sin(ang) * r * 1.05).toFixed(1);
        rays.push(`<line x1="${x1}" y1="${y1}" x2="${x2}" y2="${y2}" ${strokeAttrs}/>`);
      }
      return `<circle cx="${cx}" cy="${cy}" r="${r * 0.45}" ${strokeAttrs}/>${rays.join('')}`;
    }
    case 'triangle-down':
      return `<polygon points="${cx - r * 0.9},${cy - r * 0.72} ${cx + r * 0.9},${cy - r * 0.72} ${cx},${cy + r * 0.85}" ${strokeAttrs}/>`;
    case 'triangle-up':
      return `<polygon points="${cx},${cy - r * 0.85} ${cx + r * 0.9},${cy + r * 0.72} ${cx - r * 0.9},${cy + r * 0.72}" ${strokeAttrs}/>`;
    case 'arrow-up':
      return `
        <line x1="${cx}" y1="${cy + r * 0.85}" x2="${cx}" y2="${cy - r * 0.78}" ${strokeAttrs}/>
        <polyline points="${cx - r * 0.55},${cy - r * 0.22} ${cx},${cy - r * 0.82} ${cx + r * 0.55},${cy - r * 0.22}" ${strokeAttrs}/>
      `;
    case 'shield':
      return `
        <path d="M ${cx} ${cy - r * 0.9} L ${cx + r * 0.78} ${cy - r * 0.56} V ${cy + r * 0.08} C ${cx + r * 0.78} ${cy + r * 0.55} ${cx + r * 0.32} ${cy + r * 0.85} ${cx} ${cy + r * 0.96} C ${cx - r * 0.32} ${cy + r * 0.85} ${cx - r * 0.78} ${cy + r * 0.55} ${cx - r * 0.78} ${cy + r * 0.08} V ${cy - r * 0.56} Z" ${strokeAttrs}/>
      `;
    case 'scale':
      return `
        <line x1="${cx}" y1="${cy - r * 0.75}" x2="${cx}" y2="${cy + r * 0.8}" ${strokeAttrs}/>
        <line x1="${cx - r * 0.48}" y1="${cy + r * 0.8}" x2="${cx + r * 0.48}" y2="${cy + r * 0.8}" ${strokeAttrs}/>
        <line x1="${cx - r * 0.8}" y1="${cy - r * 0.45}" x2="${cx + r * 0.8}" y2="${cy - r * 0.45}" ${strokeAttrs}/>
        <path d="M ${cx - r * 0.8} ${cy - r * 0.45} L ${cx - r * 1.0} ${cy + r * 0.12} H ${cx - r * 0.6} Z" ${strokeAttrs}/>
        <path d="M ${cx + r * 0.8} ${cy - r * 0.45} L ${cx + r * 0.6} ${cy + r * 0.12} H ${cx + r * 1.0} Z" ${strokeAttrs}/>
      `;
    case 'compass':
      return `
        <circle cx="${cx}" cy="${cy}" r="${r * 0.88}" ${strokeAttrs}/>
        <polygon points="${cx},${cy - r * 0.58} ${cx + r * 0.18},${cy} ${cx},${cy + r * 0.58} ${cx - r * 0.18},${cy}" ${strokeAttrs}/>
      `;
    case 'ban':
      return `
        <circle cx="${cx}" cy="${cy}" r="${r * 0.84}" ${strokeAttrs}/>
        <line x1="${cx - r * 0.58}" y1="${cy - r * 0.58}" x2="${cx + r * 0.58}" y2="${cy + r * 0.58}" ${strokeAttrs}/>
      `;
    case 'check':
      return `
        <circle cx="${cx}" cy="${cy}" r="${r * 0.88}" ${strokeAttrs}/>
        <polyline points="${cx - r * 0.42},${cy + r * 0.02} ${cx - r * 0.1},${cy + r * 0.34} ${cx + r * 0.46},${cy - r * 0.32}" ${strokeAttrs}/>
      `;
    case 'pillars':
      return `
        <line x1="${cx - r * 0.85}" y1="${cy - r * 0.6}" x2="${cx + r * 0.85}" y2="${cy - r * 0.6}" ${strokeAttrs}/>
        <line x1="${cx - r * 0.85}" y1="${cy + r * 0.72}" x2="${cx + r * 0.85}" y2="${cy + r * 0.72}" ${strokeAttrs}/>
        <line x1="${cx - r * 0.55}" y1="${cy - r * 0.6}" x2="${cx - r * 0.55}" y2="${cy + r * 0.72}" ${strokeAttrs}/>
        <line x1="${cx}" y1="${cy - r * 0.6}" x2="${cx}" y2="${cy + r * 0.72}" ${strokeAttrs}/>
        <line x1="${cx + r * 0.55}" y1="${cy - r * 0.6}" x2="${cx + r * 0.55}" y2="${cy + r * 0.72}" ${strokeAttrs}/>
      `;
    case 'spark':
      return `
        <path d="M ${cx} ${cy - r * 0.92} Q ${cx} ${cy} ${cx + r * 0.92} ${cy} Q ${cx} ${cy} ${cx} ${cy + r * 0.92} Q ${cx} ${cy} ${cx - r * 0.92} ${cy} Q ${cx} ${cy} ${cx} ${cy - r * 0.92} Z" ${strokeAttrs}/>
      `;
    default:
      return `
        <circle cx="${cx}" cy="${cy}" r="${r * 0.78}" ${strokeAttrs}/>
        <circle cx="${cx}" cy="${cy}" r="${r * 0.22}" fill="${color}"/>
      `;
  }
}

function renderMultilineText(lines, x, startY, lineHeight, attrs) {
  return lines
    .map((line, i) => `<text x="${x}" y="${startY + i * lineHeight}" ${attrs}>${escapeXml(line)}</text>`)
    .join('\n');
}

function renderHeader(spec, accentHex, zone) {
  const eyebrow = String(spec.eyebrow || '').trim().toUpperCase();
  const title = String(spec.title || '').trim();
  const parts = [];
  let y = zone.top;

  if (eyebrow) {
    parts.push(
      `<text x="${zone.cx}" y="${y + 22}" text-anchor="middle" font-family="${SANS_FONT}" font-size="22" font-weight="700" fill="${accentHex}" letter-spacing="5">${escapeXml(eyebrow)}</text>`
    );
    y += 42;
  }
  if (title) {
    const fitted = fitTextBlock(title, zone.width - 80, 44, 28, 2);
    const lh = Math.round(fitted.fontSize * 1.24);
    parts.push(
      renderMultilineText(
        fitted.lines,
        zone.cx,
        y + fitted.fontSize,
        lh,
        `text-anchor="middle" font-family="${SERIF_FONT}" font-size="${fitted.fontSize}" font-weight="700" fill="#FDF8EE" letter-spacing="0.6"`
      )
    );
    y += fitted.lines.length * lh + 18;
    parts.push(
      `<line x1="${zone.cx - 84}" y1="${y}" x2="${zone.cx + 84}" y2="${y}" stroke="${accentHex}" stroke-opacity="0.7" stroke-width="2.5"/>`
    );
    y += 26;
  }
  return { svg: parts.join('\n'), contentTop: y };
}

function renderFlow(spec, accentHex, zone, contentTop) {
  const nodes = Array.isArray(spec.nodes) ? spec.nodes.slice(0, 4) : [];
  if (nodes.length === 0) return '';
  const availH = zone.bottom - contentTop;
  const maxLabelLen = Math.max(...nodes.map((n) => String(n?.label || '').length));
  const useVertical = spec.direction === 'vertical' || nodes.length >= 4 || (nodes.length === 3 && maxLabelLen > 12);

  if (!useVertical && nodes.length <= 3) {
    const n = nodes.length;
    const arrowGap = n === 2 ? 96 : 64;
    const cardW = Math.min(390, Math.floor((zone.width - arrowGap * (n - 1)) / n));
    const totalW = n * cardW + (n - 1) * arrowGap;
    const startX = Math.round(zone.cx - totalW / 2);
    const cardH = Math.min(440, Math.max(300, Math.round(availH * 0.72)));
    const cardY = Math.round(contentTop + (availH - cardH) / 2);
    const parts = [];

    nodes.forEach((node, idx) => {
      const x = startX + idx * (cardW + arrowGap);
      const tone = resolveTone(node.tone || (idx === n - 1 ? 'gold' : 'slate'), accentHex);
      const cx = x + cardW / 2;
      const iconCy = cardY + Math.round(cardH * 0.32);

      parts.push(`
        <rect x="${x}" y="${cardY}" width="${cardW}" height="${cardH}" rx="22" fill="${tone.fill}" stroke="${tone.stroke}" stroke-opacity="0.82" stroke-width="3"/>
        <circle cx="${cx}" cy="${iconCy}" r="${Math.round(Math.min(cardW, cardH) * 0.19)}" fill="#0B0D12" fill-opacity="0.55" stroke="${tone.stroke}" stroke-opacity="0.35" stroke-width="2"/>
        ${renderIconSvg(node.icon || 'circle', cx, iconCy, Math.round(Math.min(cardW, cardH) * 0.28), tone.stroke)}
      `);

      const lblFit = fitTextBlock(String(node.label || '').toUpperCase(), cardW - 36, n === 2 ? 36 : 30, 22, 2);
      const lblLh = Math.round(lblFit.fontSize * 1.2);
      const lblY = cardY + Math.round(cardH * 0.66);
      parts.push(
        renderMultilineText(
          lblFit.lines,
          cx,
          lblY,
          lblLh,
          `text-anchor="middle" font-family="${SANS_FONT}" font-size="${lblFit.fontSize}" font-weight="800" fill="${tone.badgeText}" letter-spacing="1.6"`
        )
      );

      if (node.sublabel) {
        const subFit = fitTextBlock(String(node.sublabel), cardW - 40, 22, 17, 2);
        const subY = lblY + lblFit.lines.length * lblLh + 10;
        parts.push(
          renderMultilineText(
            subFit.lines,
            cx,
            subY,
            Math.round(subFit.fontSize * 1.25),
            `text-anchor="middle" font-family="${SANS_FONT}" font-size="${subFit.fontSize}" font-weight="500" fill="${tone.text}" letter-spacing="0.4"`
          )
        );
      }

      if (idx < n - 1) {
        const ax1 = x + cardW + 14;
        const ax2 = x + cardW + arrowGap - 16;
        const ay = cardY + cardH / 2;
        parts.push(`
          <line x1="${ax1}" y1="${ay}" x2="${ax2}" y2="${ay}" stroke="${accentHex}" stroke-width="4.5" stroke-linecap="round"/>
          <polyline points="${ax2 - 14},${ay - 12} ${ax2},${ay} ${ax2 - 14},${ay + 12}" fill="none" stroke="${accentHex}" stroke-width="4.5" stroke-linecap="round" stroke-linejoin="round"/>
        `);
      }
    });

    return parts.join('\n');
  }

  const n = nodes.length;
  const arrowGap = 48;
  const cardW = Math.min(820, zone.width);
  const cardX = Math.round(zone.cx - cardW / 2);
  const cardH = Math.min(185, Math.floor((availH - arrowGap * (n - 1) - 20) / n));
  const totalH = n * cardH + (n - 1) * arrowGap;
  const startY = Math.round(contentTop + (availH - totalH) / 2);
  const parts = [];

  nodes.forEach((node, idx) => {
    const y = startY + idx * (cardH + arrowGap);
    const tone = resolveTone(node.tone || (idx === n - 1 ? 'gold' : 'slate'), accentHex);
    const iconCx = cardX + 76;
    const cy = y + cardH / 2;

    parts.push(`
      <rect x="${cardX}" y="${y}" width="${cardW}" height="${cardH}" rx="18" fill="${tone.fill}" stroke="${tone.stroke}" stroke-opacity="0.82" stroke-width="2.8"/>
      <circle cx="${iconCx}" cy="${cy}" r="42" fill="#0B0D12" fill-opacity="0.55" stroke="${tone.stroke}" stroke-opacity="0.4" stroke-width="2"/>
      ${renderIconSvg(node.icon || 'circle', iconCx, cy, 54, tone.stroke)}
    `);

    const textX = cardX + 146;
    const textMaxW = cardW - 178;
    const lblFit = fitTextBlock(String(node.label || '').toUpperCase(), textMaxW, 32, 22, 2);
    const lblLh = Math.round(lblFit.fontSize * 1.2);
    const hasSub = Boolean(node.sublabel);
    const lblY = hasSub ? y + Math.round(cardH * 0.44) : cy + Math.round(lblFit.fontSize * 0.35);

    parts.push(
      renderMultilineText(
        lblFit.lines,
        textX,
        lblY,
        lblLh,
        `text-anchor="start" font-family="${SANS_FONT}" font-size="${lblFit.fontSize}" font-weight="800" fill="${tone.badgeText}" letter-spacing="1.4"`
      )
    );

    if (hasSub) {
      const subFit = fitTextBlock(String(node.sublabel), textMaxW, 22, 17, 2);
      parts.push(
        renderMultilineText(
          subFit.lines,
          textX,
          lblY + lblFit.lines.length * lblLh + 6,
          Math.round(subFit.fontSize * 1.25),
          `text-anchor="start" font-family="${SANS_FONT}" font-size="${subFit.fontSize}" font-weight="500" fill="${tone.text}"`
        )
      );
    }

    if (idx < n - 1) {
      const ay1 = y + cardH + 8;
      const ay2 = y + cardH + arrowGap - 10;
      parts.push(`
        <line x1="${zone.cx}" y1="${ay1}" x2="${zone.cx}" y2="${ay2}" stroke="${accentHex}" stroke-width="4" stroke-linecap="round"/>
        <polyline points="${zone.cx - 11},${ay2 - 11} ${zone.cx},${ay2} ${zone.cx + 11},${ay2 - 11}" fill="none" stroke="${accentHex}" stroke-width="4" stroke-linecap="round" stroke-linejoin="round"/>
      `);
    }
  });

  return parts.join('\n');
}

function renderComparison(spec, accentHex, zone, contentTop) {
  const left = spec.left || {};
  const right = spec.right || {};
  const availH = zone.bottom - contentTop;
  const gap = 44;
  const colW = Math.floor((zone.width - gap) / 2);
  const cardH = Math.min(620, Math.max(420, Math.round(availH * 0.84)));
  const cardY = Math.round(contentTop + (availH - cardH) / 2);
  const cols = [
    { data: left, x: zone.left, defaultTone: 'crimson' },
    { data: right, x: zone.left + colW + gap, defaultTone: 'gold' },
  ];

  const parts = [];
  const divX = zone.cx;
  const divY1 = cardY + 28;
  const divY2 = cardY + cardH - 28;
  parts.push(`
    <line x1="${divX}" y1="${divY1}" x2="${divX}" y2="${divY2}" stroke="#2A3142" stroke-width="2.5"/>
    <circle cx="${divX}" cy="${cardY + Math.round(cardH * 0.44)}" r="26" fill="#0E1118" stroke="#3B4459" stroke-width="2"/>
    <text x="${divX}" y="${cardY + Math.round(cardH * 0.44) + 7}" text-anchor="middle" font-family="${SANS_FONT}" font-size="18" font-weight="800" fill="#9AA6BD" letter-spacing="1.5">VS</text>
  `);

  for (const col of cols) {
    const d = col.data;
    const tone = resolveTone(d.tone || col.defaultTone, accentHex);
    const cx = col.x + colW / 2;
    const iconCy = cardY + Math.round(cardH * 0.34);

    parts.push(`
      <rect x="${col.x}" y="${cardY}" width="${colW}" height="${cardH}" rx="22" fill="${tone.fill}" stroke="${tone.stroke}" stroke-opacity="0.78" stroke-width="3"/>
      <rect x="${col.x + 24}" y="${cardY}" width="${colW - 48}" height="6" rx="3" fill="${tone.stroke}" fill-opacity="0.92"/>
    `);

    if (d.eyebrow) {
      parts.push(
        `<text x="${cx}" y="${cardY + 56}" text-anchor="middle" font-family="${SANS_FONT}" font-size="20" font-weight="700" fill="${tone.text}" letter-spacing="3.5">${escapeXml(String(d.eyebrow).toUpperCase())}</text>`
      );
    }

    parts.push(`
      <circle cx="${cx}" cy="${iconCy}" r="74" fill="#0B0D12" fill-opacity="0.58" stroke="${tone.stroke}" stroke-opacity="0.35" stroke-width="2.2"/>
      ${renderIconSvg(d.icon || (col.defaultTone === 'crimson' ? 'triangle-down' : 'sun'), cx, iconCy, 108, tone.stroke)}
    `);

    const lblFit = fitTextBlock(String(d.label || '').toUpperCase(), colW - 44, 42, 26, 2);
    const lblLh = Math.round(lblFit.fontSize * 1.18);
    const lblY = cardY + Math.round(cardH * 0.62);
    parts.push(
      renderMultilineText(
        lblFit.lines,
        cx,
        lblY,
        lblLh,
        `text-anchor="middle" font-family="${SANS_FONT}" font-size="${lblFit.fontSize}" font-weight="800" fill="${tone.badgeText}" letter-spacing="1.5"`
      )
    );

    let nextY = lblY + lblFit.lines.length * lblLh + 14;
    if (d.sublabel) {
      const subText = String(d.sublabel).toUpperCase();
      const pillW = Math.min(colW - 56, Math.max(190, Math.round(subText.length * 18 + 52)));
      const pillH = 54;
      const pillX = Math.round(cx - pillW / 2);
      parts.push(`
        <rect x="${pillX}" y="${nextY}" width="${pillW}" height="${pillH}" rx="12" fill="#0B0D12" fill-opacity="0.72" stroke="${tone.stroke}" stroke-opacity="0.6" stroke-width="2"/>
        <text x="${cx}" y="${nextY + 35}" text-anchor="middle" font-family="${SANS_FONT}" font-size="24" font-weight="700" fill="${tone.text}" letter-spacing="2.2">${escapeXml(subText)}</text>
      `);
      nextY += pillH + 18;
    }

    if (Array.isArray(d.bullets) && d.bullets.length > 0) {
      for (const b of d.bullets.slice(0, 2)) {
        const bFit = fitTextBlock(String(b), colW - 48, 20, 16, 2);
        parts.push(
          renderMultilineText(
            bFit.lines,
            cx,
            nextY + 18,
            24,
            `text-anchor="middle" font-family="${SANS_FONT}" font-size="${bFit.fontSize}" font-weight="500" fill="#B8C2D4"`
          )
        );
        nextY += bFit.lines.length * 24 + 8;
      }
    }
  }

  return parts.join('\n');
}

function renderHierarchy(spec, accentHex, zone, contentTop) {
  const rawTiers = Array.isArray(spec.tiers) ? spec.tiers.slice(0, 4) : [];
  if (rawTiers.length === 0) return '';
  const direction = spec.direction === 'down' ? 'down' : 'up';
  const visualOrder = direction === 'up' ? [...rawTiers].reverse() : rawTiers;
  const n = visualOrder.length;
  const availH = zone.bottom - contentTop;
  const arrowGap = n <= 2 ? 120 : 62;
  const barH = n === 2 ? 168 : Math.min(165, Math.floor((availH - arrowGap * (n - 1) - 30) / n));
  const totalH = n * barH + (n - 1) * arrowGap;
  const startY = Math.round(contentTop + (availH - totalH) / 2);
  const parts = [];

  visualOrder.forEach((tier, idx) => {
    const isApex = direction === 'up' ? idx === 0 : idx === n - 1;
    const tone = resolveTone(tier.tone || (isApex ? 'gold' : 'slate'), accentHex);
    const y = startY + idx * (barH + arrowGap);
    const w = isApex ? 640 : Math.min(840, 640 + idx * 80);
    const x = Math.round(zone.cx - w / 2);

    if (isApex && n <= 3) {
      parts.push(`
        <rect x="${x}" y="${y}" width="${w}" height="${barH}" rx="${Math.round(barH / 2)}" fill="${tone.fill}" stroke="${tone.stroke}" stroke-width="3.5"/>
        <rect x="${x - 8}" y="${y - 8}" width="${w + 16}" height="${barH + 16}" rx="${Math.round(barH / 2 + 8)}" fill="none" stroke="${tone.stroke}" stroke-opacity="0.28" stroke-width="3"/>
      `);
    } else {
      parts.push(
        `<rect x="${x}" y="${y}" width="${w}" height="${barH}" rx="18" fill="${tone.fill}" stroke="${tone.stroke}" stroke-opacity="0.8" stroke-width="2.8"/>`
      );
    }

    const iconName = tier.icon || (isApex ? 'halo' : 'circle');
    const hasIcon = Boolean(tier.icon || isApex);
    if (hasIcon) {
      parts.push(renderIconSvg(iconName, x + 76, y + barH / 2, 62, tone.stroke));
    }

    const lblFit = fitTextBlock(String(tier.label || '').toUpperCase(), w - 180, isApex ? 44 : 34, 24, 1);
    const hasSub = Boolean(tier.sublabel);
    const lblY = hasSub ? y + Math.round(barH * 0.48) : y + Math.round(barH / 2 + lblFit.fontSize * 0.35);
    parts.push(
      renderMultilineText(
        lblFit.lines,
        zone.cx + (hasIcon ? 18 : 0),
        lblY,
        Math.round(lblFit.fontSize * 1.15),
        `text-anchor="middle" font-family="${SANS_FONT}" font-size="${lblFit.fontSize}" font-weight="800" fill="${tone.badgeText}" letter-spacing="3"`
      )
    );
    if (hasSub) {
      parts.push(
        `<text x="${zone.cx + (hasIcon ? 18 : 0)}" y="${lblY + 36}" text-anchor="middle" font-family="${SANS_FONT}" font-size="22" font-weight="500" fill="${tone.text}" letter-spacing="0.5">${escapeXml(String(tier.sublabel))}</text>`
      );
    }

    if (idx < n - 1) {
      const ayTop = y + barH + 14;
      const ayBot = y + barH + arrowGap - 14;
      if (direction === 'up') {
        parts.push(`
          <line x1="${zone.cx}" y1="${ayBot}" x2="${zone.cx}" y2="${ayTop}" stroke="${accentHex}" stroke-width="5.5" stroke-linecap="round"/>
          <polyline points="${zone.cx - 16},${ayTop + 18} ${zone.cx},${ayTop} ${zone.cx + 16},${ayTop + 18}" fill="none" stroke="${accentHex}" stroke-width="5.5" stroke-linecap="round" stroke-linejoin="round"/>
        `);
      } else {
        parts.push(`
          <line x1="${zone.cx}" y1="${ayTop}" x2="${zone.cx}" y2="${ayBot}" stroke="${accentHex}" stroke-width="5.5" stroke-linecap="round"/>
          <polyline points="${zone.cx - 16},${ayBot - 18} ${zone.cx},${ayBot} ${zone.cx + 16},${ayBot - 18}" fill="none" stroke="${accentHex}" stroke-width="5.5" stroke-linecap="round" stroke-linejoin="round"/>
        `);
      }
    }
  });

  return parts.join('\n');
}

function renderTaxonomy(spec, accentHex, zone, contentTop) {
  const pillars = Array.isArray(spec.pillars) ? spec.pillars.slice(0, 4) : [];
  if (pillars.length === 0) return '';
  const n = pillars.length;
  const availH = zone.bottom - contentTop;
  const gap = n >= 4 ? 22 : 34;
  const cardW = Math.min(280, Math.floor((zone.width - gap * (n - 1)) / n));
  const totalW = n * cardW + (n - 1) * gap;
  const startX = Math.round(zone.cx - totalW / 2);
  const cardH = Math.min(295, Math.round(availH * 0.44));
  const topY = Math.round(contentTop + Math.max(24, (availH - (cardH + 225)) / 2));
  const parts = [];

  pillars.forEach((p, idx) => {
    const x = startX + idx * (cardW + gap);
    const cx = x + cardW / 2;
    const tone = resolveTone(p.tone || 'gold', accentHex);
    const iconCy = topY + Math.round(cardH * 0.37);

    parts.push(`
      <rect x="${x}" y="${topY}" width="${cardW}" height="${cardH}" rx="20" fill="${tone.fill}" stroke="${tone.stroke}" stroke-opacity="0.78" stroke-width="2.6"/>
      <circle cx="${cx}" cy="${iconCy}" r="${Math.round(Math.min(cardW, cardH) * 0.21)}" fill="#0B0D12" fill-opacity="0.6" stroke="${tone.stroke}" stroke-opacity="0.4" stroke-width="2"/>
      ${renderIconSvg(p.icon || 'pillars', cx, iconCy, Math.round(Math.min(cardW, cardH) * 0.30), tone.stroke)}
    `);

    const lblFit = fitTextBlock(String(p.label || '').toUpperCase(), cardW - 24, n >= 4 ? 22 : 26, 18, 2);
    const lblLh = Math.round(lblFit.fontSize * 1.2);
    const lblY = topY + Math.round(cardH * 0.72);
    parts.push(
      renderMultilineText(
        lblFit.lines,
        cx,
        lblY,
        lblLh,
        `text-anchor="middle" font-family="${SANS_FONT}" font-size="${lblFit.fontSize}" font-weight="800" fill="${tone.badgeText}" letter-spacing="1.4"`
      )
    );
    if (p.sublabel) {
      const subFit = fitTextBlock(String(p.sublabel), cardW - 24, 18, 14, 1);
      parts.push(
        renderMultilineText(
          subFit.lines,
          cx,
          lblY + lblFit.lines.length * lblLh + 6,
          20,
          `text-anchor="middle" font-family="${SANS_FONT}" font-size="${subFit.fontSize}" font-weight="500" fill="${tone.text}"`
        )
      );
    }
  });

  if (spec.unifier && spec.unifier.label) {
    const uTone = resolveTone(spec.unifier.tone || 'gold', accentHex);
    const firstCx = startX + cardW / 2;
    const lastCx = startX + (n - 1) * (cardW + gap) + cardW / 2;
    const bracketTop = topY + cardH + 18;
    const bracketMid = bracketTop + 34;
    const badgeY = bracketMid + 46;

    parts.push(`
      <path d="M ${firstCx} ${bracketTop} V ${bracketMid} H ${lastCx} V ${bracketTop}" fill="none" stroke="${uTone.stroke}" stroke-opacity="0.82" stroke-width="3" stroke-linecap="round" stroke-linejoin="round"/>
      <line x1="${zone.cx}" y1="${bracketMid}" x2="${zone.cx}" y2="${badgeY - 8}" stroke="${uTone.stroke}" stroke-width="3"/>
      <circle cx="${firstCx}" cy="${bracketTop}" r="5" fill="${uTone.stroke}"/>
      <circle cx="${lastCx}" cy="${bracketTop}" r="5" fill="${uTone.stroke}"/>
    `);

    const uLabel = String(spec.unifier.label).toUpperCase();
    const badgeW = Math.min(zone.width - 80, Math.max(380, Math.round(uLabel.length * 26 + 96)));
    const badgeH = spec.unifier.sublabel ? 124 : 92;
    const badgeX = Math.round(zone.cx - badgeW / 2);

    parts.push(`
      <rect x="${badgeX}" y="${badgeY}" width="${badgeW}" height="${badgeH}" rx="18" fill="${uTone.fill}" stroke="${uTone.stroke}" stroke-width="3"/>
      <text x="${zone.cx}" y="${badgeY + (spec.unifier.sublabel ? 54 : 58)}" text-anchor="middle" font-family="${SANS_FONT}" font-size="36" font-weight="800" fill="${uTone.badgeText}" letter-spacing="3">${escapeXml(uLabel)}</text>
    `);

    if (spec.unifier.sublabel) {
      parts.push(
        `<text x="${zone.cx}" y="${badgeY + 94}" text-anchor="middle" font-family="${SANS_FONT}" font-size="22" font-weight="500" fill="${uTone.text}" letter-spacing="0.6">${escapeXml(String(spec.unifier.sublabel))}</text>`
      );
    }
  }

  return parts.join('\n');
}

function renderStat(spec, accentHex, zone, contentTop) {
  const tone = resolveTone(spec.tone || 'gold', accentHex);
  const availH = zone.bottom - contentTop;
  const cardW = Math.min(820, zone.width);
  const cardH = Math.min(480, Math.max(340, Math.round(availH * 0.68)));
  const cardX = Math.round(zone.cx - cardW / 2);
  const cardY = Math.round(contentTop + (availH - cardH) / 2);
  const valStr = String(spec.value ?? '').trim();
  const valFontSize = valStr.length > 8 ? 86 : valStr.length > 5 ? 114 : 138;

  const parts = [
    `<rect x="${cardX}" y="${cardY}" width="${cardW}" height="${cardH}" rx="24" fill="${tone.fill}" stroke="${tone.stroke}" stroke-opacity="0.82" stroke-width="3"/>`,
    `<text x="${zone.cx}" y="${cardY + Math.round(cardH * 0.46)}" text-anchor="middle" font-family="${SERIF_FONT}" font-size="${valFontSize}" font-weight="700" fill="${tone.stroke}" letter-spacing="2">${escapeXml(valStr)}</text>`,
    `<line x1="${zone.cx - 110}" y1="${cardY + Math.round(cardH * 0.56)}" x2="${zone.cx + 110}" y2="${cardY + Math.round(cardH * 0.56)}" stroke="${tone.stroke}" stroke-opacity="0.65" stroke-width="2.5"/>`,
  ];

  const lblFit = fitTextBlock(String(spec.label || '').toUpperCase(), cardW - 80, 34, 22, 2);
  const lblLh = Math.round(lblFit.fontSize * 1.24);
  const lblY = cardY + Math.round(cardH * 0.69);
  parts.push(
    renderMultilineText(
      lblFit.lines,
      zone.cx,
      lblY,
      lblLh,
      `text-anchor="middle" font-family="${SANS_FONT}" font-size="${lblFit.fontSize}" font-weight="800" fill="#FDF8EE" letter-spacing="2"`
    )
  );

  if (spec.sublabel) {
    const subFit = fitTextBlock(String(spec.sublabel), cardW - 96, 24, 18, 2);
    parts.push(
      renderMultilineText(
        subFit.lines,
        zone.cx,
        lblY + lblFit.lines.length * lblLh + 12,
        Math.round(subFit.fontSize * 1.25),
        `text-anchor="middle" font-family="${SANS_FONT}" font-size="${subFit.fontSize}" font-weight="500" fill="${tone.text}"`
      )
    );
  }

  return parts.join('\n');
}

function renderThesis(spec, accentHex, zone, contentTop) {
  const tone = resolveTone(spec.tone || 'gold', accentHex);
  const availH = zone.bottom - contentTop;
  const cardW = Math.min(860, zone.width);
  const cardH = Math.min(540, Math.max(360, Math.round(availH * 0.74)));
  const cardX = Math.round(zone.cx - cardW / 2);
  const cardY = Math.round(contentTop + (availH - cardH) / 2);
  const headline = String(spec.headline || spec.title || '').trim();
  const fitted = fitTextBlock(headline, cardW - 100, 56, 32, 4);
  const lh = Math.round(fitted.fontSize * 1.26);
  const textBlockH = fitted.lines.length * lh;
  const textStartY = Math.round(cardY + (cardH - textBlockH) / 2 + fitted.fontSize * 0.55 - (spec.sublabel ? 24 : 0));

  const parts = [
    `<rect x="${cardX}" y="${cardY}" width="${cardW}" height="${cardH}" rx="24" fill="${tone.fill}" stroke="${tone.stroke}" stroke-opacity="0.72" stroke-width="2.8"/>`,
    `<line x1="${zone.cx - 90}" y1="${cardY + 46}" x2="${zone.cx + 90}" y2="${cardY + 46}" stroke="${tone.stroke}" stroke-width="4"/>`,
    renderMultilineText(
      fitted.lines,
      zone.cx,
      textStartY,
      lh,
      `text-anchor="middle" font-family="${SERIF_FONT}" font-size="${fitted.fontSize}" font-weight="700" fill="#FDF8EE" letter-spacing="0.6"`
    ),
  ];

  if (spec.sublabel) {
    const subFit = fitTextBlock(String(spec.sublabel), cardW - 110, 26, 18, 2);
    parts.push(
      renderMultilineText(
        subFit.lines,
        zone.cx,
        textStartY + textBlockH + 22,
        Math.round(subFit.fontSize * 1.3),
        `text-anchor="middle" font-family="${SANS_FONT}" font-size="${subFit.fontSize}" font-weight="600" fill="${tone.stroke}" letter-spacing="1.8"`
      )
    );
  }

  return parts.join('\n');
}

/**
 * Render an editorial infographic PNG deterministically using pure inline SVG + sharp.
 * @param {Record<string, any>} spec
 * @param {Record<string, any>} storyboard
 * @param {{ width?: number, height?: number, outPath: string }} options
 */
export async function renderEditorialGraphicPng(spec, storyboard, { width = 1536, height = 2752, outPath }) {
  if (!spec || typeof spec !== 'object') {
    throw new Error('editorialGraphic spec must be a non-null object');
  }
  if (!outPath) {
    throw new Error('outPath is required for renderEditorialGraphicPng');
  }

  const accentHex = safeHexColor(spec.accentColor || storyboard?.accentColor, '#D4A657');
  const isPortrait = height >= width;
  const normW = isPortrait ? 1080 : 1920;
  const normH = isPortrait ? 1920 : 1080;

  // Strict vertical safe zone on 9:16: y=260..1255 (13.5%..65.4%) so top section pill & bottom captions never collide
  const zone = isPortrait
    ? { left: 74, right: 1006, width: 932, cx: 540, top: 260, bottom: 1255 }
    : { left: 160, right: 1760, width: 1600, cx: 960, top: 140, bottom: 860 };

  const header = renderHeader(spec, accentHex, zone);
  const type = String(spec.type || 'thesis').toLowerCase().trim();
  let bodySvg = '';

  if (type === 'flow') {
    bodySvg = renderFlow(spec, accentHex, zone, header.contentTop);
  } else if (type === 'comparison' || type === 'versus' || type === 'split') {
    bodySvg = renderComparison(spec, accentHex, zone, header.contentTop);
  } else if (type === 'hierarchy' || type === 'ascension' || type === 'ladder') {
    bodySvg = renderHierarchy(spec, accentHex, zone, header.contentTop);
  } else if (type === 'taxonomy' || type === 'pillars') {
    bodySvg = renderTaxonomy(spec, accentHex, zone, header.contentTop);
  } else if (type === 'stat' || type === 'metric') {
    bodySvg = renderStat(spec, accentHex, zone, header.contentTop);
  } else {
    bodySvg = renderThesis(spec, accentHex, zone, header.contentTop);
  }

  const bottomScrimY = Math.round(normH * 0.68);
  const svg = Buffer.from(`
    <svg width="${width}" height="${height}" viewBox="0 0 ${normW} ${normH}" xmlns="http://www.w3.org/2000/svg">
      <defs>
        <radialGradient id="egBg" cx="50%" cy="38%" r="62%">
          <stop offset="0%" stop-color="#151923"/>
          <stop offset="65%" stop-color="#0C0E13"/>
          <stop offset="100%" stop-color="#07080C"/>
        </radialGradient>
        <linearGradient id="egBottom" x1="0" y1="0" x2="0" y2="1">
          <stop offset="0%" stop-color="#07080C" stop-opacity="0"/>
          <stop offset="28%" stop-color="#07080C" stop-opacity="0.92"/>
          <stop offset="100%" stop-color="#050609" stop-opacity="1"/>
        </linearGradient>
      </defs>
      <rect width="${normW}" height="${normH}" fill="url(#egBg)"/>
      <rect x="44" y="44" width="${normW - 88}" height="${normH - 88}" rx="28" fill="none" stroke="${accentHex}" stroke-opacity="0.14" stroke-width="1.5"/>
      <rect x="0" y="${bottomScrimY}" width="${normW}" height="${normH - bottomScrimY}" fill="url(#egBottom)"/>
      ${header.svg}
      ${bodySvg}
    </svg>
  `);

  fs.mkdirSync(path.dirname(outPath), { recursive: true });
  const tmpOut = `${outPath}.eg.tmp.png`;
  await sharp(svg).png({ compressionLevel: 6 }).toFile(tmpOut);
  fs.renameSync(tmpOut, outPath);
  return outPath;
}
