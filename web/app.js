/**
 * Article-to-Video Studio — Frontend Pipeline Visualizer
 * Strict XSS-safe DOM manipulation only (createElement / textContent / replaceChildren).
 */

const STAGES = [
  { key: 'ingest', label: '1. Ingest' },
  { key: 'portrait', label: '2. Portrait' },
  { key: 'audio', label: '3. Audio' },
  { key: 'talking-head', label: '4. Talking Head' },
  { key: 'images', label: '5. Slides' },
  { key: 'clips', label: '6. Hero Clips' },
  { key: 'music', label: '7. Music' },
  { key: 'render', label: '8. Master MP4' },
];

const ENGINE_LABELS = [
  ['flashhead', 'SoulX-FlashHead'],
  ['ditto', 'Ditto TalkingHead'],
  ['zImage', 'Z-Image-Turbo (FP8)'],
  ['fluxKlein', 'FLUX.2-klein-4B'],
  ['editorialGraphics', 'Editorial SVG (0W GPU)'],
  ['ltxVideo', 'LTX-Video 2B'],
  ['qwenTts', 'Qwen3-TTS 1.7B'],
  ['aceStep', 'ACE-Step 1.5'],
  ['aligner', 'Wav2Vec2 Aligner'],
  ['geminiApi', 'Gemini Cloud API'],
];

let csrfToken = '';
let currentMode = 'url';
let currentProjectId = null;
let currentProject = null;
let eventSource = null;

const $ = (id) => document.getElementById(id);

function showNotice(message) {
  const el = $('formNotice');
  if (!message) {
    el.classList.add('hidden');
    el.textContent = '';
    return;
  }
  el.textContent = message;
  el.classList.remove('hidden');
}

async function apiGet(url) {
  const res = await fetch(url, { credentials: 'same-origin' });
  const data = await res.json();
  if (!res.ok) throw new Error(data.error || `Request failed (${res.status})`);
  return data;
}

async function apiPost(url, payload) {
  const res = await fetch(url, {
    method: 'POST',
    credentials: 'same-origin',
    headers: {
      'Content-Type': 'application/json',
      'X-CSRF-Token': csrfToken,
    },
    body: JSON.stringify(payload || {}),
  });
  const data = await res.json();
  if (!res.ok) throw new Error(data.error || `Request failed (${res.status})`);
  return data;
}

function fileToBase64(file) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => {
      const result = String(reader.result || '');
      const comma = result.indexOf(',');
      resolve(comma >= 0 ? result.slice(comma + 1) : result);
    };
    reader.onerror = () => reject(new Error('Failed to read uploaded file.'));
    reader.readAsDataURL(file);
  });
}

function fileToText(file) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(String(reader.result || ''));
    reader.onerror = () => reject(new Error('Failed to read Markdown file.'));
    reader.readAsText(file);
  });
}

function renderEngines(engines) {
  const list = $('enginesList');
  list.replaceChildren();
  for (const [key, label] of ENGINE_LABELS) {
    const li = document.createElement('li');
    li.className = 'engine-item';
    const nameSpan = document.createElement('span');
    nameSpan.textContent = label;
    const statusSpan = document.createElement('span');
    const ready = Boolean(engines && engines[key]);
    statusSpan.className = ready ? 'dot-ok' : 'dot-no';
    statusSpan.textContent = ready ? 'Ready' : 'Missing';
    li.appendChild(nameSpan);
    li.appendChild(statusSpan);
    list.appendChild(li);
  }
}

function renderProjectList(projects) {
  const container = $('projectsList');
  container.replaceChildren();
  if (!projects || projects.length === 0) {
    const empty = document.createElement('p');
    empty.className = 'hint';
    empty.textContent = 'No projects yet. Create one above.';
    container.appendChild(empty);
    return;
  }
  for (const p of projects) {
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.className = p.projectId === currentProjectId ? 'project-item active' : 'project-item';
    const titleEl = document.createElement('span');
    titleEl.className = 'project-item-title';
    titleEl.textContent = p.title || p.projectId;
    const metaEl = document.createElement('span');
    metaEl.className = 'project-item-meta';
    const statusTag = p.running ? 'Running' : p.finalVideoUrl ? 'Rendered' : 'Draft';
    metaEl.textContent = `${p.beats.length} beats · ${p.aspectRatio} · ${statusTag}`;
    btn.appendChild(titleEl);
    btn.appendChild(metaEl);
    btn.addEventListener('click', () => selectProject(p.projectId));
    container.appendChild(btn);
  }
}

function renderPipelineDag(proj) {
  const dag = $('pipelineDag');
  dag.replaceChildren();
  for (const st of STAGES) {
    const info = (proj.stages && proj.stages[st.key]) || { status: 'pending', completed: 0, total: 1 };
    const isRunning = proj.running && proj.activeStage === st.key;
    const stateClass = isRunning ? 'running' : info.status;

    const btn = document.createElement('button');
    btn.type = 'button';
    btn.className = `stage-node ${stateClass}`;
    btn.disabled = proj.running || st.key === 'ingest';

    const title = document.createElement('span');
    title.className = 'stage-title';
    title.textContent = st.label;

    const meta = document.createElement('span');
    meta.className = 'stage-meta';
    const statusText = isRunning ? 'Running…' : info.status;
    meta.textContent = `${statusText} (${info.completed}/${info.total})`;

    const track = document.createElement('div');
    track.className = 'progress-track';
    const fill = document.createElement('div');
    fill.className = 'progress-fill';
    const pct = info.total > 0 ? Math.round((info.completed / info.total) * 100) : 0;
    fill.style.width = `${isRunning ? Math.max(20, pct) : pct}%`;
    track.appendChild(fill);

    btn.appendChild(title);
    btn.appendChild(meta);
    btn.appendChild(track);
    if (st.key !== 'ingest') {
      btn.addEventListener('click', () => runStage(st.key));
    }
    dag.appendChild(btn);
  }
}

function renderBeatsGrid(proj) {
  const grid = $('beatsGrid');
  grid.replaceChildren();
  $('beatSummary').textContent = `${proj.beats.length} beats`;

  for (const beat of proj.beats) {
    const card = document.createElement('article');
    card.className = 'beat-card';

    const head = document.createElement('div');
    head.className = 'beat-head';
    const idLabel = document.createElement('span');
    idLabel.textContent = `BEAT ${beat.id} · ${(beat.layout || 'pip').toUpperCase()}`;
    const durLabel = document.createElement('span');
    durLabel.textContent = beat.assets?.durationSec ? `${beat.assets.durationSec.toFixed(1)}s` : '';
    head.appendChild(idLabel);
    head.appendChild(durLabel);
    card.appendChild(head);

    if (beat.assets?.image) {
      const img = document.createElement('img');
      img.className = 'beat-thumb';
      img.src = beat.assets.image;
      img.alt = `Beat ${beat.id} visual`;
      img.loading = 'lazy';
      card.appendChild(img);
    }

    const text = document.createElement('p');
    text.className = 'beat-text';
    text.textContent = beat.spokenText;
    card.appendChild(text);

    if (beat.assets?.audio) {
      const audio = document.createElement('audio');
      audio.controls = true;
      audio.preload = 'none';
      audio.src = beat.assets.audio;
      card.appendChild(audio);
    }

    const pills = document.createElement('div');
    pills.className = 'beat-pills';
    const flags = [
      ['Audio', Boolean(beat.assets?.audio)],
      ['Slide', Boolean(beat.assets?.image)],
      ...(beat.layout !== 'visual_only' ? [['Host', Boolean(beat.assets?.talkingHead)]] : []),
      ...(beat.heroVideo ? [['Hero Clip', Boolean(beat.assets?.clip)]] : []),
    ];
    for (const [label, ready] of flags) {
      const pill = document.createElement('span');
      pill.className = ready ? 'pill ready' : 'pill';
      pill.textContent = ready ? `✓ ${label}` : label;
      pills.appendChild(pill);
    }
    card.appendChild(pills);
    grid.appendChild(card);
  }
}

function renderProject(proj) {
  currentProject = proj;
  $('emptyState').classList.add('hidden');
  $('projectView').classList.remove('hidden');

  const modeLabel = (proj.executionMode || 'offline').toUpperCase();
  const variantLabel = proj.talkingHeadEngine === 'flashhead' ? `:${(proj.flashheadVariant || 'pro').toUpperCase()}` : '';
  $('projAspect').textContent = `${proj.aspectRatio} · ${proj.talkingHeadEngine.toUpperCase()}${variantLabel} · ${modeLabel}`;
  $('projTitle').textContent = proj.title || proj.projectId;
  $('projSubtitle').textContent = proj.sourceUrl || proj.subtitle || 'Offline Local GPU Project';

  $('runAllBtn').disabled = proj.running;
  $('stopBtn').classList.toggle('hidden', !proj.running);
  $('streamStatus').textContent = proj.running ? `Running: ${proj.activeStage || 'pipeline'}` : 'Idle';

  renderPipelineDag(proj);
  renderBeatsGrid(proj);

  const finalCard = $('finalVideoCard');
  if (proj.finalVideoUrl) {
    finalCard.classList.remove('hidden');
    const player = $('finalVideoPlayer');
    if (player.getAttribute('data-src') !== proj.finalVideoUrl) {
      player.setAttribute('data-src', proj.finalVideoUrl);
      player.src = proj.finalVideoUrl;
    }
    $('downloadFinalLink').href = `${proj.finalVideoUrl}?download=1`;
  } else {
    finalCard.classList.add('hidden');
  }

  if (proj.logs && proj.logs.length > 0 && !$('consoleLog').textContent) {
    $('consoleLog').textContent = proj.logs.join('\n') + '\n';
  }
}

function connectEvents(projectId) {
  if (eventSource) {
    eventSource.close();
    eventSource = null;
  }
  const es = new EventSource(`/api/projects/${encodeURIComponent(projectId)}/events`);
  eventSource = es;

  es.addEventListener('snapshot', (e) => {
    const data = JSON.parse(e.data);
    if (data.project) renderProject(data.project);
  });

  es.addEventListener('pipeline', (e) => {
    const data = JSON.parse(e.data);
    if (data.project) renderProject(data.project);
  });

  es.addEventListener('log', (e) => {
    const data = JSON.parse(e.data);
    const box = $('consoleLog');
    box.textContent += `${data.line}\n`;
    box.scrollTop = box.scrollHeight;
  });

  es.addEventListener('done', async (e) => {
    const data = JSON.parse(e.data);
    if (data.project) renderProject(data.project);
    es.close();
    eventSource = null;
    await refreshProjectsList();
  });

  es.onerror = () => {
    es.close();
    eventSource = null;
  };
}

async function selectProject(projectId) {
  currentProjectId = projectId;
  $('consoleLog').textContent = '';
  const data = await apiGet(`/api/projects/${encodeURIComponent(projectId)}`);
  renderProject(data.project);
  if (data.project.running) connectEvents(projectId);
  await refreshProjectsList();
}

async function refreshProjectsList() {
  const data = await apiGet('/api/projects');
  renderProjectList(data.projects || []);
}

async function runStage(stage) {
  if (!currentProjectId) return;
  showNotice('');
  $('consoleLog').textContent = `Starting stage: ${stage}...\n`;
  try {
    const gpuProfile = $('gpuProfile').value;
    const executionMode = currentProject?.executionMode || $('executionMode').value;
    const data = await apiPost(`/api/projects/${encodeURIComponent(currentProjectId)}/run`, {
      stage,
      gpuProfile,
      executionMode,
      localImageModel: currentProject?.localImageModel || $('localImageModel').value,
      flashheadVariant: currentProject?.flashheadVariant || 'pro',
    });
    renderProject(data.project);
    connectEvents(currentProjectId);
  } catch (err) {
    showNotice(err.message || 'Failed to start pipeline.');
  }
}

async function stopActiveJob() {
  if (!currentProjectId) return;
  try {
    await apiPost(`/api/projects/${encodeURIComponent(currentProjectId)}/stop`, {});
    await selectProject(currentProjectId);
  } catch (err) {
    showNotice(err.message || 'Failed to stop job.');
  }
}

async function pollGpu() {
  try {
    const g = await apiGet('/api/gpu');
    if (g.available) {
      $('gpuName').textContent = g.name.replace('NVIDIA GeForce ', '');
      $('gpuPower').textContent = `${g.powerW.toFixed(1)} W`;
      $('gpuTemp').textContent = `${g.tempC} °C`;
      $('gpuVram').textContent = `${(g.vramUsedMb / 1024).toFixed(1)} / ${(g.vramTotalMb / 1024).toFixed(0)} GB`;
    } else {
      $('gpuName').textContent = 'CPU Mode';
    }
  } catch {}
}

function setupTabs() {
  const tabs = document.querySelectorAll('#sourceTabs .tab');
  tabs.forEach((tab) => {
    tab.addEventListener('click', () => {
      currentMode = tab.dataset.mode;
      tabs.forEach((t) => t.classList.toggle('active', t === tab));
      $('urlGroup').classList.toggle('hidden', currentMode !== 'url');
      $('mdGroup').classList.toggle('hidden', currentMode !== 'markdown');
      $('textGroup').classList.toggle('hidden', currentMode !== 'text');
    });
  });
}

async function handleCreateSubmit(e) {
  e.preventDefault();
  showNotice('');
  const btn = $('createBtn');
  btn.disabled = true;
  btn.textContent = 'Building Storyboard…';

  try {
    const thSpec = $('talkingHeadEngine').value;
    const [talkingHeadEngine, flashheadVariant] = thSpec.includes(':') ? thSpec.split(':') : [thSpec, 'pro'];
    const executionMode = talkingHeadEngine === 'omni' ? 'online' : $('executionMode').value;
    const payload = {
      mode: currentMode,
      aspectRatio: $('aspectRatio').value,
      maxBeats: Number($('maxBeats').value) || 10,
      talkingHeadEngine,
      flashheadVariant,
      gpuProfile: $('gpuProfile').value,
      executionMode,
      localImageModel: $('localImageModel').value,
    };

    if (currentMode === 'url') {
      payload.url = $('articleUrl').value.trim();
    } else if (currentMode === 'markdown') {
      const f = $('mdFile').files[0];
      if (!f) throw new Error('Please choose a Markdown (.md) file.');
      payload.filename = f.name;
      payload.content = await fileToText(f);
    } else {
      payload.title = $('articleTitle').value.trim();
      payload.content = $('articleText').value.trim();
    }

    const audioFile = $('audioFile').files[0];
    if (audioFile) payload.audioBase64 = await fileToBase64(audioFile);

    const portraitFile = $('portraitFile').files[0];
    if (portraitFile) payload.portraitBase64 = await fileToBase64(portraitFile);

    const data = await apiPost('/api/projects', payload);
    await selectProject(data.project.projectId);
  } catch (err) {
    showNotice(err.message || 'Could not create project.');
  } finally {
    btn.disabled = false;
    btn.textContent = 'Create Storyboard';
  }
}

async function init() {
  setupTabs();
  $('createForm').addEventListener('submit', handleCreateSubmit);
  $('runAllBtn').addEventListener('click', () => runStage('all'));
  $('stopBtn').addEventListener('click', stopActiveJob);

  const session = await apiGet('/api/session');
  csrfToken = session.csrfToken;
  renderEngines(session.engines);
  await refreshProjectsList();
  if (session.activeJob?.projectId) {
    await selectProject(session.activeJob.projectId);
  }

  await pollGpu();
  setInterval(pollGpu, 3000);
}

init();
