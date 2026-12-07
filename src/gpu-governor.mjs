/**
 * Adaptive 3-Tier Hardware GPU Clock Governor & Thermal Gate
 *
 * Uses allow-listed Windows Scheduled Tasks (MediaGpuMax / MediaGpuBackground /
 * MediaGpuQuiet / MediaGpuUncap) via WSL2 schtasks.exe when installed, removing
 * boost power transients while keeping software PWM sleeps disabled. Falls back
 * gracefully to software thermal cooldowns when tasks are not installed or on
 * native Linux / macOS.
 */

import fs from 'node:fs';
import path from 'node:path';
import { spawn } from 'node:child_process';
import { fileURLToPath } from 'node:url';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const DEFAULT_WORKERS_DIR = path.join(__dirname, 'workers');

const WIN_SCHTASKS_BIN = '/mnt/c/Windows/System32/schtasks.exe';
const GPU_PROFILE_TASKS = {
  quiet: 'MediaGpuQuiet',
  background: 'MediaGpuBackground',
  max: 'MediaGpuMax',
  uncap: 'MediaGpuUncap',
};
const GPU_TIERS = ['quiet', 'background', 'max'];
const ALLOWED_GPU_TASKS = new Set(Object.values(GPU_PROFILE_TASKS));

const GOVERNOR_HOT_C = Number(process.env.FEED_VIDEO_GOV_HOT_C || 78);
const GOVERNOR_COOL_C = Number(process.env.FEED_VIDEO_GOV_COOL_C || 68);
const GOVERNOR_HOT_W = Number(process.env.FEED_VIDEO_GOV_HOT_W || 120);
const GOVERNOR_EMERGENCY_W = Number(process.env.FEED_VIDEO_GOV_EMERGENCY_W || 132);
const GOVERNOR_COOL_W = Number(process.env.FEED_VIDEO_GOV_COOL_W || 100);
const EMERGENCY_TEMP_C = Number(process.env.FEED_VIDEO_EMERGENCY_TEMP_C || 83);

const powerState = {
  hardwareCap: false,
  profile: null, // 'quiet' | 'background' | 'max'
  mode: 'auto', // 'auto' | 'quiet' | 'background' | 'max'
  governorTimer: null,
  governorBusy: false,
  hotSince: null,
  coolSince: null,
  telemetryProc: null,
  telemetryPath: null,
};

export function isHardwareCapped() {
  return powerState.hardwareCap;
}

export function workerThrottleArgs() {
  if (!powerState.hardwareCap) return [];
  return [
    '--block-sleep-ms', '0',
    '--step-sleep-sec', '0',
    '--cooldown-sec', '0',
    '--max-temp-c', String(EMERGENCY_TEMP_C),
  ];
}

function execSimple(bin, args, timeoutMs = 4000) {
  return new Promise((resolve, reject) => {
    let settled = false;
    const child = spawn(bin, args, { stdio: ['ignore', 'pipe', 'pipe'] });
    let stdout = '';
    child.stdout.on('data', (d) => { stdout += d.toString(); });
    const timer = setTimeout(() => {
      if (!settled) {
        settled = true;
        try { child.kill('SIGKILL'); } catch {}
        reject(new Error(`${path.basename(bin)} timed out`));
      }
    }, timeoutMs);
    child.on('error', (err) => {
      if (!settled) {
        settled = true;
        clearTimeout(timer);
        reject(err);
      }
    });
    child.on('close', (code) => {
      if (!settled) {
        settled = true;
        clearTimeout(timer);
        if (code === 0) resolve(stdout);
        else reject(new Error(`${path.basename(bin)} exited ${code}`));
      }
    });
  });
}

function runWinScheduledTaskFast(taskName, action = '/Run', timeoutMs = 4000) {
  if (!ALLOWED_GPU_TASKS.has(taskName) || !fs.existsSync(WIN_SCHTASKS_BIN)) {
    return Promise.resolve(false);
  }
  const safeArgs = action === '/Query' ? ['/Query', '/TN', taskName] : ['/Run', '/TN', taskName];
  return new Promise((resolve) => {
    let settled = false;
    const child = spawn(WIN_SCHTASKS_BIN, safeArgs, { stdio: 'ignore' });
    const timer = setTimeout(() => {
      if (!settled) {
        settled = true;
        try { child.kill('SIGKILL'); } catch {}
        resolve(false);
      }
    }, timeoutMs);
    child.on('error', () => {
      if (!settled) {
        settled = true;
        clearTimeout(timer);
        resolve(false);
      }
    });
    child.on('close', (code) => {
      if (!settled) {
        settled = true;
        clearTimeout(timer);
        resolve(code === 0);
      }
    });
  });
}

async function applyGpuProfile(profile, reason = '') {
  if (powerState.profile === profile) return true;
  const ok = await runWinScheduledTaskFast(GPU_PROFILE_TASKS[profile], '/Run');
  if (ok) {
    powerState.profile = profile;
    powerState.hotSince = null;
    powerState.coolSince = null;
    console.log(`  [GPU-Power] Profile -> ${profile} (${GPU_PROFILE_TASKS[profile]})${reason ? ` — ${reason}` : ''}`);
  } else {
    console.warn(`  [GPU-Power] ⚠ Failed to run ${GPU_PROFILE_TASKS[profile]}`);
  }
  return ok;
}

async function readGpuStats() {
  const stdout = await execSimple('nvidia-smi', [
    '--query-gpu=temperature.gpu,power.draw,clocks.gr',
    '--format=csv,noheader,nounits',
  ]);
  const [t, w, c] = stdout.trim().split('\n')[0].split(',').map((s) => s.trim());
  return { temp: parseInt(t, 10), watts: parseFloat(w), clockMHz: parseInt(c, 10) };
}

async function governorTick() {
  if (powerState.governorBusy || !powerState.hardwareCap) return;
  powerState.governorBusy = true;
  try {
    const { temp, watts } = await readGpuStats();
    const tierIdx = GPU_TIERS.indexOf(powerState.profile);
    if (tierIdx === -1) return;
    const now = Date.now();
    const isEmergency =
      (Number.isFinite(temp) && temp >= EMERGENCY_TEMP_C) ||
      (Number.isFinite(watts) && watts >= GOVERNOR_EMERGENCY_W);
    const isHotOrHeavy =
      (Number.isFinite(temp) && temp >= GOVERNOR_HOT_C) ||
      (Number.isFinite(watts) && watts >= GOVERNOR_HOT_W);
    const isCoolAndLight =
      (!Number.isFinite(temp) || temp <= GOVERNOR_COOL_C) &&
      (!Number.isFinite(watts) || watts <= GOVERNOR_COOL_W);

    if (isEmergency && tierIdx > 0) {
      powerState.coolSince = null;
      const nextTier = GPU_TIERS[tierIdx - 1];
      await applyGpuProfile(
        nextTier,
        `immediate step-down (${Number.isFinite(temp) ? `${temp}°C` : '?'}, ${Number.isFinite(watts) ? `${watts.toFixed(0)}W` : '?'})`
      );
    } else if (isHotOrHeavy) {
      powerState.coolSince = null;
      if (tierIdx > 0) {
        powerState.hotSince ??= now;
        if (now - powerState.hotSince >= 6000) {
          const nextTier = GPU_TIERS[tierIdx - 1];
          await applyGpuProfile(
            nextTier,
            `GPU ${Number.isFinite(temp) ? `${temp}°C` : '?'}, ${Number.isFinite(watts) ? `${watts.toFixed(0)}W` : '?'} for 6s`
          );
        }
      }
    } else if (isCoolAndLight) {
      powerState.hotSince = null;
      if (tierIdx < GPU_TIERS.length - 1) {
        powerState.coolSince ??= now;
        if (now - powerState.coolSince >= 45000) {
          const nextTier = GPU_TIERS[tierIdx + 1];
          await applyGpuProfile(
            nextTier,
            `GPU ${Number.isFinite(temp) ? `${temp}°C` : '?'}, ${Number.isFinite(watts) ? `${watts.toFixed(0)}W` : '?'} for 45s`
          );
        }
      }
    } else {
      powerState.hotSince = null;
      powerState.coolSince = null;
    }
  } catch {
    // nvidia-smi hiccup — skip this tick
  } finally {
    powerState.governorBusy = false;
  }
}

function startGpuTelemetry(projectDir) {
  if (process.env.FEED_VIDEO_GPU_TELEMETRY === '0' || powerState.telemetryProc || !projectDir) return;
  try {
    const logDir = path.join(projectDir, 'logs');
    fs.mkdirSync(logDir, { recursive: true });
    const stamp = new Date().toISOString().replace(/[:.]/g, '-');
    powerState.telemetryPath = path.join(logDir, `gpu-telemetry-${stamp}.csv`);
    powerState.telemetryProc = spawn('nvidia-smi', [
      '--query-gpu=timestamp,temperature.gpu,power.draw,clocks.gr,utilization.gpu,memory.used',
      '--format=csv,nounits',
      '-lms', '250',
      '-f', powerState.telemetryPath,
    ], { stdio: 'ignore' });
    powerState.telemetryProc.on('error', () => { powerState.telemetryProc = null; });
    console.log(`  [GPU-Power] Telemetry (250 ms) -> ${powerState.telemetryPath}`);
  } catch {
    powerState.telemetryProc = null;
  }
}

function stopGpuTelemetry() {
  if (!powerState.telemetryProc) return;
  try { powerState.telemetryProc.kill('SIGTERM'); } catch {}
  powerState.telemetryProc = null;
  try {
    const rows = fs.readFileSync(powerState.telemetryPath, 'utf8').trim().split('\n').slice(1)
      .map((l) => l.split(',').map((s) => s.trim()))
      .map((p) => ({
        temp: parseFloat(p[1]),
        watts: parseFloat(p[2]),
        clock: parseFloat(p[3]),
        vram: parseFloat(p[5]),
      }))
      .filter((r) => Number.isFinite(r.watts));
    if (rows.length) {
      const max = (k) => Math.max(...rows.map((r) => r[k]).filter(Number.isFinite));
      const avg = (k) => rows.reduce((s, r) => s + r[k], 0) / rows.length;
      const vramMax = max('vram');
      console.log(
        `  [GPU-Power] Telemetry summary: peak ${max('watts').toFixed(0)}W (avg ${avg('watts').toFixed(0)}W), ` +
        `peak clock ${max('clock').toFixed(0)}MHz, peak temp ${max('temp').toFixed(0)}°C` +
        `${Number.isFinite(vramMax) ? `, peak VRAM ${vramMax.toFixed(0)}MiB` : ''} over ${rows.length} samples`
      );
    }
  } catch {}
}

export async function acquireScopedGpuCap(projectDir, opts = {}) {
  startGpuTelemetry(projectDir);
  if (powerState.hardwareCap || process.env.FEED_VIDEO_DISABLE_GPU_CAP === '1') return;
  if (!fs.existsSync(WIN_SCHTASKS_BIN)) return;

  const installed = await Promise.all(
    Object.values(GPU_PROFILE_TASKS).map((t) => runWinScheduledTaskFast(t, '/Query'))
  );
  if (!installed.every(Boolean)) {
    let winSetupPath = path.join(opts.workersDir || DEFAULT_WORKERS_DIR, 'setup-windows-gpu-cap.ps1');
    try {
      const out = await execSimple('wslpath', ['-w', winSetupPath]);
      if (out.trim()) winSetupPath = out.trim();
    } catch {}
    console.warn(
      '[GPU-Power] ⚠ Hardware GPU clock profiles are NOT installed — falling back to legacy software throttling,\n' +
      '            which can still trigger laptop power shutdowns. Run once in an Admin PowerShell on Windows:\n' +
      `            powershell -ExecutionPolicy Bypass -File "${winSetupPath}"`
    );
    return;
  }

  const mode = ['auto', ...GPU_TIERS].includes(opts.gpuProfile) ? opts.gpuProfile : 'auto';
  powerState.mode = mode;
  const initial = mode === 'auto' ? 'max' : mode;
  if (!(await applyGpuProfile(initial, `mode=${mode}`))) return;
  powerState.hardwareCap = true;
  await new Promise((r) => setTimeout(r, 800));
  console.log('[GPU-Power] Hardware clock lock active — software PWM sleeps & long cooldowns disabled (steady load).');

  if (mode === 'auto') {
    powerState.governorTimer = setInterval(governorTick, 2000);
    powerState.governorTimer.unref?.();
  }
}

export async function releaseScopedGpuCap() {
  if (powerState.governorTimer) {
    clearInterval(powerState.governorTimer);
    powerState.governorTimer = null;
  }
  stopGpuTelemetry();
  if (!powerState.hardwareCap) return;
  powerState.hardwareCap = false;
  powerState.profile = null;
  const ok = await runWinScheduledTaskFast(GPU_PROFILE_TASKS.uncap, '/Run');
  if (ok) {
    console.log('[GPU-Power] Restored default GPU clocks (MediaGpuUncap).');
  }
}

export async function waitForGpuCooldown(
  label,
  { minPauseSec = 8, targetTempC = 62, maxWaitSec = 120, onEvent } = {}
) {
  if (powerState.hardwareCap) {
    minPauseSec = Math.min(minPauseSec, 2);
    targetTempC = Math.max(targetTempC, EMERGENCY_TEMP_C);
  }
  onEvent?.('thermal', { label, status: 'cooling', minPauseSec, targetTempC });
  const start = Date.now();
  if (minPauseSec > 0) {
    await new Promise((r) => setTimeout(r, minPauseSec * 1000));
  }
  while ((Date.now() - start) / 1000 < maxWaitSec) {
    try {
      const stdout = await execSimple('nvidia-smi', [
        '--query-gpu=temperature.gpu,power.draw,enforced.power.limit',
        '--format=csv,noheader,nounits',
      ]);
      const parts = stdout.trim().split('\n')[0].split(',').map((s) => s.trim());
      const temp = parseInt(parts[0], 10);
      const watts = parseFloat(parts[1]);
      const limitW = parseFloat(parts[2]);
      const statsStr = [
        Number.isFinite(temp) ? `${temp}°C` : null,
        Number.isFinite(watts) ? `${watts.toFixed(1)}W` : null,
        Number.isFinite(limitW) ? `cap=${limitW.toFixed(0)}W` : null,
      ].filter(Boolean).join(', ');
      if (!Number.isFinite(temp) || temp <= targetTempC) {
        if (minPauseSec > 0) {
          console.log(`  [Thermal] GPU ready (${label}: ${statsStr || 'ok'})`);
        }
        onEvent?.('thermal', { label, status: 'ready', tempC: temp });
        return;
      }
      console.log(`  [Thermal] Cooling GPU (${label}: ${statsStr} > ${targetTempC}°C)...`);
      await new Promise((r) => setTimeout(r, 5000));
    } catch {
      onEvent?.('thermal', { label, status: 'ready' });
      return;
    }
  }
  onEvent?.('thermal', { label, status: 'ready' });
}

for (const sig of ['SIGINT', 'SIGTERM']) {
  process.on(sig, () => {
    releaseScopedGpuCap().finally(() => process.exit(130));
  });
}
