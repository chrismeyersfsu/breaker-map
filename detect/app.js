// Live detection test: YOLO-World (devices, breakers), YOLOv8n Open Images, plus device re-identification.
import { rlog } from './remotelog.js';
import * as ort from 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/ort.all.min.mjs';
import { ReId, deviceLabel } from './reid.js';

ort.env.wasm.wasmPaths = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/';

const SIZE = 640;
const IOU = 0.45;

// Open Images classes relevant to breaker mapping (shown unless "all classes" is ticked).
const OIV7_RELEVANT = new Set([
  'Light switch', 'Power plugs and sockets', 'Light bulb', 'Lamp', 'Ceiling fan',
  'Mechanical fan', 'Television', 'Refrigerator', 'Microwave oven', 'Oven',
  'Washing machine', 'Dishwasher', 'Computer monitor', 'Printer', 'Coffeemaker',
]);

const MODELS = {
  oiv7: { file: 'models/yolov8n-oiv7', color: '#4cc3ff', toggle: 'use-oiv7' },
  world: { file: 'models/yolov8s-world', color: '#ffb02e', toggle: 'use-world' },
  panel: { file: 'models/yolov8s-world-panel', color: '#5fe07a', toggle: 'use-panel' },
};
const TAGS = { oiv7: 'OI', world: 'W', panel: 'P' };

const $ = (id) => document.getElementById(id);
const video = $('video');
const overlay = $('overlay');
const octx = overlay.getContext('2d');
const work = document.createElement('canvas');
work.width = work.height = SIZE;
const wctx = work.getContext('2d', { willReadFrequently: true });

const log = (msg) => { $('log').textContent += msg + '\n'; console.log(msg); };
window.addEventListener('error', (e) => log('error: ' + e.message));
window.addEventListener('unhandledrejection', (e) => log('error: ' + (e.reason?.message || e.reason)));

$('conf').oninput = () => { $('conf-val').textContent = $('conf').value; };

const reid = new ReId(video);
window.__reid = reid; // debug hook
let reidBackend = null;
$('thr').oninput = () => { reid.threshold = parseFloat($('thr').value); $('thr-val').textContent = $('thr').value; };
$('learn').onchange = () => { reid.autoLearn = $('learn').checked; };
$('forget-all').onclick = () => { if (confirm('Forget all saved devices?')) { reid.forgetAll(); renderDevices(); } };

function renderDevices() {
  const list = $('devices');
  list.replaceChildren(...reid.devices.map((d) => {
    const li = document.createElement('li');
    li.textContent = `${deviceLabel(d)} (${d.views.length} views) `;
    const b = document.createElement('button');
    b.textContent = 'forget';
    b.onclick = () => { reid.forget(d.id); renderDevices(); };
    li.append(b);
    return li;
  }));
  $('device-count').textContent = reid.devices.length;
}
renderDevices();

let toastTimer;
function toast(msg) {
  rlog('ui', 'toast:', msg);
  const el = $('toast');
  el.textContent = msg;
  el.classList.add('show');
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => el.classList.remove('show'), 1500);
}

// Tap a box: confirm / correct a recognised device, or name a new one.
// pointerup on the overlay itself (not a delegated click) so iOS Safari delivers it.
overlay.addEventListener('pointerup', async (e) => {
  if (!running) return toast('Start the camera first');
  if (!$('recognize').checked) return toast('Turn on "recognize saved devices"');
  if (!reidBackend) return toast('Recognition model still loading…');
  const r = overlay.getBoundingClientRect();
  const k = video.videoWidth / r.width;
  const x = (e.clientX - r.left) * k;
  const y = (e.clientY - r.top) * (video.videoHeight / r.height);
  const t = reid.trackAt(x, y, 24 * k); // 24 CSS px of finger slop
  if (!t) return toast(reid.tracks.length ? 'No box there – tap inside a box' : 'No devices detected');
  rlog('ui', 'tapped', t.match ? `recognized ${deviceLabel(t.match.device)} ${t.match.score.toFixed(2)}` : `new ${t.group}`);
  openSheet(t); // synchronous up to here: speech recognition must start inside the tap gesture (iOS)
});

// ---- label sheet: voice (Web Speech API) or typed label --------------------
const SpeechRecognition = window.SpeechRecognition || window.webkitSpeechRecognition;
let sheetTrack = null;
let sheetMode = null; // 'new' | 'confirm' | 'rename' | 'different'
let recognizer = null;

function sheetStatus(msg) { $('sheet-status').textContent = msg; }

function listen() {
  if (!SpeechRecognition) {
    sheetStatus('Voice input not supported in this browser – type the label (or use the keyboard mic).');
    $('sheet-name').focus();
    return;
  }
  recognizer?.abort();
  const rec = recognizer = new SpeechRecognition();
  rec.lang = navigator.language || 'en-US';
  rec.interimResults = true;
  rec.continuous = false;
  rec.onstart = () => { $('sheet-mic').classList.add('listening'); sheetStatus('Listening… say the label'); };
  rec.onresult = (e) => {
    $('sheet-name').value = Array.from(e.results).map((r) => r[0].transcript).join('').trim();
    if (e.results[e.results.length - 1].isFinal) {
      sheetStatus('Got it – tap Save, or 🎤 to say it again');
      rlog('ui', 'heard:', $('sheet-name').value);
    }
  };
  rec.onerror = (e) => { sheetStatus(`Mic: ${e.error}${e.error === 'not-allowed' ? ' – allow microphone access for this site' : ''}`); rlog('error', 'speech error', e.error); };
  rec.onend = () => { $('sheet-mic').classList.remove('listening'); if (recognizer === rec) recognizer = null; };
  try { rec.start(); } catch (err) { sheetStatus(`Mic: ${err.message}`); rlog('error', 'speech start', err); }
}

function stopListening() { recognizer?.abort(); recognizer = null; }

function setSheetMode(mode) {
  sheetMode = mode;
  const t = sheetTrack;
  const entry = mode !== 'confirm';
  $('sheet-confirm').hidden = mode !== 'confirm';
  $('sheet-entry').hidden = !entry;
  $('sheet-save').hidden = !entry;
  $('sheet-existing').hidden = mode !== 'new' && mode !== 'different';
  $('sheet-title').textContent = {
    new: `New ${t.group}: ${reid.nextCode(t.group)} – say a description (optional)`,
    confirm: `Is this ${t.match && deviceLabel(t.match.device)}? (score ${t.match?.score.toFixed(2)})`,
    rename: `Describe ${t.match?.device.code}`,
    different: `Which ${t.group} is this?`,
  }[mode];
  sheetStatus('');
  if (entry) {
    $('sheet-name').value = mode === 'rename' ? t.match.device.name : '';
    listen();
  }
}

function openSheet(t) {
  sheetTrack = t;
  // Existing devices of the same kind: tap one to say "it's this one" (teaches a new view).
  $('sheet-existing').replaceChildren(...reid.devices.filter((d) => d.group === t.group && d !== t.match?.device).map((d) => {
    const b = document.createElement('button');
    b.textContent = deviceLabel(d);
    b.onclick = () => finish(() => reid.addView(t, d));
    return b;
  }));
  $('sheet').hidden = false;
  setSheetMode(t.match ? 'confirm' : 'new');
}

async function finish(action) {
  stopListening();
  $('sheet').hidden = true;
  keepCameraAlive();
  if (action) { await action(); renderDevices(); }
  sheetTrack = sheetMode = null;
}

$('sheet-mic').onclick = listen;
$('sheet-cancel').onclick = () => finish(null);
$('sheet-yes').onclick = () => finish(() => reid.addView(sheetTrack, sheetTrack.match.device));
$('sheet-rename').onclick = () => setSheetMode('rename');
$('sheet-different').onclick = () => setSheetMode('different');
$('sheet-name').addEventListener('keydown', (e) => { if (e.key === 'Enter') $('sheet-save').click(); });
$('sheet-save').onclick = () => {
  const name = $('sheet-name').value.trim();
  const t = sheetTrack;
  rlog('ui', `save ${sheetMode}:`, name);
  if (sheetMode === 'rename') return finish(async () => reid.rename(t.match.device, name));
  const key = name.toLowerCase();
  const existing = name && reid.devices.find((d) => d.group === t.group && (d.code.toLowerCase() === key || d.name.toLowerCase() === key));
  finish(() => (existing ? reid.addView(t, existing) : reid.enroll(t, name)));
};
if (!navigator.gpu) $('backend').value = 'wasm';

let running = false;
let loadedBackend = null;

// WebGPU gets the fp16 export (half the memory; iOS Safari tabs run out otherwise), falling
// back to fp32 if fp16 fails. WASM uses fp32. Unticked models are released to free memory.
async function createSession(base, backend) {
  const files = backend === 'webgpu' ? [`${base}-fp16.onnx`, `${base}.onnx`] : [`${base}.onnx`];
  for (const [i, file] of files.entries()) {
    try {
      const t = performance.now();
      const s = await ort.InferenceSession.create(file, { executionProviders: [backend], graphOptimizationLevel: 'all' });
      rlog('info', `loaded ${file} on ${backend} in ${(performance.now() - t).toFixed(0)} ms`);
      return s;
    } catch (e) {
      rlog('error', `failed ${file} on ${backend}:`, e);
      if (i === files.length - 1) {
        if (/out of memory/i.test(String(e?.message || e))) {
          throw new Error(`${e.message} — Safari ran out of memory. Close this tab, open the page in a new tab, and tick fewer models.`);
        }
        throw e;
      }
    }
  }
}

async function release(m) {
  const s = m.session;
  m.session = null;
  await s?.release?.();
}

async function loadModels(backend) {
  if (backend !== loadedBackend) for (const m of Object.values(MODELS)) await release(m);
  for (const [key, m] of Object.entries(MODELS)) {
    if (!$(m.toggle).checked) { if (m.session) { await release(m); rlog('info', `released ${key}`); } continue; }
    if (m.session) continue;
    $('stats').textContent = `Loading ${key} (${backend})…`;
    m.labels = await (await fetch(`${m.file}.names.json`)).json();
    m.session = await createSession(m.file, backend);
    m.ms = 0;
  }
  if ($('recognize').checked && reidBackend !== backend) {
    $('stats').textContent = `Loading DINOv2 (${backend})…`;
    await reid.init(backend);
    reidBackend = backend;
  }
  loadedBackend = backend;
}

async function startCamera() {
  const stream = await navigator.mediaDevices.getUserMedia({
    audio: false,
    video: { facingMode: { ideal: 'environment' }, width: { ideal: 1280 }, height: { ideal: 720 } },
  });
  video.srcObject = stream;
  const track = stream.getVideoTracks()[0];
  track.onended = () => rlog('warn', 'camera track ended');
  track.onmute = () => rlog('warn', 'camera track muted');
  track.onunmute = () => rlog('info', 'camera track unmuted');
  await video.play();
}

// iOS Safari pauses the camera video around native dialogs and when speech recognition takes
// the audio session, and can end the camera track. Detection would then run on a frozen frame,
// so check every loop iteration: resume a paused video, reopen an ended camera.
let recovering = false;
async function keepCameraAlive() {
  if (recovering) return;
  const track = video.srcObject?.getVideoTracks()[0];
  if (!track || track.readyState === 'ended') {
    recovering = true;
    rlog('warn', 'camera ended – reopening');
    try { await startCamera(); } catch (e) { rlog('error', 'camera reopen failed', e); toast('Camera stopped – tap Stop, then Start camera'); }
    recovering = false;
  } else if (video.paused) {
    recovering = true;
    rlog('warn', 'video paused – resuming');
    try { await video.play(); } catch (e) { rlog('error', 'video resume failed', e); }
    recovering = false;
  }
}
document.addEventListener('visibilitychange', () => { if (!document.hidden && running) keepCameraAlive(); });

// Letterbox the current video frame into a 640x640 CHW float tensor.
function preprocess() {
  const vw = video.videoWidth, vh = video.videoHeight;
  const scale = Math.min(SIZE / vw, SIZE / vh);
  const nw = Math.round(vw * scale), nh = Math.round(vh * scale);
  const padX = (SIZE - nw) / 2, padY = (SIZE - nh) / 2;
  wctx.fillStyle = 'rgb(114,114,114)';
  wctx.fillRect(0, 0, SIZE, SIZE);
  wctx.drawImage(video, padX, padY, nw, nh);
  const px = wctx.getImageData(0, 0, SIZE, SIZE).data;
  const area = SIZE * SIZE;
  const data = new Float32Array(3 * area);
  for (let i = 0; i < area; i++) {
    data[i] = px[i * 4] / 255;
    data[i + area] = px[i * 4 + 1] / 255;
    data[i + 2 * area] = px[i * 4 + 2] / 255;
  }
  return { tensor: new ort.Tensor('float32', data, [1, 3, SIZE, SIZE]), scale, padX, padY };
}

// Output is [1, 4 + numClasses, N]: cx, cy, w, h then per-class scores.
function postprocess(out, labels, minConf, filter, lb) {
  const [, rows, n] = out.dims;
  const d = out.data;
  const boxes = [];
  for (let j = 0; j < n; j++) {
    let best = 0, cls = -1;
    for (let c = 4; c < rows; c++) {
      const s = d[c * n + j];
      if (s > best) { best = s; cls = c - 4; }
    }
    if (best < minConf || (filter && !filter.has(labels[cls]))) continue;
    const cx = d[j], cy = d[n + j], w = d[2 * n + j], h = d[3 * n + j];
    boxes.push({
      x1: (cx - w / 2 - lb.padX) / lb.scale, y1: (cy - h / 2 - lb.padY) / lb.scale,
      x2: (cx + w / 2 - lb.padX) / lb.scale, y2: (cy + h / 2 - lb.padY) / lb.scale,
      score: best, label: labels[cls],
    });
  }
  return nms(boxes);
}

function iou(a, b) {
  const ix = Math.max(0, Math.min(a.x2, b.x2) - Math.max(a.x1, b.x1));
  const iy = Math.max(0, Math.min(a.y2, b.y2) - Math.max(a.y1, b.y1));
  const inter = ix * iy;
  return inter / ((a.x2 - a.x1) * (a.y2 - a.y1) + (b.x2 - b.x1) * (b.y2 - b.y1) - inter);
}

// Class-agnostic: overlapping prompts ("wall outlet" / "electrical outlet") keep one box.
function nms(boxes) {
  boxes.sort((a, b) => b.score - a.score);
  const keep = [];
  for (const b of boxes) {
    if (keep.every((k) => iou(k, b) < IOU)) keep.push(b);
  }
  return keep;
}

function draw(results) {
  const r = video.getBoundingClientRect();
  if (overlay.width !== r.width * devicePixelRatio) {
    overlay.width = r.width * devicePixelRatio;
    overlay.height = r.height * devicePixelRatio;
  }
  const sx = overlay.width / video.videoWidth, sy = overlay.height / video.videoHeight;
  octx.clearRect(0, 0, overlay.width, overlay.height);
  octx.lineWidth = 3 * devicePixelRatio;
  octx.font = `${14 * devicePixelRatio}px system-ui`;
  for (const { color, boxes, tag } of results) {
    for (const b of boxes) {
      const x = b.x1 * sx, y = b.y1 * sy, w = (b.x2 - b.x1) * sx, h = (b.y2 - b.y1) * sy;
      octx.strokeStyle = b.color || color;
      octx.setLineDash(b.dashed ? [8 * devicePixelRatio, 6 * devicePixelRatio] : []);
      octx.strokeRect(x, y, w, h);
      octx.setLineDash([]);
      const text = b.text || `${tag} ${b.label} ${(b.score * 100).toFixed(0)}%`;
      const tw = octx.measureText(text).width + 6;
      const ty = y > 20 * devicePixelRatio ? y - 18 * devicePixelRatio : y + h;
      octx.fillStyle = b.color || color;
      octx.fillRect(x, ty, tw, 18 * devicePixelRatio);
      octx.fillStyle = '#000';
      octx.fillText(text, x + 3, ty + 14 * devicePixelRatio);
    }
  }
}

// Recognised devices: solid cyan box with the device name. Unrecognised: dashed orange with
// the detected type and, if any, the closest saved device and its score (to tune the threshold).
function labelTracks(tracks) {
  return tracks.map((t) => {
    if (t.match) return { ...t, color: '#3ff0ff', text: `${deviceLabel(t.match.device)} ${t.match.score.toFixed(2)}` };
    const near = t.candidate ? `  ? ${t.candidate.device.code} ${t.candidate.score.toFixed(2)}` : '';
    return { ...t, dashed: true, text: `${t.group}${t.emb ? '' : ' …'}${near}` };
  });
}

let lastStatLog = 0;
async function loop() {
  let frames = 0, t0 = performance.now(), fps = 0;
  while (running) {
    await keepCameraAlive();
    const backend = $('backend').value;
    await loadModels(backend);
    const minConf = parseFloat($('conf').value);
    const lb = preprocess();
    const results = [];
    for (const [key, m] of Object.entries(MODELS)) {
      if (!$(m.toggle).checked) continue;
      const t = performance.now();
      const out = await m.session.run({ [m.session.inputNames[0]]: lb.tensor });
      m.ms = 0.8 * m.ms + 0.2 * (performance.now() - t);
      const filter = key === 'oiv7' && !$('all-classes').checked ? OIV7_RELEVANT : null;
      let boxes = postprocess(out[m.session.outputNames[0]], m.labels, minConf, filter, lb);
      if (key === 'world' && $('recognize').checked) boxes = labelTracks(await reid.update(boxes));
      results.push({ color: m.color, tag: TAGS[key], boxes });
    }
    draw(results);
    frames++;
    const now = performance.now();
    if (now - t0 > 1000) { fps = frames * 1000 / (now - t0); frames = 0; t0 = now; }
    if (now - lastStatLog > 5000) {
      lastStatLog = now;
      rlog('stat', `${fps.toFixed(1)} fps`, Object.fromEntries(Object.entries(MODELS).filter(([, m]) => m.session).map(([k, m]) => [k, Math.round(m.ms)])),
        `reid ${Math.round(reid.ms)} ms`, 'tracks', reid.tracks.map((t) => `${t.match ? t.match.device.code : t.group}${t.candidate ? '~' + t.candidate.score.toFixed(2) : ''}`));
    }
    $('stats').textContent =
      `backend ${loadedBackend}  ${fps.toFixed(1)} fps  ${video.videoWidth}x${video.videoHeight}\n` +
      Object.entries(MODELS).filter(([, m]) => m.session).map(([key, m]) =>
        `${TAGS[key].padEnd(3)} ${m.ms.toFixed(0).padStart(5)} ms  ${results.find((r) => r.tag === TAGS[key])?.boxes.length ?? '-'} boxes  ${key === 'oiv7' ? '' : m.labels.join(', ')}`).join('\n') +
      (reidBackend ? `\nID  ${reid.ms.toFixed(0).padStart(5)} ms  (DINOv2, per re-id batch)` : '');
    await new Promise(requestAnimationFrame);
  }
}

$('start').onclick = async () => {
  if (running) {
    running = false;
    video.srcObject?.getTracks().forEach((t) => t.stop());
    $('start').textContent = 'Start camera';
    return;
  }
  $('start').disabled = true;
  try {
    await startCamera();
    await loadModels($('backend').value);
    running = true;
    $('start').textContent = 'Stop';
    loop();
  } catch (e) {
    log('start failed: ' + e.message);
  } finally {
    $('start').disabled = false;
  }
};
