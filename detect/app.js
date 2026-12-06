// Side-by-side live detection test: YOLOv8n (Open Images V7) vs YOLO-World (baked prompts).
import * as ort from 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/ort.all.min.mjs';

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
  oiv7: { file: 'models/yolov8n-oiv7.onnx', names: 'models/yolov8n-oiv7.names.json', color: '#4cc3ff', toggle: 'use-oiv7' },
  world: { file: 'models/yolov8s-world.onnx', names: 'models/yolov8s-world.names.json', color: '#ffb02e', toggle: 'use-world' },
  panel: { file: 'models/yolov8s-world-panel.onnx', names: 'models/yolov8s-world-panel.names.json', color: '#5fe07a', toggle: 'use-panel' },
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
if (!navigator.gpu) $('backend').value = 'wasm';

let running = false;
let loadedBackend = null;

async function loadModels(backend) {
  if (backend !== loadedBackend) for (const m of Object.values(MODELS)) m.session = null;
  for (const [key, m] of Object.entries(MODELS)) {
    if (!$(m.toggle).checked || m.session) continue;
    $('stats').textContent = `Loading ${key} (${backend})…`;
    m.labels = await (await fetch(m.names)).json();
    m.session = await ort.InferenceSession.create(m.file, { executionProviders: [backend], graphOptimizationLevel: 'all' });
    m.ms = 0;
  }
  loadedBackend = backend;
}

async function startCamera() {
  const stream = await navigator.mediaDevices.getUserMedia({
    audio: false,
    video: { facingMode: { ideal: 'environment' }, width: { ideal: 1280 }, height: { ideal: 720 } },
  });
  video.srcObject = stream;
  await video.play();
}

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

function nms(boxes) {
  boxes.sort((a, b) => b.score - a.score);
  const keep = [];
  for (const b of boxes) {
    if (keep.every((k) => k.label !== b.label || iou(k, b) < IOU)) keep.push(b);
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
      octx.strokeStyle = color;
      octx.strokeRect(x, y, w, h);
      const text = `${tag} ${b.label} ${(b.score * 100).toFixed(0)}%`;
      const tw = octx.measureText(text).width + 6;
      const ty = y > 20 * devicePixelRatio ? y - 18 * devicePixelRatio : y + h;
      octx.fillStyle = color;
      octx.fillRect(x, ty, tw, 18 * devicePixelRatio);
      octx.fillStyle = '#000';
      octx.fillText(text, x + 3, ty + 14 * devicePixelRatio);
    }
  }
}

async function loop() {
  let frames = 0, t0 = performance.now(), fps = 0;
  while (running) {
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
      results.push({ color: m.color, tag: TAGS[key], boxes: postprocess(out[m.session.outputNames[0]], m.labels, minConf, filter, lb) });
    }
    draw(results);
    frames++;
    const now = performance.now();
    if (now - t0 > 1000) { fps = frames * 1000 / (now - t0); frames = 0; t0 = now; }
    $('stats').textContent =
      `backend ${loadedBackend}  ${fps.toFixed(1)} fps  ${video.videoWidth}x${video.videoHeight}\n` +
      Object.entries(MODELS).filter(([, m]) => m.session).map(([key, m]) =>
        `${TAGS[key].padEnd(3)} ${m.ms.toFixed(0).padStart(5)} ms  ${results.find((r) => r.tag === TAGS[key])?.boxes.length ?? '-'} boxes  ${key === 'oiv7' ? '' : m.labels.join(', ')}`).join('\n');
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
