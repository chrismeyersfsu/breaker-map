// Device re-identification: recognise devices that were saved before, with no training.
//
// Each detection gets two DINOv2-small descriptors: the CLS token of a tight crop of the
// device, and a spatial grid of patch features from a wider "context" crop (the device plus
// the wall/furniture around it). Identical-looking devices (two white outlets) differ mostly
// in their surroundings, and the grid keeps *where* things are around the device, so two
// devices whose context crops overlap still get different descriptors. Context carries most
// of the weight. Saved devices keep several views; a detection matches the device whose best view
// is most similar, if it clears the threshold and beats the runner-up by a margin.
// Between embeddings, boxes are followed frame to frame with a simple IoU tracker.
import * as ort from 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/ort.all.min.mjs';

const EMB_SIZE = 224;
const MEAN = [0.485, 0.456, 0.406];
const STD = [0.229, 0.224, 0.225];
const CONTEXT_SCALE = 3;     // context crop side = this × the box's longer side
const CONTEXT_WEIGHT = 0.65; // similarity = (1 - w) × tight + w × context
const REID_INTERVAL_MS = 700;
const MAX_REID_PER_UPDATE = 6;
const TRACK_IOU = 0.3;
const TRACK_TTL_MS = 600;
const MAX_VIEWS = 30;
const LEARN_BONUS = 0.08;     // auto-add a view when score >= threshold + this
const LEARN_INTERVAL_MS = 2000;
const GRID = 4;               // context descriptor: GRID x GRID pooled patch features
const STORAGE_KEY = 'breakermap.reid.devices.v2';

export const GROUP = {
  'wall outlet': 'outlet', 'electrical outlet': 'outlet',
  'light switch': 'switch', 'dimmer switch': 'switch',
  'ceiling light': 'light', 'light fixture': 'light', 'lamp': 'light',
};
export const groupOf = (label) => GROUP[label] || label;

// Short device codes: type prefix + running number (WO1, WO2, SW1, ...). Numbering is per type
// for now; once devices have rooms it becomes per room, so "Kitchen WO1" identifies a device.
export const PREFIX = {
  outlet: 'WO', switch: 'SW', light: 'LT', 'ceiling fan': 'CF', 'smoke detector': 'SD', thermostat: 'TS',
};
const prefixOf = (group) => PREFIX[group] || group.split(/\s+/).map((w) => w[0]).join('').toUpperCase();

// "WO1" or "WO1 · left of sink"
export const deviceLabel = (d) => (d.name ? `${d.code} · ${d.name}` : d.code);

const iou = (a, b) => {
  const ix = Math.max(0, Math.min(a.x2, b.x2) - Math.max(a.x1, b.x1));
  const iy = Math.max(0, Math.min(a.y2, b.y2) - Math.max(a.y1, b.y1));
  const inter = ix * iy;
  return inter / ((a.x2 - a.x1) * (a.y2 - a.y1) + (b.x2 - b.x1) * (b.y2 - b.y1) - inter);
};
const dot = (a, b) => { let s = 0; for (let i = 0; i < a.length; i++) s += a[i] * b[i]; return s; };

const toB64 = (f32) => btoa(String.fromCharCode(...new Uint8Array(f32.buffer)));
const fromB64 = (s) => new Float32Array(Uint8Array.from(atob(s), (c) => c.charCodeAt(0)).buffer);

export class ReId {
  constructor(video) {
    this.video = video;
    this.canvas = document.createElement('canvas');
    this.canvas.width = this.canvas.height = EMB_SIZE;
    this.ctx = this.canvas.getContext('2d', { willReadFrequently: true });
    this.tracks = [];
    this.nextTrackId = 1;
    this.threshold = 0.65;
    this.margin = 0.03;
    this.autoLearn = true;
    this.ms = 0;
    this.devices = this.#load();
  }

  async init(backend) {
    await this.session?.release?.();
    this.session = await ort.InferenceSession.create('models/dinov2-small-fp16.onnx', {
      executionProviders: [backend], graphOptimizationLevel: 'all',
    });
    console.log(`loaded DINOv2 on ${backend}`);
  }

  // ---- persistence -------------------------------------------------------
  #load() {
    let devices;
    try {
      devices = (JSON.parse(localStorage.getItem(STORAGE_KEY)) || []).map((d) => ({
        ...d, views: d.views.map((v) => ({ tight: fromB64(v.tight), ctx: fromB64(v.ctx) })),
      }));
    } catch { return []; }
    // Devices saved before codes existed get one now.
    for (const d of devices) if (!d.code) d.code = this.nextCode(d.group, devices);
    return devices;
  }

  nextCode(group, devices = this.devices) {
    const prefix = prefixOf(group);
    const used = devices.filter((d) => d.code?.startsWith(prefix)).map((d) => parseInt(d.code.slice(prefix.length), 10) || 0);
    return `${prefix}${Math.max(0, ...used) + 1}`;
  }

  save() {
    localStorage.setItem(STORAGE_KEY, JSON.stringify(this.devices.map((d) => ({
      ...d, views: d.views.map((v) => ({ tight: toB64(v.tight), ctx: toB64(v.ctx) })),
    }))));
  }

  // ---- embedding ---------------------------------------------------------
  // Square crop around the box, `scale` × its longer side, kept inside the frame.
  #cropInto(box, scale, data, offset) {
    const vw = this.video.videoWidth, vh = this.video.videoHeight;
    const side = Math.min(Math.max(box.x2 - box.x1, box.y2 - box.y1) * scale, vw, vh);
    const cx = (box.x1 + box.x2) / 2, cy = (box.y1 + box.y2) / 2;
    const sx = Math.min(Math.max(cx - side / 2, 0), vw - side);
    const sy = Math.min(Math.max(cy - side / 2, 0), vh - side);
    this.ctx.drawImage(this.video, sx, sy, side, side, 0, 0, EMB_SIZE, EMB_SIZE);
    const px = this.ctx.getImageData(0, 0, EMB_SIZE, EMB_SIZE).data;
    const area = EMB_SIZE * EMB_SIZE;
    for (let c = 0; c < 3; c++) {
      const base = offset + c * area;
      for (let i = 0; i < area; i++) data[base + i] = (px[i * 4 + c] / 255 - MEAN[c]) / STD[c];
    }
  }

  // Returns one {tight, ctx} pair per box: tight = CLS of the tight crop, ctx = GRID x GRID
  // average-pooled patch tokens of the context crop. Both L2-normalised.
  async embed(boxes) {
    if (!boxes.length) return [];
    const t = performance.now();
    const per = 3 * EMB_SIZE * EMB_SIZE;
    const n = boxes.length * 2;
    const data = new Float32Array(n * per);
    boxes.forEach((b, i) => {
      this.#cropInto(b, 1.15, data, (2 * i) * per);
      this.#cropInto(b, CONTEXT_SCALE, data, (2 * i + 1) * per);
    });
    const out = await this.session.run({ pixel_values: new ort.Tensor('float32', data, [n, 3, EMB_SIZE, EMB_SIZE]) });
    const h = out.last_hidden_state;
    const [, tokens, dim] = h.dims;
    const side = Math.round(Math.sqrt(tokens - 1)); // patches per side (16 for 224/14)
    const normalise = (v) => { let s = 0; for (const x of v) s += x * x; s = Math.sqrt(s) || 1; for (let i = 0; i < v.length; i++) v[i] /= s; return v; };
    const cls = (k) => normalise(Float32Array.from(h.data.subarray(k * tokens * dim, k * tokens * dim + dim)));
    const grid = (k) => {
      const v = new Float32Array(GRID * GRID * dim);
      const cell = side / GRID;
      for (let p = 0; p < side * side; p++) {
        const g = Math.floor(Math.floor(p / side) / cell) * GRID + Math.floor((p % side) / cell);
        const src = k * tokens * dim + (p + 1) * dim;
        for (let i = 0; i < dim; i++) v[g * dim + i] += h.data[src + i];
      }
      // normalise each cell, then the whole vector, so every cell counts equally
      for (let g = 0; g < GRID * GRID; g++) normalise(v.subarray(g * dim, (g + 1) * dim));
      return normalise(v);
    };
    this.ms = 0.8 * this.ms + 0.2 * (performance.now() - t);
    return boxes.map((_, i) => ({ tight: cls(2 * i), ctx: grid(2 * i + 1) }));
  }

  // ---- matching ----------------------------------------------------------
  #similarity(emb, device) {
    let best = -1;
    for (const v of device.views) {
      best = Math.max(best, (1 - CONTEXT_WEIGHT) * dot(emb.tight, v.tight) + CONTEXT_WEIGHT * dot(emb.ctx, v.ctx));
    }
    return best;
  }

  // Best and runner-up candidate among saved devices of the same group.
  #rank(emb, group) {
    const scored = this.devices
      .filter((d) => d.group === group)
      .map((d) => ({ device: d, score: this.#similarity(emb, d) }))
      .sort((a, b) => b.score - a.score);
    return { best: scored[0] || null, second: scored[1] || null };
  }

  #identify(track, now) {
    const { best, second } = this.#rank(track.emb, track.group);
    track.candidate = best;
    const ok = best && best.score >= this.threshold && (!second || best.score - second.score >= this.margin);
    track.match = ok ? best : null;
    if (ok && this.autoLearn && best.score >= this.threshold + LEARN_BONUS &&
        now - (best.device.lastLearn || 0) > LEARN_INTERVAL_MS && best.device.views.length < MAX_VIEWS) {
      best.device.views.push(track.emb);
      best.device.lastLearn = now;
      this.save();
    }
  }

  // ---- tracking ----------------------------------------------------------
  // dets: [{x1,y1,x2,y2,score,label}] in video pixels. Returns the live tracks.
  async update(dets, now = performance.now()) {
    const unmatched = new Set(this.tracks);
    for (const d of dets) {
      const group = groupOf(d.label);
      let best = null, bestIou = TRACK_IOU;
      for (const t of unmatched) {
        const o = iou(t, d);
        if (t.group === group && o > bestIou) { best = t; bestIou = o; }
      }
      if (best) {
        unmatched.delete(best);
        Object.assign(best, d, { group, seen: now });
      } else {
        this.tracks.push({ ...d, group, id: this.nextTrackId++, seen: now, lastReid: 0, emb: null, match: null, candidate: null });
      }
    }
    this.tracks = this.tracks.filter((t) => now - t.seen < TRACK_TTL_MS);

    const visible = this.tracks.filter((t) => t.seen === now);
    const due = visible
      .filter((t) => now - t.lastReid > REID_INTERVAL_MS)
      .sort((a, b) => a.lastReid - b.lastReid)
      .slice(0, MAX_REID_PER_UPDATE);
    if (due.length) {
      const embs = await this.embed(due);
      due.forEach((t, i) => { t.emb = embs[i]; t.lastReid = now; this.#identify(t, now); });
    }
    return visible;
  }

  // Box under (x, y), allowing `pad` pixels of slop for fingers; smallest box wins.
  trackAt(x, y, pad = 0) {
    const hits = this.tracks.filter((t) => x >= t.x1 - pad && x <= t.x2 + pad && y >= t.y1 - pad && y <= t.y2 + pad);
    return hits.sort((a, b) => (a.x2 - a.x1) * (a.y2 - a.y1) - (b.x2 - b.x1) * (b.y2 - b.y1))[0] || null;
  }

  // ---- user actions ------------------------------------------------------
  async #ensureEmb(track) {
    if (!track.emb) [track.emb] = await this.embed([track]);
  }

  async enroll(track, name = '') {
    await this.#ensureEmb(track);
    const device = {
      id: crypto.randomUUID(), code: this.nextCode(track.group), name, group: track.group,
      views: [track.emb], lastLearn: performance.now(),
    };
    this.devices.push(device);
    this.save();
    track.match = track.candidate = { device, score: 1 };
  }

  async addView(track, device) {
    await this.#ensureEmb(track);
    if (device.views.length >= MAX_VIEWS) device.views.shift();
    device.views.push(track.emb);
    device.lastLearn = performance.now();
    this.save();
    track.match = track.candidate = { device, score: 1 };
  }

  rename(device, name) {
    device.name = name;
    this.save();
  }

  forget(id) {
    this.devices = this.devices.filter((d) => d.id !== id);
    this.save();
    for (const t of this.tracks) if (t.match?.device.id === id || t.candidate?.device.id === id) t.match = t.candidate = null;
  }

  forgetAll() {
    this.devices = [];
    this.save();
    for (const t of this.tracks) t.match = t.candidate = null;
  }
}
