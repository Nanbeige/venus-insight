import { TimelineData, ST, NS, REQ, REQ_STRIDE, lbEnd, lbStart, meanP, pad, fmtDur, fmtT } from './data.js';

// ---------- style ----------
// Neutral and semantic color tokens aligned with web/src/styles/tokens.css (light default / .dark)
const THEMES = {
  light: { bg: '#fafafa', panel: '#ffffff', expand: '#f4f4f5', line: '#e9e9ec', line2: '#dcdce2', dim: '#a3a3a3', text: '#737373',
    text2: '#404040', hi: '#0a0a0a', sel: 'rgba(10,10,10,0.05)', sel2: 'rgba(10,10,10,0.06)', selEdge: 'rgba(10,10,10,0.55)',
    grid: 'rgba(10,10,10,0.07)', hover: 'rgba(10,10,10,0.04)', hoverBar: 'rgba(10,10,10,0.5)', cross: 'rgba(10,10,10,0.4)',
    fill: 'rgba(10,10,10,0.06)', util: 'rgba(115,115,115,0.22)', mask: 'rgba(255,255,255,0.68)', idle: '#f0efeb', restart: '#ffedd5',
    restartOv: '#fdba74', unkBg: '#e7e5e4', unkFg: '#a8a29e', inflight: 'rgba(67,56,202,0.42)', prefill: '#c7d2fe', decode: '#4338ca',
    expRGB: [244, 244, 245], preRGB: [199, 210, 254], decRGB: [67, 56, 202], label: 'rgba(255,255,255,0.95)', future: 'rgba(10,10,10,0.025)' },
  dark: { bg: '#09090b', panel: '#111216', expand: '#0d0e11', line: '#1e2028', line2: '#2a2d37', dim: '#737373', text: '#a1a1a1',
    text2: '#d4d4d4', hi: '#fafafa', sel: 'rgba(250,250,250,0.06)', sel2: 'rgba(250,250,250,0.08)', selEdge: 'rgba(250,250,250,0.6)',
    grid: 'rgba(250,250,250,0.07)', hover: 'rgba(250,250,250,0.05)', hoverBar: 'rgba(250,250,250,0.4)', cross: 'rgba(250,250,250,0.45)',
    fill: 'rgba(250,250,250,0.07)', util: 'rgba(163,163,163,0.22)', mask: 'rgba(10,10,10,0.62)', idle: '#1e1f24', restart: '#431407',
    restartOv: '#9a3412', unkBg: '#292524', unkFg: '#78716c', inflight: 'rgba(67,56,202,0.58)', prefill: '#312e81', decode: '#4338ca',
    expRGB: [13, 14, 17], preRGB: [49, 46, 129], decRGB: [67, 56, 202], label: 'rgba(255,255,255,0.95)', future: 'rgba(250,250,250,0.03)' },
};
const C = {};
const FONT = '11px ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, "Liberation Mono", monospace';
// Resource-grouped colorblind-safe GPU state palette (petrol compute, indigo rollout, berry sync, ochre offload, steel checkpoint, olive aux)
const SC = [];
SC[ST.TRAIN] = '#0f766e'; SC[ST.SYNC] = '#be185d'; SC[ST.OFFLOAD] = '#b45309'; SC[ST.PREP] = '#78716c';
SC[ST.CKPT] = '#0369a1'; SC[ST.ERROR] = '#b91c1c'; SC[ST.ROLLOUT] = '#4338ca'; SC[ST.AUX] = '#65a30d';
const LEVELS = 6;
const rgba = (rgb, a) => `rgba(${rgb},${a.toFixed(3)})`;
const ROLL_L = [...Array(LEVELS)].map((_, i) => rgba('67,56,202', 0.18 + 0.82 * i / (LEVELS - 1)));
// request status colors: [prefill, decode]
const REQC = {
  light: { [REQ.KEPT]: ['#c7d2fe', '#4338ca'], [REQ.PENDING]: ['#c7d2fe', '#4338ca'], [REQ.DISCARDED]: ['#d6d3d1', '#78716c'],
    [REQ.EVAL]: ['#fef08a', '#a16207'], [REQ.CANCELLED]: ['#f1e5ea', '#9f7a8b'], [REQ.OPEN]: ['#fed7aa', '#ea580c'] },
  dark: { [REQ.KEPT]: ['#312e81', '#4338ca'], [REQ.PENDING]: ['#312e81', '#4338ca'], [REQ.DISCARDED]: ['#44403c', '#78716c'],
    [REQ.EVAL]: ['#422006', '#d97706'], [REQ.CANCELLED]: ['#36242c', '#8a6576'], [REQ.OPEN]: ['#7c2d12', '#ea580c'] },
};
const REWC = { light: ['#d9f99d', '#65a30d'], dark: ['#365314', '#65a30d'] }; // reward-model calls
let REWARD_ENGINES = new Set();
const STATE_NAME = ['none', 'idle', 'rollout', 'train', 'weight sync', 'offload / wake', 'preprocess', 'checkpoint', 'aux inference',
  'error', 'restarting', 'train + infer (concurrent)', 'unknown occupant'];
const REQ_STATUS = ['pending', 'kept', 'discarded', 'eval', 'cancelled', 'in flight'];
let Z = [];
let THEME = 'light';
function applyTheme(name) {
  THEME = name;
  Object.assign(C, THEMES[name]);
  SC[ST.IDLE] = C.idle; SC[ST.RESTART] = C.restart;
  // z-order of batches (later = on top): short critical states must survive at coarse zoom
  Z = [SC[ST.IDLE], ...ROLL_L, SC[ST.AUX], SC[ST.PREP], SC[ST.OFFLOAD], SC[ST.TRAIN], 'conc', 'unk', SC[ST.CKPT], SC[ST.SYNC], SC[ST.RESTART], SC[ST.ERROR]];
}
// Trainer phase hues grouped by hardware role (cyan/petrol compute, burnt sienna backward, ochre grad-sync, berry weight sync, steel checkpoint)
const PHC = { train: '#0f766e', actor_train: '#0d9488', log_probs: '#4338ca', ref_log_probs: '#4338ca', 'forward-backward': '#0e7490', forward: '#0891b2',
  backward: '#c2410c', 'all-grads-sync': '#a16207', 'conditional-embedder-grads-all-reduce': '#a16207',
  'non-tensor-parallel-grads-all-reduce': '#a16207', 'embedding-grads-all-reduce': '#a16207', sleep: '#b45309',
  wake_up: '#b45309', update_weights: '#be185d', data_preprocess: '#78716c', save_model: '#0369a1' };

const GUT = 196, H_OV = 38, H_AX = 28, H_MT = 40;
const L_PH = 11, L_UT = 30, L_INF = 34;

// Mounts the workbench into `root` (markup rendered by web/src/pages/TimelinePage.tsx).
// opts: { runId, apiRoot, dark, navigate(path) }. Returns { setTheme(dark), destroy() }.
export function mountTimeline(root, opts) {
  const $ = id => root.querySelector('#' + id);
  const ac = new AbortController(), signal = ac.signal;
  const on = (target, type, fn, options = {}) => target.addEventListener(type, fn, { ...options, signal });
  let alive = true, pollTimer = 0;
  const S = { scrollY: 0, expanded: new Map(), metrics: null, sel: null, hover: null, drag: null, collapsedSec: new Set(), keys: new Set(),
    follow: false };
  let D = null, M = null, rows = [], ys = [], totalH = 0, ovCache = null;
  const view = { t0: 0, t1: 1 }, target = { t0: 0, t1: 1 };
  const cv = $('cv'), ctx = cv.getContext('2d', { alpha: false });
  const ovc = $('ov'), octx = ovc.getContext('2d');
  let dirtyOv = true;
  let W = 0, H = 0, dpr = 1, dirty = true;
  const tip = $('tip');
  let PAT = {};

  // ---------- model (rows from the manifest) ----------
  function buildModel() {
    const m = D.manifest;
    const byLane = new Map(), flags = new Map(), dead = new Map();
    for (const a of m.anomalies) for (const id of a.lanes || []) {
      (flags.get(id) || flags.set(id, []).get(id)).push(a.kind);
      if ((a.kind === 'failure' || a.kind === 'restart') && a.t0 != null) (dead.get(id) || dead.set(id, []).get(id)).push([a.t0, Math.max(a.t1 ?? a.t0, a.t0 + 1)]);
    }
    const lanes = [...m.lanes].sort((a, b) => a.order - b.order);
    const engines = m.engines;
    const engineIdx = new Map(engines.map(e => [e.id, e]));
    const unattributed = engines.find(e => e.worker_type === 'unattributed');
    const nodeIndex = new Map(m.nodes.map((n, i) => [n, i]));
    const gpus = lanes.map(l => {
      const t = l.tenant;
      // requests an expanded GPU row shows: only its own engine's; unattributed
      // requests are not this GPU's and stay in the engines section
      const own = l.engines.find(e => engineIdx.get(e)?.n) ?? null;
      // in-flight that tints the rollout band: the own engine, else the unattributed pool
      const inflightEngine = own ?? (l.engines.length && unattributed ? unattributed.id : null);
      const row = { kind: 'gpu', key: 'g' + l.id, id: l.id, order: l.order, node: nodeIndex.get(l.node) ?? 0, host: l.node, local: l.gpu,
        tenant: { kind: t, ranks: l.ranks, engines: l.engines }, engine: own, inflightEngine, processes: l.processes, flags: flags.get(l.id) || [],
        dead: dead.get(l.id) || [], label: 'G' + pad(l.order, 4) };
      byLane.set(l.id, row);
      return row;
    });
    const noAttribution = m.attribution.mode === 'none';
    const engRows = engines.filter(e => !(noAttribution && e.worker_type !== 'unattributed' && !e.n)).map(e => {
      const firstLane = e.lanes.length ? byLane.get(e.lanes[0]) : null;
      let port = '';
      try { port = e.addr ? new URL(e.addr).port : ''; } catch { /* keep blank */ }
      const deadWins = e.lanes.flatMap(id => byLane.get(id)?.dead || []);
      return { kind: 'engine', key: 'e' + e.id, id: e.id, engine: e.id, addr: e.addr, worker: e.worker_type, n: e.n, lanes: e.lanes,
        gpuLabel: firstLane ? firstLane.label : '', port, dead: deadWins,
        label: e.worker_type === 'unattributed' ? 'E·unattr' : e.worker_type === 'reward' ? 'RM·calls' : 'E' + pad(e.engine_rank ?? e.id, 4) };
    });
    REWARD_ENGINES = new Set(engines.filter(e => e.worker_type === 'reward').map(e => e.id));
    return { gpus, engines: engRows, byLane, nodes: m.nodes.length, steps: m.steps, marks: m.marks, anomalies: m.anomalies };
  }

  // ---------- geometry ----------
  const RH = () => (M.gpus.length <= 64 ? 18 : 14);
  const topH = () => H_OV + H_AX + S.metrics.length * H_MT;
  const tw = () => W - GUT;
  const k = () => tw() / (view.t1 - view.t0);
  const tx = t => GUT + (t - view.t0) * k();
  const xt = x => view.t0 + (x - GUT) / k();
  const DUR = () => D.DUR;
  const clampT = (a, b) => {
    const dur = Math.max(1, DUR());
    const minSpan = Math.min(dur, 20);
    const span = Math.min(dur, Math.max(minSpan, b - a));
    let t0 = a;
    let t1 = a + span;
    if (t0 < 0) { t0 = 0; t1 = span; }
    if (t1 > dur) { t1 = dur; t0 = Math.max(0, dur - span); }
    return [t0, t1];
  };
  function setTarget(a, b, instant = false, fromUser = true) {
    [target.t0, target.t1] = clampT(a, b);
    if (instant) { view.t0 = target.t0; view.t1 = target.t1; }
    // following the live edge stops once the user looks elsewhere
    if (fromUser) S.follow = false;
    dirty = true; saveHash(); updateFollow();
  }
  function zoomAt(t, f) { setTarget(t - (t - target.t0) * f, t + (target.t1 - t) * f); }

  function rowH(r) {
    if (r.kind === 'sec') return 24;
    return S.expanded.get(r.key) || RH();
  }
  function defaultExpandH(r) {
    if (r.kind === 'engine') return 180;
    if (r.tenant.kind === 'trainer' || r.tenant.kind === 'colocated') return r.engine !== null ? 260 : 110;
    if (r.tenant.kind === 'engine') return 220;
    return 70;
  }
  function layout() {
    rows = []; ys = [];
    rows.push({ kind: 'sec', key: 'sec:gpu', title: `GPUS · ${M.gpus.length}`, sub: `${M.nodes} node${M.nodes === 1 ? '' : 's'}` });
    if (!S.collapsedSec.has('sec:gpu')) rows.push(...M.gpus);
    if (M.engines.length) {
      const attr = D.manifest.attribution;
      const sub = attr.mode === 'none' ? 'requests not attributed to engines (producer reported no engine URL)'
        : attr.mode === 'partial' ? `${attr.attributed}/${attr.requests} requests attributed` : 'per serving engine';
      rows.push({ kind: 'sec', key: 'sec:eng', title: `SGLANG ENGINES · ${M.engines.filter(e => e.worker !== 'unattributed' && e.worker !== 'reward').length}`, sub });
      if (!S.collapsedSec.has('sec:eng')) rows.push(...M.engines);
    }
    let y = 0;
    for (const r of rows) { ys.push(y); y += rowH(r); }
    totalH = y;
    clampScroll();
  }
  function clampScroll() { S.scrollY = Math.max(0, Math.min(S.scrollY, totalH - (H - topH()) + 40)); }
  function rowAtY(y) { // y in content coords
    let lo = 0, hi = rows.length - 1;
    while (lo < hi) { const m = (lo + hi + 1) >> 1; if (ys[m] <= y) lo = m; else hi = m - 1; }
    return lo;
  }
  function visibleRows() {
    const T = topH(), out = [];
    for (let i = rowAtY(S.scrollY); i < rows.length && ys[i] < S.scrollY + H - T; i++) out.push(rows[i]);
    return out;
  }

  // ---------- drawing helpers ----------
  class Batch {
    constructor() { this.m = new Map(); }
    add(style, x, y, w, h) { const x1 = Math.round(x + w); x = Math.round(x); w = Math.max(1, x1 - x); y = Math.round(y); h = Math.max(1, Math.round(h)); let a = this.m.get(style); if (!a) this.m.set(style, a = []);
      const n = a.length;
      if (n && a[n - 3] === y && a[n - 1] === h && x <= a[n - 4] + a[n - 2]) { a[n - 2] = Math.max(a[n - 2], x + w - a[n - 4]); return; }
      a.push(x, y, w, h); }
    flush(order) {
      const keys = order ? [...order.filter(s => this.m.has(s)), ...[...this.m.keys()].filter(s => !order.includes(s))] : [...this.m.keys()];
      for (const s of keys) {
        const a = this.m.get(s);
        ctx.fillStyle = s === 'conc' ? PAT.conc : s === 'unk' ? PAT.unk : s;
        ctx.beginPath();
        for (let i = 0; i < a.length; i += 4) ctx.rect(a[i], a[i + 1], a[i + 2], a[i + 3]);
        ctx.fill();
      }
      this.m.clear();
    }
  }
  const batch = new Batch();

  function makePatterns() {
    const mk = (bg, fg, sz = 6) => {
      const c = document.createElement('canvas'); c.width = c.height = Math.round(sz * dpr);
      const g = c.getContext('2d'); g.scale(dpr, dpr);
      g.fillStyle = bg; g.fillRect(0, 0, sz, sz);
      g.strokeStyle = fg; g.lineWidth = 1.6;
      g.beginPath(); g.moveTo(-1, sz + 1); g.lineTo(sz + 1, -1); g.moveTo(-1, 1); g.lineTo(1, -1); g.moveTo(sz - 1, sz + 1); g.lineTo(sz + 1, sz - 1); g.stroke();
      const p = ctx.createPattern(c, 'repeat'); p.setTransform(new DOMMatrix().scale(1 / dpr)); return p;
    };
    PAT.conc = mk(SC[ST.TRAIN], SC[ST.ROLLOUT]);
    PAT.unk = mk(C.unkBg, C.unkFg);
    PAT.dead = mk('rgba(0,0,0,0)', 'rgba(185,28,28,0.35)', 8);
  }

  // one closed polygon per area chart (integer x) - far cheaper to raster than N column rects
  function areaPath(P, bin, origin, cap, y, h, colW, maxT) {
    const bot = y + h, pts = [];
    for (let x = GUT; x < W; x += colW) {
      const ta = xt(x), tb = xt(x + colW);
      if (tb < origin || ta > maxT) { if (pts.length) break; continue; }
      pts.push(x, bot - Math.min(1, meanP(P, bin, ta, tb, origin) / cap) * h);
    }
    if (!pts.length) return null;
    ctx.beginPath(); ctx.moveTo(pts[0], bot);
    for (let i = 0; i < pts.length; i += 2) { ctx.lineTo(pts[i], pts[i + 1]); ctx.lineTo(Math.min(W, pts[i] + colW), pts[i + 1]); }
    ctx.lineTo(Math.min(W, pts[pts.length - 2] + colW), bot); ctx.closePath();
    return pts;
  }
  const level = (v, cap) => Math.max(0, Math.min(LEVELS - 1, Math.ceil(v / cap * (LEVELS - 1))));
  // intensity scale of an engine's in-flight: its peak over the run (the request slots when loaded)
  const capCache = new Map();
  function engineCap(e) {
    const slots = D.rowCache.get(`req:${e}`)?.data?.slots;
    if (slots) return Math.max(1, slots);
    const arr = D.ov.inflight.get(e);
    let c = capCache.get(arr);
    if (c === undefined) { c = 1; if (arr) for (const v of arr) if (v > c) c = v; capCache.set(arr, c); }
    return c;
  }
  function enginePrefix(e) {
    const det = D.rowCache.get(`inf:${e}`);
    if (det && !det.stale && det.t0 <= view.t0 && det.t1 >= view.t1) return det.data;
    const P = D.P().eng.get(e);
    return P ? { P, bin: D.bucket, origin: 0 } : null;
  }

  // state band of one GPU: sub-pixel segments keep 1px so short syncs/errors never vanish
  function drawBand(r, y, h) {
    const s = D.segsFor(r.id, view), t0 = view.t0, t1 = view.t1;
    const src = r.inflightEngine !== null ? enginePrefix(r.inflightEngine) : null, cap = r.inflightEngine !== null ? engineCap(r.inflightEngine) : 1;
    const colW = Math.max(2, tw() / 480);
    for (let i = lbEnd(s, t0); i < s.length && s[i] < t1; i += 3) {
      const st = s[i + 2];
      let x0 = Math.max(GUT, tx(s[i])), x1 = Math.min(W, tx(s[i + 1]));
      if (x1 - x0 < 1) { x0 = Math.floor(x0); x1 = x0 + 1; }
      if (st === ST.ROLLOUT && src) {
        let runX = x0, runL = -1;
        for (let x = x0; x < x1; x += colW) {
          const xb = Math.min(x1, x + colW);
          const lv = level(meanP(src.P, src.bin, xt(x), xt(xb), src.origin), cap);
          if (lv !== runL) { if (runL >= 0) batch.add(ROLL_L[runL], runX, y, x - runX, h); runX = x; runL = lv; }
        }
        if (runL >= 0) batch.add(ROLL_L[runL], runX, y, x1 - runX, h);
      } else {
        batch.add(st === ST.CONC ? 'conc' : st === ST.UNKNOWN ? 'unk' : SC[st], x0, y, x1 - x0, h);
      }
    }
    batch.flush(Z);
  }

  function drawPhases(r, y) {
    const lv = D.phases(r.id, view, tw());
    if (!lv) { drawLoading(y, 4 * L_PH); return; }
    const names = D.manifest.phase_types;
    ctx.font = FONT; ctx.textBaseline = 'middle';
    const labels = [];
    lv.forEach((s, d) => {
      const yy = y + d * L_PH;
      let filled = -1;
      for (let i = lbEnd(s, view.t0); i < s.length; i += 3) {
        if (s[i] >= view.t1) break;
        const x0 = Math.max(GUT, tx(s[i])), x1r = Math.min(W, tx(s[i + 1]));
        if (x1r <= filled) continue;
        filled = Math.floor(x0) + 1;
        const w = Math.max(1, x1r - x0 - (x1r - x0 > 4 ? 1 : 0));
        const name = names[s[i + 2]];
        batch.add(PHC[name] || '#57534e', x0, yy, w, L_PH - 1);
        if (w > 46) labels.push([name, x0 + 3, yy + L_PH / 2, w - 6]);
      }
    });
    batch.flush();
    ctx.fillStyle = C.label;
    for (const [n, x, yy, w] of labels) ctx.fillText(clip(n, w), x, yy + 0.5);
  }

  function drawLoading(y, h) {
    ctx.fillStyle = C.fill; ctx.fillRect(GUT, y, tw(), h);
    ctx.fillStyle = C.dim; ctx.font = FONT; ctx.textBaseline = 'middle'; ctx.fillText('loading…', GUT + 8, y + h / 2);
  }

  function drawTelemetry(r, y, h) {
    const tel = D.telemetry(r.id, view, tw());
    if (!tel) { drawLoading(y, h); return; }
    const colW = Math.max(1, Math.round(tw() / 900)), maxT = tel.origin + (tel.util.length - 1) * tel.bin;
    if (areaPath(tel.util, tel.bin, tel.origin, 100, y + 1, h - 2, colW, maxT)) { ctx.fillStyle = C.util; ctx.fill(); }
    let memMax = 0;
    for (const v of tel.raw.mem || []) if (v > memMax) memMax = v;
    const lane = D.manifest.lanes.find(l => l.id === r.id);
    const cap = Math.max(memMax, ...(lane?.processes || []).map(p => p.mem_mb || 0), 1);
    const pts = [];
    for (let x = GUT; x < W; x += colW * 2) {
      const ta = xt(x), tb = xt(x + colW * 2);
      if (tb < tel.origin || ta > maxT) continue;
      pts.push(x, Math.round(y + h - 1 - meanP(tel.mem, tel.bin, ta, tb, tel.origin) / cap * (h - 2)) + 0.5);
    }
    if (pts.length) {
      ctx.strokeStyle = '#be185d'; ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(pts[0], pts[1]);
      for (let i = 2; i < pts.length; i += 2) ctx.lineTo(pts[i], pts[i + 1]);
      ctx.stroke();
    }
  }

  // in-flight area (coarse) or per-request raster (fine). Lanes are fixed per engine (sticky slots).
  function drawRequests(e, y, h, inflightH, key) {
    const req = D.requests(e, view, tw());
    const src = enginePrefix(e);
    D.inflightDetail(e, view, tw());
    const slots = req ? req.slots : engineCap(e);
    if (src && areaPath(src.P, src.bin, src.origin, slots, y + 1, inflightH - 2, Math.max(1, Math.round(tw() / 900)), DUR())) { ctx.fillStyle = C.inflight; ctx.fill(); }
    ctx.fillStyle = C.line; ctx.fillRect(GUT, y + inflightH, tw(), 1);
    const ry = y + inflightH + 1, rh = h - inflightH - 2;
    if (rh < 8) return;
    if (!req) { drawLoading(ry, rh); return; }
    if (req.truncated) {
      ctx.fillStyle = C.dim; ctx.font = FONT; ctx.textBaseline = 'middle';
      ctx.fillText(`${req.inWindow.toLocaleString()} requests in view · zoom in for per-request lanes`, GUT + 8, ry + 10);
      return;
    }
    const R = req.R, n = req.n, L = slots;
    const lo = lbStart(R, REQ_STRIDE, n, view.t0 - req.maxDur), hi = lbStart(R, REQ_STRIDE, n, view.t1);
    const lh = rh / L;
    if (hi - lo > 6000 || lh < 1.5) { drawReqDensity(key, R, lo, hi, L, ry, rh); return; }
    const hh = Math.max(1, lh - (lh >= 4 ? 1 : 0));
    const ticks = [], col = REQC[THEME], reward = REWARD_ENGINES.has(e);
    for (let i = lo; i < hi; i++) {
      const o = i * REQ_STRIDE, s = R[o], en = R[o + 1];
      if (en < view.t0) continue;
      const [pc, dc] = reward ? REWC[THEME] : col[R[o + 8]] || col[REQ.KEPT];
      const ttft = R[o + 2] >= 0 ? R[o + 2] : 0;
      const x0 = Math.max(GUT, tx(s)), x1 = Math.min(W, tx(en)), xt1 = Math.min(x1, Math.max(x0, tx(s + ttft)));
      const yy = ry + R[o + 3] * lh;
      if (xt1 > x0) batch.add(pc, x0, yy, Math.max(1, xt1 - x0), hh);
      batch.add(dc, xt1, yy, Math.max(1, x1 - xt1), hh);
      if (lh >= 3 && x1 - x0 > 6) ticks.push(x0, x1 - 1, yy);
    }
    batch.flush();
    if (ticks.length) {
      ctx.beginPath();
      for (let i = 0; i < ticks.length; i += 3) { ctx.rect(ticks[i], ticks[i + 2], 1, hh); ctx.rect(ticks[i + 1], ticks[i + 2], 1, hh); }
      ctx.fillStyle = C.hi; ctx.fill();
    }
  }

  // dense LOD: requests -> per-pixel slot occupancy image (O(requests + pixels)), prefill dark / decode bright
  const dens = new Map();
  function drawReqDensity(key, R, lo, hi, L, ry, rh) {
    const cols = Math.max(1, Math.ceil(tw())), prow = Math.max(1, Math.floor(rh)), stride = cols + 1;
    let d = dens.get(key);
    if (!d || d.cols !== cols || d.prow !== prow) {
      const c = document.createElement('canvas'); c.width = cols; c.height = prow;
      d = { cols, prow, c, g: c.getContext('2d'), img: new ImageData(cols, prow), A: new Float32Array(stride * prow), Bq: new Float32Array(stride * prow) };
      dens.set(key, d);
    }
    const A = d.A, Bq = d.Bq; A.fill(0); Bq.fill(0);
    const kk = k(), t0 = view.t0;
    const cx = t => Math.max(0, Math.min(cols, (t - t0) * kk));
    for (let i = lo; i < hi; i++) {
      const o = i * REQ_STRIDE, s = R[o], e = R[o + 1];
      if (e < t0) continue;
      const row = Math.min(prow - 1, Math.floor(R[o + 3] * prow / L)) * stride;
      const ttft = R[o + 2] >= 0 ? R[o + 2] : 0;
      const x0 = cx(s), xm = Math.max(x0, cx(s + ttft)), x1 = Math.max(xm, cx(e));
      // fractional coverage at both ends keeps sub-pixel requests visible
      const add = (arr, a, b) => {
        if (b <= a) return;
        const ia = Math.floor(a), ib = Math.floor(b);
        if (ia === ib) { arr[row + ia] += b - a; arr[row + ia + 1] -= b - a; return; }
        arr[row + ia] += 1 - (a - ia); arr[row + ia + 1] -= 1 - (a - ia);
        arr[row + ia + 1] += 1; arr[row + ib] -= 1;
        if (b > ib) { arr[row + ib] += b - ib; arr[row + ib + 1] -= b - ib; }
      };
      add(Bq, x0, xm); add(A, xm, x1);
    }
    const px = d.img.data, per = L / prow, bg = C.expRGB, dc = C.decRGB, pc = C.preRGB;
    for (let r = 0; r < prow; r++) {
      let a = 0, b = 0;
      for (let x = 0; x < cols; x++) {
        a += A[r * stride + x]; b += Bq[r * stride + x];
        const dv = Math.min(1, a / per), pv = Math.min(1, b / per), q = (r * cols + x) * 4;
        for (let c = 0; c < 3; c++) px[q + c] = bg[c] + dv * (dc[c] - bg[c]) + pv * (pc[c] - bg[c]);
        px[q + 3] = 255;
      }
    }
    d.g.putImageData(d.img, 0, 0);
    ctx.imageSmoothingEnabled = false;
    ctx.drawImage(d.c, GUT, ry, cols, prow);
  }

  function clip(s, w) {
    const cw = 6.3;
    if (s.length * cw <= w) return s;
    const n = Math.floor(w / cw) - 1;
    return n > 0 ? s.slice(0, n) + '…' : '';
  }

  // ---------- rows ----------
  function subLayout(r, h) {
    // returns list of [name, y-offset, height] for expanded rows
    const band = RH(), out = [];
    let y = band;
    const trainer = r.kind === 'gpu' && (r.tenant.kind === 'trainer' || r.tenant.kind === 'colocated');
    if (r.kind === 'gpu' && trainer) {
      out.push(['phase', y + 3, 4 * L_PH]); y += 3 + 4 * L_PH + 4;
      out.push(['util', y, L_UT]); y += L_UT + 4;
      if (r.engine !== null) out.push(['req', y, h - y - 6]);
    } else if (r.kind === 'gpu' && r.engine !== null) {
      out.push(['util', y + 3, L_UT]); y += 3 + L_UT + 4;
      out.push(['req', y, h - y - 6]);
    } else if (r.kind === 'gpu') {
      out.push(['util', y + 3, Math.max(20, h - band - 10)]);
    } else {
      out.push(['req', y + 3, h - y - 9]);
    }
    return out;
  }

  function tenantTag(r) {
    const t = r.tenant;
    if (t.kind === 'trainer') return [`R${pad(t.ranks[0] ?? 0, 4)}`, SC[ST.TRAIN]];
    if (t.kind === 'colocated') return [`R${pad(t.ranks[0] ?? 0, 4)}·E`, SC[ST.TRAIN]];
    if (t.kind === 'engine') return ['ENG', SC[ST.ROLLOUT]];
    if (t.kind === 'aux_inference') return ['AUX', SC[ST.AUX]];
    if (t.kind === 'unknown') return ['??', C.dim];
    return ['—', C.dim];
  }

  function drawRow(r, y, h) {
    const exp = S.expanded.has(r.key);
    if (r.kind === 'sec') {
      ctx.fillStyle = C.panel; ctx.fillRect(0, y, W, h);
      ctx.fillStyle = C.line2; ctx.fillRect(0, y, W, 1); ctx.fillRect(0, y + h - 1, W, 1);
      ctx.font = FONT; ctx.textBaseline = 'middle'; ctx.fillStyle = C.text2;
      ctx.fillText(`${S.collapsedSec.has(r.key) ? '▸' : '▾'} ${r.title}`, 10, y + h / 2 + 0.5);
      ctx.fillStyle = C.dim; ctx.fillText(r.sub, GUT + 8, y + h / 2 + 0.5);
      return;
    }
    const band = RH();
    if (exp) { ctx.fillStyle = C.expand; ctx.fillRect(GUT, y, tw(), h); }
    ctx.save(); ctx.beginPath(); ctx.rect(GUT, y, tw(), h); ctx.clip();
    if (r.kind === 'gpu') drawBand(r, y + 1, band - 2);
    else drawEngineBand(r, y + 1, band - 2);
    if (exp) {
      for (const [name, oy, lh] of subLayout(r, h)) {
        if (name === 'phase') drawPhases(r, y + oy);
        else if (name === 'util') drawTelemetry(r, y + oy, lh);
        else if (name === 'req') drawRequests(r.engine, y + oy, lh, L_INF, r.key);
      }
      for (const [a, b] of r.dead || []) { // fault window covers everything the GPU hosts
        const x0 = Math.max(GUT, tx(a)), x1 = Math.min(W, tx(b));
        if (x1 > x0) { ctx.fillStyle = PAT.dead; ctx.fillRect(x0, y + band, x1 - x0, h - band); }
      }
    }
    ctx.restore();
    // gutter
    ctx.fillStyle = C.panel; ctx.fillRect(0, y, GUT, h);
    ctx.font = FONT; ctx.textBaseline = 'middle';
    const cy = y + band / 2 + 0.5;
    ctx.fillStyle = exp ? C.hi : C.text2;
    ctx.fillText((exp ? '▾ ' : '▸ ') + r.label, 6, cy);
    ctx.fillStyle = C.dim;
    if (r.kind === 'gpu') {
      ctx.fillText(`${pad(r.node, 3)}:${r.local}`, 76, cy);
      const [tag, color] = tenantTag(r);
      ctx.fillStyle = color; ctx.fillText(tag, 124, cy);
      if (r.flags.length) {
        const f = r.flags.includes('failure') ? SC[ST.ERROR] : r.flags.includes('restart') ? C.restartOv
          : r.flags.includes('straggler') ? SC[ST.SYNC] : r.flags.includes('concurrent') ? SC[ST.ROLLOUT] : C.dim;
        ctx.fillStyle = f; ctx.fillRect(GUT - 8, y + band / 2 - 2, 4, 4);
      }
    } else {
      ctx.fillText(r.worker === 'unattributed' || r.worker === 'reward' ? `${r.n.toLocaleString()} ${r.worker === 'reward' ? 'calls' : 'req'}` : `:${r.port} → ${r.gpuLabel}`, 76, cy);
      if (r.dead.length) { ctx.fillStyle = SC[ST.ERROR]; ctx.fillRect(GUT - 8, y + band / 2 - 2, 4, 4); }
    }
    if (exp) {
      ctx.fillStyle = C.dim;
      for (const [name, oy] of subLayout(r, h)) {
        const quiet = r.kind === 'gpu' && (r.tenant.kind === 'aux_inference' || r.tenant.kind === 'unknown' || r.tenant.kind === 'idle');
        const lab = name === 'phase' ? 'PHASE' : name === 'util' ? (quiet ? `UTIL · ${r.tenant.kind.replace('_', ' ')}` : 'UTIL ▮ MEM ─')
          : `REQ  ${D.rowCache.get(`req:${r.engine}`)?.data?.slots ?? '…'} slots`;
        ctx.fillText(lab, 18, y + oy + 7);
        if (name === 'req') { ctx.fillText('in-flight', 18, y + oy + 19); }
        ctx.fillStyle = C.line; ctx.fillRect(18, y + oy - 2, GUT - 30, 1); ctx.fillStyle = C.dim;
      }
      // resize grip
      ctx.fillStyle = C.line2; ctx.fillRect(GUT, y + h - 3, tw(), 1);
    }
    ctx.fillStyle = C.line; ctx.fillRect(0, y + h - 1, W, 1);
    ctx.fillRect(GUT - 1, y, 1, h);
  }

  const RM_L = [...Array(LEVELS)].map((_, i) => rgba('101,163,13', 0.18 + 0.82 * i / (LEVELS - 1)));
  function drawEngineBand(r, y, h) {
    const src = enginePrefix(r.engine), cap = engineCap(r.engine), colW = Math.max(2, tw() / 480);
    const L = r.worker === 'reward' ? RM_L : ROLL_L;
    if (!src) return;
    let runX = GUT, runL = -1;
    for (let x = GUT; x < W; x += colW) {
      const ta = xt(x), tb = xt(x + colW);
      let lv = -1;
      if (tb > 0 && ta < DUR()) { const v = meanP(src.P, src.bin, ta, tb, src.origin); lv = v < 0.5 ? -1 : level(v, cap); }
      if (r.dead.some(([a, b]) => tb > a && ta < b)) lv = -2;
      if (lv !== runL) { if (runL !== -1) batch.add(runL === -2 ? SC[ST.ERROR] : L[runL], runX, y, x - runX, h); runX = x; runL = lv; }
    }
    if (runL !== -1) batch.add(runL === -2 ? SC[ST.ERROR] : L[runL], runX, y, W - runX, h);
    batch.flush();
  }

  // ---------- top: overview, axis, metric tracks ----------
  function drawOverview() {
    const y = 0, h = H_OV - 1;
    const hist = D.ov.fleet;
    if (!ovCache || ovCache.w !== W || ovCache.dpr !== dpr || ovCache.hist !== hist || ovCache.theme !== THEME || ovCache.dur !== DUR()) {
      const oc = document.createElement('canvas'); oc.width = Math.round(W * dpr); oc.height = Math.round(H_OV * dpr);
      const g = oc.getContext('2d'); g.scale(dpr, dpr);
      g.fillStyle = C.panel; g.fillRect(0, 0, W, H_OV);
      const Bn = hist ? hist.length / NS : 0, cw = D.bucket / DUR() * (W - GUT);
      const order = [ST.TRAIN, ST.CONC, ST.SYNC, ST.OFFLOAD, ST.PREP, ST.CKPT, ST.ROLLOUT, ST.AUX, ST.UNKNOWN, ST.ERROR, ST.RESTART];
      for (let b = 0; b < Bn; b++) {
        let yy = h - 3;
        for (const st of order) {
          const f = hist[b * NS + st]; if (f <= 0) continue;
          const hh = f * (h - 6);
          g.fillStyle = st === ST.CONC ? '#0e7490' : st === ST.UNKNOWN ? C.unkFg : st === ST.RESTART ? C.restartOv : SC[st];
          g.globalAlpha = st === ST.ROLLOUT || st === ST.AUX ? 0.55 : 0.9;
          g.fillRect(GUT + b * cw, yy - hh, cw + 0.5, hh); yy -= hh;
        }
      }
      g.globalAlpha = 1;
      ovCache = { c: oc, w: W, dpr, hist, theme: THEME, dur: DUR() };
    }
    ctx.drawImage(ovCache.c, 0, 0, W, H_OV);
    // brush
    const ox = t => GUT + t / DUR() * tw();
    const a = Math.max(GUT, ox(view.t0)), b = Math.min(W, ox(view.t1));
    ctx.fillStyle = C.mask;
    ctx.fillRect(GUT, y, a - GUT, h); ctx.fillRect(b, y, W - b, h);
    ctx.strokeStyle = C.hi; ctx.lineWidth = 1;
    ctx.strokeRect(Math.round(a) + 0.5, y + 0.5, Math.max(1, Math.round(b - a) - 1), h - 1);
    ctx.fillStyle = C.hi; ctx.fillRect(Math.round(a), y + h / 2 - 5, 2, 10); ctx.fillRect(Math.round(b) - 2, y + h / 2 - 5, 2, 10);
    ctx.font = FONT; ctx.textBaseline = 'middle'; ctx.fillStyle = C.text2;
    ctx.fillText('FLEET STATE', 10, 12);
    ctx.fillStyle = C.dim; ctx.fillText(`whole run · ${fmtDur(DUR())}`, 10, 26);
    ctx.fillStyle = C.line2; ctx.fillRect(0, H_OV - 1, W, 1);
  }

  function niceStep(ms) {
    const c = [1, 2, 5, 10, 20, 50, 100, 200, 500, 1e3, 2e3, 5e3, 1e4, 15e3, 3e4, 6e4, 12e4, 3e5, 6e5, 9e5, 18e5, 36e5, 72e5, 144e5];
    return c.find(x => x >= ms) || 288e5;
  }

  function drawAxis() {
    const y = H_OV, h = H_AX;
    ctx.fillStyle = C.panel; ctx.fillRect(0, y, W, h);
    const step = niceStep(110 / k()), minor = step / 5;
    ctx.font = FONT; ctx.textBaseline = 'middle';
    ctx.fillStyle = C.line2;
    const tLo = Math.max(0, view.t0), tHi = Math.min(DUR(), view.t1);
    for (let t = Math.ceil(tLo / minor) * minor; t <= tHi + 1e-6; t += minor) ctx.fillRect(Math.round(tx(t)), y + h - 4, 1, 4);
    for (let t = Math.ceil(tLo / step) * step; t <= tHi + 1e-6; t += step) {
      const x = Math.round(tx(t));
      ctx.fillStyle = C.dim; ctx.fillRect(x, y + h - 9, 1, 9);
      ctx.fillStyle = C.text; ctx.fillText(fmtT(t, step < 1000), x + 4, y + h - 8);
    }
    // steps
    const st = M.steps, px = (st.length > 1 ? (st[st.length - 1].anchor - st[0].anchor) / (st.length - 1) : 1) * k();
    const every = Math.max(1, Math.ceil(30 / Math.max(px, 1e-6)));
    for (const s of st) {
      if (s.anchor < view.t0 || s.anchor > view.t1) continue;
      const x = Math.round(tx(s.anchor));
      ctx.fillStyle = C.dim; ctx.fillRect(x, y, 1, 10);
      if (s.step % every === 0) { ctx.fillStyle = C.text2; ctx.fillText('S' + s.step, x + 3, y + 6); }
    }
    // lifecycle marks
    for (const m of M.marks) {
      if (!m.type.startsWith('fault') && !m.type.startsWith('restart')) continue;
      if (m.t < view.t0 || m.t > view.t1) continue;
      ctx.fillStyle = m.type.startsWith('fault') ? SC[ST.ERROR] : C.restartOv;
      ctx.fillRect(Math.round(tx(m.t)) - 1, y, 3, 6);
    }
    ctx.fillStyle = C.text2; ctx.fillText('TIME', 10, y + 8);
    ctx.fillStyle = C.dim; ctx.fillText(`${fmtDur(view.t1 - view.t0)} · ${fmtDur(1 / k())}/px`, 10, y + 20);
    ctx.fillStyle = C.line2; ctx.fillRect(0, y + h - 1, W, 1);
  }

  function metricInfo(name) {
    if (name.startsWith('fleet/')) {
      const unit = name === 'fleet/gpu_util' ? '%' : '';
      const det = D.fleetSeries(view, tw());
      if (det && det[name]) return { kind: 'series', ...det[name], unit, detail: true };
      const s = D.P().ser[name];
      return s ? { kind: 'series', P: s.P, data: s.data, bin: D.bucket, origin: 0, unit } : null;
    }
    const map = D.stepMetrics.get(name);
    if (!map || !map.size) return null;
    let lo = Infinity, hi = -Infinity;
    for (const x of map.values()) { if (x < lo) lo = x; if (x > hi) hi = x; }
    return { kind: 'step', map, lo, hi };
  }
  let mcache = new Map();
  function minfo(name) {
    if (name.startsWith('fleet/')) return metricInfo(name);
    if (!mcache.has(name)) mcache.set(name, metricInfo(name));
    return mcache.get(name);
  }

  function stepSpan(i) {
    const s = M.steps[i], nx = M.steps[i + 1];
    return [s.anchor, nx ? nx.anchor : (s.t1 ?? s.w1 ?? DUR())];
  }

  function drawMetric(name, y, h) {
    ctx.fillStyle = C.bg; ctx.fillRect(0, y, W, h);
    const m = minfo(name);
    const top = y + 5, bot = y + h - 4, ph = bot - top;
    ctx.save(); ctx.beginPath(); ctx.rect(GUT, y, tw(), h); ctx.clip();
    if (m && m.kind === 'step') {
      const sc = v => bot - (m.hi > m.lo ? (v - m.lo) / (m.hi - m.lo) : 0.5) * ph;
      ctx.fillStyle = C.fill; ctx.beginPath();
      const line = [];
      for (let i = 0; i < M.steps.length; i++) {
        const v = m.map.get(M.steps[i].step); if (v === undefined) continue;
        const [a, b] = stepSpan(i);
        if (b < view.t0 || a > view.t1) continue;
        const x0 = tx(a), x1 = tx(b), yy = Math.round(sc(v)) + 0.5;
        ctx.rect(x0, yy, x1 - x0, bot - yy);
        line.push(x0, x1, yy);
      }
      ctx.fill();
      ctx.strokeStyle = C.text2; ctx.lineWidth = 1; ctx.beginPath();
      for (let i = 0; i < line.length; i += 3) {
        if (i === 0) ctx.moveTo(line[0], line[2]); else ctx.lineTo(line[i], line[i + 2]);
        ctx.lineTo(line[i + 1], line[i + 2]);
      }
      ctx.stroke();
    } else if (m) {
      const colW = Math.max(1, tw() / 700);
      let hiV = 0; for (let i = 0; i < m.data.length; i++) if (m.data[i] > hiV) hiV = m.data[i];
      if (m.unit === '%') hiV = 100;
      const maxT = m.origin + m.data.length * m.bin;
      ctx.strokeStyle = C.text2; ctx.fillStyle = C.fill; ctx.lineWidth = 1;
      ctx.beginPath(); let first = true, lastX = 0;
      for (let x = GUT; x < W; x += colW) {
        const ta = xt(x), tb = xt(x + colW);
        if (tb < m.origin || ta > maxT) continue;
        const v = meanP(m.P, m.bin, ta, tb, m.origin), yy = bot - v / (hiV || 1) * ph;
        if (first) { ctx.moveTo(x, bot); ctx.lineTo(x, yy); first = false; } else ctx.lineTo(x, yy);
        lastX = x;
      }
      if (!first) { ctx.lineTo(lastX, bot); ctx.fill(); }
      ctx.beginPath(); first = true;
      for (let x = GUT; x < W; x += colW) {
        const ta = xt(x), tb = xt(x + colW);
        if (tb < m.origin || ta > maxT) continue;
        const yy = Math.round(bot - meanP(m.P, m.bin, ta, tb, m.origin) / (hiV || 1) * ph) + 0.5;
        if (first) { ctx.moveTo(x, yy); first = false; } else ctx.lineTo(x, yy);
      }
      ctx.stroke();
    }
    ctx.restore();
    ctx.fillStyle = C.panel; ctx.fillRect(0, y, GUT, h);
    ctx.font = FONT; ctx.textBaseline = 'middle';
    ctx.fillStyle = C.text2; ctx.fillText(clip(name, GUT - 22), 10, y + 12);
    ctx.fillStyle = C.dim;
    const fv = v => Math.abs(v) >= 1000 ? v.toFixed(0) : Math.abs(v) >= 10 ? v.toFixed(1) : v.toFixed(3);
    const sub = !m ? 'no data' : m.kind === 'step' ? `${fv(m.lo)} … ${fv(m.hi)}` : 'continuous';
    ctx.fillText(sub, 10, y + 27);
    ctx.fillText('×', GUT - 14, y + 12);
    ctx.fillStyle = C.line; ctx.fillRect(0, y + h - 1, W, 1); ctx.fillRect(GUT - 1, y, 1, h);
  }

  // ---------- frame ----------
  function draw() {
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.fillStyle = C.bg; ctx.fillRect(0, 0, W, H);
    const T = topH();
    // rows (virtualized)
    ctx.save(); ctx.beginPath(); ctx.rect(0, T, W, H - T); ctx.clip();
    const y0 = S.scrollY, y1 = S.scrollY + H - T;
    for (let i = rowAtY(y0); i < rows.length && ys[i] < y1; i++) drawRow(rows[i], T + ys[i] - S.scrollY, rowH(rows[i]));
    // step grid
    const sp = M.steps.length > 1 ? (M.steps[1].anchor - M.steps[0].anchor) * k() : 0;
    if (sp > 8) {
      ctx.fillStyle = C.grid;
      for (const s of M.steps) if (s.anchor > view.t0 && s.anchor < view.t1) ctx.fillRect(Math.round(tx(s.anchor)), T, 1, H - T);
    }
    // the live edge: data beyond it does not exist yet
    const edge = D.manifest.data_end_ms;
    if (edge < view.t1) { const x = Math.max(GUT, tx(edge)); ctx.fillStyle = C.future; ctx.fillRect(x, T, W - x, H - T); }
    drawSelection(T, H);
    ctx.restore();
    // top region
    drawOverview();
    drawAxis();
    S.metrics.forEach((m, i) => drawMetric(m, H_OV + H_AX + i * H_MT, H_MT));
    ctx.save(); ctx.beginPath(); ctx.rect(GUT, H_OV, tw(), T - H_OV); ctx.clip(); drawSelection(H_OV, T); ctx.restore();
    ctx.fillStyle = C.line2; ctx.fillRect(0, T - 1, W, 1);
    // scrollbar
    const vis = H - T;
    if (totalH > vis) {
      const th = Math.max(24, vis * vis / totalH), ty = T + (S.scrollY / (totalH - vis + 40)) * (vis - th);
      ctx.fillStyle = C.line2; ctx.fillRect(W - 4, ty, 3, th);
    }
    requestDetail();
  }

  // ask the data layer for what the current view needs (deduplicated, debounced by the layer)
  function requestDetail() {
    const vis = visibleRows();
    D.wantDetail(view, tw(), vis.filter(r => r.kind === 'gpu').map(r => r.id));
  }

  // overlay: everything that follows the pointer, so hovering never repaints content
  function drawOverlay() {
    const g = octx;
    g.setTransform(dpr, 0, 0, dpr, 0, 0); g.clearRect(0, 0, W, H);
    const hv = S.hover, T = topH();
    if (!hv || S.drag) return;
    if (hv.zone === 'row' && hv.row.kind !== 'sec' && hv.ry + hv.h > T) {
      g.save(); g.beginPath(); g.rect(0, T, W, H - T); g.clip();
      g.fillStyle = C.hover; g.fillRect(0, hv.ry, GUT - 1, hv.h);
      g.fillStyle = C.hoverBar; g.fillRect(0, hv.ry, 2, hv.h);
      g.restore();
    }
    if (hv.x <= GUT) return;
    const t = xt(hv.x);
    // metric values under the cursor
    g.font = FONT; g.textBaseline = 'middle';
    S.metrics.forEach((name, i) => {
      const m = minfo(name), y = H_OV + H_AX + i * H_MT;
      if (!m) return;
      let txt = '';
      if (m.kind === 'step') {
        const si = M.steps.findIndex((s, j) => { const [a, b] = stepSpan(j); return t >= a && t < b; });
        if (si >= 0) {
          const st = M.steps[si], v = m.map.get(st.step);
          if (v !== undefined) {
            const [a, b] = stepSpan(si), x0 = Math.max(GUT, tx(a)), x1 = Math.min(W, tx(b));
            const top = y + 5, bot = y + H_MT - 4, yy = Math.round(bot - (m.hi > m.lo ? (v - m.lo) / (m.hi - m.lo) : 0.5) * (bot - top));
            g.fillStyle = C.sel2; g.fillRect(x0, top, x1 - x0, bot - top);
            g.fillStyle = C.hi; g.fillRect(x0, yy - 1, x1 - x0, 2);
            txt = `S${st.step}  ${fmtV(v)}`;
          }
        }
      } else txt = fmtV(meanP(m.P, m.bin, t - D.bucket / 2, t + D.bucket / 2, m.origin)) + (m.unit || '');
      if (txt) { g.fillStyle = C.panel; g.fillRect(4, y + 20, GUT - 10, 14); g.fillStyle = C.hi; g.fillText(txt, 10, y + 27); }
    });
    const x = Math.round(hv.x) + 0.5;
    g.strokeStyle = C.cross; g.lineWidth = 1;
    g.beginPath(); g.moveTo(x, H_OV); g.lineTo(x, H); g.stroke();
    const lab = fmtT(t, 1 / k() < 50);
    const w = g.measureText(lab).width + 8, lx = Math.min(W - w, x + 1);
    g.fillStyle = C.hi; g.fillRect(lx, H_OV + H_AX - 15, w, 14);
    g.fillStyle = C.bg; g.fillText(lab, lx + 4, H_OV + H_AX - 7.5);
  }
  const fmtV = v => Math.abs(v) >= 1000 ? v.toFixed(0) : Math.abs(v) >= 10 ? v.toFixed(1) : v.toFixed(3);

  function drawSelection(y0, y1) {
    if (!S.sel) return;
    const a = tx(Math.min(S.sel[0], S.sel[1])), b = tx(Math.max(S.sel[0], S.sel[1]));
    ctx.fillStyle = C.sel; ctx.fillRect(a, y0, b - a, y1 - y0);
    ctx.fillStyle = C.selEdge; ctx.fillRect(Math.round(a), y0, 1, y1 - y0); ctx.fillRect(Math.round(b), y0, 1, y1 - y0);
  }

  // ---------- loop ----------
  let last = performance.now();
  function frame(now) {
    if (!alive) return;
    const dt = Math.min(0.05, (now - last) / 1000); last = now;
    let moving = false;
    if (S.keys.size) {
      const span = target.t1 - target.t0;
      const c = S.hover && S.hover.x > GUT ? xt(S.hover.x) : (target.t0 + target.t1) / 2;
      if (S.keys.has('w')) zoomAt(c, Math.exp(-3.2 * dt));
      if (S.keys.has('s')) zoomAt(c, Math.exp(3.2 * dt));
      if (S.keys.has('a')) setTarget(target.t0 - span * 1.1 * dt, target.t1 - span * 1.1 * dt);
      if (S.keys.has('d')) setTarget(target.t0 + span * 1.1 * dt, target.t1 + span * 1.1 * dt);
      moving = true;
    }
    const a = 1 - Math.exp(-dt * 20);
    const ppx = (target.t1 - target.t0) / tw();
    if (Math.abs(target.t0 - view.t0) > ppx * 0.25 || Math.abs(target.t1 - view.t1) > ppx * 0.25) {
      view.t0 += (target.t0 - view.t0) * a; view.t1 += (target.t1 - view.t1) * a; moving = true;
    } else if (view.t0 !== target.t0 || view.t1 !== target.t1) { view.t0 = target.t0; view.t1 = target.t1; moving = true; }
    if (dirty || moving) { draw(); dirty = false; dirtyOv = true; updateReadout(); }
    if (dirtyOv) { drawOverlay(); dirtyOv = false; }
    requestAnimationFrame(frame);
  }

  // ---------- hit testing & tooltip ----------
  function hit(x, y) {
    const T = topH();
    if (y < H_OV) return { zone: 'ov' };
    if (y < H_OV + H_AX) return { zone: 'ax' };
    if (y < T) { const i = Math.floor((y - H_OV - H_AX) / H_MT); return { zone: 'mt', i, name: S.metrics[i], close: x > GUT - 20 && x < GUT && (y - H_OV - H_AX - i * H_MT) < 22 }; }
    const cy = y - T + S.scrollY;
    if (cy >= totalH) return { zone: 'none' };
    const i = rowAtY(cy), r = rows[i], oy = cy - ys[i], h = rowH(r);
    let sub = 'band';
    if (S.expanded.has(r.key)) {
      for (const [name, sy, sh] of subLayout(r, h)) if (oy >= sy - 2 && oy < sy + sh + 2) sub = name;
      if (oy > h - 6) sub = 'resize';
    }
    return { zone: 'row', row: r, oy, sub, ry: T + ys[i] - S.scrollY, h };
  }

  function inflightAt(e, t) {
    const src = enginePrefix(e);
    return src ? meanP(src.P, src.bin, t - 500, t + 500, src.origin) : 0;
  }

  function requestAt(r, h, t) {
    const sl = subLayout(r, h.h).find(s => s[0] === 'req');
    const req = D.rowCache.get(`req:${r.engine}`)?.data;
    if (!sl || !req || req.truncated) return -1;
    const ry = sl[1] + L_INF + 1, rh = sl[2] - L_INF - 2;
    const R = req.R, lane = Math.floor((h.oy - ry) / rh * req.slots), tol = 2 / k();
    const lo = lbStart(R, REQ_STRIDE, req.n, t - req.maxDur), hi = lbStart(R, REQ_STRIDE, req.n, t + tol);
    let best = -1;
    for (let i = lo; i < hi; i++) {
      const o = i * REQ_STRIDE;
      if (R[o + 1] >= t - tol && Math.abs(R[o + 3] - lane) <= Math.max(1, req.slots / rh)) { best = i; if (R[o + 3] === lane) break; }
    }
    return best;
  }

  function tipFor(x, y, h) {
    if (h.zone !== 'row' || x < GUT) return null;
    const r = h.row, t = xt(x);
    if (r.kind === 'sec') return null;
    const lines = [];
    const head = r.kind === 'gpu' ? `${r.label} · ${r.host}:${r.local}` : `${r.label} · ${r.addr || 'unattributed requests'}`;
    if (h.sub === 'band' || h.sub === 'resize') {
      if (r.kind === 'gpu') {
        const s = D.segsFor(r.id, view), i = lbEnd(s, t);
        if (i < s.length && s[i] <= t) {
          const st = s[i + 2];
          lines.push([STATE_NAME[st], `${fmtDur(s[i + 1] - s[i])}`], ['span', `${fmtT(s[i])} → ${fmtT(s[i + 1])}`]);
          if (st === ST.ROLLOUT && r.inflightEngine !== null) lines.push([r.engine !== null ? 'in-flight' : 'in-flight (all engines)', inflightAt(r.inflightEngine, t).toFixed(0) + ' req']);
          if (st === ST.UNKNOWN) lines.push(['note', 'GPU busy, no registered tenant']);
          if (st === ST.CONC) lines.push(['note', 'trainer + engine active together']);
          if (st === ST.AUX || st === ST.UNKNOWN) for (const p of r.processes.slice(0, 3)) lines.push(['process', `${p.name} · ${(p.mem_mb / 1024).toFixed(1)} GiB`]);
          lines.zoom = [s[i], s[i + 1]];
        } else lines.push(['state', 'no telemetry']);
        lines.push(['tenant', r.tenant.kind.replace('_', ' ') + (r.tenant.ranks.length ? ` · rank ${r.tenant.ranks.join(',')}` : '')]);
        for (const f of r.flags) lines.push(['anomaly', f]);
      } else {
        lines.push(['in-flight', inflightAt(r.engine, t).toFixed(0) + ' req'], ['requests', r.n.toLocaleString()]);
      }
    } else if (h.sub === 'phase') {
      const sl = subLayout(r, h.h).find(s => s[0] === 'phase');
      const lv = D.rowCache.get(`ph:${r.id}`)?.data;
      const d = Math.floor((h.oy - sl[1]) / L_PH), s = lv && lv[d];
      if (s) {
        const i = lbEnd(s, t);
        if (i < s.length && s[i] <= t) {
          lines.push([D.manifest.phase_types[s[i + 2]], fmtDur(s[i + 1] - s[i])], ['span', `${fmtT(s[i], true)} → ${fmtT(s[i + 1], true)}`], ['depth', String(d)]);
          lines.zoom = [s[i], s[i + 1]];
        }
      }
    } else if (h.sub === 'util') {
      const tel = D.rowCache.get(`tel:${r.id}`)?.data;
      if (tel) {
        const w = Math.max(tel.bin, 1000);
        lines.push(['util', meanP(tel.util, tel.bin, t - w, t + w, tel.origin).toFixed(0) + ' %'],
          ['mem', (meanP(tel.mem, tel.bin, t - w, t + w, tel.origin) / 1024).toFixed(1) + ' GiB'],
          ['power', meanP(tel.power, tel.bin, t - w, t + w, tel.origin).toFixed(0) + ' W']);
      }
    } else if (h.sub === 'req') {
      const sl = subLayout(r, h.h).find(s => s[0] === 'req');
      if (h.oy < sl[1] + L_INF) {
        lines.push(['in-flight', inflightAt(r.engine, t).toFixed(0) + ' req']);
      } else {
        const best = requestAt(r, h, t);
        const R = D.rowCache.get(`req:${r.engine}`)?.data?.R;
        if (best >= 0 && R) {
          const o = best * REQ_STRIDE;
          lines.push([`${REWARD_ENGINES.has(r.engine) ? 'reward call' : 'request'} · ${REQ_STATUS[R[o + 8]]}`, fmtDur(R[o + 1] - R[o])], ['sent', fmtT(R[o], true)],
            ['first token', R[o + 2] >= 0 ? `+${fmtDur(R[o + 2])}` : '—'], ['received', R[o + 8] === REQ.OPEN ? 'in flight' : fmtT(R[o + 1], true)],
            ['tokens', `${R[o + 4]} → ${R[o + 5] >= 0 ? R[o + 5] : '…'}`], ['sample · group', `${R[o + 6]} · ${R[o + 7]}`], ['slot', String(R[o + 3])],
            ['', 'click for details']);
          lines.zoom = [R[o], R[o + 1]];
          lines.request = R[o + 9];
        }
      }
    }
    if (!lines.length) return null;
    return { head, lines, t };
  }

  function showTip(x, y, info) {
    if (!info) { tip.style.display = 'none'; return; }
    tip.innerHTML = `<div class="h">${esc(info.head)}<span>${fmtT(info.t, 1 / k() < 50)}</span></div>` +
      info.lines.map(([a, b]) => `<div><b>${esc(a)}</b><i>${esc(b)}</i></div>`).join('');
    tip.style.display = 'block';
    const r = tip.getBoundingClientRect(), cr = cv.getBoundingClientRect();
    let lx = x + 14, ly = y + 14;
    if (lx + r.width > cr.width) lx = x - r.width - 10;
    if (ly + r.height > cr.height) ly = y - r.height - 10;
    tip.style.transform = `translate(${lx + cr.left}px, ${ly + cr.top}px)`;
  }
  const esc = s => String(s).replace(/[&<>"]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));

  // ---------- request detail panel ----------
  const panel = $('panel');
  async function openRequest(id) {
    panel.classList.add('open');
    panel.innerHTML = '<div class="ph"><b>Request</b><button class="x">×</button></div><div class="pb muted">loading…</div>';
    panel.querySelector('.x').onclick = () => panel.classList.remove('open');
    let d;
    try { d = await D.requestDetail(id); } catch (e) { panel.querySelector('.pb').textContent = String(e); return; }
    const term = d.terminal || {};
    const rowsHtml = [
      ['status', d.status], ['engine', d.engine_addr || 'unattributed'], ['sent', fmtT(d.start_ms, true)],
      ['received', d.open ? 'in flight' : fmtT(d.end_ms, true)], ['latency', fmtDur(d.end_ms - d.start_ms)],
      ['first token', d.ttft_ms != null ? fmtDur(d.ttft_ms) : '—'], ['tokens', `${d.prompt_tokens} → ${d.completion_tokens >= 0 ? d.completion_tokens : '…'}`],
      ['weight version', d.weight_version ?? '—'], ['sample', d.sample_id ?? '—'], ['group', d.group_id ?? '—'],
      ['outcome', term.outcome ?? '—'], ['reward', term.reward != null ? Number(term.reward).toFixed(4) : '—'],
      ['trainer step', term.trainer_step ?? '—'], ['eval', term.eval_name ?? '—'], ['operation', d.operation_id],
    ].map(([a, b]) => `<div><b>${esc(a)}</b><i>${esc(b)}</i></div>`).join('');
    const qs = new URLSearchParams({ run_id: D.runId });
    if (term.trainer_step != null) qs.set('step', term.trainer_step);
    if (d.group_id != null) qs.set('group', d.group_id);
    if (d.sample_id != null) qs.set('sample', d.sample_id);
    panel.querySelector('.pb').outerHTML = `<div class="pb">${rowsHtml}</div><div class="pa">
      <button class="btn" id="pzoom">Zoom to request</button>
      ${d.sample_id != null ? `<button class="btn" id="proll">Open in Rollouts</button>` : ''}</div>`;
    panel.querySelector('#pzoom').onclick = () => { const pd = (d.end_ms - d.start_ms) * 0.1 + 5; setTarget(d.start_ms - pd, d.end_ms + pd); };
    const roll = panel.querySelector('#proll');
    if (roll) roll.onclick = () => navigateParent(`/rollouts?${qs}`);
  }
  function navigateParent(path) { opts.navigate(path); }

  // ---------- input ----------
  function pos(e) { const r = cv.getBoundingClientRect(); return [e.clientX - r.left, e.clientY - r.top]; }

  on(cv, 'wheel', e => {
    e.preventDefault();
    const [x, y] = pos(e);
    const unit = e.deltaMode === 1 ? 16 : e.deltaMode === 2 ? H : 1;
    const dx = e.deltaX * unit, dy = e.deltaY * unit;
    const inTop = y < topH();
    if (e.ctrlKey || e.metaKey || (inTop && Math.abs(dy) >= Math.abs(dx))) {
      zoomAt(x > GUT ? xt(x) : (target.t0 + target.t1) / 2, Math.exp(dy * 0.0022));
    } else if (e.shiftKey || Math.abs(dx) > Math.abs(dy)) {
      const d = (e.shiftKey ? dy || dx : dx) / k();
      setTarget(target.t0 + d, target.t1 + d, true);
    } else { S.scrollY += dy; clampScroll(); dirty = true; }
    S.hover = { x, y, ...hit(x, y) };
  }, { passive: false });

  on(cv, 'mousedown', e => {
    const [x, y] = pos(e), h = hit(x, y);
    tip.style.display = 'none';
    if (h.zone === 'ov') {
      const ox = t => GUT + t / DUR() * tw(), a = ox(target.t0), b = ox(target.t1);
      if (x < GUT) return;
      let mode = Math.abs(x - a) < 5 ? 'l' : Math.abs(x - b) < 5 ? 'r' : x > a && x < b ? 'move' : 'jump';
      if (mode === 'jump') { const span = target.t1 - target.t0, c = (x - GUT) / tw() * DUR(); setTarget(c - span / 2, c + span / 2, true); mode = 'move'; }
      S.drag = { kind: 'ov', mode, x0: x, t0: target.t0, t1: target.t1 };
    } else if (h.zone === 'ax' || (h.zone === 'row' && e.shiftKey && x > GUT) || (h.zone === 'mt' && x > GUT)) {
      if (x < GUT) return;
      S.drag = { kind: 'sel', x0: x }; S.sel = [xt(x), xt(x)];
    } else if (h.zone === 'mt' && h.close) {
      S.metrics.splice(h.i, 1); layout(); renderPicker(); saveHash();
    } else if (h.zone === 'row') {
      const r = h.row;
      if (r.kind === 'sec') { if (S.collapsedSec.has(r.key)) S.collapsedSec.delete(r.key); else S.collapsedSec.add(r.key); layout(); }
      else if (h.sub === 'resize') S.drag = { kind: 'resize', key: r.key, y0: y, h0: h.h };
      else if (x < GUT) toggleExpand(r);
      else S.drag = { kind: 'pan', x0: x, y0: y, t0: target.t0, t1: target.t1, s0: S.scrollY, moved: false, hit: h };
    }
    dirty = true;
  });

  on(window, 'mousemove', e => {
    const [x, y] = pos(e);
    const d = S.drag;
    if (d) {
      if (d.kind === 'pan') {
        const dt = (x - d.x0) / k();
        if (Math.abs(x - d.x0) + Math.abs(y - d.y0) > 3) d.moved = true;
        if (d.moved) { setTarget(d.t0 - dt, d.t1 - dt, true); S.scrollY = d.s0 - (y - d.y0); clampScroll(); }
      } else if (d.kind === 'ov') {
        const dt = (x - d.x0) / tw() * DUR();
        if (d.mode === 'move') setTarget(d.t0 + dt, d.t1 + dt, true);
        else if (d.mode === 'l') setTarget(Math.min(d.t0 + dt, d.t1 - 20), d.t1, true);
        else setTarget(d.t0, Math.max(d.t1 + dt, d.t0 + 20), true);
      } else if (d.kind === 'sel') { S.sel[1] = xt(Math.max(GUT, Math.min(W, x))); updateSel(); }
      else if (d.kind === 'resize') { S.expanded.set(d.key, Math.max(60, Math.min(2400, d.h0 + y - d.y0))); layout(); }
      dirty = true; return;
    }
    if (e.target !== cv) { if (S.hover) { S.hover = null; dirtyOv = true; tip.style.display = 'none'; } return; }
    const h = hit(x, y);
    S.hover = { x, y, ...h };
    cv.style.cursor = h.sub === 'resize' ? 'ns-resize' : h.zone === 'ov' ? 'pointer' : h.zone === 'ax' || h.zone === 'mt' ? 'col-resize' : h.zone === 'row' && x < GUT ? 'pointer' : 'crosshair';
    showTip(x, y, tipFor(x, y, h));
    dirtyOv = true;
  });

  on(window, 'mouseup', e => {
    const d = S.drag; S.drag = null;
    if (d && d.kind === 'sel' && S.sel && Math.abs(tx(S.sel[1]) - tx(S.sel[0])) < 3) { S.sel = null; updateSel(); }
    if (d && d.kind === 'pan' && !d.moved && d.hit.sub === 'req') {
      // a click (not a drag) on a request opens its details
      const [x] = pos(e), info = tipFor(x, 0, d.hit);
      if (info && info.lines.request !== undefined) openRequest(info.lines.request);
    }
    dirty = true;
  });

  on(cv, 'dblclick', e => {
    const [x, y] = pos(e), h = hit(x, y);
    if (S.sel && h.zone !== 'row') { zoomSel(); return; }
    if (h.zone === 'row' && x > GUT) {
      const info = tipFor(x, y, h);
      if (info && info.lines.zoom) { const [a, b] = info.lines.zoom, pd = (b - a) * 0.08 + 5; setTarget(a - pd, b + pd); }
    }
  });

  function zoomSel() { if (!S.sel) return; const a = Math.min(...S.sel), b = Math.max(...S.sel); setTarget(a, b); S.sel = null; updateSel(); }
  function toggleExpand(r) {
    if (S.expanded.has(r.key)) S.expanded.delete(r.key); else S.expanded.set(r.key, defaultExpandH(r));
    layout(); saveHash(); dirty = true;
  }

  on(window, 'keydown', e => {
    if (e.ctrlKey || e.metaKey || e.altKey) return;
    if (e.target.tagName === 'INPUT' || e.target.tagName === 'TEXTAREA' || e.target.tagName === 'SELECT') return;
    const kk = e.key.toLowerCase();
    if ('wasd'.includes(kk) && kk.length === 1) { S.keys.add(kk); e.preventDefault(); }
    else if (kk === 'f') { if (S.sel) zoomSel(); else setTarget(0, DUR()); }
    else if (kk === 'l') { followLive(); }
    else if (kk === 'escape') { S.sel = null; updateSel(); panel.classList.remove('open'); dirty = true; }
    else if (kk === 'e' && S.hover && S.hover.row && S.hover.row.kind !== 'sec') toggleExpand(S.hover.row);
    else if (kk === 'c') { S.expanded.clear(); layout(); saveHash(); dirty = true; }
  });
  on(window, 'keyup', e => S.keys.delete(e.key.toLowerCase()));
  on(window, 'blur', () => S.keys.clear());

  // ---------- DOM chrome ----------
  function updateReadout() {
    $('win').textContent = `${fmtT(view.t0)} → ${fmtT(view.t1)}`;
  }
  function rangeStats(a, b) {
    const tot = new Float64Array(NS);
    for (const r of M.gpus) {
      const s = D.segsFor(r.id, { t0: a, t1: b });
      for (let i = lbEnd(s, a); i < s.length && s[i] < b; i += 3) tot[s[i + 2]] += Math.min(b, s[i + 1]) - Math.max(a, s[i]);
    }
    const all = (b - a) * Math.max(1, M.gpus.length);
    tot[ST.NONE] += Math.max(0, all - tot.reduce((x, y) => x + y, 0));
    return [...tot].map(x => x / all);
  }
  function updateSel() {
    const el = $('sel');
    if (!S.sel || Math.abs(S.sel[1] - S.sel[0]) < 1) { el.innerHTML = ''; return; }
    const a = Math.max(0, Math.min(...S.sel)), b = Math.min(DUR(), Math.max(...S.sel));
    if (b <= a) { el.innerHTML = ''; return; }
    const f = rangeStats(a, b);
    const order = [ST.TRAIN, ST.ROLLOUT, ST.SYNC, ST.OFFLOAD, ST.PREP, ST.AUX, ST.CONC, ST.UNKNOWN, ST.ERROR, ST.RESTART, ST.IDLE, ST.NONE];
    const nm = s => s === ST.NONE ? 'no data' : STATE_NAME[s];
    el.innerHTML = `<span class="badge">SEL</span> ${fmtDur(b - a)} <span class="bar">` +
      order.filter(s => f[s] > 0.0005).map(s => `<i class="s${s}" style="width:${(f[s] * 100).toFixed(2)}%" title="${nm(s)} ${(f[s] * 100).toFixed(1)}%"></i>`).join('') +
      '</span>' + order.filter(s => f[s] > 0.005).slice(0, 5).map(s => `<span class="lg"><i class="s${s}"></i>${nm(s).split(' ')[0]} ${(f[s] * 100).toFixed(1)}%</span>`).join('') +
      `<span class="hint">dbl-click / F to zoom</span>`;
  }

  function renderAnomalies() {
    const el = $('an');
    const items = M.anomalies;
    const attr = D.manifest.attribution;
    const notes = [];
    if (attr.mode === 'none' && attr.requests) notes.push('<span class="note">engine attribution unavailable for this run</span>');
    el.innerHTML = notes.join('') + (items.length ? items.slice(0, 12).map((a, i) =>
      `<button class="an ${esc(a.kind)}" data-i="${i}" title="${esc(a.text)}">${esc(a.kind.replace('_', ' '))}: ${esc(clipText(a.text, 48))}</button>`).join('')
      : '<span class="muted">no anomalies detected</span>');
    el.querySelectorAll('.an').forEach(b => b.onclick = () => focusAnomaly(items[+b.dataset.i]));
  }
  const clipText = (s, n) => s.length > n ? s.slice(0, n - 1) + '…' : s;
  function focusAnomaly(a) {
    if (a.t0 != null) { const pd = Math.max(5000, (a.t1 - a.t0) * 0.3); setTarget(a.t0 - pd, (a.t1 ?? a.t0) + pd); }
    const lane = (a.lanes || [])[0];
    if (lane !== undefined) {
      const i = rows.findIndex(r => r.kind === 'gpu' && r.id === lane);
      if (i >= 0) { S.scrollY = Math.max(0, ys[i] - 60); clampScroll(); }
    }
    dirty = true;
  }

  const ALL_FLEET = ['fleet/gpu_util', 'fleet/requests_in_flight'];
  function renderPicker() {
    const q = $('mq').value.toLowerCase();
    const names = [...ALL_FLEET, ...D.catalog].filter(n => n.toLowerCase().includes(q));
    $('mlist').innerHTML = names.slice(0, 300).map(n =>
      `<div class="mi${S.metrics.includes(n) ? ' on' : ''}" data-n="${esc(n)}"><span>${S.metrics.includes(n) ? '■' : '□'}</span>${esc(n)}${ALL_FLEET.includes(n) ? '<em>continuous</em>' : ''}</div>`).join('');
    $('mcount').textContent = S.metrics.length;
  }
  on($('mlist'), 'mousedown', async e => {
    const el = e.target.closest('.mi'); if (!el) return;
    e.preventDefault();
    const n = el.dataset.n, i = S.metrics.indexOf(n);
    if (i >= 0) S.metrics.splice(i, 1); else { S.metrics.push(n); await D.loadStepMetrics([n]); mcache.delete(n); }
    layout(); renderPicker(); saveHash(); dirty = true;
  });
  on($('mq'), 'input', renderPicker);
  on($('mbtn'), 'click', () => {
    const p = $('picker'); p.classList.toggle('open');
    if (p.classList.contains('open')) { renderPicker(); $('mq').focus(); }
  });
  on(document, 'mousedown', e => { if (!e.target.closest('#picker') && !e.target.closest('#mbtn')) $('picker').classList.remove('open'); });

  // ---------- live ----------
  function followLive() {
    const span = Math.min(target.t1 - target.t0, DUR());
    S.follow = true;
    setTarget(Math.abs(target.t0) <= 1 ? 0 : DUR() - span, DUR(), false, false);
    updateFollow();
  }
  function updateFollow() {
    const b = $('follow');
    if (!b || !D) return;
    b.classList.toggle('on', S.follow);
    b.style.display = D.manifest.live ? '' : 'none';
  }
  function updateLive() {
    const m = D.manifest, el = $('live');
    if (m.live) {
      el.className = 'live on';
      el.textContent = m.live_source === 'head' ? `LIVE · ${m.live_head_age_s != null ? m.live_head_age_s.toFixed(0) + 's' : ''}` : 'LIVE · minute shards';
      el.title = m.live_source === 'head' ? 'collector live head: data within seconds' : 'collector without live head: data arrives as minute shards (~1-2 min)';
    } else {
      el.className = 'live';
      el.textContent = 'finished';
    }
    updateFollow();
  }
  let polling = false;
  async function poll() {
    if (polling || !alive) return;
    polling = true;
    try {
      const prevDur = DUR();
      const r = await D.poll();
      if (r.changed || r.grew) {
        const keepExpanded = new Map(S.expanded);
        M = buildModel();
        S.expanded = keepExpanded;
        mcache = new Map();
        if (r.stepsChanged) await D.loadStepMetrics(S.metrics);
        layout();
        renderAnomalies();
        if (S.follow) {
          const span = target.t1 - target.t0;
          const full = Math.abs(target.t0) <= 1;
          setTarget(full ? 0 : DUR() - span, DUR(), prevDur === 0, false);
        }
        dirty = true;
      }
      updateLive();
    } catch (e) {
      $('status').textContent = 'poll failed: ' + e.message;
    } finally {
      polling = false;
      if (alive) pollTimer = setTimeout(poll, D.manifest.live_source === 'head' ? 2000 : D.manifest.live ? 5000 : 15000);
    }
  }

  // ---------- url state ----------
  let hashT = 0;
  function saveHash() {
    clearTimeout(hashT);
    hashT = setTimeout(() => {
      const ex = [...S.expanded].map(([k, v]) => `${k}:${v}`).join(',');
      const p = new URLSearchParams(location.search);
      const hash = `t=${Math.round(target.t0)},${Math.round(target.t1)}&f=${S.follow ? 1 : 0}&m=${encodeURIComponent(S.metrics.join('|'))}&x=${ex}`;
      if (location.hash.slice(1) !== hash) history.replaceState(history.state, '', `${location.pathname}?${p}#${hash}`);
    }, 250);
  }
  function loadHash() {
    const p = new URLSearchParams(location.hash.slice(1));
    return { t: p.get('t') ? p.get('t').split(',').map(Number) : null, f: p.get('f'),
      m: p.has('m') ? decodeURIComponent(p.get('m')).split('|').filter(Boolean) : null,
      x: p.get('x') ? p.get('x').split(',').filter(Boolean).map(s => s.split(':')) : [] };
  }

  function resize() {
    dpr = window.devicePixelRatio || 1;
    const r = cv.getBoundingClientRect();
    W = r.width; H = r.height;
    cv.width = ovc.width = Math.round(W * dpr); cv.height = ovc.height = Math.round(H * dpr);
    makePatterns(); if (M) layout(); dirty = true;
  }
  const ro = new ResizeObserver(resize);
  ro.observe(cv);

  function setTheme(dark) {
    applyTheme(dark ? 'dark' : 'light'); makePatterns(); ovCache = null; dirty = true; dirtyOv = true;
  }
  applyTheme(opts.dark ? 'dark' : 'light');
  on($('follow'), 'click', () => { if (S.follow) { S.follow = false; updateFollow(); saveHash(); } else followLive(); });

  let loadTimer = 0;
  const setLoadingUi = (title, detail, pct) => {
    const lt = $('loading-title'), ld = $('loading-detail'), lp = $('loading-progress');
    if (lt && title) lt.textContent = title;
    if (ld && detail) ld.textContent = detail;
    if (lp && pct != null) lp.style.width = `${pct}%`;
  };
  const hideLoadingUi = () => {
    clearInterval(loadTimer);
    const el = $('loading');
    if (el) el.style.display = 'none';
  };

  (async () => {
    const st = $('status');
    st.textContent = 'loading…';
    const t = performance.now();
    const apiRoot = opts.apiRoot, runId = opts.runId;
    $('run').textContent = runId;
    setLoadingUi('Loading Timeline…', `Building index & fetching manifest for ${runId}…`, 20);
    loadTimer = setInterval(() => {
      const el = $('loading-elapsed');
      if (el) el.textContent = `${((performance.now() - t) / 1000).toFixed(1)}s`;
    }, 100);
    try {
      D = new TimelineData(runId, apiRoot);
      D.onChange = () => { if (alive) dirty = true; };
      await D.init((stage, manifest) => {
        if (!alive) return;
        if (stage === 'manifest') {
          setLoadingUi('Building Timeline Index…', `Fetching manifest for ${runId}…`, 25);
        } else if (stage === 'overview' && manifest) {
          const nGpus = (manifest.lanes || []).length;
          const nEng = (manifest.engines || []).length;
          const nSteps = (manifest.steps || []).length;
          setLoadingUi(
            'Loading GPU Lanes & Telemetry…',
            `${nGpus} GPUs · ${nEng} engines · ${nSteps} steps · ${fmtDur(Math.max(1, manifest.duration_ms))}`,
            62
          );
        } else if (stage === 'metrics') {
          setLoadingUi('Loading Metric Tracks…', 'Aligning step metrics & rendering canvas…', 88);
        }
      });
    } catch (e) {
      hideLoadingUi();
      st.textContent = '';
      $('err').textContent = `Timeline unavailable: ${e.message}`;
      $('err').style.display = 'flex';
      return;
    }
    if (!alive) { hideLoadingUi(); return; }
    M = buildModel();
    const h = loadHash();
    const defaults = ['fleet/requests_in_flight', 'fleet/gpu_util', ...['rollout/raw_reward', 'perf/step_time'].filter(n => D.catalog.includes(n))];
    S.metrics = h.m || defaults;
    await D.loadStepMetrics(S.metrics);
    if (!alive) { hideLoadingUi(); return; }
    setLoadingUi('Rendering Canvas…', `${M.gpus.length} GPU lanes ready`, 100);
    resize();
    for (const [key, v] of h.x) S.expanded.set(key, +v);
    layout();
    if (h.t) { setTarget(h.t[0], h.t[1], true, false); S.follow = h.f === '1' && D.manifest.live; }
    else setTarget(0, DUR(), true, false);
    if (!h.t) S.follow = h.f === '1' && D.manifest.live;
    $('run').textContent = D.runId;
    $('mcount').textContent = S.metrics.length;
    renderAnomalies();
    updateLive();
    st.textContent = `loaded ${((performance.now() - t) / 1000).toFixed(1)}s`;
    draw();
    hideLoadingUi();
    requestAnimationFrame(frame);
    pollTimer = setTimeout(poll, D.manifest.live ? 2000 : 15000);
  })();

  return {
    setTheme,
    destroy() {
      alive = false;
      clearInterval(loadTimer);
      ac.abort();
      ro.disconnect();
      clearTimeout(pollTimer);
      clearTimeout(hashT);
      if (window.__timeline && window.__timeline.data === D) delete window.__timeline;
    },
  };
}
