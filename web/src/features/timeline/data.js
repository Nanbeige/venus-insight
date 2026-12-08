// Timeline data layer: Insight Timeline API client, two-tier caches and live updates.
//
// Overview tier: every lane's state segments, fleet composition, fleet series and
// per-engine in-flight for the whole run at one fixed bucket size. While the run is
// live only the tail is refetched and spliced in.
// Detail tier: visible lanes / expanded rows for the current view at screen
// resolution, refetched when the view leaves the fetched window.
// All times are integer ms relative to the run start (manifest.t0_epoch).

export const ST = { NONE: 0, IDLE: 1, ROLLOUT: 2, TRAIN: 3, SYNC: 4, OFFLOAD: 5, PREP: 6, CKPT: 7, AUX: 8,
  ERROR: 9, RESTART: 10, CONC: 11, UNKNOWN: 12 };
export const NS = 13;
export const REQ = { PENDING: 0, KEPT: 1, DISCARDED: 2, EVAL: 3, CANCELLED: 4, OPEN: 5 };
export const REQ_STRIDE = 10; // t0 t1 ttft slot ptok ctok sample group status id

const OVERVIEW_TARGET = 2500;   // buckets across the run
const OVERVIEW_MAX = 4000;      // re-base past this many (also the server's fleet bucket cap)
const C_TYPES = { int32: Int32Array, uint16: Uint16Array, uint8: Uint8Array, float32: Float32Array, int64: BigInt64Array, float64: Float64Array };

export function decodeFrame(buf) {
  const view = new DataView(buf);
  const n = view.getUint32(0, true);
  const head = JSON.parse(new TextDecoder().decode(new Uint8Array(buf, 4, n)));
  const base = 4 + n, arrays = {};
  for (const [name, [off, dtype, count]] of Object.entries(head.arrays || {})) {
    const T = C_TYPES[dtype];
    arrays[name] = T ? new T(buf, base + off, count) : null;
  }
  return { head, arrays };
}

export function prefix(arr) {
  const p = new Float64Array(arr.length + 1);
  for (let i = 0; i < arr.length; i++) p[i + 1] = p[i] + (Number.isFinite(arr[i]) ? arr[i] : 0);
  return p;
}

// mean of a gridded series over [ta, tb) (ms) using its prefix sum; origin = time of index 0
export function meanP(P, bin, ta, tb, origin = 0) {
  const n = P.length - 1;
  if (n <= 0) return 0;
  const at = x => {
    if (x <= 0) return 0;
    if (x >= n) return P[n];
    const i = Math.floor(x);
    return P[i] + (x - i) * (P[i + 1] - P[i]);
  };
  const a = (ta - origin) / bin, b = (tb - origin) / bin;
  if (b > a) return (at(b) - at(a)) / (b - a);
  const i = Math.min(n - 1, Math.max(0, Math.floor(a)));
  return P[i + 1] - P[i];
}

// first triple index whose end > t (segments sorted, non-overlapping)
export function lbEnd(s, t) {
  let lo = 0, hi = s.length / 3;
  while (lo < hi) { const m = (lo + hi) >> 1; if (s[m * 3 + 1] <= t) lo = m + 1; else hi = m; }
  return lo * 3;
}
// first record index (stride k) whose field0 >= t
export function lbStart(s, k, n, t) {
  let lo = 0, hi = n;
  while (lo < hi) { const m = (lo + hi) >> 1; if (s[m * k] < t) lo = m + 1; else hi = m; }
  return lo;
}

// keep segments ending before `cut`, clip the one spanning it, append `add`, merge equal neighbours
export function spliceSegs(old, cut, add) {
  const out = [];
  for (let i = 0; i < old.length; i += 3) {
    if (old[i] >= cut) break;
    out.push(old[i], Math.min(old[i + 1], cut), old[i + 2]);
  }
  for (let i = 0; i < add.length; i += 3) {
    if (add[i + 1] <= cut) continue;
    const s = Math.max(add[i], cut), e = add[i + 1], v = add[i + 2];
    const n = out.length;
    if (n && out[n - 1] === v && out[n - 2] >= s) out[n - 2] = Math.max(out[n - 2], e);
    else out.push(s, e, v);
  }
  return Int32Array.from(out);
}

export function pad(n, w) { return String(n).padStart(w, '0'); }
export function fmtDur(ms) {
  ms = Math.abs(ms);
  if (ms < 1000) return ms.toFixed(ms < 10 ? 2 : 0) + 'ms';
  if (ms < 60000) return (ms / 1000).toFixed(ms < 10000 ? 2 : 1) + 's';
  const s = Math.round(ms / 1000), h = Math.floor(s / 3600), m = Math.floor(s / 60) % 60, ss = s % 60;
  return h ? `${h}h${pad(m, 2)}m` : `${m}m${pad(ss, 2)}s`;
}
export function fmtT(ms, frac = false) {
  const sign = ms < 0 ? '−' : '+';
  ms = Math.abs(ms);
  const s = Math.floor(ms / 1000), h = Math.floor(s / 3600), m = Math.floor(s / 60) % 60;
  let out = `${sign}${pad(h, 2)}:${pad(m, 2)}:${pad(s % 60, 2)}`;
  if (frac) out += '.' + pad(Math.floor(ms % 1000), 3);
  return out;
}

class Gate {
  constructor(n) { this.n = n; this.q = []; }
  async run(fn) {
    if (this.n <= 0) await new Promise(r => this.q.push(r));
    this.n--;
    try { return await fn(); } finally { this.n++; const r = this.q.shift(); if (r) r(); }
  }
}

export class TimelineData {
  constructor(runId, apiRoot) {
    this.runId = runId;
    this.api = `${apiRoot}runs/${encodeURIComponent(runId)}`;
    this.base = `${this.api}/timeline`;
    this.gate = new Gate(4);
    this.manifest = null;
    this.bucket = 1000;              // overview bucket ms
    this.ov = { segs: new Map(), fleet: null, series: {}, inflight: new Map(), end: 0 };
    this.detail = null;              // { t0, t1, res, ids:Set, segs:Map, gen }
    this.rowCache = new Map();       // key -> { t0, t1, res, gen, data }
    this.pending = new Map();
    this.stepMetrics = new Map();    // name -> Map(step -> value)
    this.catalog = [];
    this.onChange = () => {};
    this.generation = -1;
  }

  async json(path) {
    const r = await fetch(path, { cache: 'no-store' });
    if (!r.ok) throw new Error(`${r.status} ${path}`);
    return r.json();
  }
  async frame(path) {
    const r = await this.gate.run(() => fetch(path, { cache: 'no-store' }));
    if (!r.ok) throw new Error(`${r.status} ${path}`);
    return decodeFrame(await r.arrayBuffer());
  }

  get DUR() { return this.manifest ? Math.max(1, this.manifest.duration_ms) : 1; }

  // ---------------------------------------------------------------- init
  async init(onStage) {
    onStage?.('manifest', null);
    this.manifest = await this.json(`${this.base}/manifest`);
    this.generation = this.manifest.generation;
    this.bucket = this.chooseBucket(this.DUR);
    onStage?.('overview', this.manifest);
    await Promise.all([this.loadOverview(0, this.DUR, true), this.loadCatalog()]);
    onStage?.('metrics', this.manifest);
  }

  chooseBucket(dur) {
    const raw = Math.max(250, dur / OVERVIEW_TARGET);
    const nice = [250, 500, 1000, 2000, 5000, 10000, 15000, 30000, 60000, 120000, 300000, 600000];
    return nice.find(x => x >= raw) || Math.ceil(raw / 600000) * 600000;
  }

  laneIds() { return this.manifest.lanes.map(l => l.id); }

  async loadOverview(cut, end, full = false) {
    const b = this.bucket;
    const a = full ? 0 : Math.max(0, Math.floor(cut / b) * b);
    if (end <= a) return;
    const n = Math.max(1, Math.ceil((end - a) / b));
    const q = `start_ms=${a}&end_ms=${a + n * b}`;
    const [lanes, fleet, series, inflight] = await Promise.all([
      this.frame(`${this.base}/lanes?${q}&buckets=${n}`),
      this.frame(`${this.base}/fleet?${q}&buckets=${n}`),
      this.frame(`${this.base}/fleet-series?${q}&buckets=${n}`),
      this.frame(`${this.base}/inflight?${q}&buckets=${n}`),
    ]);
    // lane segments
    let off = 0;
    lanes.head.lanes.forEach((id, i) => {
      const cnt = lanes.head.counts[i] * 3;
      const add = lanes.arrays.segs.subarray(off, off + cnt);
      off += cnt;
      const old = this.ov.segs.get(id);
      this.ov.segs.set(id, full || !old ? Int32Array.from(add) : spliceSegs(old, a, add));
    });
    // fleet composition, bucket-indexed from 0 (the request keeps one bucket = this.bucket)
    const first = Math.floor(a / b), total = first + n;
    const hist = new Float32Array(total * NS);
    if (!full && this.ov.fleet) hist.set(this.ov.fleet.subarray(0, Math.min(this.ov.fleet.length, first * NS)));
    hist.set(fleet.arrays.hist.subarray(0, Math.min(fleet.arrays.hist.length, n * NS)), first * NS);
    this.ov.fleet = hist;
    // fleet series and engine in-flight, bucket-indexed from 0
    const splice = (old, add) => {
      const start = Math.floor(a / b), out = new Float32Array(start + add.length);
      if (!full && old) out.set(old.subarray(0, Math.min(old.length, start)));
      out.set(add, start);
      return out;
    };
    for (const [name, arr] of Object.entries(series.arrays)) this.ov.series[name] = splice(this.ov.series[name], arr);
    const seen = new Set();
    for (const [name, arr] of Object.entries(inflight.arrays)) {
      const e = +name.slice(1); seen.add(e);
      this.ov.inflight.set(e, splice(this.ov.inflight.get(e), arr));
    }
    for (const e of this.ov.inflight.keys()) if (!seen.has(e)) {
      if (full) this.ov.inflight.delete(e);
      else this.ov.inflight.set(e, splice(this.ov.inflight.get(e), new Float32Array(n)));
    }
    this.ov.end = a + n * b;
    this.ovP = null;
  }

  // prefix sums of overview grids (lazy)
  P() {
    if (!this.ovP) {
      const eng = new Map();
      for (const [e, arr] of this.ov.inflight) eng.set(e, prefix(arr));
      const ser = {};
      for (const [k, arr] of Object.entries(this.ov.series)) ser[k] = { data: arr, P: prefix(arr) };
      this.ovP = { eng, ser };
    }
    return this.ovP;
  }

  async loadCatalog() {
    try {
      const r = await this.json(`${this.api}/metrics/catalog`);
      this.catalog = (r.metrics || []).map(m => m.name).filter(Boolean).sort();
    } catch { this.catalog = []; }
  }

  async loadStepMetrics(names) {
    const want = names.filter(n => !n.startsWith('fleet/'));
    if (!want.length) return;
    const q = want.map(n => `metric_names=${encodeURIComponent(n)}`).join('&');
    try {
      const r = await this.json(`${this.api}/metrics/step?${q}`);
      const by = new Map(want.map(n => [n, new Map()]));
      for (const row of r.metrics || []) {
        if (typeof row.value === 'number' && by.has(row.metric_name)) by.get(row.metric_name).set(row.step, row.value);
      }
      for (const [n, m] of by) this.stepMetrics.set(n, m);
    } catch { /* tracks stay empty */ }
  }

  // ---------------------------------------------------------------- live
  async poll() {
    const m = await this.json(`${this.base}/manifest`);
    const prev = this.manifest;
    const grew = m.duration_ms > prev.duration_ms;
    const changed = m.generation !== this.generation;
    const real = x => x.engines.filter(e => !['unattributed', 'reward'].includes(e.worker_type));
    const engineSig = x => real(x).map(e => `${e.id}:${e.addr}:${e.worker_type}`).join('|');
    const enginesChanged = engineSig(prev) !== engineSig(m);
    // Pseudo ids follow the real engine count. Retain empty rows without letting
    // an old pseudo id collide with an appended real engine after recovery.
    for (const kind of ['unattributed', 'reward']) {
      const old = prev.engines.find(e => e.worker_type === kind);
      if (old && !m.engines.some(e => e.worker_type === kind)) {
        m.engines.push({ ...old, id: real(m).length + (kind === 'reward' ? 1 : 0), n: 0 });
      }
    }
    m.engines.sort((a, b) => a.id - b.id);
    const stepSig = x => (x.steps || []).map(s => `${s.step}:${s.t1 != null ? 1 : 0}`).join('|');
    const stepsChanged = stepSig(prev) !== stepSig(m);
    this.manifest = m;
    if (!changed && !grew) return { changed: false, grew: false, prevDur: prev.duration_ms };
    this.generation = m.generation;
    if (enginesChanged) {
      // A real engine appended or changed:
      // per-engine caches are keyed by id, so rebuild them
      for (const k of [...this.rowCache.keys()]) if (k.startsWith('req:') || k.startsWith('inf:')) this.rowCache.delete(k);
      await this.loadOverview(0, m.duration_ms, true);
      if (this.detail) { this.detail.stale = true; this.detail.staleFrom = 0; }
      return { changed, grew, stepsChanged, prevDur: prev.duration_ms };
    }
    if (m.duration_ms / this.bucket > OVERVIEW_MAX) {
      this.bucket = this.chooseBucket(m.duration_ms);
      await this.loadOverview(0, m.duration_ms, true);
    } else {
      const cut = Math.max(0, Math.min(prev.data_end_ms, prev.duration_ms) - 3 * this.bucket);
      await this.loadOverview(cut, m.duration_ms);
      // anything cached past the cut may be stale
      if (this.detail && this.detail.t1 > cut) {
        this.detail.stale = true;
        this.detail.staleFrom = Math.min(this.detail.staleFrom ?? Infinity, cut);
      }
      for (const v of this.rowCache.values()) if (v.t1 > cut) {
        v.stale = true;
        v.staleFrom = Math.min(v.staleFrom ?? Infinity, cut);
      }
    }
    return { changed, grew, stepsChanged, prevDur: prev.duration_ms };
  }

  // ---------------------------------------------------------------- detail
  segsFor(id, view) {
    const d = this.detail;
    if (d && (!d.stale || view.t1 <= d.staleFrom) && d.segs.has(id) && d.t0 <= view.t0 && d.t1 >= view.t1) return d.segs.get(id);
    return this.ov.segs.get(id) || new Int32Array(0);
  }

  // request screen-resolution segments for the visible lanes when the overview is too coarse
  wantDetail(view, pxW, ids) {
    const span = view.t1 - view.t0, res = span / Math.max(200, pxW);
    if (res >= this.bucket * 0.75 || !ids.length) return;
    const d = this.detail;
    const ok = d && (!d.stale || view.t1 <= d.staleFrom) && d.t0 <= view.t0 && d.t1 >= view.t1 && d.res <= res * 1.6 && d.res >= res / 4
      && ids.every(id => d.segs.has(id));
    if (ok || this.pending.has('lanes')) return;
    const t0 = Math.max(0, view.t0 - span * 0.5), t1 = Math.min(this.DUR, view.t1 + span * 0.5);
    if (t1 <= t0) return;
    const r = Math.max(1, res / 1.5), key = 'lanes';
    const req = { t0, t1, res: r, ids: [...new Set(ids)] };
    const incremental = d && d.stale && d.t0 <= t0 && d.t1 >= d.staleFrom && d.res <= res * 1.6 && d.res >= res / 4 && req.ids.every(id => d.segs.has(id));
    const cut = incremental ? Math.max(t0, Math.floor(d.staleFrom)) : t0;
    const fetchRes = incremental ? d.res : r;
    this.schedule(key, async () => {
      const generation = this.generation;
      const f = await this.frame(`${this.base}/lanes?start_ms=${Math.round(cut)}&end_ms=${Math.round(t1)}&res_ms=${fetchRes.toFixed(3)}&ids=${req.ids.join(',')}`);
      const segs = new Map();
      let off = 0;
      f.head.lanes.forEach((id, i) => { const c = f.head.counts[i] * 3; segs.set(id, incremental ? spliceSegs(d.segs.get(id), cut, f.arrays.segs.subarray(off, off + c)) : f.arrays.segs.slice(off, off + c)); off += c; });
      this.detail = { t0: incremental ? d.t0 : t0, t1, res: fetchRes, segs, stale: generation !== this.generation, staleFrom: cut };
    });
  }

  // generic per-row windowed cache (phases / telemetry / requests / inflight detail)
  /** @param {{ resFactor?: number, needRes?: boolean, merge?: ((old: any, add: any) => any) | null }} [options] */
  rowData(key, view, pxW, fetcher, options = {}) {
    const { resFactor = 1, needRes = true, merge = null } = options;
    const span = view.t1 - view.t0, res = span / Math.max(200, pxW) * resFactor;
    const c = this.rowCache.get(key);
    const ok = c && (!c.stale || view.t1 <= c.staleFrom) && c.t0 <= view.t0 && c.t1 >= view.t1 && (!needRes || (c.res <= res * 1.6 && c.res >= res / 4));
    if (!ok && !this.pending.has(key)) {
      const t0 = Math.max(0, view.t0 - span * 0.5), t1 = Math.min(this.DUR, view.t1 + span * 0.5);
      if (t1 > t0) this.schedule(key, async () => {
        const generation = this.generation;
        const incremental = merge && c && c.stale && c.t0 <= t0 && c.t1 >= c.staleFrom && c.res <= res * 1.6 && c.res >= res / 4;
        const r = incremental ? c.res : Math.max(1, res / 1.5);
        // Keep the original grid origin/bin, replacing whole intersecting bins.
        const cut = incremental ? Math.max(c.t0, c.data.origin + Math.floor((c.staleFrom - c.data.origin) / c.data.bin) * c.data.bin) : t0;
        const end = incremental ? c.data.origin + Math.ceil((t1 - c.data.origin) / c.data.bin) * c.data.bin : t1;
        const add = await fetcher(cut, end, r, incremental ? c.data.bin : null);
        const data = incremental ? merge(c.data, add) : add;
        this.rowCache.set(key, { t0: incremental ? c.t0 : t0, t1, res: r, data, stale: generation !== this.generation, staleFrom: cut });
      });
    }
    return c ? c.data : null;
  }

  schedule(key, fn) {
    const p = this.pending.get(key);
    if (p) { p.next = fn; return; }
    const entry = { next: null };
    this.pending.set(key, entry);
    const run = async f => {
      try { await f(); } catch (e) { console.warn('timeline fetch failed', key, e); }
      if (entry.next) { const n = entry.next; entry.next = null; await run(n); return; }
      this.pending.delete(key);
      this.onChange();
    };
    setTimeout(() => run(fn), 0);
  }

  // Phase nesting is window-dependent; request slots and terminal labels can
  // change on completion. These two caches deliberately reload the visible
  // window when it intersects the mutable tail, and retain historical views.
  phases(lane, view, pxW) {
    return this.rowData(`ph:${lane}`, view, pxW, async (t0, t1, res) => {
      const f = await this.frame(`${this.base}/phases?lane=${lane}&start_ms=${Math.round(t0)}&end_ms=${Math.round(t1)}&min_ms=${(res / 3).toFixed(3)}`);
      return [f.arrays.d0, f.arrays.d1, f.arrays.d2, f.arrays.d3].map(a => a || new Int32Array(0));
    });
  }

  telemetry(lane, view, pxW) {
    return this.rowData(`tel:${lane}`, view, pxW, async (t0, t1, res, gridBin) => {
      const bin = gridBin ?? Math.max(1000, res * 2);
      const f = await this.frame(`${this.base}/telemetry?ids=${lane}&start_ms=${t0}&end_ms=${t1}&bin_ms=${bin}`);
      const P = k => prefix(f.arrays[`${k}${lane}`] || new Float32Array(0));
      return { origin: f.head.start_ms, bin: f.head.bin_ms, util: P('util'), mem: P('mem'), power: P('power'),
        raw: { util: f.arrays[`util${lane}`], mem: f.arrays[`mem${lane}`], power: f.arrays[`power${lane}`] } };
    }, { merge: mergeTelemetry });
  }

  requests(engine, view, pxW) {
    return this.rowData(`req:${engine}`, view, pxW, async (t0, t1) => {
      const f = await this.frame(`${this.base}/requests?engine=${engine}&start_ms=${Math.round(t0)}&end_ms=${Math.round(t1)}`);
      return { R: f.arrays.req, n: f.head.n, slots: Math.max(1, f.head.slots), maxDur: f.head.max_dur_ms, truncated: f.head.truncated,
        inWindow: f.head.in_window };
    }, { needRes: false });
  }

  inflightDetail(engine, view, pxW) {
    return this.rowData(`inf:${engine}`, view, pxW, async (t0, t1, res, gridBin) => {
      const f = await this.frame(`${this.base}/inflight?start_ms=${t0}&end_ms=${t1}&bin_ms=${gridBin ?? Math.max(10, res)}`);
      const arr = f.arrays[`e${engine}`] || new Float32Array(0);
      return { origin: f.head.start_ms, bin: f.head.bin_ms, raw: arr, P: prefix(arr) };
    }, { merge: mergeInflight });
  }

  fleetSeries(view, pxW) {
    const span = view.t1 - view.t0;
    if (span / Math.max(200, pxW) * 2 >= this.bucket) return null; // the overview is fine enough
    return this.rowData('fleet-series', view, pxW, async (t0, t1, res, gridBin) => {
      const n = Math.min(20000, Math.max(1, Math.round((t1 - t0) / (gridBin ?? Math.max(res * 2, 50)))));
      const f = await this.frame(`${this.base}/fleet-series?start_ms=${t0}&end_ms=${t1}&buckets=${n}`);
      const out = { origin: f.head.start_ms, bin: f.head.bin_ms };
      for (const [name, arr] of Object.entries(f.arrays)) out[name] = { data: arr, P: prefix(arr), bin: f.head.bin_ms, origin: f.head.start_ms };
      return out;
    }, { resFactor: 2, merge: mergeFleetSeries });
  }

  async requestDetail(id) { return this.json(`${this.base}/request?id=${id}`); }
}

// Grid tails use the original origin and bin width. Prefix sums are rebuilt after
// replacement; summing prefixes themselves would double-count overlapping bins.
export function mergeGrid(old, add, origin, cut, bin) {
  const first = Math.max(0, Math.round((cut - origin) / bin));
  const out = new Float32Array(first + add.length);
  out.set(old.subarray(0, first));
  out.set(add, first);
  return out;
}
export function mergeTelemetry(old, add) {
  /** @type {Record<string, Float32Array>} */
  const raw = {};
  for (const name of ['util', 'mem', 'power']) raw[name] = mergeGrid(old.raw[name], add.raw[name], old.origin, add.origin, old.bin);
  return { origin: old.origin, bin: old.bin, raw, util: prefix(raw.util), mem: prefix(raw.mem), power: prefix(raw.power) };
}
export function mergeInflight(old, add) {
  const raw = mergeGrid(old.raw, add.raw, old.origin, add.origin, old.bin);
  return { origin: old.origin, bin: old.bin, raw, P: prefix(raw) };
}

export function mergeFleetSeries(old, add) {
  const out = { origin: old.origin, bin: old.bin };
  for (const name of Object.keys(add)) {
    if (name === 'origin' || name === 'bin') continue;
    const data = mergeGrid(old[name]?.data || new Float32Array(0), add[name].data, old.origin, add.origin, old.bin);
    out[name] = { origin: old.origin, bin: old.bin, data, P: prefix(data) };
  }
  return out;
}
