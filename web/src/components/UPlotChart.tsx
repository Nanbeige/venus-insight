import { memo, useEffect, useId, useMemo, useRef, useState } from "react";
import uPlot from "uplot";
import "uplot/dist/uPlot.min.css";
import { Maximize2, Pin, RotateCcw, X } from "lucide-react";
import { fmtNum } from "@/lib/api";

export interface ChartSeriesInput {
  runId: string;
  label: string;
  color: string;
  isLive?: boolean;
  x: number[];
  y: number[];
  raw?: number[];
  /** Shared x-origin (unix seconds) for time mode so all metrics of the same run share t=0. */
  xOrigin?: number;
}

interface UPlotChartProps {
  title: string;
  subtitle?: string;
  series: ChartSeriesInput[];
  xMode: "step" | "time";
  showRawGhost?: boolean;
  dark: boolean;
  syncKey?: string;
  height?: number;
  pinned?: boolean;
  onTogglePin?: () => void;
  expanded?: boolean;
  highlightedRunId?: string | null;
  focusedRunId?: string | null;
  onHoverRun?: (runId: string | null) => void;
  onFocusRun?: (runId: string | null) => void;
}

// ---------- Cross-chart X-value (step / time) hover sync bus ----------

interface SyncedHover {
  sourceId: string | null;
  xVal: number | null;
  xMode: "step" | "time";
}

type HoverListener = (state: SyncedHover) => void;

interface HoverChannel {
  state: SyncedHover;
  listeners: Map<string, HoverListener>;
  rafId: number | null;
  pending: SyncedHover | null;
}

const hoverChannels = new Map<string, HoverChannel>();

function getHoverChannel(key: string): HoverChannel {
  let ch = hoverChannels.get(key);
  if (!ch) {
    ch = {
      state: { sourceId: null, xVal: null, xMode: "step" },
      listeners: new Map(),
      rafId: null,
      pending: null,
    };
    hoverChannels.set(key, ch);
  }
  return ch;
}

function subscribeHover(key: string, id: string, fn: HoverListener): () => void {
  const ch = getHoverChannel(key);
  ch.listeners.set(id, fn);
  return () => {
    ch.listeners.delete(id);
    if (ch.state.sourceId === id) {
      clearHover(key, id);
    }
    if (ch.listeners.size === 0) {
      if (ch.rafId !== null) cancelAnimationFrame(ch.rafId);
      hoverChannels.delete(key);
    }
  };
}

function publishHover(key: string, next: SyncedHover): void {
  const ch = hoverChannels.get(key);
  if (!ch) return;
  ch.state = next;
  ch.pending = next;
  if (ch.rafId === null) {
    ch.rafId = requestAnimationFrame(() => {
      ch.rafId = null;
      const payload = ch.pending;
      ch.pending = null;
      if (!payload) return;
      ch.listeners.forEach((fn, id) => {
        if (id !== payload.sourceId) fn(payload);
      });
    });
  }
}

function clearHover(key: string, sourceId: string | null): void {
  const ch = hoverChannels.get(key);
  if (!ch) return;
  // Never let a delayed mouseleave from an earlier chart wipe a newly hovered chart
  if (sourceId !== null && ch.state.sourceId !== null && ch.state.sourceId !== sourceId) {
    return;
  }
  if (ch.rafId !== null) {
    cancelAnimationFrame(ch.rafId);
    ch.rafId = null;
  }
  ch.pending = null;
  const cleared: SyncedHover = { sourceId: null, xVal: null, xMode: ch.state.xMode };
  ch.state = cleared;
  ch.listeners.forEach((fn, id) => {
    if (id !== sourceId) fn(cleared);
  });
}

// ---------- Geometry & normalized series helpers ----------

interface NormSeries {
  xs: number[];
  ys: number[];
}

function hexWithAlpha(hex: string, alpha: number): string {
  const m = /^#?([0-9a-f]{6})$/i.exec(hex);
  if (!m) return hex;
  const n = parseInt(m[1], 16);
  const r = (n >> 16) & 255;
  const g = (n >> 8) & 255;
  const b = n & 255;
  return `rgba(${r}, ${g}, ${b}, ${alpha})`;
}

function safeCssColor(raw: string): string {
  const c = String(raw || "").trim();
  if (/^#[0-9a-fA-F]{3,8}$/.test(c) || /^var\(--[a-zA-Z0-9_-]+\)$/.test(c) || /^rgba?\([0-9.,\s%]+\)$/.test(c)) {
    return c;
  }
  return "#6366f1";
}

function escapeHtml(s: string): string {
  return s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");
}

function lowerBound(arr: number[], target: number): number {
  let lo = 0;
  let hi = arr.length;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (arr[mid] < target) lo = mid + 1;
    else hi = mid;
  }
  return lo;
}

function upperBound(arr: number[], target: number): number {
  let lo = 0;
  let hi = arr.length;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (arr[mid] <= target) lo = mid + 1;
    else hi = mid;
  }
  return lo;
}

/**
 * Evaluate a normalized series at exact X (step or relative minutes).
 * Returns null when targetX lies outside this series's domain [xs[0], xs[last]],
 * exact sample value on a recorded point, or linear interpolation on the drawn segment.
 */
function evalSeriesAtX(
  xs: number[],
  ys: number[],
  targetX: number,
  snapEps = 1e-6
): { val: number; exact: boolean } | null {
  const n = xs.length;
  if (n === 0 || !Number.isFinite(targetX)) return null;
  if (targetX < xs[0] - snapEps || targetX > xs[n - 1] + snapEps) return null;
  if (n === 1) {
    return Math.abs(xs[0] - targetX) <= snapEps ? { val: ys[0], exact: true } : null;
  }

  const hi = lowerBound(xs, targetX);
  if (hi < n && Math.abs(xs[hi] - targetX) <= snapEps) {
    return { val: ys[hi], exact: true };
  }
  if (hi > 0 && Math.abs(xs[hi - 1] - targetX) <= snapEps) {
    return { val: ys[hi - 1], exact: true };
  }
  if (hi > 0 && hi < n) {
    const x0 = xs[hi - 1];
    const x1 = xs[hi];
    const y0 = ys[hi - 1];
    const y1 = ys[hi];
    const dx = x1 - x0;
    const t = dx > 0 ? (targetX - x0) / dx : 0;
    const val = y0 + (y1 - y0) * t;
    return Number.isFinite(val) ? { val, exact: false } : null;
  }
  return null;
}

/** Exact Euclidean distance in CSS pixels from point (px, py) to segment (x1, y1)-(x2, y2). */
function distPointToSegment(
  px: number,
  py: number,
  x1: number,
  y1: number,
  x2: number,
  y2: number
): number {
  const dx = x2 - x1;
  const dy = y2 - y1;
  const lenSq = dx * dx + dy * dy;
  let t = lenSq > 1e-9 ? ((px - x1) * dx + (py - y1) * dy) / lenSq : 0;
  if (t < 0) t = 0;
  else if (t > 1) t = 1;
  return Math.hypot(px - (x1 + t * dx), py - (y1 + t * dy));
}

/**
 * Find the visually nearest curve to mouse (mx, my) in CSS pixels relative to plot.over,
 * using true 2D point-to-polyline-segment distance across normalized series coordinates.
 */
function findNearestSeries(
  u: uPlot,
  curSeries: ChartSeriesInput[],
  normSeries: NormSeries[],
  mx: number,
  my: number,
  hitRadiusPx = 32
): string | null {
  if (curSeries.length <= 1) return null;
  const xA = u.posToVal(mx - hitRadiusPx, "x");
  const xB = u.posToVal(mx + hitRadiusPx, "x");
  if (!Number.isFinite(xA) || !Number.isFinite(xB)) return null;
  const xMin = Math.min(xA, xB);
  const xMax = Math.max(xA, xB);

  let bestDist = Infinity;
  let bestRunId: string | null = null;

  for (let sIdx = 0; sIdx < curSeries.length; sIdx++) {
    const ns = normSeries[sIdx];
    if (!ns || ns.xs.length === 0) continue;
    const { xs, ys } = ns;
    const n = xs.length;
    let seriesMin = Infinity;

    if (n === 1) {
      const x1 = u.valToPos(xs[0], "x", false);
      const y1 = u.valToPos(ys[0], "y", false);
      if (Number.isFinite(x1) && Number.isFinite(y1)) {
        seriesMin = Math.hypot(mx - x1, my - y1);
      }
    } else {
      const i0 = Math.max(0, lowerBound(xs, xMin) - 1);
      const i1 = Math.min(n - 1, upperBound(xs, xMax));
      for (let i = i0; i < i1; i++) {
        const x1 = u.valToPos(xs[i], "x", false);
        const y1 = u.valToPos(ys[i], "y", false);
        const x2 = u.valToPos(xs[i + 1], "x", false);
        const y2 = u.valToPos(ys[i + 1], "y", false);
        if (!Number.isFinite(x1) || !Number.isFinite(y1) || !Number.isFinite(x2) || !Number.isFinite(y2)) {
          continue;
        }
        const d = distPointToSegment(mx, my, x1, y1, x2, y2);
        if (d < seriesMin) seriesMin = d;
      }
    }

    if (seriesMin < bestDist) {
      bestDist = seriesMin;
      bestRunId = curSeries[sIdx].runId;
    }
  }

  return bestDist <= hitRadiusPx ? bestRunId : null;
}

function formatXLabel(xVal: number, xMode: "step" | "time"): string {
  if (xMode === "time") {
    return `${xVal.toFixed(1)} min`;
  }
  const rounded = Math.round(xVal);
  return Math.abs(xVal - rounded) < 1e-4 ? `step ${rounded}` : `step ${xVal.toFixed(1)}`;
}

// ---------- Component ----------

function UPlotChartInner({
  title,
  subtitle,
  series,
  xMode,
  showRawGhost = false,
  dark,
  syncKey = "metrics",
  height = 205,
  pinned = false,
  onTogglePin,
  expanded = false,
  highlightedRunId = null,
  focusedRunId = null,
  onHoverRun,
  onFocusRun,
}: UPlotChartProps) {
  const chartId = useId();
  const cardRef = useRef<HTMLDivElement>(null);
  const containerRef = useRef<HTMLDivElement>(null);
  const tooltipRef = useRef<HTMLDivElement>(null);
  const plotRef = useRef<uPlot | null>(null);

  const [inView, setInView] = useState<boolean>(expanded);
  const [logScale, setLogScale] = useState(false);
  const [modalOpen, setModalOpen] = useState(false);
  const [zoomed, setZoomed] = useState(false);

  const zoomedRef = useRef(false);
  zoomedRef.current = zoomed;

  const hoverXRef = useRef<number | null>(null);
  const isDirectHoverRef = useRef<boolean>(false);
  const directCursorTopRef = useRef<number | undefined>(undefined);
  const applyHoverRef = useRef<((xVal: number | null, isDirect: boolean, cursorTop?: number) => void) | null>(null);

  useEffect(() => {
    if (!modalOpen) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") setModalOpen(false);
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [modalOpen]);

  const activeHighlight = highlightedRunId || focusedRunId || null;
  const externalHighlightRef = useRef<string | null>(activeHighlight);
  externalHighlightRef.current = activeHighlight;
  const localNearestRef = useRef<string | null>(null);

  const onHoverRunRef = useRef(onHoverRun);
  onHoverRunRef.current = onHoverRun;
  const darkRef = useRef(dark);
  darkRef.current = dark;
  const xModeRef = useRef(xMode);
  xModeRef.current = xMode;

  // Lazy mount offscreen charts to keep scrolling & initial render 60fps
  useEffect(() => {
    if (expanded || inView) return;
    const node = cardRef.current;
    if (!node || typeof IntersectionObserver === "undefined") {
      setInView(true);
      return;
    }
    const io = new IntersectionObserver(
      (entries) => {
        if (entries.some((e) => e.isIntersecting)) {
          setInView(true);
          io.disconnect();
        }
      },
      { rootMargin: "350px 0px" }
    );
    io.observe(node);
    return () => io.disconnect();
  }, [expanded, inView]);

  const canLog = useMemo(() => {
    let anyPos = false;
    for (const s of series) {
      for (const v of s.y) {
        if (Number.isFinite(v)) {
          if (v <= 0) return false;
          anyPos = true;
        }
      }
    }
    return anyPos;
  }, [series]);

  const effectiveLog = logScale && canLog;

  const aligned = useMemo(() => {
    const xSet = new Set<number>();
    const mainMaps = series.map((s) => {
      const m = new Map<number, number>();
      const x0 = xMode === "time" ? (s.xOrigin ?? (s.x.length > 0 ? s.x[0] : 0)) : 0;
      for (let i = 0; i < s.x.length; i++) {
        const xv = xMode === "time" ? (s.x[i] - x0) / 60 : s.x[i];
        if (Number.isFinite(xv) && Number.isFinite(s.y[i])) {
          xSet.add(xv);
          m.set(xv, s.y[i]);
        }
      }
      return m;
    });

    const normSeries: NormSeries[] = mainMaps.map((m) => {
      const keys = Array.from(m.keys()).sort((a, b) => a - b);
      const vals = keys.map((k) => m.get(k)!);
      return { xs: keys, ys: vals };
    });

    const rawMaps = showRawGhost
      ? series.map((s) => {
          const m = new Map<number, number>();
          const x0 = xMode === "time" ? (s.xOrigin ?? (s.x.length > 0 ? s.x[0] : 0)) : 0;
          const r = s.raw && s.raw.length === s.x.length ? s.raw : [];
          for (let i = 0; i < r.length; i++) {
            const xv = xMode === "time" ? (s.x[i] - x0) / 60 : s.x[i];
            if (Number.isFinite(xv) && Number.isFinite(r[i])) {
              m.set(xv, r[i]);
            }
          }
          return m;
        })
      : [];

    const xs = Array.from(xSet).sort((a, b) => a - b);
    const allIntSteps = xMode === "step" && xs.every((v) => Math.abs(v - Math.round(v)) < 1e-6);
    const data: uPlot.AlignedData = [
      xs,
      ...rawMaps.map((m) => xs.map((x) => (m.has(x) ? m.get(x)! : null))),
      ...mainMaps.map((m) => xs.map((x) => (m.has(x) ? m.get(x)! : null))),
    ];
    return { xs, data, rawOffset: rawMaps.length, normSeries, allIntSteps };
  }, [series, xMode, showRawGhost]);

  const alignedRef = useRef(aligned);
  alignedRef.current = aligned;

  const seriesRef = useRef(series);
  seriesRef.current = series;

  const showPoints = aligned.xs.length <= 24;
  const hasData = aligned.xs.length > 0;
  const structureKey = useMemo(
    () =>
      JSON.stringify({
        inView,
        hasData,
        xMode,
        showRawGhost,
        effectiveLog,
        dark,
        syncKey,
        height,
        expanded,
        meta: series.map((s) => [s.runId, s.label, s.color, Boolean(s.isLive)]),
      }),
    [inView, hasData, showPoints, xMode, showRawGhost, effectiveLog, dark, syncKey, height, expanded, series]
  );

  // Clear stale cross-chart hover when switching xMode (step <-> time)
  useEffect(() => {
    hoverXRef.current = null;
    isDirectHoverRef.current = false;
    directCursorTopRef.current = undefined;
    if (!expanded) clearHover(syncKey, null);
  }, [xMode, syncKey, expanded]);

  // Structural mount / rebuild only when options or series composition change
  useEffect(() => {
    const el = containerRef.current;
    const curAligned = alignedRef.current;
    const curSeries = seriesRef.current;
    if (!inView || !el || curAligned.xs.length === 0) return;

    const width = Math.max(260, el.clientWidth);
    const gridColor = dark ? "rgba(255,255,255,0.06)" : "rgba(9,9,11,0.06)";
    const axisColor = "#71717a";

    const getEffectiveFocus = () => externalHighlightRef.current || localNearestRef.current;

    const uSeries: uPlot.Series[] = [{}];
    if (showRawGhost) {
      for (const s of curSeries) {
        uSeries.push({
          label: `${s.label} (raw)`,
          stroke: () => {
            const foc = getEffectiveFocus();
            const a = foc ? (foc === s.runId ? 0.30 : 0.06) : dark ? 0.22 : 0.20;
            return hexWithAlpha(s.color, a);
          },
          width: 1,
          spanGaps: true,
          points: { show: false },
        });
      }
    }
    for (const s of curSeries) {
      uSeries.push({
        label: s.label,
        stroke: () => {
          const foc = getEffectiveFocus();
          if (foc) {
            return foc === s.runId ? s.color : hexWithAlpha(s.color, 0.18);
          }
          return s.color;
        },
        width: s.isLive ? (expanded ? 2.5 : 2.2) : expanded ? 2 : 1.75,
        spanGaps: true,
        points: {
          show: showPoints,
          size: s.isLive ? 4.5 : 3.5,
          fill: s.color,
        },
      });
    }

    const drawWBEmphasis = (u: uPlot) => {
      const ctx = u.ctx;
      const curS = seriesRef.current;
      const curA = alignedRef.current;
      if (curA.xs.length === 0) return;
      const foc = getEffectiveFocus();
      const dpr = window.devicePixelRatio || 1;

      ctx.save();
      ctx.beginPath();
      ctx.rect(u.bbox.left, u.bbox.top, u.bbox.width, u.bbox.height);
      ctx.clip();

      // 1. Re-draw highlighted/focused curve ON TOP with W&B-style bold stroke + subtle halo glow
      if (foc) {
        const sIdx = curS.findIndex((s) => s.runId === foc);
        if (sIdx >= 0) {
          const s = curS[sIdx];
          const ns = curA.normSeries[sIdx];
          if (ns && ns.xs.length > 0) {
            ctx.beginPath();
            let started = false;
            for (let i = 0; i < ns.xs.length; i++) {
              const px = u.valToPos(ns.xs[i], "x", true);
              const py = u.valToPos(ns.ys[i], "y", true);
              if (!Number.isFinite(px) || !Number.isFinite(py)) continue;
              if (!started) {
                ctx.moveTo(px, py);
                started = true;
              } else {
                ctx.lineTo(px, py);
              }
            }
            if (started) {
              ctx.lineJoin = "round";
              ctx.lineCap = "round";
              ctx.strokeStyle = hexWithAlpha(s.color, darkRef.current ? 0.35 : 0.25);
              ctx.lineWidth = 6 * dpr;
              ctx.stroke();

              ctx.strokeStyle = s.color;
              ctx.lineWidth = (expanded ? 2.8 : 2.6) * dpr;
              ctx.stroke();
            }
          }
        }
      }

      // 2. Draw W&B-style live endpoint beacon (outer halo + crisp core dot) for any running (isLive) curve
      curS.forEach((s, sIdx) => {
        if (!s.isLive) return;
        const ns = curA.normSeries[sIdx];
        if (!ns || ns.xs.length === 0) return;
        const lastIdx = ns.xs.length - 1;
        const px = u.valToPos(ns.xs[lastIdx], "x", true);
        const py = u.valToPos(ns.ys[lastIdx], "y", true);
        if (!Number.isFinite(px) || !Number.isFinite(py)) return;
        const dimmed = Boolean(foc && foc !== s.runId);
        const alpha = dimmed ? 0.25 : 1.0;

        ctx.beginPath();
        ctx.arc(px, py, 7.5 * dpr, 0, Math.PI * 2);
        ctx.fillStyle = hexWithAlpha(s.color, 0.22 * alpha);
        ctx.fill();

        ctx.beginPath();
        ctx.arc(px, py, 3.6 * dpr, 0, Math.PI * 2);
        ctx.fillStyle = dimmed ? hexWithAlpha(s.color, 0.4) : s.color;
        ctx.fill();
        ctx.lineWidth = 1.4 * dpr;
        ctx.strokeStyle = darkRef.current ? "#09090b" : "#ffffff";
        ctx.stroke();
      });

      // 3. Draw X-only vertical crosshair at exact synced step/time + curve intersection markers
      const xVal = hoverXRef.current;
      const xMin = u.scales.x.min;
      const xMax = u.scales.x.max;
      if (
        xVal !== null &&
        xMin !== undefined &&
        xMax !== undefined &&
        Number.isFinite(xVal) &&
        xVal >= xMin - 1e-6 &&
        xVal <= xMax + 1e-6
      ) {
        const px = u.valToPos(xVal, "x", true);
        if (Number.isFinite(px) && px >= u.bbox.left - 1 && px <= u.bbox.left + u.bbox.width + 1) {
          const lineX = Math.round(px) + 0.5;
          ctx.beginPath();
          ctx.setLineDash([4 * dpr, 3 * dpr]);
          ctx.lineWidth = 1 * dpr;
          ctx.strokeStyle = isDirectHoverRef.current
            ? darkRef.current
              ? "rgba(244,244,245,0.55)"
              : "rgba(9,9,11,0.48)"
            : darkRef.current
              ? "rgba(212,212,216,0.38)"
              : "rgba(39,39,42,0.32)";
          ctx.moveTo(lineX, u.bbox.top);
          ctx.lineTo(lineX, u.bbox.top + u.bbox.height);
          ctx.stroke();
          ctx.setLineDash([]);

          // Draw intersection dots on every curve that covers xVal
          curS.forEach((s, sIdx) => {
            const ns = curA.normSeries[sIdx];
            if (!ns) return;
            const ev = evalSeriesAtX(ns.xs, ns.ys, xVal);
            if (!ev) return;
            const py = u.valToPos(ev.val, "y", true);
            if (!Number.isFinite(py)) return;
            const isEmph = foc === s.runId;
            const dimmed = Boolean(foc && foc !== s.runId);
            const r = (isEmph ? 4.4 : dimmed ? 2.6 : 3.4) * dpr;

            ctx.beginPath();
            ctx.arc(px, py, r, 0, Math.PI * 2);
            ctx.fillStyle = dimmed ? hexWithAlpha(s.color, 0.35) : s.color;
            ctx.fill();
            ctx.lineWidth = 1.5 * dpr;
            ctx.strokeStyle = darkRef.current ? "#09090b" : "#ffffff";
            ctx.stroke();
          });
        }
      }

      ctx.restore();
    };

    const opts: uPlot.Options = {
      width,
      height,
      padding: [10, 14, 0, 0],
      legend: { show: false },
      cursor: {
        // Own X-only vertical crosshair + intersection dots + synced tooltips;
        // keep drag-to-zoom enabled without uPlot's Y crosshair or pixel-sync interference.
        x: false,
        y: false,
        drag: { x: true, y: false },
        points: { show: false },
      },
      scales: {
        x: { time: false },
        y: effectiveLog
          ? { distr: 3, log: 10 }
          : {
              auto: true,
              range: (_u, min, max) => {
                if (!Number.isFinite(min) || !Number.isFinite(max)) return [0, 1];
                if (Math.abs(max - min) < 1e-12) {
                  const pad = Math.max(Math.abs(min) * 0.1, 0.05);
                  return [min - pad, max + pad];
                }
                const pad = (max - min) * 0.08;
                return [min - pad, max + pad];
              },
            },
      },
      axes: [
        {
          stroke: axisColor,
          font: "10px 'JetBrains Mono', monospace",
          grid: { stroke: gridColor, width: 1 },
          ticks: { stroke: gridColor, width: 1, size: 4 },
          values: (_u, vals) => vals.map((v) => (xMode === "time" ? `${v.toFixed(1)}m` : String(Math.round(v)))),
        },
        {
          stroke: axisColor,
          font: "10px 'JetBrains Mono', monospace",
          size: 56,
          grid: { stroke: gridColor, width: 1 },
          ticks: { stroke: gridColor, width: 1, size: 4 },
          values: (_u, vals) => vals.map((v) => fmtNum(v, 3)),
        },
      ],
      series: uSeries,
      hooks: {
        draw: [drawWBEmphasis],
        setScale: [
          (u, key) => {
            const xsNow = alignedRef.current.xs;
            if (key === "x" && xsNow.length > 1) {
              const min = u.scales.x.min ?? xsNow[0];
              const max = u.scales.x.max ?? xsNow[xsNow.length - 1];
              setZoomed(min > xsNow[0] + 1e-6 || max < xsNow[xsNow.length - 1] - 1e-6);
              if (hoverXRef.current !== null) {
                applyHoverRef.current?.(hoverXRef.current, isDirectHoverRef.current, directCursorTopRef.current);
              }
            }
          },
        ],
      },
    };

    const plot = new uPlot(opts, curAligned.data, el);
    plotRef.current = plot;

    const applyHover = (xVal: number | null, isDirect: boolean, cursorTop?: number) => {
      hoverXRef.current = xVal;
      isDirectHoverRef.current = isDirect;
      directCursorTopRef.current = isDirect ? cursorTop : undefined;
      if (!isDirect && localNearestRef.current !== null) {
        localNearestRef.current = null;
      }

      const curS = seriesRef.current;
      const curA = alignedRef.current;
      const tip = tooltipRef.current;

      // Skip canvas & tooltip work for synced charts scrolled completely out of viewport
      if (!isDirect && xVal !== null && cardRef.current) {
        const cr = cardRef.current.getBoundingClientRect();
        if (cr.bottom < -80 || cr.top > window.innerHeight + 80) {
          if (tip) tip.style.display = "none";
          return;
        }
      }

      const xMin = plot.scales.x.min;
      const xMax = plot.scales.x.max;
      const inRange =
        xVal !== null &&
        xMin !== undefined &&
        xMax !== undefined &&
        Number.isFinite(xVal) &&
        xVal >= xMin - 1e-6 &&
        xVal <= xMax + 1e-6;

      // Evaluate series values at synced xVal for this chart's floating tooltip
      const rows: { s: ChartSeriesInput; val: number; exact: boolean }[] = [];
      if (inRange) {
        curS.forEach((s, sIdx) => {
          const ns = curA.normSeries[sIdx];
          const ev = ns ? evalSeriesAtX(ns.xs, ns.ys, xVal!) : null;
          if (ev) {
            rows.push({ s, val: ev.val, exact: ev.exact });
          }
        });
      }

      // Redraw canvas vertical line + intersection dots + nearest-curve emphasis
      plot.redraw(false);

      // Update floating hover readout on EVERY chart (both directly hovered and synced siblings)
      if (!tip) return;
      if (!inRange || rows.length === 0) {
        tip.style.display = "none";
        return;
      }

      const xPx = plot.valToPos(xVal!, "x", false);
      if (!Number.isFinite(xPx)) {
        tip.style.display = "none";
        return;
      }

      const foc = getEffectiveFocus();
      rows.sort((a, b) => {
        const aTop = a.s.runId === foc ? 1 : 0;
        const bTop = b.s.runId === foc ? 1 : 0;
        if (aTop !== bTop) return bTop - aTop;
        return b.val - a.val;
      });

      const maxRows = expanded ? 8 : 6;
      const hiddenCount = Math.max(0, rows.length - maxRows);
      const xLabel = formatXLabel(xVal!, xModeRef.current);

      const htmlRows = rows
        .slice(0, maxRows)
        .map(({ s, val }) => {
          const isEmph = !foc || foc === s.runId;
          const liveTag = s.isLive
            ? '<span style="color:var(--accent-emerald);font-size:9px;font-weight:600;margin-left:3px;">LIVE</span>'
            : "";
          return `<div style="display:flex;align-items:center;justify-content:space-between;gap:8px;opacity:${isEmph ? 1 : 0.45};font-weight:${foc === s.runId ? 600 : 400};line-height:1.35;">
            <span style="display:flex;align-items:center;gap:5px;min-width:0;">
              <span style="width:6px;height:6px;border-radius:1.5px;background:${escapeHtml(safeCssColor(s.color))};flex-shrink:0;"></span>
              <span style="overflow:hidden;text-overflow:ellipsis;white-space:nowrap;max-width:132px;">${escapeHtml(s.label)}</span>${liveTag}
            </span>
            <span class="mono" style="flex-shrink:0;">${fmtNum(val, 4)}</span>
          </div>`;
        })
        .join("");

      const moreHtml =
        hiddenCount > 0
          ? `<div class="mono" style="font-size:10px;color:var(--ink-muted);margin-top:2px;">+${hiddenCount} more</div>`
          : "";

      tip.innerHTML = `<div class="mono" style="font-size:10px;color:var(--ink-muted);margin-bottom:3px;border-bottom:1px solid var(--border-subtle);padding-bottom:2px;">${escapeHtml(xLabel)}</div><div style="display:flex;flex-direction:column;gap:1px;font-size:11px;">${htmlRows}${moreHtml}</div>`;
      tip.style.display = "block";

      const plotLeft = plot.over.offsetLeft;
      const plotTop = plot.over.offsetTop;
      const plotW = el.clientWidth;
      const plotH = plot.over.clientHeight || height;
      const tipW = tip.offsetWidth || 180;
      const tipH = tip.offsetHeight || 56;
      const anchorX = plotLeft + xPx;
      const gap = isDirect ? 14 : 10;

      const leftPx =
        anchorX + gap + tipW > plotW - 4
          ? Math.max(4, anchorX - gap - tipW)
          : anchorX + gap;

      const topPx =
        isDirect && cursorTop !== undefined && Number.isFinite(cursorTop)
          ? Math.max(plotTop + 4, Math.min(plotTop + plotH - tipH - 4, plotTop + cursorTop - 14))
          : plotTop + 6;

      tip.style.transform = `translate3d(${Math.round(leftPx)}px, ${Math.round(topPx)}px, 0)`;
    };

    applyHoverRef.current = applyHover;

    const over = plot.over;

    const onMouseMove = (e: MouseEvent) => {
      // Hide floating overlay while drag-zooming with primary mouse button pressed
      if (e.buttons & 1) {
        if (tooltipRef.current) tooltipRef.current.style.display = "none";
        return;
      }
      const rect = over.getBoundingClientRect();
      const mx = e.clientX - rect.left;
      const my = e.clientY - rect.top;
      if (mx < 0 || mx > rect.width || my < 0 || my > rect.height) {
        localNearestRef.current = null;
        applyHover(null, false);
        if (!expanded) clearHover(syncKey, chartId);
        return;
      }

      const curA = alignedRef.current;
      const curS = seriesRef.current;
      const rawX = plot.posToVal(mx, "x");
      if (!Number.isFinite(rawX)) return;

      // Resolve exact step/time X value: snap to nearby recorded point, otherwise exact cursor X
      let xVal = rawX;
      if (curA.xs.length > 0) {
        const hi = lowerBound(curA.xs, rawX);
        let nearIdx = Math.min(hi, curA.xs.length - 1);
        if (hi > 0 && Math.abs(curA.xs[hi - 1] - rawX) <= Math.abs(curA.xs[nearIdx] - rawX)) {
          nearIdx = hi - 1;
        }
        const nearX = curA.xs[nearIdx];
        const nearPx = plot.valToPos(nearX, "x", false);
        const snapPx = xModeRef.current === "step" ? 12 : 6;
        if (Number.isFinite(nearPx) && Math.abs(nearPx - mx) <= snapPx) {
          xVal = nearX;
        } else if (curA.allIntSteps) {
          xVal = Math.round(rawX);
        }
      }

      // Compute visually nearest curve using true 2D pixel distance to polyline segments
      localNearestRef.current = findNearestSeries(plot, curS, curA.normSeries, mx, my, 32);

      // Update hovered chart synchronously (0ms lag) and broadcast exact xVal to all sibling charts
      applyHover(xVal, true, my);
      if (!expanded) {
        publishHover(syncKey, { sourceId: chartId, xVal, xMode: xModeRef.current });
      }
    };

    const onMouseLeave = () => {
      localNearestRef.current = null;
      applyHover(null, false);
      if (!expanded) {
        clearHover(syncKey, chartId);
      }
    };

    over.addEventListener("mousemove", onMouseMove);
    over.addEventListener("mouseleave", onMouseLeave);

    const unsubSync = expanded
      ? null
      : subscribeHover(syncKey, chartId, (state) => {
          if (state.xVal === null || state.xMode !== xModeRef.current) {
            applyHover(null, false);
          } else {
            applyHover(state.xVal, false);
          }
        });

    const ro = new ResizeObserver((entries) => {
      const w = Math.max(260, Math.floor(entries[0].contentRect.width));
      plot.setSize({ width: w, height });
      if (hoverXRef.current !== null) {
        applyHover(hoverXRef.current, isDirectHoverRef.current, directCursorTopRef.current);
      }
    });
    ro.observe(el);

    return () => {
      unsubSync?.();
      applyHoverRef.current = null;
      over.removeEventListener("mousemove", onMouseMove);
      over.removeEventListener("mouseleave", onMouseLeave);
      ro.disconnect();
      plot.destroy();
      plotRef.current = null;
    };
  }, [structureKey, chartId]);

  // Smooth in-place canvas data update (no DOM teardown, preserves user zoom)
  useEffect(() => {
    if (plotRef.current && aligned.xs.length > 0) {
      plotRef.current.setData(aligned.data, !zoomedRef.current);
      if (hoverXRef.current !== null) {
        applyHoverRef.current?.(hoverXRef.current, isDirectHoverRef.current, directCursorTopRef.current);
      }
    }
  }, [aligned]);

  // Fast canvas-only redraw when highlighted/focused run changes (zero rebuild!)
  useEffect(() => {
    if (plotRef.current) {
      if (hoverXRef.current !== null) {
        applyHoverRef.current?.(hoverXRef.current, isDirectHoverRef.current, directCursorTopRef.current);
      } else {
        plotRef.current.redraw(false);
      }
    }
  }, [activeHighlight]);

  function resetZoom() {
    if (plotRef.current && aligned.xs.length > 1) {
      plotRef.current.setScale("x", { min: aligned.xs[0], max: aligned.xs[aligned.xs.length - 1] });
      setZoomed(false);
    }
  }

  return (
    <>
      <div
        ref={cardRef}
        className={`surface-panel flex flex-col p-3.5 transition-colors ${
          pinned ? "border-[var(--accent-amber)]/50" : "hover:border-[var(--border-strong)]"
        }`}
      >
        <div className="mb-1.5 flex items-center justify-between gap-2">
          <div className="min-w-0">
            <div className="mono truncate text-[13px] font-medium text-[var(--ink-primary)]" title={title}>
              {title}
            </div>
            {subtitle && <div className="text-[11px] text-[var(--ink-muted)] truncate">{subtitle}</div>}
          </div>
          <div className="flex items-center gap-1 shrink-0">
            {zoomed && (
              <button type="button" onClick={resetZoom} title="Reset zoom" className="btn-ghost btn-icon-sm">
                <RotateCcw className="h-3 w-3" />
              </button>
            )}
            <button
              type="button"
              onClick={() => canLog && setLogScale((v) => !v)}
              disabled={!canLog}
              data-active={effectiveLog ? "true" : "false"}
              aria-pressed={effectiveLog}
              title={canLog ? "Toggle log10 Y axis" : "Log scale requires all positive values"}
              className="btn-ghost btn-sm mono"
            >
              LOG
            </button>
            {onTogglePin && !expanded && (
              <button
                type="button"
                onClick={onTogglePin}
                data-active={pinned ? "true" : "false"}
                title={pinned ? "Unpin chart" : "Pin chart to top"}
                className="btn-ghost btn-icon-sm"
              >
                <Pin className={`h-3 w-3 ${pinned ? "text-[var(--accent-amber)]" : ""}`} />
              </button>
            )}
            {!expanded && (
              <button type="button" onClick={() => setModalOpen(true)} title="Expand chart" className="btn-ghost btn-icon-sm">
                <Maximize2 className="h-3 w-3" />
              </button>
            )}
          </div>
        </div>

        {aligned.xs.length === 0 ? (
          <div className="flex items-center justify-center text-[12px] text-[var(--ink-muted)]" style={{ height }}>
            No numeric points in selected runs
          </div>
        ) : (
          <div className="relative w-full" style={{ minHeight: height }}>
            <div ref={containerRef} className="w-full" style={{ minHeight: height }} />
            <div
              ref={tooltipRef}
              data-chart-tooltip="true"
              style={{ display: "none" }}
              className="pointer-events-none absolute left-0 top-0 z-20 min-w-[164px] max-w-[244px] rounded-[5px] border border-[var(--border-strong)] bg-[var(--bg-elevated)]/95 px-2 py-1.5 shadow-xl backdrop-blur-xs"
            />
          </div>
        )}

        {/* Interactive W&B-Style Legend: hover highlights curve, click locks focus */}
        <div className="mt-2 flex flex-wrap items-center gap-x-2.5 gap-y-1 border-t border-[var(--border-subtle)] pt-2">
          {series.map((s) => {
            const latestVal = s.y.length > 0 ? s.y[s.y.length - 1] : null;
            const isEmph = !activeHighlight || activeHighlight === s.runId;
            const isFocused = focusedRunId === s.runId;
            return (
              <button
                key={s.runId}
                type="button"
                onMouseEnter={() => onHoverRunRef.current?.(s.runId)}
                onMouseLeave={() => onHoverRunRef.current?.(null)}
                onClick={() => onFocusRun?.(isFocused ? null : s.runId)}
                title={isFocused ? "Click to clear curve focus" : "Click to focus this curve across charts"}
                className={`inline-flex h-5 items-center gap-1.5 rounded-[3px] px-1.5 text-[11px] min-w-0 transition-opacity cursor-pointer ${
                  isFocused
                    ? "bg-[var(--bg-active)] ring-1 ring-[var(--border-strong)]"
                    : "hover:bg-[var(--bg-hover)]"
                }`}
                style={{ opacity: isEmph ? 1 : 0.35 }}
              >
                <span className="status-dot" style={{ background: s.color }} />
                <span className={`truncate max-w-[130px] ${isFocused ? "font-semibold text-[var(--ink-primary)]" : "text-[var(--ink-secondary)]"}`}>
                  {s.label}
                </span>
                {s.isLive && (
                  <span className="inline-block h-1.5 w-1.5 rounded-full bg-[var(--accent-emerald)] animate-pulse shrink-0" title="Live running" />
                )}
                <span className="mono font-medium text-[var(--ink-primary)]">
                  {fmtNum(latestVal, 4)}
                </span>
              </button>
            );
          })}
        </div>
      </div>

      {/* Fullscreen Chart Modal with Stats Table */}
      {modalOpen && (
        <div
          className="fixed inset-0 z-50 flex items-center justify-center bg-black/65 backdrop-blur-[2px] p-6"
          onClick={() => setModalOpen(false)}
        >
          <div
            role="dialog" aria-modal="true" aria-label={title} className="w-full max-w-[1040px] overflow-hidden rounded-[6px] border border-[var(--border-strong)] bg-[var(--bg-elevated)] shadow-2xl"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="flex items-center justify-between border-b border-[var(--border-subtle)] px-4 py-3">
              <div>
                <div className="mono text-[14px] font-semibold">{title}</div>
                {subtitle && <div className="text-[11px] text-[var(--ink-muted)]">{subtitle}</div>}
              </div>
              <button type="button" onClick={() => setModalOpen(false)} aria-label="Close expanded chart" className="btn-ghost btn-icon-sm">
                <X className="h-4 w-4" />
              </button>
            </div>
            <div className="p-4 space-y-4">
              <UPlotChart
                title={title}
                subtitle={subtitle}
                series={series}
                xMode={xMode}
                showRawGhost={showRawGhost}
                dark={dark}
                height={380}
                expanded
                highlightedRunId={highlightedRunId}
                focusedRunId={focusedRunId}
                onHoverRun={onHoverRun}
                onFocusRun={onFocusRun}
              />
              <div className="surface-panel overflow-x-auto">
                <table className="w-full border-collapse text-left">
                  <thead>
                    <tr className="border-b border-[var(--border-subtle)] bg-[var(--bg-rail)]/70 text-[11px] uppercase tracking-wider text-[var(--ink-muted)]">
                      <th className="px-3 py-2">Run</th>
                      <th className="px-3 py-2 text-right">Points</th>
                      <th className="px-3 py-2 text-right">Latest</th>
                      <th className="px-3 py-2 text-right">Min</th>
                      <th className="px-3 py-2 text-right">Max</th>
                      <th className="px-3 py-2 text-right">Mean</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-[var(--border-subtle)] mono text-[12px]">
                    {series.map((s) => {
                      const vals = s.y.filter((v) => Number.isFinite(v));
                      const min = vals.length ? Math.min(...vals) : null;
                      const max = vals.length ? Math.max(...vals) : null;
                      const mean = vals.length ? vals.reduce((a, b) => a + b, 0) / vals.length : null;
                      return (
                        <tr
                          key={s.runId}
                          onMouseEnter={() => onHoverRun?.(s.runId)}
                          onMouseLeave={() => onHoverRun?.(null)}
                          onClick={() => onFocusRun?.(focusedRunId === s.runId ? null : s.runId)}
                          className={`cursor-pointer transition-colors ${focusedRunId === s.runId ? "bg-[var(--bg-active)]" : "hover:bg-[var(--bg-hover)]"}`}
                        >
                          <td className="px-3 py-2 flex items-center gap-2 font-sans">
                            <span className="status-dot" style={{ background: s.color }} />
                            <span className="mono">{s.label}</span>
                            {s.isLive && (
                              <span className="rounded-[2px] bg-[var(--accent-emerald)]/15 px-1 py-0.5 text-[10px] font-semibold uppercase text-[var(--accent-emerald)]">
                                LIVE
                              </span>
                            )}
                          </td>
                          <td className="px-3 py-2 text-right text-[var(--ink-muted)]">{vals.length}</td>
                          <td className="px-3 py-2 text-right font-medium">{fmtNum(vals[vals.length - 1], 4)}</td>
                          <td className="px-3 py-2 text-right">{fmtNum(min, 4)}</td>
                          <td className="px-3 py-2 text-right">{fmtNum(max, 4)}</td>
                          <td className="px-3 py-2 text-right">{fmtNum(mean, 4)}</td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            </div>
          </div>
        </div>
      )}
    </>
  );
}

export const UPlotChart = memo(UPlotChartInner);
