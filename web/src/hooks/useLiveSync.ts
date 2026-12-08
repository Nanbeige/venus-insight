import { apiUrl } from "@/lib/basePath";
import { useCallback, useEffect, useRef, useState } from "react";
import { useQueryClient } from "@tanstack/react-query";

export type LiveConnectionStatus = "connected" | "reconnecting" | "paused" | "idle";

export interface LiveSyncState {
  liveEnabled: boolean;
  toggleLive: () => void;
  status: LiveConnectionStatus;
  liveRunDetected: boolean;
  lastUpdateAt: number | null;
  updateCount: number;
  refreshNow: () => void;
}

const LIVE_QUERY_KEYS = [
  ["runs"],
  ["metric-catalog"],
  ["metrics-compare"],
  ["rollouts"],
  ["rollout-groups"],
  ["rollout-detail"],
  ["fleet"],
  ["diagnostics"],
  ["compute"],
  ["logs"],
  ["log-facets"],
] as const;

export function useLiveSync(activeRunId: string): LiveSyncState {
  const queryClient = useQueryClient();
  const [liveEnabled, setLiveEnabled] = useState<boolean>(() => {
    const saved = localStorage.getItem("venus-insight-live");
    return saved ? saved !== "paused" : true;
  });
  const [status, setStatus] = useState<LiveConnectionStatus>(liveEnabled ? "idle" : "paused");
  const [liveRunDetected, setLiveRunDetected] = useState(false);
  const [lastUpdateAt, setLastUpdateAt] = useState<number | null>(null);
  const [updateCount, setUpdateCount] = useState(0);
  const [tabVisible, setTabVisible] = useState<boolean>(() =>
    typeof document === "undefined" ? true : document.visibilityState !== "hidden"
  );

  const lastRevRef = useRef<string | null>(null);

  useEffect(() => {
    localStorage.setItem("venus-insight-live", liveEnabled ? "on" : "paused");
  }, [liveEnabled]);

  const invalidateActive = useCallback(() => {
    for (const key of LIVE_QUERY_KEYS) {
      queryClient.invalidateQueries({ queryKey: [...key], refetchType: "active" });
    }
  }, [queryClient]);

  const refreshNow = useCallback(() => {
    invalidateActive();
    setLastUpdateAt(Date.now());
  }, [invalidateActive]);

  const toggleLive = useCallback(() => {
    setLiveEnabled((prev) => !prev);
  }, []);

  const prevLiveRef = useRef(liveEnabled);
  useEffect(() => {
    if (liveEnabled && !prevLiveRef.current) {
      invalidateActive();
    }
    prevLiveRef.current = liveEnabled;
  }, [liveEnabled, invalidateActive]);

  useEffect(() => {
    const onVis = () => {
      const vis = document.visibilityState !== "hidden";
      setTabVisible(vis);
      if (vis && liveEnabled) {
        invalidateActive();
      }
    };
    document.addEventListener("visibilitychange", onVis);
    return () => document.removeEventListener("visibilitychange", onVis);
  }, [liveEnabled, invalidateActive]);

  useEffect(() => {
    lastRevRef.current = null;
    setLiveRunDetected(false);
  }, [activeRunId]);

  useEffect(() => {
    if (!liveEnabled) {
      setStatus("paused");
      return;
    }
    if (!activeRunId || !tabVisible) {
      setStatus("idle");
      return;
    }

    let closed = false;
    let es: EventSource | null = null;
    let retryTimer: ReturnType<typeof setTimeout> | null = null;
    let retryMs = 1500;

    const connect = () => {
      if (closed) return;
      const url = apiUrl(`/api/runs/${encodeURIComponent(activeRunId)}/events/stream`);
      es = new EventSource(url);

      es.onopen = () => {
        if (closed) return;
        retryMs = 1500;
        setStatus("connected");
      };

      const handleUpdate = (ev: MessageEvent) => {
        if (closed) return;
        try {
          const data = JSON.parse(ev.data) as {
            revision?: string;
            is_live?: boolean;
          };
          setStatus("connected");
          setLiveRunDetected(Boolean(data.is_live));
          const rev = data.revision ?? null;
          if (rev && lastRevRef.current === null) {
            lastRevRef.current = rev;
            return;
          }
          if (rev && rev !== lastRevRef.current) {
            lastRevRef.current = rev;
            setLastUpdateAt(Date.now());
            setUpdateCount((c) => c + 1);
            invalidateActive();
          }
        } catch {
          // ignore non-JSON keepalive
        }
      };

      es.addEventListener("update", handleUpdate as EventListener);
      es.onmessage = handleUpdate;

      es.onerror = () => {
        if (closed) return;
        es?.close();
        es = null;
        setStatus("reconnecting");
        retryTimer = setTimeout(() => {
          retryMs = Math.min(10000, Math.round(retryMs * 1.5));
          connect();
        }, retryMs);
      };
    };

    connect();

    return () => {
      closed = true;
      if (retryTimer) clearTimeout(retryTimer);
      es?.close();
    };
  }, [activeRunId, liveEnabled, tabVisible, invalidateActive]);

  return {
    liveEnabled,
    toggleLive,
    status,
    liveRunDetected,
    lastUpdateAt,
    updateCount,
    refreshNow,
  };
}
