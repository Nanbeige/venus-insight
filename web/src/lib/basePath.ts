declare global {
  interface Window {
    __VENUS_BASE_PATH__?: string;
  }
}

const KNOWN_ROUTES = ["/metrics", "/rollouts", "/timeline", "/fleet", "/logs"];
const SAFE_BASE_PATH_RE = /^\/[A-Za-z0-9._~/-]*$/;

function sanitizeBasePath(candidate: string): string {
  const trimmed = candidate.replace(/\/+$/, "");
  if (!trimmed) return "";
  if (
    !trimmed.startsWith("/") ||
    trimmed.startsWith("//") ||
    trimmed.includes("//") ||
    trimmed.includes("\\") ||
    trimmed.includes("..") ||
    !SAFE_BASE_PATH_RE.test(trimmed)
  ) {
    return "";
  }
  return trimmed;
}

function computeBasePath(): string {
  if (typeof window === "undefined") return "";
  if (typeof window.__VENUS_BASE_PATH__ === "string") {
    return sanitizeBasePath(window.__VENUS_BASE_PATH__);
  }
  const raw = window.location.pathname || "/";
  if (
    !raw.startsWith("/") ||
    raw.startsWith("//") ||
    raw.includes("//") ||
    raw.includes("\\") ||
    raw.includes("..")
  ) {
    return "";
  }
  const pathname = raw.length > 1 ? raw.replace(/\/+$/, "") : raw;
  const route = KNOWN_ROUTES.find((r) => pathname === r || pathname.endsWith(r));
  const base = route ? pathname.slice(0, -route.length) : pathname === "/" ? "" : pathname;
  return sanitizeBasePath(base);
}

export const BASE_PATH = computeBasePath();

export function apiUrl(path: string): string {
  const clean = path.startsWith("/") ? path : `/${path}`;
  return `${BASE_PATH}${clean}`;
}
