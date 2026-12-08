export function fmtInt(n: number | null | undefined): string {
  if (n === null || n === undefined || !Number.isFinite(n)) return "—";
  const rounded = Math.round(n);
  try {
    return new Intl.NumberFormat("en-US").format(rounded);
  } catch {
    return String(rounded).replace(/\B(?=(\d{3})+(?!\d))/g, ",");
  }
}

export function modelBasename(modelPath: string | null | undefined): string {
  if (!modelPath) return "";
  const cleaned = modelPath.replace(/\/+$/, "");
  const parts = cleaned.split("/");
  return parts[parts.length - 1] || cleaned;
}

export function isMacPlatform(): boolean {
  if (typeof navigator === "undefined") return false;
  return /Mac|iPhone|iPad|iPod/i.test(navigator.platform || navigator.userAgent || "");
}
