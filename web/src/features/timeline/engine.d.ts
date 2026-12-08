export interface TimelineHandle {
  destroy(): void;
  setTheme(dark: boolean): void;
}
export interface MountTimelineOptions {
  runId: string;
  apiRoot: string;
  dark: boolean;
  navigate?: (path: string) => void;
}
export function mountTimeline(root: HTMLElement, options: MountTimelineOptions): TimelineHandle;
