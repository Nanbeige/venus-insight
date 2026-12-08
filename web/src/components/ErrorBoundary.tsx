import React from "react";

interface Props {
  children: React.ReactNode;
  compact?: boolean;
  label?: string;
}

interface State {
  error: Error | null;
}

export class ErrorBoundary extends React.Component<Props, State> {
  state: State = { error: null };

  static getDerivedStateFromError(error: Error): State {
    return { error };
  }

  componentDidCatch(error: Error) {
    console.error("[Venus Insight ErrorBoundary]", error);
  }

  render() {
    if (!this.state.error) return this.props.children;
    if (this.props.compact) {
      return (
        <div className="surface-panel flex items-center justify-between gap-3 p-3 text-[12px] text-[var(--ink-muted)]">
          <span className="truncate">
            Failed to render {this.props.label || "panel"}: {this.state.error.message}
          </span>
          <button
            type="button"
            onClick={() => this.setState({ error: null })}
            className="btn-outline btn-sm shrink-0"
          >
            Retry
          </button>
        </div>
      );
    }
    return (
      <div className="flex h-full items-center justify-center p-8">
        <div className="surface-panel max-w-[460px] p-5 space-y-3">
          <div className="text-[14px] font-semibold text-[var(--ink-primary)]">
            Something went wrong rendering this view
          </div>
          <div className="mono text-[12px] text-[var(--ink-muted)] break-words">
            {this.state.error.message}
          </div>
          <div className="flex items-center gap-2 pt-1">
            <button
              type="button"
              onClick={() => this.setState({ error: null })}
              className="btn-primary"
            >
              Try again
            </button>
            <button
              type="button"
              onClick={() => window.location.reload()}
              className="btn-outline"
            >
              Reload page
            </button>
          </div>
        </div>
      </div>
    );
  }
}
