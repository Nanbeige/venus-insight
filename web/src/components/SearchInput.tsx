import { Search, X } from "lucide-react";

interface SearchInputProps {
  value: string;
  onChange: (value: string) => void;
  placeholder?: string;
  className?: string;
  autoFocus?: boolean;
}

export function SearchInput({ value, onChange, placeholder = "Search…", className = "", autoFocus = false }: SearchInputProps) {
  return (
    <div
      className={`flex h-[28px] items-center gap-2 rounded-[4px] border border-[var(--border-strong)] bg-[var(--bg-surface)] px-2.5 transition-colors focus-within:border-[var(--ink-secondary)] focus-within:shadow-[0_0_0_2px_color-mix(in_oklab,var(--ink-primary)_10%,transparent)] ${className}`}
    >
      <Search className="h-3.5 w-3.5 shrink-0 text-[var(--ink-muted)] pointer-events-none" />
      <input
        autoFocus={autoFocus}
        value={value}
        onChange={(e) => onChange(e.target.value)}
        placeholder={placeholder}
        className="min-w-0 flex-1 bg-transparent text-[12px] text-[var(--ink-primary)] outline-none placeholder:text-[var(--ink-muted)]"
      />
      {value && (
        <button
          type="button"
          aria-label="Clear search"
          onClick={() => onChange("")}
          className="flex h-4 w-4 shrink-0 items-center justify-center rounded-[2px] text-[var(--ink-muted)] hover:bg-[var(--bg-hover)] hover:text-[var(--ink-primary)] cursor-pointer"
        >
          <X className="h-3 w-3" />
        </button>
      )}
    </div>
  );
}
