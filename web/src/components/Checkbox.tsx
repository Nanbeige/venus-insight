import { Check, Minus } from "lucide-react";

interface CheckboxProps {
  checked: boolean;
  indeterminate?: boolean;
  disabled?: boolean;
  ariaLabel?: string;
  onChange: () => void;
}

export function Checkbox({ checked, indeterminate = false, disabled = false, ariaLabel, onChange }: CheckboxProps) {
  const isActive = checked || indeterminate;
  return (
    <button
      type="button"
      role="checkbox"
      aria-checked={indeterminate ? "mixed" : checked}
      aria-label={ariaLabel}
      disabled={disabled}
      onClick={(e) => {
        e.stopPropagation();
        if (!disabled) onChange();
      }}
      className={`inline-flex h-[15px] w-[15px] shrink-0 items-center justify-center rounded-[3px] border transition-all focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[var(--ink-secondary)]/40 ${
        disabled ? "opacity-35 cursor-not-allowed" : "cursor-pointer"
      } ${
        isActive
          ? "border-[var(--btn-primary-bg)] bg-[var(--btn-primary-bg)] text-[var(--btn-primary-fg)]"
          : "border-[var(--border-strong)] bg-[var(--bg-surface)] text-transparent hover:border-[var(--ink-secondary)] hover:bg-[var(--bg-hover)]"
      }`}
    >
      {indeterminate ? (
        <Minus className="h-[11px] w-[11px]" strokeWidth={2.75} />
      ) : checked ? (
        <Check className="h-[11px] w-[11px]" strokeWidth={2.75} />
      ) : null}
    </button>
  );
}
