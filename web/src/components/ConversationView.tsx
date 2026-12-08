import { useState } from "react";
import {
  AlertTriangle,
  Bot,
  Brain,
  Check,
  CheckCircle2,
  ChevronDown,
  Copy,
  Terminal,
  User,
  Wrench,
} from "lucide-react";
import {
  parsePromptBlocks,
  parseResponseBlocks,
  splitCodeFences,
  type ConversationBlock,
} from "@/lib/parseConversation";

function SmallCopy({ text, label = "Copy" }: { text: string; label?: string }) {
  const [copied, setCopied] = useState(false);
  return (
    <button
      type="button"
      onClick={(e) => {
        e.stopPropagation();
        navigator.clipboard?.writeText(text).catch(() => {});
        setCopied(true);
        setTimeout(() => setCopied(false), 1400);
      }}
      className="btn-ghost btn-sm"
    >
      {copied ? <Check className="h-3 w-3 text-[var(--accent-emerald)]" /> : <Copy className="h-3 w-3" />}
      <span>{copied ? "Copied" : label}</span>
    </button>
  );
}

function FormattedText({ text }: { text: string }) {
  const chunks = splitCodeFences(text);
  return (
    <div className="space-y-2">
      {chunks.map((c, idx) =>
        c.type === "code" ? (
          <div key={idx} className="rounded-[4px] border border-[var(--border-subtle)] bg-[var(--bg-surface)] overflow-hidden">
            {c.lang && (
              <div className="flex items-center justify-between border-b border-[var(--border-subtle)] bg-[var(--bg-rail)]/60 px-2.5 py-1 text-[10px] mono uppercase tracking-wider text-[var(--ink-muted)]">
                <span>{c.lang}</span>
                <SmallCopy text={c.content} />
              </div>
            )}
            <pre className="mono whitespace-pre-wrap break-words p-2.5 text-[11px] leading-relaxed text-[var(--ink-primary)] max-h-[340px] overflow-y-auto">
              {c.content}
            </pre>
          </div>
        ) : (
          <div
            key={idx}
            className="whitespace-pre-wrap break-words text-[12px] font-sans leading-relaxed text-[var(--ink-primary)]"
          >
            {c.content}
          </div>
        )
      )}
    </div>
  );
}

function ThinkBlockCard({ block }: { block: Extract<ConversationBlock, { kind: "think" }> }) {
  const [open, setOpen] = useState(true);
  return (
    <div className="rounded-[4px] border border-[var(--border-subtle)] bg-[var(--bg-rail)]/40 overflow-hidden">
      <button
        type="button"
        onClick={() => setOpen((v) => !v)}
        className="flex w-full items-center justify-between px-3 py-2 text-[11px] font-medium text-[var(--ink-secondary)] hover:bg-[var(--bg-hover)] cursor-pointer"
      >
        <span className="flex items-center gap-1.5">
          <Brain className="h-3.5 w-3.5 text-[var(--accent-violet)]" />
          <span>Reasoning Trace</span>
          {block.unclosed && (
            <span className="mono text-[10px] text-[var(--accent-red)]">(unclosed / truncated)</span>
          )}
        </span>
        <span className="flex items-center gap-1.5 mono text-[11px] text-[var(--ink-muted)]">
          {block.content.length} chars
          <ChevronDown className={`h-3.5 w-3.5 transition-transform ${open ? "" : "-rotate-90"}`} />
        </span>
      </button>
      {open && (
        <pre className="whitespace-pre-wrap break-words border-t border-[var(--border-subtle)] p-3 text-[12px] text-[var(--ink-secondary)] font-sans leading-relaxed max-h-[380px] overflow-y-auto">
          {block.content}
        </pre>
      )}
    </div>
  );
}

function ToolCallCard({ block }: { block: Extract<ConversationBlock, { kind: "tool_call" }> }) {
  const [open, setOpen] = useState(true);
  const bodyText = block.command ?? (block.args ? JSON.stringify(block.args, null, 2) : block.raw);
  const lineCount = bodyText.split("\n").length;
  return (
    <div className="rounded-[4px] border border-[var(--accent-sky)]/35 bg-[var(--bg-rail)]/55 overflow-hidden">
      <div
        onClick={() => setOpen((v) => !v)}
        className="flex items-center justify-between gap-2 px-3 py-1.5 bg-[var(--accent-sky)]/8 hover:bg-[var(--accent-sky)]/12 cursor-pointer"
      >
        <div className="flex items-center gap-2 min-w-0">
          <Wrench className="h-3.5 w-3.5 text-[var(--accent-sky)] shrink-0" />
          <span className="text-[11px] font-semibold text-[var(--ink-primary)]">Tool Call</span>
          <span className="mono rounded-[3px] border border-[var(--accent-sky)]/40 bg-[var(--accent-sky)]/15 px-1.5 py-0.5 text-[10px] font-medium text-[var(--ink-primary)]">
            {block.name}
          </span>
          {block.parseError && (
            <span className="inline-flex items-center gap-1 rounded-[3px] border border-[var(--accent-amber)]/40 bg-[var(--accent-amber)]/15 px-1.5 py-0.5 text-[10px] text-[var(--accent-amber)]">
              <AlertTriangle className="h-2.5 w-2.5" />
              partial parse
            </span>
          )}
        </div>
        <div className="flex items-center gap-1.5 shrink-0">
          <span className="mono text-[10px] text-[var(--ink-muted)]">{lineCount} lines</span>
          <SmallCopy text={bodyText} />
          <ChevronDown className={`h-3.5 w-3.5 text-[var(--ink-muted)] transition-transform ${open ? "" : "-rotate-90"}`} />
        </div>
      </div>
      {open && (
        <pre className="mono whitespace-pre-wrap break-words border-t border-[var(--border-subtle)] bg-[var(--bg-surface)] p-2.5 text-[11px] leading-relaxed text-[var(--ink-primary)] max-h-[340px] overflow-y-auto">
          {bodyText}
        </pre>
      )}
    </div>
  );
}

function ToolResponseCard({ block }: { block: Extract<ConversationBlock, { kind: "tool_response" }> }) {
  const [open, setOpen] = useState(true);
  const ok = block.returncode === undefined || block.returncode === 0;
  const hasOut = block.output.trim().length > 0 || Boolean(block.stderr);
  return (
    <div className="rounded-[4px] border border-[var(--border-subtle)] bg-[var(--bg-rail)]/45 overflow-hidden">
      <div
        onClick={() => setOpen((v) => !v)}
        className="flex items-center justify-between gap-2 px-3 py-1.5 hover:bg-[var(--bg-hover)] cursor-pointer"
      >
        <div className="flex items-center gap-2 min-w-0">
          <Terminal className="h-3.5 w-3.5 text-[var(--ink-muted)] shrink-0" />
          <span className="text-[11px] font-medium text-[var(--ink-secondary)]">Tool Output</span>
          {block.returncode !== undefined && (
            <span
              className={`mono inline-flex items-center gap-1 rounded-[3px] border px-1.5 py-0.5 text-[10px] ${
                ok
                  ? "border-[var(--accent-emerald)]/35 bg-[var(--accent-emerald)]/15 text-[var(--accent-emerald-ink)]"
                  : "border-[var(--accent-red)]/35 bg-[var(--accent-red)]/15 text-[var(--accent-red-ink)]"
              }`}
            >
              {ok ? <CheckCircle2 className="h-2.5 w-2.5" /> : <AlertTriangle className="h-2.5 w-2.5" />}
              exit {block.returncode}
            </span>
          )}
        </div>
        <div className="flex items-center gap-1.5 shrink-0">
          {hasOut && <SmallCopy text={[block.output, block.stderr].filter(Boolean).join("\n")} />}
          <ChevronDown className={`h-3.5 w-3.5 text-[var(--ink-muted)] transition-transform ${open ? "" : "-rotate-90"}`} />
        </div>
      </div>
      {open && (
        <div className="border-t border-[var(--border-subtle)] bg-[var(--bg-canvas)] p-2.5">
          {hasOut ? (
            <div className="space-y-2">
              {block.output.trim().length > 0 && (
                <pre className="mono whitespace-pre-wrap break-words text-[11px] leading-relaxed text-[var(--ink-secondary)] max-h-[260px] overflow-y-auto">
                  {block.output}
                </pre>
              )}
              {block.stderr && (
                <pre className="mono whitespace-pre-wrap break-words rounded-[3px] border border-[var(--accent-red)]/30 bg-[var(--accent-red)]/10 p-2 text-[11px] text-[var(--accent-red-ink)] max-h-[200px] overflow-y-auto">
                  {block.stderr}
                </pre>
              )}
            </div>
          ) : (
            <span className="mono text-[11px] italic text-[var(--ink-muted)]">(empty output)</span>
          )}
        </div>
      )}
    </div>
  );
}

function MessageCard({ block, defaultOpen = true }: { block: Extract<ConversationBlock, { kind: "message" }>; defaultOpen?: boolean }) {
  const [open, setOpen] = useState(defaultOpen);
  const isSystem = block.role === "system";
  const isUser = block.role === "user";
  const roleLabel =
    block.role === "system" ? "System" : block.role === "user" ? "User" : block.role === "tool" ? "Tool" : "Assistant";

  return (
    <div className="rounded-[4px] border border-[var(--border-subtle)] bg-[var(--bg-canvas)] overflow-hidden">
      <div
        onClick={() => isSystem && setOpen((v) => !v)}
        className={`flex items-center justify-between gap-2 px-3 py-1.5 border-b border-[var(--border-subtle)] bg-[var(--bg-rail)]/45 ${
          isSystem ? "cursor-pointer hover:bg-[var(--bg-hover)]" : ""
        }`}
      >
        <div className="flex items-center gap-1.5 text-[11px] font-medium text-[var(--ink-secondary)]">
          {isUser || isSystem ? (
            <User className="h-3.5 w-3.5 text-[var(--ink-muted)]" />
          ) : (
            <Bot className="h-3.5 w-3.5 text-[var(--accent-emerald)]" />
          )}
          <span>{roleLabel}</span>
          {block.turnIndex !== undefined && block.turnIndex > 0 && block.role === "assistant" && (
            <span className="mono text-[10px] text-[var(--ink-muted)]">· Turn {block.turnIndex + 1}</span>
          )}
        </div>
        <div className="flex items-center gap-1.5">
          <SmallCopy text={block.content} />
          {isSystem && (
            <ChevronDown className={`h-3.5 w-3.5 text-[var(--ink-muted)] transition-transform ${open ? "" : "-rotate-90"}`} />
          )}
        </div>
      </div>
      {open && (
        <div className="p-3">
          <FormattedText text={block.content} />
        </div>
      )}
    </div>
  );
}

export function ConversationBlocksView({
  prompt,
  response,
  messages,
  segments,
}: {
  prompt: string;
  response: string;
  messages?: unknown;
  segments?: Record<string, unknown>[];
}) {
  const [rawMode, setRawMode] = useState(false);
  const [activeSeg, setActiveSeg] = useState<number>(-1); // -1 = All segments combined when >1
  const segList = Array.isArray(segments) && segments.length > 1 ? segments : null;
  const effectivePrompt =
    segList && activeSeg >= 0 && segList[activeSeg]
      ? String(segList[activeSeg].prompt || prompt)
      : segList && segList[0]
        ? String(segList[0].prompt || prompt)
        : prompt;
  const effectiveResponse =
    segList && activeSeg >= 0 && segList[activeSeg]
      ? String(segList[activeSeg].response || "")
      : segList
        ? segList.map((seg) => String(seg.response || "")).filter(Boolean).join("\n\n")
        : response;
  const effectiveMessages =
    segList && activeSeg >= 0 && segList[activeSeg]
      ? segList[activeSeg].messages
      : segList && segList[0]
        ? (segList[0].messages ?? messages)
        : messages;

  const promptBlocks = parsePromptBlocks(effectivePrompt, effectiveMessages);
  const responseBlocks = parseResponseBlocks(effectiveResponse);
  const toolCallCount = responseBlocks.filter((b) => b.kind === "tool_call").length;
  const toolRespCount = responseBlocks.filter((b) => b.kind === "tool_response").length;

  return (
    <div className="space-y-4">
      {/* Mode switch bar */}
      <div className="flex items-center justify-between gap-2">
        <div className="flex items-center gap-2 text-[11px] text-[var(--ink-muted)]">
          <span className="uppercase tracking-wider text-[10px]">Conversation</span>
          {toolCallCount > 0 && (
            <span className="mono rounded-[3px] border border-[var(--border-subtle)] bg-[var(--bg-rail)]/60 px-1.5 py-0.5 text-[10px]">
              {toolCallCount} tool call{toolCallCount > 1 ? "s" : ""}
              {toolRespCount > 0 ? ` · ${toolRespCount} output${toolRespCount > 1 ? "s" : ""}` : ""}
            </span>
          )}
        </div>
        <div className="inline-flex rounded-[4px] border border-[var(--border-subtle)] bg-[var(--bg-rail)]/60 p-0.5 text-[11px]">
          <button
            type="button"
            onClick={() => setRawMode(false)}
            className={`px-2 py-0.5 rounded-[3px] cursor-pointer transition-colors ${
              !rawMode ? "bg-[var(--bg-surface)] text-[var(--ink-primary)] font-medium shadow-xs" : "text-[var(--ink-muted)] hover:text-[var(--ink-primary)]"
            }`}
          >
            Parsed
          </button>
          <button
            type="button"
            onClick={() => setRawMode(true)}
            className={`px-2 py-0.5 rounded-[3px] cursor-pointer transition-colors ${
              rawMode ? "bg-[var(--bg-surface)] text-[var(--ink-primary)] font-medium shadow-xs" : "text-[var(--ink-muted)] hover:text-[var(--ink-primary)]"
            }`}
          >
            Raw
          </button>
        </div>
      </div>

      {segList && (
        <div className="flex flex-wrap items-center gap-1.5 rounded-[4px] border border-[var(--border-subtle)] bg-[var(--bg-rail)]/45 px-2.5 py-1.5 text-[11px]">
          <span className="text-[10px] uppercase tracking-wider text-[var(--ink-muted)] mr-1">
            Segments ({segList.length})
          </span>
          <button
            type="button"
            onClick={() => setActiveSeg(-1)}
            className={`mono px-2 py-0.5 rounded-[3px] cursor-pointer transition-colors ${
              activeSeg === -1
                ? "bg-[var(--bg-surface)] text-[var(--ink-primary)] font-medium border border-[var(--border-subtle)]"
                : "text-[var(--ink-muted)] hover:text-[var(--ink-primary)]"
            }`}
          >
            All
          </button>
          {segList.map((seg, idx) => (
            <button
              key={idx}
              type="button"
              onClick={() => setActiveSeg(idx)}
              className={`mono px-2 py-0.5 rounded-[3px] cursor-pointer transition-colors ${
                activeSeg === idx
                  ? "bg-[var(--bg-surface)] text-[var(--ink-primary)] font-medium border border-[var(--border-subtle)]"
                  : "text-[var(--ink-muted)] hover:text-[var(--ink-primary)]"
              }`}
            >
              S{idx + 1} ({Number(seg.response_tokens ?? 0)}t)
            </button>
          ))}
        </div>
      )}

      {rawMode ? (
        <div className="space-y-3">
          <div>
            <div className="flex items-center justify-between mb-1">
              <span className="text-[10px] uppercase tracking-wider text-[var(--ink-muted)]">Prompt (Raw)</span>
              <SmallCopy text={effectivePrompt} />
            </div>
            <pre className="whitespace-pre-wrap break-words rounded-[4px] border border-[var(--border-subtle)] bg-[var(--bg-rail)]/45 p-3 text-[12px] font-mono leading-relaxed max-h-[360px] overflow-y-auto">
              {effectivePrompt || "—"}
            </pre>
          </div>
          <div>
            <div className="flex items-center justify-between mb-1">
              <span className="text-[10px] uppercase tracking-wider text-[var(--ink-muted)]">Response (Raw)</span>
              <SmallCopy text={effectiveResponse} />
            </div>
            <pre className="whitespace-pre-wrap break-words rounded-[4px] border border-[var(--border-subtle)] bg-[var(--bg-canvas)] p-3 text-[12px] font-mono leading-relaxed max-h-[520px] overflow-y-auto">
              {effectiveResponse || "—"}
            </pre>
          </div>
        </div>
      ) : (
        <div className="space-y-4">
          {/* Prompt / Request */}
          <div className="space-y-2">
            <div className="flex items-center justify-between">
              <span className="text-[10px] uppercase tracking-wider text-[var(--ink-muted)]">Request / Prompt</span>
              <SmallCopy text={effectivePrompt} />
            </div>
            {promptBlocks.length === 0 ? (
              <div className="rounded-[4px] border border-[var(--border-subtle)] bg-[var(--bg-rail)]/45 p-3 text-[12px] text-[var(--ink-muted)]">—</div>
            ) : (
              promptBlocks.map((b, idx) =>
                b.kind === "message" ? (
                  <MessageCard key={`p-${activeSeg}-${b.role}-${idx}`} block={b} defaultOpen={b.role !== "system"} />
                ) : null
              )
            )}
          </div>

          {/* Response / Multi-turn Trace */}
          <div className="space-y-2">
            <div className="flex items-center justify-between">
              <span className="text-[10px] uppercase tracking-wider text-[var(--ink-muted)]">Response</span>
              <SmallCopy text={effectiveResponse} />
            </div>
            {responseBlocks.length === 0 ? (
              <div className="rounded-[4px] border border-[var(--border-subtle)] bg-[var(--bg-canvas)] p-3 text-[12px] text-[var(--ink-muted)]">—</div>
            ) : (
              responseBlocks.map((b, idx) => {
                if (b.kind === "think") return <ThinkBlockCard key={`r-${activeSeg}-${b.kind}-${idx}`} block={b} />;
                if (b.kind === "tool_call") return <ToolCallCard key={`r-${activeSeg}-${b.kind}-${idx}`} block={b} />;
                if (b.kind === "tool_response") return <ToolResponseCard key={`r-${activeSeg}-${b.kind}-${idx}`} block={b} />;
                return <MessageCard key={`r-${activeSeg}-${b.kind}-${idx}`} block={b} />;
              })
            )}
          </div>
        </div>
      )}
    </div>
  );
}
