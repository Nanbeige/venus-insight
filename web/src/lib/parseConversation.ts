export type RoleKind = "system" | "user" | "assistant" | "tool";

export interface TextChunk {
  type: "text" | "code";
  content: string;
  lang?: string;
}

export type ConversationBlock =
  | {
      kind: "message";
      role: RoleKind;
      content: string;
      turnIndex?: number;
    }
  | {
      kind: "think";
      content: string;
      unclosed?: boolean;
      turnIndex?: number;
    }
  | {
      kind: "tool_call";
      name: string;
      command?: string;
      args?: Record<string, unknown>;
      raw: string;
      parseError?: boolean;
      turnIndex?: number;
    }
  | {
      kind: "tool_response";
      returncode?: number;
      output: string;
      stderr?: string;
      raw: string;
      isJson?: boolean;
      turnIndex?: number;
    };

export function splitCodeFences(text: string): TextChunk[] {
  const chunks: TextChunk[] = [];
  const re = /```([a-zA-Z0-9_+-]*)\n([\s\S]*?)```/g;
  let last = 0;
  let m: RegExpExecArray | null;
  while ((m = re.exec(text)) !== null) {
    if (m.index > last) {
      const before = text.slice(last, m.index).trim();
      if (before) chunks.push({ type: "text", content: before });
    }
    chunks.push({ type: "code", lang: m[1] || undefined, content: m[2].replace(/\n$/, "") });
    last = m.index + m[0].length;
  }
  if (last < text.length) {
    const rest = text.slice(last).trim();
    if (rest) chunks.push({ type: "text", content: rest });
  }
  return chunks.length ? chunks : [{ type: "text", content: text }];
}

function normalizeRole(raw: string): RoleKind {
  const r = raw.trim().toLowerCase();
  if (r === "system" || r === "developer") return "system";
  if (r === "user" || r === "human") return "user";
  if (r === "tool" || r === "environment" || r === "observation") return "tool";
  return "assistant";
}

function parseToolCallBody(rawBody: string): Extract<ConversationBlock, { kind: "tool_call" }> {
  const trimmed = rawBody.trim();
  try {
    const parsed = JSON.parse(trimmed);
    if (parsed && typeof parsed === "object") {
      const name = String(parsed.name || parsed.function?.name || "tool");
      let args: unknown = parsed.arguments ?? parsed.function?.arguments ?? parsed.input ?? parsed.parameters;
      if (typeof args === "string") {
        try {
          args = JSON.parse(args);
        } catch {
          // keep string
        }
      }
      if (args && typeof args === "object" && !Array.isArray(args)) {
        const rec = args as Record<string, unknown>;
        const cmdKey = ["command", "cmd", "script", "code", "bash"].find(
          (k) => typeof rec[k] === "string" && (rec[k] as string).length > 0
        );
        if (cmdKey && Object.keys(rec).length === 1) {
          return {
            kind: "tool_call",
            name,
            command: String(rec[cmdKey]),
            args: rec,
            raw: trimmed,
          };
        }
        return { kind: "tool_call", name, args: rec, raw: trimmed };
      }
      return { kind: "tool_call", name, command: typeof args === "string" ? args : undefined, raw: trimmed };
    }
  } catch {
    // Fallback regex extraction for partially escaped bash commands
    const nameMatch = trimmed.match(/"name"\s*:\s*"([^"]+)"/);
    const cmdMatch = trimmed.match(/"command"\s*:\s*"([\s\S]*)"\s*\}\s*\}?$/);
    if (nameMatch && cmdMatch) {
      const unescaped = cmdMatch[1].replace(/\\([nt"\\])/g, (_, ch: string) =>
        ch === "n" ? "\n" : ch === "t" ? "\t" : ch
      );
      return {
        kind: "tool_call",
        name: nameMatch[1],
        command: unescaped,
        raw: trimmed,
        parseError: true,
      };
    }
  }
  return { kind: "tool_call", name: "tool_call", raw: trimmed, parseError: true };
}

function parseToolResponseBody(rawBody: string): Extract<ConversationBlock, { kind: "tool_response" }> {
  const trimmed = rawBody.trim();
  try {
    const parsed = JSON.parse(trimmed);
    if (parsed && typeof parsed === "object" && !Array.isArray(parsed)) {
      const rcRaw = parsed.returncode ?? parsed.exit_code ?? parsed.exitCode ?? parsed.code;
      const returncode = typeof rcRaw === "number" ? rcRaw : undefined;
      const out =
        typeof parsed.output === "string"
          ? parsed.output
          : typeof parsed.stdout === "string"
            ? parsed.stdout
            : typeof parsed.content === "string"
              ? parsed.content
              : JSON.stringify(parsed, null, 2);
      const stderr = typeof parsed.stderr === "string" && parsed.stderr.trim() ? parsed.stderr : undefined;
      return { kind: "tool_response", returncode, output: out, stderr, raw: trimmed, isJson: true };
    }
  } catch {
    // plain text tool response
  }
  return { kind: "tool_response", output: trimmed, raw: trimmed, isJson: false };
}

function stripChatMarkers(s: string): string {
  return s
    .replace(/<\|im_end\|>/g, "")
    .replace(/<\|endoftext\|>/g, "")
    .trim();
}

export function parsePromptBlocks(prompt: string, messages?: unknown): ConversationBlock[] {
  if (Array.isArray(messages) && messages.length > 0) {
    const out: ConversationBlock[] = [];
    for (const m of messages) {
      if (!m || typeof m !== "object") continue;
      const rec = m as Record<string, unknown>;
      const role = normalizeRole(String(rec.role || "user"));
      const rawContent = rec.content;
      const content =
        typeof rawContent === "string"
          ? rawContent
          : Array.isArray(rawContent)
            ? rawContent
                .map((part) => (typeof part === "string" ? part : String((part as Record<string, unknown>)?.text || JSON.stringify(part))))
                .join("\n")
            : rawContent != null
              ? JSON.stringify(rawContent, null, 2)
              : "";
      if (content.trim()) {
        out.push({ kind: "message", role, content: content.trim() });
      }
    }
    if (out.length > 0) return out;
  }

  const text = (prompt || "").trim();
  if (!text) return [];

  // Parse <|im_start|>role\n...<|im_end|> chat template format if present
  if (text.includes("<|im_start|>")) {
    const out: ConversationBlock[] = [];
    const re = /<\|im_start\|>([a-zA-Z0-9_-]+)\s*\n([\s\S]*?)(?=<\|im_end\|>|<\|im_start\|>|$)/g;
    let m: RegExpExecArray | null;
    while ((m = re.exec(text)) !== null) {
      const role = normalizeRole(m[1]);
      const content = stripChatMarkers(m[2]);
      if (content) out.push({ kind: "message", role, content });
    }
    if (out.length > 0) return out;
  }

  return [{ kind: "message", role: "user", content: text }];
}

export function parseResponseBlocks(response: string): ConversationBlock[] {
  const raw = (response || "").trim();
  if (!raw) return [];

  const blocks: ConversationBlock[] = [];
  // Normalize <|im_start|>role\n and <|im_end|> markers while scanning structured tags
  const tokenRe =
    /<think>([\s\S]*?)(?:<\/think>|$)|<tool_call>([\s\S]*?)(?:<\/tool_call>|$)|<tool_response>([\s\S]*?)(?:<\/tool_response>|$)|<\|im_start\|>(system|user|assistant|tool)\s*\n|<\|im_end\|>/g;

  let currentRole: RoleKind = "assistant";
  let turnIndex = 0;
  let last = 0;
  let m: RegExpExecArray | null;

  const pushPlainText = (segment: string) => {
    // Strip standalone role boundary lines emitted by decoded Qwen templates (e.g. "\nuser\n" before <tool_response>, "\nassistant\n" after </tool_response>)
    const cleaned = stripChatMarkers(segment)
      .replace(/^(?:user|assistant|tool)\s*\n+/i, (match) => {
        const r = match.trim().toLowerCase();
        if (r === "assistant") {
          currentRole = "assistant";
          turnIndex += 1;
        } else if (r === "user") {
          currentRole = "user";
        }
        return "";
      })
      .replace(/\n+(?:user|assistant|tool)\s*$/i, (match) => {
        const r = match.trim().toLowerCase();
        if (r === "user") currentRole = "user";
        else if (r === "assistant") currentRole = "assistant";
        return "";
      })
      .trim();
    if (!cleaned) return;
    if (cleaned === "user" || cleaned === "assistant" || cleaned === "tool") {
      if (cleaned === "assistant") {
        currentRole = "assistant";
        turnIndex += 1;
      } else {
        currentRole = normalizeRole(cleaned);
      }
      return;
    }
    blocks.push({ kind: "message", role: currentRole, content: cleaned, turnIndex });
  };

  while ((m = tokenRe.exec(raw)) !== null) {
    if (m.index > last) {
      pushPlainText(raw.slice(last, m.index));
    }
    if (m[0].startsWith("<think>")) {
      const unclosed = !m[0].endsWith("</think>");
      const content = stripChatMarkers(m[1] || "");
      if (content || unclosed) {
        blocks.push({ kind: "think", content, unclosed, turnIndex });
      }
    } else if (m[0].startsWith("<tool_call>")) {
      blocks.push({ ...parseToolCallBody(m[2] || ""), turnIndex });
    } else if (m[0].startsWith("<tool_response>")) {
      blocks.push({ ...parseToolResponseBody(m[3] || ""), turnIndex });
      currentRole = "assistant";
    } else if (m[4]) {
      const nextRole = normalizeRole(m[4]);
      if (nextRole === "assistant" && blocks.length > 0) turnIndex += 1;
      currentRole = nextRole;
    }
    last = m.index + m[0].length;
  }

  if (last < raw.length) {
    pushPlainText(raw.slice(last));
  }

  return blocks;
}

export function cleanPreviewText(text: string | null | undefined, maxLen = 220): string {
  if (!text) return "—";
  const cleaned = text
    .replace(/<\|im_start\|>[a-zA-Z0-9_-]+\s*/g, "")
    .replace(/<\|im_end\|>/g, " ")
    .replace(/<think>[\s\S]*?<\/think>/g, "[reasoning] ")
    .replace(/<tool_call>[\s\S]*?<\/tool_call>/g, "[tool_call] ")
    .replace(/<tool_response>[\s\S]*?<\/tool_response>/g, "[tool_response] ")
    .replace(/\s+/g, " ")
    .trim();
  if (!cleaned) return "—";
  return cleaned.length > maxLen ? `${cleaned.slice(0, maxLen)}…` : cleaned;
}
