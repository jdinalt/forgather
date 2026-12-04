// LaTeX math in the webui's markdown surfaces.
//
// Parsing is client-side (remark-math: `$...$` inline, `$$...$$` display,
// fenced ```math blocks); rendering is server-side (POST /api/math/render,
// ziamath -> SVG; see tools/forgather_server/math_render.py). Every formula
// mounted in the same tick is sent in one batched request and the result is
// cached by content, so a page with hundreds of formulas costs one round
// trip and a re-render costs none.
//
// The SVG draws with fill="currentColor" and is sized in em, so it follows
// the surrounding text colour and font size with no CSS involvement.
//
// Usage:
//   <ReactMarkdown
//     remarkPlugins={[remarkGfm, ...remarkMathPlugins]}
//     components={withMath(components)}
//   >

import { useCallback, useRef, useSyncExternalStore } from "react";
import type { Components } from "react-markdown";
import remarkMath from "remark-math";

import { api, MathRenderResult } from "./api";

// ---------------------------------------------------------------------------
// Parsing
// ---------------------------------------------------------------------------

const DISPLAY_INLINE_CLASS = "math-display-inline";

/** Apply GitHub's dollar rules on top of remark-math, and promote `$$`.
 *
 *  remark-math pairs dollar signs the way code spans pair backticks, so
 *  prose like "costs $5 and $10" or "set $HOME and $PATH" would become a
 *  formula. Like GitHub (and pandoc), a single-`$` formula must not start
 *  or end with whitespace, and no formula may close on a `$` followed by
 *  a digit. A pair that breaks a rule is turned back into ordinary
 *  markdown (re-parsed, so `**bold**` or links inside it still work).
 *
 *  remark-math also only treats `$$` as display math when the fences sit
 *  on their own lines; `$$E=mc^2$$` alone in a paragraph becomes a display
 *  block here, and `$$...$$` inside a sentence renders display-style in
 *  line. */
function remarkMathRules(this: any) {
  const processor = this;

  const reparse = (raw: string, fence: string): any[] => {
    const inner = raw.slice(fence.length, raw.length - fence.length);
    const lead = /^\s*/.exec(inner)![0];
    const trail = inner.length > lead.length ? /\s*$/.exec(inner)![0] : "";
    const core = inner.slice(lead.length, inner.length - trail.length);
    const text = (value: string) => ({ type: "text", value });
    if (!core) return [text(raw)];
    try {
      const root = processor.parse(core);
      const kids = root?.children ?? [];
      if (kids.length === 1 && kids[0].type === "paragraph") {
        // Nested math in the re-parse has no usable source offsets; keep
        // it as text rather than guessing.
        const flatten = (nodes: any[]): any[] =>
          nodes.map((n) =>
            n.type === "inlineMath"
              ? text(String(n.value ?? ""))
              : Array.isArray(n.children)
                ? { ...n, children: flatten(n.children) }
                : n,
          );
        return [
          text(fence + lead),
          ...flatten(kids[0].children),
          text(trail + fence),
        ];
      }
    } catch {
      // fall through
    }
    return [text(raw)];
  };

  const displayBlock = (value: string, position: unknown) => ({
    type: "math",
    value,
    position,
    data: {
      hName: "pre",
      hChildren: [
        {
          type: "element",
          tagName: "code",
          properties: { className: ["language-math", "math-display"] },
          children: [{ type: "text", value }],
        },
      ],
    },
  });

  return (tree: any, file: any) => {
    const source = String(file ?? "");
    const walk = (node: any) => {
      const children = node?.children;
      if (!Array.isArray(children)) return;
      for (let i = 0; i < children.length; i++) {
        const child = children[i];
        if (child?.type !== "inlineMath") {
          walk(child);
          // A paragraph that is nothing but one `$$...$$` is a display block.
          if (
            child?.type === "paragraph" &&
            child.children?.length === 1 &&
            child.children[0].type === "inlineMath" &&
            child.children[0].data?.[DISPLAY_INLINE_CLASS]
          ) {
            const m = child.children[0];
            children[i] = displayBlock(String(m.value ?? ""), child.position);
          }
          continue;
        }
        const start = child.position?.start?.offset;
        const end = child.position?.end?.offset;
        if (typeof start !== "number" || typeof end !== "number") continue;
        const raw = source.slice(start, end);
        const fence = /^\$+/.exec(raw)?.[0] ?? "$";
        const inner = raw.slice(fence.length, raw.length - fence.length);
        const digitAfter = /[0-9]/.test(source.charAt(end));
        const spaced = fence.length === 1 && (/^\s/.test(inner) || /\s$/.test(inner));
        if (digitAfter || spaced) {
          const repl = reparse(raw, fence);
          children.splice(i, 1, ...repl);
          i += repl.length - 1;
          continue;
        }
        if (fence.length >= 2) {
          child.data = child.data ?? {};
          child.data[DISPLAY_INLINE_CLASS] = true;
          child.data.hProperties = {
            ...(child.data.hProperties ?? {}),
            className: ["language-math", "math-inline", DISPLAY_INLINE_CLASS],
          };
        }
      }
    };
    walk(tree);
  };
}

/** Add to `remarkPlugins` (after remark-gfm). */
export const remarkMathPlugins = [remarkMath, remarkMathRules];

// ---------------------------------------------------------------------------
// Batched, cached rendering
// ---------------------------------------------------------------------------

interface Entry {
  tex: string;
  display: boolean;
  result?: MathRenderResult;
  /** The last request failed for a reason other than the formula (network,
   *  server busy or restarting): retried while still on screen. */
  transient?: boolean;
  retries: number;
  queued: boolean;
  listeners: Set<() => void>;
}

const MAX_BATCH = 1000; // matches routes/math.py
const MAX_ENTRIES = 3000;
const MAX_BYTES = 32 * 1024 * 1024;
const RETRY_DELAYS_MS = [2000, 5000, 15000];

const entries = new Map<string, Entry>();
let cacheBytes = 0;
let queue: string[] = [];
let flushTimer: ReturnType<typeof setTimeout> | null = null;

function keyOf(tex: string, display: boolean): string {
  return (display ? "D" : "I") + "\0" + tex;
}

function sizeOf(e: Entry): number {
  return (e.result?.svg?.length ?? 0) + (e.result?.error?.length ?? 0);
}

function prune() {
  if (entries.size <= MAX_ENTRIES && cacheBytes <= MAX_BYTES) return;
  // Map iterates oldest first. Never evict anything on screen.
  for (const [k, e] of entries) {
    if (e.listeners.size === 0 && !e.queued) {
      cacheBytes -= sizeOf(e);
      entries.delete(k);
    }
    if (entries.size <= MAX_ENTRIES / 2 && cacheBytes <= MAX_BYTES / 2) break;
  }
}

function scheduleFlush() {
  if (flushTimer !== null) return;
  // A short delay rather than a microtask: coalesces a whole page's
  // formulas, and a streaming chat's per-token partial formulas.
  flushTimer = setTimeout(flush, 30);
}

function enqueue(key: string, e: Entry) {
  if (e.queued) return;
  e.queued = true;
  queue.push(key);
  scheduleFlush();
}

function settle(key: string, result: MathRenderResult, transient: boolean) {
  const e = entries.get(key);
  if (!e) return;
  cacheBytes -= sizeOf(e);
  e.result = result;
  e.transient = transient;
  cacheBytes += sizeOf(e);
  if (transient && e.listeners.size && e.retries < RETRY_DELAYS_MS.length) {
    const delay = RETRY_DELAYS_MS[e.retries++];
    setTimeout(() => {
      if (entries.get(key) === e && e.listeners.size) enqueue(key, e);
    }, delay);
  }
  for (const fn of e.listeners) fn();
  prune();
}

function flush() {
  flushTimer = null;
  // Formulas that left the screen before their turn (e.g. a streaming
  // message's partials) are not worth a render.
  const live: string[] = [];
  for (const k of queue) {
    const e = entries.get(k);
    if (!e) continue;
    e.queued = false;
    if (e.listeners.size) live.push(k);
    else if (!e.result) entries.delete(k);
  }
  queue = live.slice(MAX_BATCH);
  for (const k of queue) entries.get(k)!.queued = true;
  if (queue.length) scheduleFlush();
  const keys = live.slice(0, MAX_BATCH);
  if (!keys.length) return;
  const items = keys.map((k) => {
    const e = entries.get(k)!;
    return { tex: e.tex, display: e.display };
  });
  api
    .renderMath(items)
    .then((results) => {
      keys.forEach((k, i) => {
        const r = results[i] ?? { error: "no result from server", retryable: true };
        settle(k, r, !!r.retryable);
      });
    })
    .catch((err: unknown) => {
      const msg = `math rendering unavailable: ${
        err instanceof Error ? err.message : String(err)
      }`;
      keys.forEach((k) => settle(k, { error: msg }, true));
    });
}

function subscribe(tex: string, display: boolean, fn: () => void): () => void {
  const key = keyOf(tex, display);
  let e = entries.get(key);
  if (e && e.transient && e.listeners.size === 0) {
    // A fresh mount of something that failed transiently: try again.
    e.retries = 0;
    enqueue(key, e);
  }
  if (!e) {
    e = { tex, display, retries: 0, queued: false, listeners: new Set() };
    entries.set(key, e);
    enqueue(key, e);
  }
  e.listeners.add(fn);
  const entry = e;
  return () => {
    entry.listeners.delete(fn);
  };
}

function useMath(tex: string, display: boolean): MathRenderResult | undefined {
  const key = keyOf(tex, display);
  const sub = useCallback(
    (fn: () => void) => subscribe(tex, display, fn),
    // key captures tex + display
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [key],
  );
  const snap = () => entries.get(key)?.result;
  return useSyncExternalStore(sub, snap, snap);
}

// ---------------------------------------------------------------------------
// Components
// ---------------------------------------------------------------------------

type MathMode = "inline" | "display-inline" | "block";

export function MathFormula({ tex, mode }: { tex: string; mode: MathMode }) {
  const display = mode !== "inline";
  const result = useMath(tex, display);
  // While a changed formula (e.g. one still streaming in) is pending, keep
  // showing the last good rendering instead of flashing the source.
  const lastSvg = useRef<string | null>(null);
  if (result?.svg) lastSvg.current = result.svg;
  if (!tex.trim()) return null;

  const svg = result?.svg ?? (result ? null : lastSvg.current);
  const fence = mode === "inline" ? "$" : "$$";
  if (svg) {
    // The SVG is built and allowlisted by our own server (math_worker.py),
    // so it is injected as-is.
    return mode === "block" ? (
      <div
        className="fg-math fg-math-display"
        dangerouslySetInnerHTML={{ __html: svg }}
      />
    ) : (
      <span
        className="fg-math fg-math-inline"
        dangerouslySetInnerHTML={{ __html: svg }}
      />
    );
  }
  if (result?.error) {
    return mode === "block" ? (
      <div className="fg-math fg-math-display fg-math-failed">
        <div className="fg-math-error-head">math error: {result.error}</div>
        <pre className="fg-math-source">{`${fence}${tex}${fence}`}</pre>
      </div>
    ) : (
      <code className="fg-math-error" title={result.error}>
        {`${fence}${tex}${fence}`}
      </code>
    );
  }
  // Pending: show the source, dimmed, so nothing jumps far when it lands.
  return mode === "block" ? (
    <div className="fg-math fg-math-display fg-math-pending">{tex}</div>
  ) : (
    <span className="fg-math fg-math-pending">{tex}</span>
  );
}

function classList(node: any): string[] {
  const cls = node?.properties?.className;
  return Array.isArray(cls) ? cls.map(String) : cls ? [String(cls)] : [];
}

function textOf(node: any): string {
  if (!node) return "";
  if (node.type === "text") return String(node.value ?? "");
  return (node.children ?? []).map(textOf).join("");
}

function isMathCode(node: any): boolean {
  return node?.tagName === "code" && classList(node).includes("language-math");
}

/** Wrap a react-markdown `components` map so math renders as SVG.
 *
 *  remark-math emits `<code class="language-math math-inline">` for
 *  inline math and `<pre><code class="language-math math-display">` for
 *  display math; a fenced ```math block arrives as
 *  `<pre><code class="language-math">`. All are intercepted here;
 *  anything else falls through to the caller's `code`/`pre` (or the
 *  default element). */
export function withMath(components: Components = {}): Components {
  const Code = components.code;
  const Pre = components.pre;
  return {
    ...components,
    code(props) {
      const { node } = props as any;
      if (isMathCode(node)) {
        const cls = classList(node);
        const mode: MathMode = !cls.includes("math-inline")
          ? "block"
          : cls.includes(DISPLAY_INLINE_CLASS)
            ? "display-inline"
            : "inline";
        return (
          <MathFormula tex={textOf(node).replace(/^\n+|\n+$/g, "")} mode={mode} />
        );
      }
      if (Code) {
        const C = Code as any;
        return <C {...(props as any)} />;
      }
      const { node: _n, ...rest } = props as any;
      return <code {...rest} />;
    },
    pre(props) {
      const { node, children } = props as any;
      const only = (node?.children ?? []).filter(
        (c: any) => !(c.type === "text" && !String(c.value).trim()),
      );
      if (only.length === 1 && isMathCode(only[0])) return <>{children}</>;
      if (Pre) {
        const P = Pre as any;
        return <P {...(props as any)} />;
      }
      const { node: _n, ...rest } = props as any;
      return <pre {...rest} />;
    },
  };
}

/** Default `components` for surfaces that have none of their own. */
export const mathComponents: Components = withMath();
