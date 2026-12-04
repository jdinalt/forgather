// LaTeX math in the webui's markdown surfaces.
//
// Parsing is client-side (remark-math: GitHub's `$...$` inline and
// `$$...$$` display syntax, plus fenced ```math blocks); rendering is
// server-side (POST /api/math/render, ziamath -> SVG; see
// tools/forgather_server/math_render.py). Every formula mounted in the
// same tick is sent in one batched request and the result is cached by
// content, so a page with hundreds of formulas costs one round trip and a
// re-render costs none.
//
// The SVG draws with fill="currentColor" and is sized in em, so it follows
// the surrounding text colour and font size with no CSS involvement.
//
// Usage:
//   <ReactMarkdown
//     remarkPlugins={[remarkGfm, ...remarkMathPlugins]}
//     components={withMath(components)}
//   >

import { useEffect, useReducer } from "react";
import type { Components } from "react-markdown";
import remarkMath from "remark-math";

import { api, MathRenderResult } from "./api";

// ---------------------------------------------------------------------------
// Parsing
// ---------------------------------------------------------------------------

/** Undo inline math whose closing `$` is followed by a digit.
 *
 *  remark-math pairs dollar signs the way code spans pair backticks, so
 *  prose like "costs $5 and $10" would parse "5 and " as a formula.
 *  GitHub and MdChef refuse a closing `$` followed by a digit; this
 *  restores the source text for those nodes. */
function remarkMathDigitGuard() {
  return (tree: any, file: any) => {
    const source = String(file ?? "");
    const walk = (node: any) => {
      const children = node?.children;
      if (!Array.isArray(children)) return;
      for (let i = 0; i < children.length; i++) {
        const child = children[i];
        if (child?.type === "inlineMath") {
          const start = child.position?.start?.offset;
          const end = child.position?.end?.offset;
          if (
            typeof start === "number" &&
            typeof end === "number" &&
            /[0-9]/.test(source.charAt(end))
          ) {
            children[i] = { type: "text", value: source.slice(start, end) };
          }
        } else {
          walk(child);
        }
      }
    };
    walk(tree);
  };
}

/** Add to `remarkPlugins` (after remark-gfm). */
export const remarkMathPlugins = [remarkMath, remarkMathDigitGuard];

// ---------------------------------------------------------------------------
// Batched, cached rendering
// ---------------------------------------------------------------------------

interface Entry {
  tex: string;
  display: boolean;
  result?: MathRenderResult;
  /** Set when the request itself failed (network, old server): the next
   *  mount retries instead of showing a stale error forever. */
  transient?: boolean;
  listeners: Set<() => void>;
}

const MAX_BATCH = 1000; // matches routes/math.py
const MAX_ENTRIES = 5000;

const entries = new Map<string, Entry>();
let queue: string[] = [];
let flushTimer: ReturnType<typeof setTimeout> | null = null;

function keyOf(tex: string, display: boolean): string {
  return (display ? "D" : "I") + "\0" + tex;
}

function prune() {
  if (entries.size <= MAX_ENTRIES) return;
  for (const [k, e] of entries) {
    if (e.result && e.listeners.size === 0) entries.delete(k);
    if (entries.size <= MAX_ENTRIES / 2) break;
  }
}

function scheduleFlush() {
  if (flushTimer !== null) return;
  // A short delay rather than a microtask: coalesces a whole page's
  // formulas, and a streaming chat's per-token partial formulas.
  flushTimer = setTimeout(flush, 30);
}

function settle(key: string, result: MathRenderResult, transient = false) {
  const e = entries.get(key);
  if (!e) return;
  e.result = result;
  e.transient = transient;
  for (const fn of e.listeners) fn();
}

function flush() {
  flushTimer = null;
  const keys = queue.slice(0, MAX_BATCH);
  queue = queue.slice(MAX_BATCH);
  if (queue.length) scheduleFlush();
  const items = keys.map((k) => {
    const e = entries.get(k)!;
    return { tex: e.tex, display: e.display };
  });
  if (!items.length) return;
  api
    .renderMath(items)
    .then((results) => {
      keys.forEach((k, i) =>
        settle(k, results[i] ?? { error: "no result from server" }),
      );
    })
    .catch((err: unknown) => {
      const msg = `math rendering unavailable: ${
        err instanceof Error ? err.message : String(err)
      }`;
      keys.forEach((k) => settle(k, { error: msg }, true));
    });
}

function ensure(tex: string, display: boolean): Entry {
  const key = keyOf(tex, display);
  let e = entries.get(key);
  if (e && e.transient && e.listeners.size === 0) {
    entries.delete(key);
    e = undefined;
  }
  if (!e) {
    prune();
    e = { tex, display, listeners: new Set() };
    entries.set(key, e);
    queue.push(key);
    scheduleFlush();
  }
  return e;
}

function useMath(tex: string, display: boolean): MathRenderResult | undefined {
  const [, rerender] = useReducer((x: number) => x + 1, 0);
  const key = keyOf(tex, display);
  useEffect(() => {
    const e = ensure(tex, display);
    if (e.result && !e.transient) return;
    e.listeners.add(rerender);
    return () => {
      e.listeners.delete(rerender);
    };
    // key captures tex + display
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [key]);
  return entries.get(key)?.result;
}

// ---------------------------------------------------------------------------
// Components
// ---------------------------------------------------------------------------

export function MathFormula({ tex, display }: { tex: string; display: boolean }) {
  const result = useMath(tex, display);
  const fence = display ? "$$" : "$";
  if (result?.svg) {
    // The SVG is built by ElementTree on our own server (all author text
    // escaped, <script> refused), so it is injected as-is.
    return display ? (
      <div
        className="fg-math fg-math-display"
        dangerouslySetInnerHTML={{ __html: result.svg }}
      />
    ) : (
      <span
        className="fg-math fg-math-inline"
        dangerouslySetInnerHTML={{ __html: result.svg }}
      />
    );
  }
  if (result?.error) {
    return display ? (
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
  return display ? (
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
 *  `<pre><code class="language-math">`. Both are intercepted here;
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
        const display = !classList(node).includes("math-inline");
        return (
          <MathFormula
            tex={textOf(node).replace(/^\n+|\n+$/g, "")}
            display={display}
          />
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
