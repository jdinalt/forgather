// Fenced code blocks in the webui's markdown surfaces.
//
// - Syntax highlighting: `rehypeCodeHighlight` (rehype-highlight /
//   highlight.js, client-side, no network). Only fences that name a
//   language are highlighted; untagged fences stay plain. Token colours
//   live in styles.css (`.hljs-*`) and follow the VS Code Dark+ palette
//   the Monaco editor uses, so a snippet looks the same in a README and
//   in the editor.
// - A "Copy" button in the block's upper-right corner.
// - Selection kept inside the block: a drag that starts in a code block
//   cannot spill into the surrounding prose (see `CodeBlock`).
//
// Usage (compose with withMath, which must be outermost so math fences
// are still intercepted):
//
//   <ReactMarkdown
//     remarkPlugins={MD_REMARK_PLUGINS}
//     rehypePlugins={MD_REHYPE_PLUGINS}
//     components={withMath(withCodeBlocks(components))}
//   >

import { useCallback, useEffect, useRef, useState } from "react";
import type { Components } from "react-markdown";
import rehypeHighlight from "rehype-highlight";
import { common } from "lowlight";
import django from "highlight.js/lib/languages/django";
import dockerfile from "highlight.js/lib/languages/dockerfile";

import { copyText } from "./clipboard";
import { withMath } from "./markdown-math";

/** rehype-highlight configured for this webui. */
export const rehypeCodeHighlight: [typeof rehypeHighlight, any] = [
  rehypeHighlight,
  {
    languages: { ...common, django, dockerfile },
    // Forgather templates are Jinja; highlight.js's django grammar covers
    // the `{{ }}` / `{% %}` / `{# #}` syntax.
    aliases: { django: ["jinja", "jinja2", "j2"] },
    // ```math fences are rendered by markdown-math, never highlighted.
    plainText: ["math", "text", "plain", "txt"],
  },
];

const BODY_SELECTING_CLASS = "md-code-selecting";
const BLOCK_SELECTING_ATTR = "data-selecting";

/** A fenced code block: the `<pre>` plus a Copy button.
 *
 *  Keeping a drag selection inside the block: while the mouse button is
 *  held after a press inside a code block, the body gets
 *  `md-code-selecting`, which turns `user-select` off everywhere except
 *  that block (styles.css). Without it, overshooting the block's top or
 *  left edge by a pixel extends the selection into the paragraph above. */
export function CodeBlock(props: React.ComponentProps<"pre"> & { node?: unknown }) {
  const { node: _node, children, ...rest } = props;
  const wrapRef = useRef<HTMLDivElement>(null);
  const preRef = useRef<HTMLPreElement>(null);
  const [copied, setCopied] = useState<"ok" | "fail" | null>(null);
  const resetTimer = useRef<ReturnType<typeof setTimeout> | null>(null);

  useEffect(
    () => () => {
      if (resetTimer.current) clearTimeout(resetTimer.current);
    },
    [],
  );

  const onCopy = useCallback(async () => {
    const text = (preRef.current?.textContent ?? "").replace(/\n$/, "");
    const ok = await copyText(text);
    setCopied(ok ? "ok" : "fail");
    if (resetTimer.current) clearTimeout(resetTimer.current);
    resetTimer.current = setTimeout(() => setCopied(null), 1500);
  }, []);

  const onMouseDown = useCallback((e: React.MouseEvent) => {
    if (e.button !== 0) return;
    const wrap = wrapRef.current;
    if (!wrap) return;
    wrap.setAttribute(BLOCK_SELECTING_ATTR, "");
    document.body.classList.add(BODY_SELECTING_CLASS);
    const end = () => {
      wrap.removeAttribute(BLOCK_SELECTING_ATTR);
      document.body.classList.remove(BODY_SELECTING_CLASS);
      window.removeEventListener("mouseup", end, true);
      window.removeEventListener("blur", end);
    };
    window.addEventListener("mouseup", end, true);
    window.addEventListener("blur", end);
  }, []);

  return (
    <div className="md-code-block" ref={wrapRef}>
      <pre {...rest} ref={preRef} onMouseDown={onMouseDown}>
        {children}
      </pre>
      <button
        type="button"
        className={"md-code-copy" + (copied ? ` ${copied}` : "")}
        onClick={onCopy}
        title="Copy to clipboard"
        aria-label="Copy code to clipboard"
      >
        {copied === "ok" ? "Copied" : copied === "fail" ? "Copy failed" : "Copy"}
      </button>
    </div>
  );
}

/** Wrap a react-markdown `components` map so fenced code blocks render as
 *  `CodeBlock`. A caller-supplied `pre` takes precedence. */
export function withCodeBlocks(components: Components = {}): Components {
  if (components.pre) return components;
  return { ...components, pre: CodeBlock as Components["pre"] };
}

/** Default `components` (math + code blocks) for surfaces that have none
 *  of their own. */
export const defaultMarkdownComponents: Components = withMath(withCodeBlocks());

/** Return a function with a stable identity that always calls the latest
 *  `fn`. For callbacks used inside a memoized react-markdown `components`
 *  map: if the map's identity changes, react-markdown sees new component
 *  types, remounts every link / code block / image, and any text
 *  selection in the document is lost. */
export function useLatestCallback<A extends unknown[], R>(
  fn: ((...args: A) => R) | undefined,
): ((...args: A) => R | undefined) | undefined {
  const ref = useRef(fn);
  ref.current = fn;
  const stable = useCallback((...args: A) => ref.current?.(...args), []);
  return fn ? stable : undefined;
}
