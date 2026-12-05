// Clipboard writes that also work when the webui is served over plain
// HTTP on a LAN. There `navigator.clipboard` is undefined (it needs a
// secure context), so we fall back to a hidden textarea and
// `document.execCommand("copy")`. That API is deprecated, but it is the
// only one that works in non-secure contexts, and we still ship to those.

/** Copy `text` to the clipboard. Resolves to whether it worked. */
export async function copyText(text: string): Promise<boolean> {
  if (navigator.clipboard?.writeText) {
    try {
      await navigator.clipboard.writeText(text);
      return true;
    } catch {
      // fall through to the legacy path
    }
  }
  return legacyCopyToClipboard(text);
}

/** Synchronous copy via a hidden textarea and `document.execCommand`.
 *  Returns whether the browser reported the copy as successful. */
export function legacyCopyToClipboard(text: string): boolean {
  const ta = document.createElement("textarea");
  ta.value = text;
  ta.setAttribute("readonly", "");
  ta.style.position = "fixed";
  ta.style.top = "-9999px";
  ta.style.opacity = "0";
  const prevFocus = document.activeElement as HTMLElement | null;
  document.body.appendChild(ta);
  ta.focus();
  ta.select();
  let ok = false;
  try {
    ok = document.execCommand("copy");
  } catch {
    ok = false;
  }
  document.body.removeChild(ta);
  prevFocus?.focus?.();
  return ok;
}
