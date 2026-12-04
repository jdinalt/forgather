"""LaTeX math rendered to inline SVG, server-side, with ziamath.

The webui's markdown surfaces (Docs view, project Info, agent thread,
inference chat/completion) parse GitHub math syntax -- ``$...$`` inline,
``$$...$$`` display, and fenced ``math`` blocks -- and send each
formula here. ziamath is pure Python (LaTeX -> MathML via latex2mathml,
laid out against a bundled STIX Two Math font), so rendering needs no
browser library, CDN or font and is ~1-2 ms a formula.

The emitted SVG draws paths with ``fill="currentColor"`` and is sized in
``em``, so a formula follows the surrounding text colour (light and dark
themes alike) and font size with no stylesheet involvement. An inline
formula carries a ``vertical-align`` that sits it on the text baseline.

Guards: a length cap (:data:`MAX_CHARS`) and a per-formula wall-clock
budget (:data:`TIMEOUT`), enforced by rendering in a daemon thread.
Results -- successes and errors alike -- are memoized by content, so a
pathological formula is attempted once.
"""

from __future__ import annotations

import threading
import xml.etree.ElementTree as ET
from collections import OrderedDict
from dataclasses import dataclass
from hashlib import sha256
from typing import Any, Callable, Optional, TypeVar

#: Font size, in px, ziamath lays everything out at. The em values written
#: onto the SVG are ``px / BASE_SIZE``; at 12, ziamath's ``x`` is ~0.48 em,
#: the x-height of a normal UI font.
BASE_SIZE = 12.0

#: Padding ziamath leaves around the ink, in the same px units.
MARGIN = 0.5

#: Longest formula we will try. Well past any real equation.
MAX_CHARS = 5000

#: Wall-clock budget for one formula, in seconds.
TIMEOUT = 5.0

#: In-process memo cap (entries). A large document is a few hundred formulas.
CACHE_MAX = 4096

#: Longest ``aria-label`` (characters).
LABEL_MAX = 200

T = TypeVar("T")


class MathError(RuntimeError):
    """A formula that cannot be rendered."""


@dataclass(frozen=True)
class Rendered:
    """One formula's result: exactly one of *svg* / *error* is set."""

    svg: Optional[str] = None
    error: Optional[str] = None


def _fmt(value: float) -> str:
    """Trim a float to at most four decimals with no trailing zeros."""
    return f"{value:.4f}".rstrip("0").rstrip(".") or "0"


def _message(exc: BaseException) -> str:
    """A line a document author can act on.

    ziamath's parse errors often carry no message at all (an empty
    ``NoAvailableTokensError`` is what an unbalanced brace looks like),
    so fall back to saying what that usually means.
    """
    text = str(exc).strip()
    name = type(exc).__name__
    if text:
        return f"{name}: {text}"
    return (
        f"{name}: could not parse the LaTeX (unbalanced braces, or an "
        f"unsupported command?)"
    )


_LABEL_STRIP = str.maketrans({c: " " for c in "<>&\"'`"})


def _label(tex: str) -> str:
    """A screen-reader label: the source, minus anything markup-shaped.

    ElementTree escapes attributes correctly; this strips anyway because
    the SVG is injected into the page as raw markup.
    """
    text = " ".join(tex.translate(_LABEL_STRIP).split())
    if len(text) > LABEL_MAX:
        text = text[: LABEL_MAX - 1] + "…"
    return text or "math"


def _namespace_ids(root: ET.Element, prefix: str) -> None:
    """Prefix every ``id`` and the ``href`` that points at it.

    ziamath names glyph symbols after the font (``STIXTwoMathRegular_3354``),
    which would collide between formulas on one page and leave a ``<use>``
    pointing at another formula's ``<symbol>``.
    """
    xlink = "{http://www.w3.org/1999/xlink}href"
    for elem in root.iter():
        ident = elem.get("id")
        if ident:
            elem.set("id", f"{prefix}{ident}")
        for key in ("href", xlink):
            ref = elem.get(key)
            if ref and ref.startswith("#"):
                elem.set(key, f"#{prefix}{ref[1:]}")


def render_svg(tex: str, display: bool) -> str:
    """LaTeX -> a self-contained ``<svg>`` string. Raises on bad input."""
    # Imported lazily: ~40 ms plus a font parse, paid only when math is used.
    import ziamath

    latex = ziamath.Latex(
        tex,
        size=BASE_SIZE,
        color="currentColor",
        inline=not display,
        margin=MARGIN,
    )
    root = latex.svgxml()
    width_px, height_px = latex.getsize()
    # getyofst() is the bbox's lowest point relative to the baseline
    # (negative for a descender); the SVG's bottom edge sits one margin
    # below it.
    depth_px = MARGIN - latex.getyofst()

    digest = sha256(f"{display}\0{tex}".encode("utf-8")).hexdigest()[:10]
    _namespace_ids(root, f"m{digest}-")

    root.set("width", f"{_fmt((width_px + 2 * MARGIN) / BASE_SIZE)}em")
    root.set("height", f"{_fmt((height_px + 2 * MARGIN) / BASE_SIZE)}em")
    root.set("class", "fg-math-svg")
    root.set("role", "img")
    root.set("aria-label", _label(tex))
    if not display:
        # Signed formatting, not "-{depth}": a formula entirely above the
        # baseline has negative depth, and "--0.1em" is not a length.
        root.set("style", f"vertical-align:{_fmt(-depth_px / BASE_SIZE)}em")

    svg = ET.tostring(root, encoding="unicode")
    # The tree is built by ElementTree, which escapes all author text, so
    # there is no path from LaTeX to markup. Checked anyway because the
    # client injects this string unsanitized.
    if "<script" in svg.lower():
        raise MathError("refusing a math SVG containing a script element")
    return svg


def _with_timeout(fn: Callable[[], T], timeout: float) -> T:
    """Run *fn* in a daemon thread and give up on it after *timeout*.

    A wedged thread cannot be killed, but the timeout result is memoized,
    so the same formula never starts a second one.
    """
    box: dict[str, Any] = {}

    def run() -> None:
        try:
            box["value"] = fn()
        except BaseException as exc:  # noqa: BLE001 - re-raised on the caller
            box["error"] = exc

    thread = threading.Thread(target=run, name="forgather-math", daemon=True)
    thread.start()
    thread.join(timeout)
    if thread.is_alive():
        raise MathError(f"math render timed out after {timeout:.0f}s")
    if "error" in box:
        exc = box["error"]
        if isinstance(exc, MathError):
            raise exc
        raise MathError(_message(exc)) from exc
    return box["value"]  # type: ignore[no-any-return]


_cache: "OrderedDict[tuple[bool, str], Rendered]" = OrderedDict()
_lock = threading.Lock()


def render(tex: str, display: bool) -> Rendered:
    """Render (or recall) one formula. Never raises."""
    key = (display, tex)
    with _lock:
        hit = _cache.get(key)
        if hit is not None:
            _cache.move_to_end(key)
            return hit

    if len(tex) > MAX_CHARS:
        result = Rendered(
            error=f"formula is {len(tex)} characters; the limit is {MAX_CHARS}"
        )
    else:
        try:
            result = Rendered(
                svg=_with_timeout(lambda: render_svg(tex, display), TIMEOUT)
            )
        except MathError as exc:
            result = Rendered(error=str(exc))
        except Exception as exc:  # noqa: BLE001 - never fails the request
            result = Rendered(error=_message(exc))

    with _lock:
        _cache[key] = result
        while len(_cache) > CACHE_MAX:
            _cache.popitem(last=False)
    return result


def engine_version() -> Optional[str]:
    """``"ziamath 0.13"``, or ``None`` when ziamath is not importable."""
    try:
        import ziamath
    except Exception:  # noqa: BLE001
        return None
    return f"ziamath {getattr(ziamath, '__version__', '?')}"


def clear_cache() -> None:
    with _lock:
        _cache.clear()
