"""Math render worker: LaTeX -> sanitized inline SVG, one formula per line.

Run as ``python -m forgather_server.math_worker`` by :mod:`.math_render`,
which owns a small pool of these processes. Rendering lives in a separate
process because ziamath's layout time grows exponentially with nesting
depth (``x^{x^{x^{...}}}``): a thread that blows its time budget cannot be
stopped and would keep a core busy inside the server, whereas a process can
be killed and replaced.

Protocol: one JSON object per line on stdin, ``{"tex": str, "display":
bool}``; one JSON object per line on stdout, ``{"svg": str}`` or
``{"error": str}``.

The SVG draws paths with ``fill="currentColor"`` and is sized in ``em``,
so a formula follows the surrounding text colour and font size. It carries
a ``vertical-align`` that sits it on the text baseline when shown inline
(display formulas are centred by the page's stylesheet; the alignment is
harmless there).
"""

from __future__ import annotations

import json
import re
import sys
import xml.etree.ElementTree as ET
from hashlib import sha256

#: Font size, in px, ziamath lays everything out at. The em values written
#: onto the SVG are ``px / BASE_SIZE``; at 12, ziamath's ``x`` is ~0.48 em,
#: the x-height of a normal UI font.
BASE_SIZE = 12.0

#: Padding ziamath leaves around the ink, in the same px units.
MARGIN = 0.5

#: Deepest ``{...}`` / ``\left...\right`` nesting accepted. ziamath's time
#: roughly doubles per level (depth 10: ~1-2 s; depth 14: tens of seconds);
#: real formulas rarely pass 5.
MAX_DEPTH = 10

#: Largest rendered box accepted, in em. Stops ``\hspace{100000em}`` from
#: blowing out a page layout.
MAX_WIDTH_EM = 400.0
MAX_HEIGHT_EM = 2000.0

#: Largest serialized SVG accepted, in bytes.
MAX_SVG_BYTES = 512 * 1024

#: Longest ``aria-label`` (characters).
LABEL_MAX = 200

SVG_NS = "http://www.w3.org/2000/svg"
XLINK_HREF = "{http://www.w3.org/1999/xlink}href"

#: Elements ziamath/ziafont can emit. Anything else is refused, so a
#: future ziamath that passes author text through as markup fails closed.
_ALLOWED_TAGS = {
    "svg",
    "symbol",
    "use",
    "path",
    "rect",
    "g",
    "ellipse",
    "defs",
    "marker",
    "polygon",
    "polyline",
    "line",
    "title",
}

#: Attributes allowed on those elements (``href`` only as a ``#fragment``,
#: colours only as colour values). Everything else is dropped.
_ALLOWED_ATTRS = {
    "id",
    "x",
    "y",
    "x1",
    "y1",
    "x2",
    "y2",
    "cx",
    "cy",
    "rx",
    "ry",
    "width",
    "height",
    "viewBox",
    "d",
    "points",
    "transform",
    "fill",
    "stroke",
    "stroke-width",
    "opacity",
    "fill-opacity",
    "stroke-opacity",
    "markerWidth",
    "markerHeight",
    "refX",
    "refY",
    "orient",
    "marker-end",
    "marker-start",
    "preserveAspectRatio",
    "href",
    XLINK_HREF,
    "xmlns",
}

_COLOR_RE = re.compile(
    r"^(none|currentColor|transparent|#[0-9a-fA-F]{3,8}|[a-zA-Z]{1,30}"
    r"|rgba?\([0-9.,%\s]{1,60}\))$"
)
_URL_REF_RE = re.compile(r"^url\(#[A-Za-z0-9_.:-]{1,200}\)$")

_LABEL_STRIP = str.maketrans({c: " " for c in "<>&\"'`"})


class MathError(RuntimeError):
    """A formula that cannot be rendered."""


def _fmt(value: float) -> str:
    """Trim a float to at most four decimals with no trailing zeros."""
    return f"{value:.4f}".rstrip("0").rstrip(".") or "0"


def message(exc: BaseException) -> str:
    """A line a document author can act on."""
    text = str(exc).strip()
    name = type(exc).__name__
    if name == "ParseError":
        # ziamath builds MathML as a string and re-parses it, so a raw
        # `<` or `&` inside \text{} breaks the XML.
        return (
            f"{name}: {text} (a '<' or '&' inside \\text{{...}} is not "
            f"supported; move it outside the \\text)"
        )
    if text:
        return f"{name}: {text}"
    # ziamath's parse errors often carry no message (an empty
    # NoAvailableTokensError is what an unbalanced brace looks like).
    return (
        f"{name}: could not parse the LaTeX (unbalanced braces, or an "
        f"unsupported command?)"
    )


def nesting_depth(tex: str) -> int:
    """Deepest brace / ``\\left`` nesting in *tex* (escaped braces ignored)."""
    depth = best = 0
    i, n = 0, len(tex)
    while i < n:
        c = tex[i]
        if c == "\\":
            if tex.startswith("\\left", i) and not tex[i + 5 : i + 6].isalpha():
                depth += 1
                best = max(best, depth)
                i += 5
                continue
            if tex.startswith("\\right", i) and not tex[i + 6 : i + 7].isalpha():
                depth -= 1
                i += 6
                continue
            i += 2  # skip the escaped character (\{, \}, \\ ...)
            continue
        if c == "{":
            depth += 1
            best = max(best, depth)
        elif c == "}":
            depth -= 1
        i += 1
    return best


def _label(tex: str) -> str:
    """A screen-reader label: the source, minus anything markup-shaped."""
    text = " ".join(tex.translate(_LABEL_STRIP).split())
    if len(text) > LABEL_MAX:
        text = text[: LABEL_MAX - 1] + "…"
    return text or "math"


def _local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _sanitize(root: ET.Element, prefix: str) -> None:
    """Allowlist the tree, namespace its ids, and make black follow the text.

    * Ids get a per-formula prefix: ziamath names glyph symbols after the
      font, which would collide between formulas on one page.
    * ``fill``/``stroke`` of black become ``currentColor``: a few
      constructs (``\\overline``, ``\\rule``) hard-code black, which is
      invisible on a dark theme.
    """
    for elem in root.iter():
        if _local(elem.tag) not in _ALLOWED_TAGS:
            raise MathError(f"refusing unexpected SVG element <{_local(elem.tag)}>")
        for key in list(elem.attrib):
            value = elem.attrib[key]
            if key not in _ALLOWED_ATTRS:
                del elem.attrib[key]
                continue
            if key == "xmlns":
                if value != SVG_NS:
                    del elem.attrib[key]
            elif key == "id":
                elem.set(key, f"{prefix}{value}")
            elif key in ("href", XLINK_HREF):
                if not value.startswith("#"):
                    del elem.attrib[key]
                else:
                    elem.set(key, f"#{prefix}{value[1:]}")
            elif key in ("fill", "stroke"):
                v = value.strip()
                if v.lower() in ("black", "#000", "#000000"):
                    elem.set(key, "currentColor")
                elif not _COLOR_RE.match(v):
                    del elem.attrib[key]
            elif key in ("marker-end", "marker-start"):
                m = _URL_REF_RE.match(value.strip())
                if not m:
                    del elem.attrib[key]
                else:
                    elem.set(key, f"url(#{prefix}{value.strip()[5:-1]})")


def render_svg(tex: str, display: bool) -> str:
    """LaTeX -> a self-contained, sanitized ``<svg>`` string."""
    if not tex.strip():
        raise MathError("empty formula")
    depth = nesting_depth(tex)
    if depth > MAX_DEPTH:
        raise MathError(f"formula nests {depth} levels deep; the limit is {MAX_DEPTH}")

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

    width_em = (width_px + 2 * MARGIN) / BASE_SIZE
    height_em = (height_px + 2 * MARGIN) / BASE_SIZE
    if width_em > MAX_WIDTH_EM or height_em > MAX_HEIGHT_EM:
        raise MathError(
            f"formula is {width_em:.0f}em x {height_em:.0f}em; the limit is "
            f"{MAX_WIDTH_EM:.0f}em x {MAX_HEIGHT_EM:.0f}em"
        )

    digest = sha256(f"{display}\0{tex}".encode("utf-8")).hexdigest()[:10]
    _sanitize(root, f"m{digest}-")

    root.set("width", f"{_fmt(width_em)}em")
    root.set("height", f"{_fmt(height_em)}em")
    root.set("class", "fg-math-svg")
    root.set("role", "img")
    root.set("aria-label", _label(tex))
    # Signed formatting, not "-{depth}": a formula entirely above the
    # baseline has negative depth, and "--0.1em" is not a length.
    root.set("style", f"vertical-align:{_fmt(-depth_px / BASE_SIZE)}em")

    svg = ET.tostring(root, encoding="unicode")
    if len(svg) > MAX_SVG_BYTES:
        raise MathError(
            f"rendered SVG is {len(svg) // 1024} KiB; the limit is "
            f"{MAX_SVG_BYTES // 1024} KiB"
        )
    return svg


def render_one(tex: str, display: bool) -> dict:
    try:
        return {"svg": render_svg(tex, display)}
    except MathError as exc:
        return {"error": str(exc)}
    except Exception as exc:  # noqa: BLE001 - one formula never kills the worker
        return {"error": message(exc)}


def main() -> None:
    for line in sys.stdin:
        try:
            req = json.loads(line)
            out = render_one(str(req["tex"]), bool(req.get("display")))
        except Exception as exc:  # noqa: BLE001
            out = {"error": f"bad request: {exc}"}
        sys.stdout.write(json.dumps(out) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
