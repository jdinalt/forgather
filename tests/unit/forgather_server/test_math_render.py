"""Tests for server-side LaTeX -> SVG rendering (math_render + /api/math)."""

import re
import xml.etree.ElementTree as ET

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

pytest.importorskip("ziamath")

from forgather_server import auth, math_render, math_worker  # noqa: E402
from forgather_server.auth import AuthMiddleware  # noqa: E402
from forgather_server.routes import math as math_routes  # noqa: E402


@pytest.fixture(autouse=True)
def _fresh_cache():
    math_render.clear_cache()
    yield
    math_render.clear_cache()


class TestWorkerRender:
    """math_worker.render_svg, in-process."""

    def test_inline_svg(self):
        svg = math_worker.render_svg(r"\frac{a}{b} + x^2", display=False)
        assert svg.startswith("<svg")
        assert 'class="fg-math-svg"' in svg
        assert 'role="img"' in svg
        assert "currentColor" in svg
        assert "vertical-align:" in svg
        assert re.search(r'width="[0-9.]+em"', svg)

    def test_display_environment(self):
        svg = math_worker.render_svg(
            r"\begin{aligned} a &= b \\ c &= d \end{aligned}", display=True
        )
        assert svg.startswith("<svg")

    def test_ids_namespaced_per_formula(self):
        def ids(svg):
            return set(re.findall(r'id="([^"]+)"', svg))

        a = ids(math_worker.render_svg("x", display=False))
        b = ids(math_worker.render_svg("x", display=True))
        assert a and b and not a & b

    def test_black_becomes_current_color(self):
        for tex in (r"\overline{x}", r"\rule{1em}{2pt}"):
            svg = math_worker.render_svg(tex, display=False)
            assert 'fill="black"' not in svg, tex

    def test_output_is_allowlisted(self):
        tex = r'\colorbox{red" onclick="alert(1)}{x} \textcolor{url(http://e/x)}{y}'
        try:
            svg = math_worker.render_svg(tex, display=False)
        except Exception:
            return  # refusing is also fine
        root = ET.fromstring(svg)
        for elem in root.iter():
            for key, value in elem.attrib.items():
                assert not key.lower().startswith("on")
                if key in ("fill", "stroke"):
                    assert "url(" not in value and '"' not in value

    @pytest.mark.parametrize(
        "tex",
        [
            "x" + "^{x" * 12 + "}" * 12,
            r"\left(" * 12 + "x" + r"\right)" * 12,
        ],
    )
    def test_deep_nesting_rejected_fast(self, tex):
        with pytest.raises(math_worker.MathError, match="nests"):
            math_worker.render_svg(tex, display=False)

    def test_nesting_depth_ignores_escaped_braces(self):
        assert math_worker.nesting_depth(r"\{\{\{\{ x \}\}\}\}") == 0
        assert math_worker.nesting_depth(r"\frac{a}{\sqrt{b}}") == 2

    def test_oversized_box_rejected(self):
        with pytest.raises(math_worker.MathError, match="limit"):
            math_worker.render_svg(r"\hspace{100000em} x", display=False)

    def test_empty_rejected(self):
        with pytest.raises(math_worker.MathError, match="empty"):
            math_worker.render_svg("  ", display=False)

    def test_text_with_ampersand_has_a_hint(self):
        out = math_worker.render_one(r"\text{R\&D}", display=False)
        if "error" in out:
            assert "\\text" in out["error"]


class TestRender:
    """math_render.render, through the worker pool."""

    def test_svg(self):
        r = math_render.render(r"\sqrt{2}", display=False)
        assert r.error is None and r.svg.startswith("<svg")

    def test_parse_error_is_reported_and_cached(self):
        r = math_render.render(r"\frac{a", display=True)
        assert r.svg is None and r.error and not r.retryable
        assert math_render.cached(r"\frac{a", True) == r

    def test_length_cap(self):
        r = math_render.render("x" * (math_render.MAX_CHARS + 1), display=False)
        assert r.svg is None and "limit" in r.error

    def test_timeout_kills_worker_and_is_retryable(self, monkeypatch):
        # Depth 9 passes the nesting guard but takes well over 1 ms.
        monkeypatch.setattr(math_render, "TIMEOUT", 0.001)
        tex = "x" + "^{x" * 9 + "}" * 9
        r = math_render.render(tex, display=False)
        assert r.retryable and "timed out" in r.error
        assert math_render.cached(tex, False) is None
        monkeypatch.setattr(math_render, "TIMEOUT", 5.0)
        assert math_render.render("y", display=False).svg

    def test_batch_dedups_and_respects_budget(self):
        out = math_render.render_batch([("a", False), ("a", False)], budget=10)
        assert out[0] is out[1] and out[0].svg
        out = math_render.render_batch([("b", False)], budget=0)
        assert out[0].retryable and "skipped" in out[0].error


def _client() -> tuple[TestClient, dict]:
    app = FastAPI()
    app.add_middleware(AuthMiddleware)
    app.include_router(math_routes.router, prefix="/api")
    return TestClient(app), {"Authorization": f"Bearer {auth.load_token()}"}


class TestRoute:
    def test_batch_in_order(self):
        client, headers = _client()
        resp = client.post(
            "/api/math/render",
            json={
                "items": [
                    {"tex": "a^2", "display": False},
                    {"tex": r"\frac{", "display": True},
                    {"tex": "b"},
                ]
            },
            headers=headers,
        )
        assert resp.status_code == 200
        results = resp.json()["results"]
        assert len(results) == 3
        assert results[0]["svg"].startswith("<svg")
        assert results[1]["svg"] is None and results[1]["error"]
        assert results[1]["retryable"] is False
        assert results[2]["svg"].startswith("<svg")

    def test_batch_cap(self):
        client, headers = _client()
        items = [{"tex": "x"}] * (math_routes.MAX_BATCH + 1)
        resp = client.post("/api/math/render", json={"items": items}, headers=headers)
        assert resp.status_code == 413

    def test_requires_auth(self):
        client, _ = _client()
        resp = client.post("/api/math/render", json={"items": []})
        assert resp.status_code == 401
