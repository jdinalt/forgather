"""Tests for server-side LaTeX -> SVG rendering (math_render + /api/math)."""

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

pytest.importorskip("ziamath")

from forgather_server import auth, math_render  # noqa: E402
from forgather_server.auth import AuthMiddleware  # noqa: E402
from forgather_server.routes import math as math_routes  # noqa: E402


@pytest.fixture(autouse=True)
def _fresh_cache():
    math_render.clear_cache()
    yield
    math_render.clear_cache()


class TestRender:
    def test_inline_svg(self):
        r = math_render.render(r"\frac{a}{b} + x^2", display=False)
        assert r.error is None
        assert r.svg.startswith("<svg")
        assert 'class="fg-math-svg"' in r.svg
        assert 'role="img"' in r.svg
        assert "currentColor" in r.svg
        # Inline formulas sit on the baseline; sized in em.
        assert "vertical-align:" in r.svg
        assert 'width="' in r.svg and 'em"' in r.svg

    def test_display_has_no_vertical_align(self):
        r = math_render.render(
            r"\begin{aligned} a &= b \\ c &= d \end{aligned}", display=True
        )
        assert r.error is None
        assert "vertical-align" not in r.svg

    def test_ids_namespaced_per_formula(self):
        a = math_render.render("x", display=False).svg
        b = math_render.render("x", display=True).svg
        ids_a = {s.split('"')[0] for s in a.split('id="')[1:]}
        ids_b = {s.split('"')[0] for s in b.split('id="')[1:]}
        assert ids_a and ids_b
        assert not ids_a & ids_b

    def test_parse_error_is_reported_not_raised(self):
        r = math_render.render(r"\frac{a", display=True)
        assert r.svg is None
        assert r.error

    def test_length_cap(self):
        r = math_render.render("x" * (math_render.MAX_CHARS + 1), display=False)
        assert r.svg is None
        assert "limit" in r.error

    def test_markup_in_source_cannot_escape(self):
        r = math_render.render(r'\text{"><script>alert(1)</script>}', display=False)
        if r.svg is not None:
            assert "<script" not in r.svg.lower()

    def test_memoized(self, monkeypatch):
        calls = []
        real = math_render.render_svg

        def counting(tex, display):
            calls.append(tex)
            return real(tex, display)

        monkeypatch.setattr(math_render, "render_svg", counting)
        math_render.render("y", display=False)
        math_render.render("y", display=False)
        assert calls == ["y"]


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
