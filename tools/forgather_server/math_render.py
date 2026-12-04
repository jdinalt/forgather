"""LaTeX math rendered to inline SVG, server-side, with ziamath.

The webui's markdown surfaces (Docs view, project Info, agent thread,
inference chat/completion) parse GitHub math syntax and send each formula
here. ziamath is pure Python (LaTeX -> MathML via latex2mathml, laid out
against a bundled STIX Two Math font), so rendering needs no browser
library, CDN or font and takes ~1-2 ms a formula.

Rendering runs in a small pool of worker processes
(:mod:`.math_worker`), not in the server process. ziamath's layout time
grows exponentially with nesting depth; the worker rejects deep nesting
up front, and a formula that still overruns :data:`TIMEOUT` gets its
worker killed and replaced, so a hostile or unlucky formula costs one
process for a few seconds rather than a core of the server forever.

Results that the same input always reproduces -- an SVG, or a parse
error -- are memoized (bounded by count and bytes). Failures that depend
on load (timeout, crashed worker, pool busy) are returned with
``retryable=True`` and not memoized, so a later request tries again.
"""

from __future__ import annotations

import atexit
import json
import select
import subprocess
import sys
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

#: Longest formula we will try. Well past any real equation.
MAX_CHARS = 5000

#: Wall-clock budget for one formula, in seconds.
TIMEOUT = 5.0

#: Worker processes; also the most formulas rendering at once.
POOL_SIZE = 2

#: Longest a formula waits for a free worker, in seconds.
QUEUE_WAIT = 10.0

#: Memo caps.
CACHE_MAX_ENTRIES = 4096
CACHE_MAX_BYTES = 64 * 1024 * 1024

_WORKER_MODULE = __name__.rsplit(".", 1)[0] + ".math_worker"
# The directory that holds the forgather_server package.
_IMPORT_ROOT = str(Path(__file__).resolve().parent.parent)


@dataclass(frozen=True)
class Rendered:
    """One formula's result: exactly one of *svg* / *error* is set.

    *retryable* marks an error caused by load rather than by the input.
    """

    svg: Optional[str] = None
    error: Optional[str] = None
    retryable: bool = False


class _WorkerFailed(RuntimeError):
    pass


class _Worker:
    """One ``math_worker`` process, spoken to over line-delimited JSON."""

    def __init__(self) -> None:
        self.proc = subprocess.Popen(
            [sys.executable, "-m", _WORKER_MODULE],
            cwd=_IMPORT_ROOT,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            bufsize=1,
        )

    def alive(self) -> bool:
        return self.proc.poll() is None

    def call(self, tex: str, display: bool, timeout: float) -> dict:
        assert self.proc.stdin is not None and self.proc.stdout is not None
        try:
            self.proc.stdin.write(json.dumps({"tex": tex, "display": display}) + "\n")
            self.proc.stdin.flush()
        except OSError as exc:
            raise _WorkerFailed(f"math worker unavailable: {exc}") from exc
        ready, _, _ = select.select([self.proc.stdout], [], [], timeout)
        if not ready:
            raise _WorkerFailed(f"math render timed out after {timeout:.0f}s")
        line = self.proc.stdout.readline()
        if not line:
            raise _WorkerFailed("math worker exited")
        return json.loads(line)

    def kill(self) -> None:
        try:
            self.proc.kill()
            self.proc.wait(timeout=5)
        except Exception:  # noqa: BLE001
            pass


_idle: list[_Worker] = []
_pool_lock = threading.Lock()
_slots = threading.BoundedSemaphore(POOL_SIZE)


def _call_worker(tex: str, display: bool) -> dict:
    if not _slots.acquire(timeout=QUEUE_WAIT):
        raise _WorkerFailed("math renderer busy")
    try:
        with _pool_lock:
            worker = _idle.pop() if _idle else None
        if worker is None or not worker.alive():
            worker = _Worker()
        try:
            out = worker.call(tex, display, TIMEOUT)
        except BaseException:
            worker.kill()
            raise
        with _pool_lock:
            _idle.append(worker)
        return out
    finally:
        _slots.release()


@atexit.register
def shutdown() -> None:
    """Stop the worker processes (they also exit on stdin EOF)."""
    with _pool_lock:
        workers, _idle[:] = list(_idle), []
    for w in workers:
        w.kill()


_cache: "OrderedDict[tuple[bool, str], Rendered]" = OrderedDict()
_cache_bytes = 0
_cache_lock = threading.Lock()


def _size(r: Rendered) -> int:
    return len(r.svg or r.error or "")


def _remember(key: tuple[bool, str], result: Rendered) -> None:
    global _cache_bytes
    with _cache_lock:
        old = _cache.pop(key, None)
        if old is not None:
            _cache_bytes -= _size(old)
        _cache[key] = result
        _cache_bytes += _size(result)
        while _cache and (
            len(_cache) > CACHE_MAX_ENTRIES or _cache_bytes > CACHE_MAX_BYTES
        ):
            _, evicted = _cache.popitem(last=False)
            _cache_bytes -= _size(evicted)


def cached(tex: str, display: bool) -> Optional[Rendered]:
    key = (display, tex)
    with _cache_lock:
        hit = _cache.get(key)
        if hit is not None:
            _cache.move_to_end(key)
        return hit


def render(tex: str, display: bool) -> Rendered:
    """Render (or recall) one formula. Never raises."""
    hit = cached(tex, display)
    if hit is not None:
        return hit
    if len(tex) > MAX_CHARS:
        result = Rendered(
            error=f"formula is {len(tex)} characters; the limit is {MAX_CHARS}"
        )
    else:
        try:
            out = _call_worker(tex, display)
        except _WorkerFailed as exc:
            return Rendered(error=str(exc), retryable=True)
        except Exception as exc:  # noqa: BLE001 - never fails the request
            return Rendered(error=f"math worker error: {exc}", retryable=True)
        if out.get("svg"):
            result = Rendered(svg=str(out["svg"]))
        else:
            result = Rendered(error=str(out.get("error") or "math render failed"))
    _remember((display, tex), result)
    return result


def render_batch(items: list[tuple[str, bool]], budget: float) -> list[Rendered]:
    """Render *items* in order, spending at most about *budget* seconds.

    Duplicates render once. Once the budget is spent, uncached items come
    back as retryable "skipped" errors rather than holding the request open.
    """
    deadline = time.monotonic() + budget
    done: dict[tuple[str, bool], Rendered] = {}
    out: list[Rendered] = []
    for tex, display in items:
        key = (tex, display)
        if key not in done:
            hit = cached(tex, display)
            if hit is not None:
                done[key] = hit
            elif time.monotonic() >= deadline:
                done[key] = Rendered(
                    error="skipped: request time budget spent", retryable=True
                )
            else:
                done[key] = render(tex, display)
        out.append(done[key])
    return out


def clear_cache() -> None:
    global _cache_bytes
    with _cache_lock:
        _cache.clear()
        _cache_bytes = 0
