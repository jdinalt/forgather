"""FastAPI app factory for the Forgather server."""

import asyncio
import hashlib
import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from starlette.types import Scope

from . import cluster, cluster_journal, scheduler, search_roots, server_config, services
from .auth import AuthMiddleware
from .routes import agent as agent_routes
from .routes import auth as auth_routes
from .routes import cluster as cluster_routes
from .routes import configs as configs_routes
from .routes import dataset_server as dataset_server_routes
from .routes import diloco as diloco_routes
from .routes import docs as docs_routes
from .routes import fs as fs_routes
from .routes import generation_configs as generation_configs_routes
from .routes import gpus as gpus_routes
from .routes import inference_proxy as inference_proxy_routes
from .routes import jobs as jobs_routes
from .routes import math as math_routes
from .routes import models as models_routes
from .routes import projects as projects_routes
from .routes import queue as queue_routes
from .routes import search_roots as search_roots_routes
from .routes import server_admin as server_admin_routes
from .routes import services as services_routes
from .routes import tb_proxy as tb_proxy_routes

log = logging.getLogger("forgather_server")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Run the dispatcher loop alongside the HTTP server.

    The dispatcher starts ``enabled=True`` so a freshly-restarted
    server resumes dispatch immediately — operators were forgetting
    to flip the switch after a restart and finding their queues
    silently stalled. Pause anytime via the ⏸ button in the sidebar
    header (``POST /api/queue/scheduler {enabled: false}``).

    When cluster mode is active, also start mDNS discovery and the
    peer-pull membership task. Discovery runs synchronously on its own
    threads inside ``python-zeroconf``; membership is an asyncio task.
    """
    tasks: list[asyncio.Task] = []
    discovery_handle = None
    if cluster.is_active():
        # Lazy import: zeroconf and the membership module pull in net
        # subsystems we don't want loading on standalone servers.
        from . import (
            cluster_dataset_inventory,
            cluster_diloco_inventory,
            cluster_discovery,
            cluster_inference_inventory,
            cluster_membership,
        )

        cluster_journal.init()
        discovery_handle = cluster_discovery.ClusterDiscovery()
        try:
            # ``Zeroconf.register_service`` is synchronous but waits on
            # its own internal asyncio loop via ``run_coroutine_threadsafe``.
            # Calling it directly from FastAPI's lifespan blocks our
            # event loop, which keeps the inner zeroconf scheduling
            # call from completing within its timeout (EventLoopBlocked).
            # Hop to a worker thread so zeroconf's internals can drive
            # themselves while we keep our loop responsive.
            await asyncio.to_thread(discovery_handle.start)
        except Exception:
            logging.getLogger("forgather_server").exception(
                "mDNS discovery failed to start; continuing without it"
            )
            discovery_handle = None
        # Wake the master dataset-inventory loops on a master-role
        # transition so a newly-elected master populates the routing
        # index within ~5s rather than waiting on the steady-state
        # cadence.
        cluster_membership.register_role_change_listener(
            lambda _prev, _new: cluster_dataset_inventory.wake_loops()
        )
        # Same wake hook for the inference inventory — a newly-elected
        # master populates its picker contents on the first tick rather
        # than waiting one full ``COLLECT_INTERVAL_SECONDS``.
        cluster_membership.register_role_change_listener(
            lambda _prev, _new: cluster_inference_inventory.wake_loops()
        )
        # And the same hook for the DiLoCo inventory.
        cluster_membership.register_role_change_listener(
            lambda _prev, _new: cluster_diloco_inventory.wake_loops()
        )
        tasks.append(asyncio.create_task(cluster_membership.membership_loop()))
        # Dataset-server cluster-routing inventory. All three loops
        # run on every node but self-gate on master status — failover
        # to a new master is automatic.
        tasks.append(
            asyncio.create_task(cluster_dataset_inventory.master_collect_servers_loop())
        )
        tasks.append(
            asyncio.create_task(cluster_dataset_inventory.master_health_loop())
        )
        tasks.append(
            asyncio.create_task(cluster_dataset_inventory.master_dataset_refresh_loop())
        )
        # Inference-server cluster picker inventory. Two loops (collect
        # + health) — no dataset-refresh analog because inference
        # servers don't have a dataset listing to mirror. Same self-
        # gate on master status as the dataset loops.
        tasks.append(
            asyncio.create_task(
                cluster_inference_inventory.master_collect_servers_loop()
            )
        )
        tasks.append(
            asyncio.create_task(cluster_inference_inventory.master_health_loop())
        )
        # DiLoCo-server cluster inventory. Same two-loop shape as the
        # inference picker — collect + health, self-gating on master.
        tasks.append(
            asyncio.create_task(
                cluster_diloco_inventory.master_collect_servers_loop()
            )
        )
        tasks.append(
            asyncio.create_task(cluster_diloco_inventory.master_health_loop())
        )

    # Enqueue auto-start services declared in the server config before
    # the dispatcher first ticks so they're picked up on the first pass
    # rather than after a poll interval.
    try:
        started = services.autostart()
        if started:
            log.info(
                "auto-started %d service(s): %s",
                len(started),
                ", ".join(s.id for s in started),
            )
    except Exception:
        log.exception("services.autostart failed at lifespan startup")

    tasks.append(asyncio.create_task(scheduler.dispatcher_loop()))
    try:
        yield
    finally:
        for t in tasks:
            t.cancel()
        for t in tasks:
            try:
                await t
            except asyncio.CancelledError:
                pass
            except Exception:
                logging.getLogger("forgather_server").exception(
                    "lifespan task raised on shutdown"
                )
        if discovery_handle is not None:
            # Same thread-hop reasoning as start() — close() also drives
            # the internal zeroconf loop synchronously.
            try:
                await asyncio.to_thread(discovery_handle.stop)
            except Exception:
                logging.getLogger("forgather_server").exception(
                    "mDNS discovery stop failed"
                )


def create_app() -> FastAPI:
    # Mount the OpenAPI schema and Swagger / Redoc UIs under ``/api/`` so
    # AuthMiddleware gates them. The defaults (``/openapi.json``, ``/docs``,
    # ``/redoc``) bypass the gate and leak the full route map — including
    # parameter shapes — to any local user, which violates the
    # other-local-users-on-host threat model.
    app = FastAPI(
        title="Forgather Server",
        version="0.1.0",
        description="Web frontend for Forgather project and job management (prototype).",
        lifespan=lifespan,
        openapi_url="/api/openapi.json",
        docs_url="/api/docs",
        redoc_url="/api/redoc",
        swagger_ui_oauth2_redirect_url="/api/docs/oauth2-redirect",
    )

    # Auth middleware is added FIRST so CORS ends up outermost — that
    # way preflight OPTIONS requests are answered by CORS without ever
    # reaching the auth gate (browsers don't send credentials on
    # preflight, so an auth check here would break every cross-origin
    # request).
    app.add_middleware(AuthMiddleware)

    # CORS for the Vite dev server, which serves the SPA on its own port
    # and proxies /api. ``allow_credentials`` must be true so the
    # session cookie can flow back to the browser; that in turn forbids
    # ``allow_origins=['*']`` per the CORS spec, so we list the dev
    # server origins explicitly.
    app.add_middleware(
        CORSMiddleware,
        allow_origins=[
            "http://localhost:5173",
            "http://127.0.0.1:5173",
        ],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/api/health")
    async def health():
        return {"status": "ok"}

    @app.get("/api/server-config-path")
    async def server_config_path():
        """Path to the YAML config file loaded at server startup.

        Returned as a string so the webui can open it in the embedded
        editor. ``path`` is ``null`` only if startup never reached
        ``server_config.load`` (shouldn't happen in normal operation).
        """
        p = server_config.loaded_path()
        return {"path": str(p) if p is not None else None}

    @app.get("/api/server-identity")
    async def server_identity():
        """Stable per-server identity for namespacing client-side
        persisted state.

        ``localStorage`` in the browser is keyed by *origin*
        (scheme + host + port), not by which Forgather server is
        currently reachable through that origin. Two different
        servers SSH-forwarded onto the same loopback port share
        localStorage and cross-contaminate persisted defaults
        (e.g. an MkDocs configFile that points at
        ``/path/from/server-A/mkdocs.yml`` ends up filling the
        modal connected to server B). The frontend mixes this
        identity into every persisted key so each server gets its
        own bucket. ``repo_root`` is included for diagnostics —
        the ``identity`` hash is what the namespace actually uses.
        """
        repo = search_roots.forgather_repo_root()
        return {
            "repo_root": repo,
            # 12 chars of hex is plenty for collision-avoidance
            # within one user's set of Forgather installs while
            # keeping the localStorage keys readable in devtools.
            "identity": hashlib.sha256(repo.encode("utf-8")).hexdigest()[:12],
        }

    app.include_router(agent_routes.router, prefix="/api")
    app.include_router(auth_routes.router, prefix="/api")
    app.include_router(cluster_routes.router, prefix="/api")
    app.include_router(search_roots_routes.router, prefix="/api")
    app.include_router(projects_routes.router, prefix="/api")
    app.include_router(configs_routes.router, prefix="/api")
    app.include_router(dataset_server_routes.router, prefix="/api")
    app.include_router(diloco_routes.router, prefix="/api")
    app.include_router(docs_routes.router, prefix="/api")
    app.include_router(fs_routes.router, prefix="/api")
    app.include_router(generation_configs_routes.router, prefix="/api")
    app.include_router(gpus_routes.router, prefix="/api")
    app.include_router(inference_proxy_routes.router, prefix="/api")
    app.include_router(jobs_routes.router, prefix="/api")
    app.include_router(math_routes.router, prefix="/api")
    app.include_router(models_routes.router, prefix="/api")
    app.include_router(queue_routes.router, prefix="/api")
    app.include_router(services_routes.router, prefix="/api")
    app.include_router(server_admin_routes.router, prefix="/api")
    # Auth-gated reverse proxy to spawned TensorBoard instances. Defaults
    # in tensorboard_ops bind TB to loopback so other local users can't
    # reach it directly; this proxy mounts it under /api/tb/{job_id}/...
    # so the webui (gated by AuthMiddleware above) can still serve it.
    app.include_router(tb_proxy_routes.router, prefix="/api")

    # Serve the built webui if it's present.
    webui_dist = Path(__file__).resolve().parent / "webui" / "dist"
    if webui_dist.is_dir():
        app.mount(
            "/",
            CachingStaticFiles(directory=str(webui_dist), html=True),
            name="webui",
        )

    return app


class CachingStaticFiles(StaticFiles):
    """StaticFiles with SPA-correct Cache-Control headers.

    Vite emits content-hashed filenames under ``/assets/`` and a single
    ``index.html`` at the root that references them. The bundles are
    safe to cache forever (their names change when contents change),
    but ``index.html`` must always be revalidated — otherwise the
    browser keeps loading old hashed bundles after a redeploy. By
    default Starlette emits no ``Cache-Control`` for either, leaving
    browsers to fall back to heuristic freshness, which on
    ``index.html`` means a freshly-rebuilt webui can stay invisible
    until the user issues a hard reload (Ctrl+Shift+R).
    """

    async def get_response(self, path: str, scope: Scope):
        response = await super().get_response(path, scope)
        if response.status_code == 200:
            if path.startswith("assets/"):
                response.headers["cache-control"] = (
                    "public, max-age=31536000, immutable"
                )
            else:
                # index.html and any other top-level file: always
                # revalidate. ``no-cache`` still uses the conditional
                # ETag/Last-Modified round-trip, so unchanged files
                # answer with a 304 — cheap, and correct.
                response.headers["cache-control"] = "no-cache"
        return response
