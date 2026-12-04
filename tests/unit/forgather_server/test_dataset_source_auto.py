"""
Out-of-box behavior of the ``auto`` (cluster routing) dataset source.

A fresh install runs in cluster mode with no dataset server. ``auto``
then has nothing to route to: the router answers ``503 retry`` forever
and the job hangs. These tests pin the guards against that:

1. ``MasterInventory.has_any_server`` — "never configured" (False) vs
   "configured, maybe down" (True) vs "don't know yet" (None).
2. ``dataset_source.resolve_to_env`` rejects ``auto`` at submit time
   only on a *confirmed* absence (or when cluster mode is off).
3. ``GET /api/cluster/dataset_routing`` — what the submit dialogs and
   CLI consult to pick their default.
4. The router's 503 detail names the "no servers configured" case.
"""

from __future__ import annotations

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from forgather_server import (
    auth,
    cluster,
    cluster_dataset_inventory,
    cluster_membership,
    dataset_source,
    paths,
)
from forgather_server.auth import AuthMiddleware
from forgather_server.cluster_dataset_inventory import (
    LocalServer,
    MasterInventory,
    MasterServerEntry,
    master_inventory,
)
from forgather_server.dataset_source import DatasetSourceError
from forgather_server.routes import cluster as cluster_routes


@pytest.fixture(autouse=True)
def isolated_state(tmp_path, monkeypatch):
    cluster_dir = tmp_path / "cluster"
    cluster_dir.mkdir()
    server_dir = tmp_path / "server"
    server_dir.mkdir()
    monkeypatch.setattr(paths, "cluster_state_dir", lambda: cluster_dir)
    monkeypatch.setattr(paths, "cluster_node_id_file", lambda: cluster_dir / "node_id")
    monkeypatch.setattr(paths, "server_state_dir", lambda: server_dir)
    monkeypatch.setattr(paths, "auth_token_file", lambda: server_dir / "auth_token")
    monkeypatch.setattr(
        paths, "password_hash_file", lambda: server_dir / "password_hash"
    )
    # This node's own servers: none unless a test says otherwise.
    monkeypatch.setattr(cluster_dataset_inventory, "local_servers", lambda: [])
    cluster._reset_for_tests()
    cluster_dataset_inventory._reset_master_state_for_tests()
    cluster_membership._reset_role_listeners_for_tests()
    auth._reset_sessions_for_tests()
    yield


def _entry(server_id: str = "s1", healthy: bool = False) -> MasterServerEntry:
    return MasterServerEntry(
        server_id=server_id,
        base_url=f"http://{server_id}:8000",
        auth_token="",
        label=server_id,
        source="user",
        peer_node_id=None,
        healthy=healthy,
    )


def _past_grace(inv: MasterInventory) -> None:
    """Pretend ``inv`` became master long enough ago to confirm absence."""
    inv._master_become_ts -= (
        cluster_dataset_inventory.NO_SERVERS_CONFIRM_GRACE_SECONDS + 1
    )


def _single_node_master() -> None:
    """Activate a one-node cluster and make the inventory master, past
    the confirmation grace period."""
    cluster.activate("c", port=8765)
    master_inventory.set_master_state(True)
    _past_grace(master_inventory)


# ---------------------------------------------------------------------------
# MasterInventory.has_any_server
# ---------------------------------------------------------------------------


class TestHasAnyServer:
    def test_unknown_when_not_master(self):
        assert MasterInventory().has_any_server() is None

    def test_unknown_before_first_collect(self):
        inv = MasterInventory()
        inv.set_master_state(True)
        assert inv.has_any_server() is None

    def test_false_after_complete_empty_collect_past_grace(self):
        inv = MasterInventory()
        inv.set_master_state(True)
        _past_grace(inv)
        inv.merge_servers({})
        assert inv.has_any_server() is False

    def test_unknown_within_grace(self):
        # A new master may not know its peers yet: an empty pass right
        # after election proves nothing.
        inv = MasterInventory()
        inv.set_master_state(True)
        inv.merge_servers({})
        assert inv.has_any_server() is None

    def test_unknown_after_incomplete_collect(self):
        # A missed peer (unreachable, failed fetch) may host a server.
        inv = MasterInventory()
        inv.set_master_state(True)
        _past_grace(inv)
        inv.merge_servers({}, complete=False)
        assert inv.has_any_server() is None

    def test_true_with_unhealthy_server(self):
        # Configured-but-down is an outage, not "never configured".
        inv = MasterInventory()
        inv.set_master_state(True)
        inv.merge_servers({"s1": _entry(healthy=False)})
        assert inv.has_any_server() is True

    def test_true_once_observed_healthy_even_if_now_empty(self):
        inv = MasterInventory()
        inv.set_master_state(True)
        inv.mark_observed_healthy()
        inv.merge_servers({})
        assert inv.has_any_server() is True


def test_unknown_when_no_longer_live_master(monkeypatch):
    # The inventory's cached master flag lags a role change; the live
    # cluster view wins so a demoted node doesn't answer from stale state.
    _single_node_master()
    master_inventory.merge_servers({})
    assert cluster_dataset_inventory.cluster_has_dataset_servers() is False
    monkeypatch.setattr(cluster, "is_self_master", lambda: False)
    assert cluster_dataset_inventory.cluster_has_dataset_servers() is None


def test_collect_tick_marks_unreachable_peer_incomplete(monkeypatch):
    import asyncio
    import uuid

    import httpx

    _single_node_master()
    cluster.update_member(
        str(uuid.uuid4()),
        hostname="peer1",
        address="10.0.0.7",
        port=8765,
        cluster_name="c",
        source="discovery",  # identity only -> starts unreachable
    )

    async def run():
        async with httpx.AsyncClient() as client:
            await cluster_dataset_inventory._collect_servers_tick(client)

    asyncio.run(run())
    assert master_inventory._last_collect_complete is False
    assert master_inventory.has_any_server() is None


def test_local_servers_count_before_master_collects(monkeypatch):
    # A server started a moment ago counts before the next collect tick.
    _single_node_master()
    master_inventory.merge_servers({})
    monkeypatch.setattr(
        cluster_dataset_inventory,
        "local_servers",
        lambda: [
            LocalServer(
                server_id="s1",
                base_url="http://127.0.0.1:8000",
                auth_token="",
                label="s1",
                source="local",
                peer_node_id=None,
            )
        ],
    )
    assert cluster_dataset_inventory.cluster_has_dataset_servers() is True


# ---------------------------------------------------------------------------
# Submit-time guard in resolve_to_env
# ---------------------------------------------------------------------------


class TestResolveAuto:
    def test_rejects_when_cluster_inactive(self):
        with pytest.raises(DatasetSourceError, match="cluster mode"):
            dataset_source.resolve_to_env({"kind": "auto"})

    def test_rejects_when_no_servers_configured(self):
        _single_node_master()
        master_inventory.merge_servers({})
        with pytest.raises(DatasetSourceError, match="Local"):
            dataset_source.resolve_to_env({"kind": "auto"})

    def test_allows_when_unknown(self):
        # Before the first collect pass we can't tell — don't block.
        _single_node_master()
        assert dataset_source.resolve_to_env({"kind": "auto"}) == {
            "FORGATHER_DATASET_SERVER": "auto"
        }

    def test_allows_when_server_configured_but_down(self):
        _single_node_master()
        master_inventory.merge_servers({"s1": _entry(healthy=False)})
        assert dataset_source.resolve_to_env({"kind": "auto"}) == {
            "FORGATHER_DATASET_SERVER": "auto"
        }

    def test_local_unaffected(self):
        assert dataset_source.resolve_to_env({"kind": "local"}) is None
        assert dataset_source.resolve_to_env(None) is None


# ---------------------------------------------------------------------------
# HTTP surface
# ---------------------------------------------------------------------------


def _client() -> tuple[TestClient, dict]:
    app = FastAPI()
    app.add_middleware(AuthMiddleware)
    app.include_router(cluster_routes.router, prefix="/api")
    return TestClient(app), {"Authorization": f"Bearer {auth.load_token()}"}


class TestDatasetRoutingEndpoint:
    def test_inactive_cluster_is_unknown(self):
        client, headers = _client()
        r = client.get("/api/cluster/dataset_routing", headers=headers)
        assert r.status_code == 200
        assert r.json()["has_servers"] is None

    def test_no_servers(self):
        _single_node_master()
        master_inventory.merge_servers({})
        client, headers = _client()
        body = client.get("/api/cluster/dataset_routing", headers=headers).json()
        assert body["has_servers"] is False
        assert "Local" in body["detail"]

    def test_has_servers(self):
        _single_node_master()
        master_inventory.merge_servers({"s1": _entry()})
        client, headers = _client()
        body = client.get("/api/cluster/dataset_routing", headers=headers).json()
        assert body == {"has_servers": True, "detail": ""}


class TestRouterDetail:
    def test_503_names_missing_servers(self):
        _single_node_master()
        master_inventory.merge_servers({})
        master_inventory.mark_dataset_pass_complete()
        client, headers = _client()
        r = client.get(
            "/api/cluster/dataset_router/resolve",
            params={"dataset_id": "roneneldan/TinyStories"},
            headers=headers,
        )
        # Still retryable (a running job must not die), but explains why.
        assert r.status_code == 503
        assert "No dataset servers are configured" in r.json()["detail"]

    def test_503_warming_up_when_servers_exist(self):
        _single_node_master()
        master_inventory.merge_servers({"s1": _entry(healthy=False)})
        client, headers = _client()
        r = client.get(
            "/api/cluster/dataset_router/resolve",
            params={"dataset_id": "roneneldan/TinyStories"},
            headers=headers,
        )
        assert r.status_code == 503
        assert "warming up" in r.json()["detail"]
