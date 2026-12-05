"""Unit tests for `forgather inf server` scheduler-by-default routing.

`inf server` is a long-running service, so it submits to the scheduler by
default; --local-only runs it in the foreground, --local-fallback foregrounds
only when the server is down. ServerClient and the foreground runner are
monkeypatched.
"""

import argparse

import pytest

from forgather.cli import inference as inf
from forgather.cli import server_client
from forgather.cli.main import parse_args


def test_pop_flag():
    toks = ["-m", "x", "--local-only", "--port", "8137"]
    assert inf._pop_flag(toks, "--local-only") is True
    assert toks == ["-m", "x", "--port", "8137"]
    assert inf._pop_flag(toks, "--local-only") is False


def test_strip_value_flags():
    toks = ["-m", "x", "--priority", "5", "--server", "http://h", "--port", "8137"]
    out = inf._strip_value_flags(toks, {"--priority", "--server"})
    assert out == ["-m", "x", "--port", "8137"]
    # equals form too
    assert inf._strip_value_flags(["--server=http://h", "-m", "x"], {"--server"}) == [
        "-m",
        "x",
    ]


class _FakeClient:
    def __init__(self, server=None, *, up=True):
        self.server = server
        self._up = up
        self.base = server or "http://127.0.0.1:8765"
        self.enqueued = None

    def ping(self):
        return self._up

    def enqueue_job(self, **kw):
        self.enqueued = kw
        return {"queue_id": "qi-1", "priority": kw["priority"]}


def _args(remainder):
    return argparse.Namespace(subcommand="server", project_dir=".", remainder=remainder)


def _fg_capture(captured):
    def _run(server_args):
        captured["args"] = server_args
        return 0

    return _run


def test_local_only_runs_foreground(monkeypatch):
    captured = {}
    monkeypatch.setattr(inf, "_run_server_foreground", _fg_capture(captured))
    rc = inf.server_cmd(_args(["--local-only", "-m", "/model", "--port", "8137"]))
    assert rc == 0
    assert captured["args"] == ["-m", "/model", "--port", "8137"]


def test_local_only_strips_scheduler_flags(monkeypatch):
    # --priority / --server are scheduler-only; the foreground server script
    # doesn't know them, so they must be stripped before forwarding.
    captured = {}
    monkeypatch.setattr(inf, "_run_server_foreground", _fg_capture(captured))
    rc = inf.server_cmd(
        _args(
            [
                "--local-only",
                "-m",
                "/model",
                "--priority",
                "3",
                "--server",
                "http://h",
                "--port",
                "8137",
            ]
        )
    )
    assert rc == 0
    assert "--priority" not in captured["args"]
    assert "--server" not in captured["args"]
    assert captured["args"] == ["-m", "/model", "--port", "8137"]


def test_default_enqueues(monkeypatch, capsys):
    fake = _FakeClient(up=True)
    monkeypatch.setattr(server_client, "ServerClient", lambda server=None: fake)
    rc = inf.server_cmd(_args(["-m", "/model", "--port", "8137"]))
    assert rc == 0
    assert fake.enqueued["job_type"] == "inference"
    assert fake.enqueued["job_params"]["model_path"].endswith("/model")
    assert "queued: qi-1" in capsys.readouterr().out


def test_unreachable_no_fallback_errors(monkeypatch):
    monkeypatch.setattr(
        server_client, "ServerClient", lambda server=None: _FakeClient(up=False)
    )
    with pytest.raises(SystemExit) as exc:
        inf.server_cmd(_args(["-m", "/model"]))
    assert exc.value.code == 1


def test_unreachable_with_fallback_foregrounds(monkeypatch):
    captured = {}
    monkeypatch.setattr(
        server_client, "ServerClient", lambda server=None: _FakeClient(up=False)
    )
    monkeypatch.setattr(inf, "_run_server_foreground", _fg_capture(captured))
    rc = inf.server_cmd(
        _args(["--local-fallback", "-m", "/model", "--priority", "2", "--port", "8137"])
    )
    assert rc == 0
    # forgather-only flags stripped before forwarding to the server script
    assert "--priority" not in captured["args"]
    assert captured["args"] == ["-m", "/model", "--port", "8137"]


def _enqueue(monkeypatch, remainder):
    fake = _FakeClient(up=True)
    monkeypatch.setattr(server_client, "ServerClient", lambda server=None: fake)
    assert inf.server_cmd(_args(remainder)) == 0
    return fake.enqueued["job_params"]


def test_bare_c_loads_latest_checkpoint(monkeypatch):
    # `-c` is the foreground server's spelling; the scheduled path must
    # accept it too, so a command line works with and without --local-only.
    params = _enqueue(monkeypatch, ["-c", "-m", "/model"])
    assert params["from_checkpoint"] is True
    assert "checkpoint_path" not in params


def test_c_with_path_selects_checkpoint(monkeypatch):
    params = _enqueue(monkeypatch, ["-m", "/model", "-c", "/model/checkpoint-100"])
    assert params["from_checkpoint"] is True
    assert params["checkpoint_path"] == "/model/checkpoint-100"


def test_long_from_checkpoint_still_works(monkeypatch):
    params = _enqueue(monkeypatch, ["-m", "/model", "--from-checkpoint"])
    assert params["from_checkpoint"] is True


def test_checkpoint_path_implies_from_checkpoint(monkeypatch):
    params = _enqueue(monkeypatch, ["-m", "/model", "--checkpoint-path", "/ck"])
    assert params["from_checkpoint"] is True
    assert params["checkpoint_path"] == "/ck"


def test_no_c_loads_finalized_model(monkeypatch):
    params = _enqueue(monkeypatch, ["-m", "/model"])
    assert params["from_checkpoint"] is False


def test_short_options_match_foreground_server(monkeypatch):
    params = _enqueue(
        monkeypatch,
        ["-m", "/model", "-H", "0.0.0.0", "-T", "float32", "-a", "sdpa", "-t", "tpl"],
    )
    assert params["host"] == "0.0.0.0"
    assert params["dtype"] == "float32"
    assert params["attn_implementation"] == "sdpa"
    assert params["chat_template"] == "tpl"


def test_local_only_forwards_c(monkeypatch):
    captured = {}
    monkeypatch.setattr(inf, "_run_server_foreground", _fg_capture(captured))
    assert inf.server_cmd(_args(["-c", "-m", "/model", "--local-only"])) == 0
    assert captured["args"] == ["-c", "-m", "/model"]


# ---------------------------------------------------------------------------
# Top-level forwarding: the inference scripts' -p/-t/-i must reach them,
# not the global -p/--project-dir, -t/--config-template, -i/--interactive.
# ---------------------------------------------------------------------------


def test_main_forwards_port_not_project_dir():
    a = parse_args(["inf", "server", "-c", "-m", "out/v2", "-p", "8199", "--local-only"])
    assert a.subcommand == "server"
    assert a.remainder == ["-c", "-m", "out/v2", "-p", "8199", "--local-only"]
    assert a.project_dir == "."


def test_main_forwards_client_t_and_i():
    a = parse_args(["inf", "client", "-t", "tpl.jinja", "-i"])
    assert a.subcommand == "client"
    assert a.remainder == ["-t", "tpl.jinja", "-i"]
    assert a.config_template is None
    assert a.interactive is False


def test_main_global_project_dir_before_inf_still_applies():
    a = parse_args(["-p", "/proj", "inf", "server", "-m", "m", "-p", "8199"])
    assert a.project_dir == "/proj"
    assert a.remainder == ["-m", "m", "-p", "8199"]
