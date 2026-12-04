#!/bin/bash
# Launch / manage the Forgather runtime container.
#
# Backend for ./fgd --runtime (the supported interface — `./fgd help`).
#
# This script is opinionated about networking, GPU access, and the
# auth-token surface, but it is *not* opinionated about which host
# directories you expose into the container. NO host paths are
# bind-mounted by default. If you want to share a HuggingFace
# cache, a scratch dir, or a dataset volume, pass it explicitly via
# HF_CACHE_HOST or EXTRA_MOUNTS — see below.
#
# Defaults that ARE applied:
#   - bridge networking with -p ${HOST_BIND}:${PORT}:8765
#   - PUID/PGID forwarded from the calling host user (so files
#     written to any volumes you DO mount get host-correct ownership)
#   - --gpus all (set GPUS=none for CPU-only)
#   - named docker volume `forgather-state` at ~/.config/forgather
#     inside the container, for auth-token / queue / GPU-policy state
#     persistence across `docker rm`. This is a docker-managed
#     volume, not a host bind-mount — set STATE_VOLUME= (empty)
#     to disable, or to a host path to bind-mount instead.
#
# Usage:
#   docker/runtime/run.sh                 # create + start (or attach if exists)
#   docker/runtime/run.sh --status        # report container state
#   docker/runtime/run.sh --logs          # tail container logs
#   docker/runtime/run.sh --shell         # diagnostic shell (`docker exec -u forgather -ti ... bash`)
#   docker/runtime/run.sh --token         # print the server's auth token
#   docker/runtime/run.sh --stop          # stop (but keep) the container
#   docker/runtime/run.sh --rm            # stop + remove the container
#   docker/runtime/run.sh --recreate      # remove and recreate
#   docker/runtime/run.sh --dev [PATH] --recreate
#                                         # debug only: bind-mount a
#                                         # host clone over the image's
#                                         # baked-in /opt/forgather/repo
#                                         # so host-side edits go live
#                                         # without rebuilding the image.
#                                         # PATH defaults to this script's
#                                         # repo root. See README.
#
# Environment overrides (applied at container CREATE time only):
#   IMAGE=forgather:my-tag                # default: forgather:latest
#   NAME=my-server                        # default: forgather-server
#   NETWORK=host                          # default: bridge (with -p
#                                         #   forwards). Use 'host' for
#                                         #   multi-node operation —
#                                         #   the cluster's mDNS
#                                         #   discovery uses multicast,
#                                         #   which doesn't traverse
#                                         #   docker bridge networks.
#                                         #   Under host networking,
#                                         #   PORT and HOST_BIND are
#                                         #   ignored (the server binds
#                                         #   directly on the host's
#                                         #   network namespace) and
#                                         #   EXTRA_PORTS is warned
#                                         #   about + ignored.
#   PORT=8765                             # default: 8765 (bridge only)
#   HOST_BIND=0.0.0.0                     # default: 127.0.0.1 (loopback only;
#                                         #   bridge only)
#   GPUS=none                             # default: all
#   GPUS='"device=0,1"'                   # specific GPUs
#   HF_CACHE_HOST=$HOME/.cache/huggingface
#                                         # opt-in: bind-mount the host's HF
#                                         # cache into the container so
#                                         # downloads are shared with the host
#                                         # install. Default: unset (no mount).
#   STATE_VOLUME=my-volume                # default: forgather-state.
#                                         # Empty = no state mount (token does
#                                         # not persist across `docker rm`).
#                                         # Set to /host/path for a bind-mount.
#   EXTRA_MOUNTS='-v /scratch:/scratch'   # additional volume args
#   EXTRA_PORTS='-p 6006:6006'            # forward additional ports (e.g. tensorboard)
#   CLUSTER=my-cluster                    # default: unset. When set, the
#                                         #   container's CMD is
#                                         #   `forgather server -H 0.0.0.0
#                                         #   -p 8765 --cluster <name>`
#                                         #   (instead of just the server
#                                         #   invocation). For multi-node
#                                         #   operation NETWORK=host is
#                                         #   strongly recommended — mDNS
#                                         #   discovery doesn't traverse
#                                         #   docker bridge networks.
#                                         #   See docs/guides/multi-node-training.md.
#   CLUSTER_ADDRESS=10.0.0.5              # default: unset. When set,
#                                         #   appends `--cluster-address
#                                         #   <ip>` to the server args
#                                         #   (overrides the auto-detected
#                                         #   interface IP advertised over
#                                         #   mDNS). Only meaningful when
#                                         #   CLUSTER is also set.
#   NO_AUTH=1                             # default: unset. When set, the
#                                         #   server starts with --no-auth
#                                         #   (no bearer-token gate).
#                                         #   TRUSTED-LAN ONLY — any host on
#                                         #   the network can hit the API.
#                                         #   Intended for smoke tests + the
#                                         #   multi-node testing flow where
#                                         #   token wrangling across N
#                                         #   containers is friction.
#   INSECURE=1                            # default: unset. When set, the
#                                         #   server starts with --insecure:
#                                         #   plaintext HTTP on 0.0.0.0.
#                                         #   The server refuses a
#                                         #   non-loopback bind without TLS
#                                         #   otherwise, so a container needs
#                                         #   TLS_INIT (or TLS state in its
#                                         #   volume) or this. PROTECTED-LAN
#                                         #   ONLY: tokens cross the wire in
#                                         #   cleartext.
#   TLS_INIT=1                            # default: unset. When set on first
#                                         #   start of a container whose
#                                         #   state volume has no TLS state
#                                         #   yet, exec `forgather tls init`
#                                         #   inside the container before
#                                         #   launching the server. The CA
#                                         #   + cert land in the state
#                                         #   volume so they persist across
#                                         #   `docker rm`. No-op on
#                                         #   containers that already have
#                                         #   TLS provisioned. For peers,
#                                         #   skip TLS_INIT and instead
#                                         #   distribute a cert from the
#                                         #   CA-holding host and run
#                                         #   `forgather tls install`
#                                         #   inside the container.
#                                         #   See docs/operations/tls.md
#                                         #   "Docker runtime image".
#   DEV=1                                 # default: unset. DEBUG-ONLY.
#   DEV=/path/to/forgather                #   When set, bind-mounts a host-
#                                         #   side forgather clone over
#                                         #   /opt/forgather/repo so an
#                                         #   operator can hot-fix the
#                                         #   image without rebuilding.
#                                         #   DEV=1 uses the script's own
#                                         #   repo root; DEV=/path uses
#                                         #   that path. The runtime image
#                                         #   is intended to be IMMUTABLE
#                                         #   AND IDENTICAL across a
#                                         #   distribution — this option
#                                         #   exists to test fixes without
#                                         #   rebuilding, NOT to deploy
#                                         #   live edits to production.
#                                         #   The flag --dev [PATH] is
#                                         #   equivalent to DEV=...
#
# Persistent overrides: if $XDG_CONFIG_HOME/forgather/docker.env (or
# ~/.config/forgather/docker.env) exists it is sourced before defaults
# are applied. Override the path with FORGATHER_DOCKER_CONFIG. Use the
# `: "${VAR:=default}"` pattern in the file so command-line
# `VAR=... run.sh` still wins.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

# Direct invocation is deprecated in favour of the ./fgd front-end,
# which calls this script with FGD_INTERNAL=1.
if [[ -z "${FGD_INTERNAL:-}" ]]; then
    echo "[${0##*/}] note: invoking ${BASH_SOURCE[0]#"${REPO_ROOT}/"} directly is deprecated; use ./fgd (see ./fgd help)" >&2
fi

# Shared scaffold (config-file load, container_state, ensure_running,
# common subcommand dispatch). See docker/_lib.sh for the contract.
# shellcheck source=../_lib.sh
source "$(dirname "${BASH_SOURCE[0]}")/../_lib.sh"
# The runtime image's in-container user is ``forgather``; the lib
# defaults to ``dev`` (the dev image's user). Override before any
# lib call so the entrypoint-remap wait targets the right name.
USER_NAME_IN_IMAGE=forgather
lib_load_config

IMAGE="${IMAGE:-forgather:latest}"
NAME="${NAME:-forgather-server}"
# Default to bridge networking (portable). Set NETWORK=host for
# multi-node operation where mDNS discovery needs unrestricted
# multicast access to the host network namespace.
NETWORK="${NETWORK:-bridge}"
PORT="${PORT:-8765}"
HOST_BIND="${HOST_BIND:-127.0.0.1}"
GPUS="${GPUS:-all}"
# HF_CACHE_HOST is unset by default — the user opts in to this bind-mount.
HF_CACHE_HOST="${HF_CACHE_HOST:-}"
# STATE_VOLUME defaults to a docker-managed named volume (not a host mapping).
# Set to empty string to disable, or a host path for a bind-mount.
#
# Tip: to share state with the dev image (forgather control list,
# trainer logs, queue, auth token, ...), set
# STATE_VOLUME=$HOME/.config/forgather so both images bind-mount the
# same host directory at /home/forgather/.config/forgather. The dev
# image lands ~/.config/forgather there transparently because it
# bind-mounts $HOME wholesale; the runtime image opts in via this
# env var.
STATE_VOLUME="${STATE_VOLUME-forgather-state}"
EXTRA_MOUNTS="${EXTRA_MOUNTS:-}"
EXTRA_PORTS="${EXTRA_PORTS:-}"
# Multi-node opt-in. When CLUSTER is set, the container's CMD becomes
# `forgather server -H 0.0.0.0 -p 8765 --cluster <name>` instead of
# just the server invocation. CLUSTER_ADDRESS, when set, appends
# `--cluster-address <ip>`.
CLUSTER="${CLUSTER:-}"
CLUSTER_ADDRESS="${CLUSTER_ADDRESS:-}"
# NO_AUTH=1 starts the server with --no-auth, disabling the bearer-token
# gate. Use ONLY on a trusted LAN: any user on the network can hit the
# API and submit jobs / read state. Intended for smoke tests and
# multi-node testing where token-fetching across N containers is
# operational friction. Default off — production deployments leave the
# token gate in place.
NO_AUTH="${NO_AUTH:-}"
# INSECURE=1 starts the server with --insecure: plaintext HTTP on its
# non-loopback bind. The container's server listens on 0.0.0.0, which
# the server refuses without TLS unless told --insecure. Protected LAN
# only.
INSECURE="${INSECURE:-}"
# TLS_INIT=1 runs `forgather tls init` inside the container on first
# start (no-op if TLS state already exists in the mounted volume).
# Convenience for single-machine HTTPS bring-up; multi-node setups
# should mint per-host certs from a CA holder instead — see
# docs/operations/tls.md.
TLS_INIT="${TLS_INIT:-}"
# DEV opts in to bind-mounting a host-side forgather clone over the
# image's baked-in /opt/forgather/repo. Empty = production mode (default).
# "1" or unset-but-flag-passed = use ${REPO_ROOT}. Any other value
# is treated as an explicit host path.
DEV="${DEV:-}"

# Poll the in-container state volume for the auth-token file the
# server writes on first start. Echoes the token on stdout if found,
# returns non-zero on timeout. Tries up to ~${1:-10} seconds.
read_auth_token() {
    local attempts="${1:-10}"
    local i
    for ((i = 0; i < attempts; i++)); do
        if docker exec "${NAME}" test -f /home/forgather/.config/forgather/server/auth_token 2>/dev/null; then
            docker exec "${NAME}" cat /home/forgather/.config/forgather/server/auth_token
            return 0
        fi
        sleep 1
    done
    return 1
}

# Detect whether the running container has TLS provisioned. Looks
# for the shared config + server cert under the state volume. Echo
# "https" on success, "http" otherwise.
detect_scheme_in_container() {
    if docker exec "${NAME}" sh -c \
        'test -f /home/forgather/.config/forgather/tls/config.yaml \
         && test -f /home/forgather/.config/forgather/tls/server.crt \
         && grep -q "enabled: true" /home/forgather/.config/forgather/tls/config.yaml' \
        2>/dev/null; then
        echo "https"
    else
        echo "http"
    fi
}

do_create_container() {
    GPU_ARGS=()
    if [[ "${GPUS}" != "none" ]]; then
        GPU_ARGS=(--gpus "${GPUS}")
    fi

    # Networking mode: bridge (default, with -p forwards) or host
    # (for multi-node mDNS / multicast discovery).
    NET_ARGS=()
    PORT_ARGS=()
    case "${NETWORK}" in
        host)
            NET_ARGS=(--network host)
            if [[ -n "${EXTRA_PORTS}" ]]; then
                echo "[run.sh] warning: extra ports (--port) are ignored under host networking" >&2
            fi
            echo "[run.sh] networking: host (multi-node-friendly; --server-port/--bind/--port ignored)" >&2
            ;;
        bridge)
            PORT_ARGS=(-p "${HOST_BIND}:${PORT}:8765")
            ;;
        *)
            echo "error: unknown NETWORK=${NETWORK} (expected 'host' or 'bridge')" >&2
            exit 2
            ;;
    esac

    # Build the volume args explicitly. Nothing is mounted unless the
    # user opted in via env var.
    VOLUME_ARGS=()

    if [[ -n "${HF_CACHE_HOST}" ]]; then
        # Lazily create the host dir so the bind-mount lands somewhere.
        mkdir -p "${HF_CACHE_HOST}"
        VOLUME_ARGS+=(-v "${HF_CACHE_HOST}:/home/forgather/.cache/huggingface")
    fi

    if [[ -n "${STATE_VOLUME}" ]]; then
        # Docker's -v LHS accepts both a named-volume identifier and a
        # host path; no need to discriminate.
        VOLUME_ARGS+=(-v "${STATE_VOLUME}:/home/forgather/.config/forgather")
    fi

    # ---- DEV bind-mount (debug only) ---------------------------------
    # Bind-mount a host-side forgather clone over the image's baked-in
    # /opt/forgather/repo. The image is installed editable from that
    # path, so mounting over it makes any host-side edit go live without
    # rebuilding the image.
    DEV_PATH=""
    if [[ -n "${DEV}" ]]; then
        if [[ "${DEV}" == "1" ]]; then
            DEV_PATH="${REPO_ROOT}"
        else
            DEV_PATH="${DEV}"
        fi
        if [[ ! -f "${DEV_PATH}/pyproject.toml" ]]; then
            echo "[run.sh] error: --dev path '${DEV_PATH}' does not look like a Forgather checkout (no pyproject.toml)" >&2
            exit 2
        fi
        VOLUME_ARGS+=(-v "${DEV_PATH}:/opt/forgather/repo")
    fi

    echo "[run.sh] creating container ${NAME} from ${IMAGE}" >&2
    echo "[run.sh]   PUID=$(id -u)  PGID=$(id -g)" >&2
    if [[ "${NETWORK}" == "host" ]]; then
        echo "[run.sh]   port:    host networking (server binds 0.0.0.0:8765 on host)" >&2
    else
        echo "[run.sh]   port:    ${HOST_BIND}:${PORT} -> 8765" >&2
    fi
    if [[ -n "${HF_CACHE_HOST}" ]]; then
        echo "[run.sh]   hf cache: ${HF_CACHE_HOST} -> /home/forgather/.cache/huggingface" >&2
    else
        echo "[run.sh]   hf cache: <not mounted; set HF_CACHE_HOST to share with host>" >&2
    fi
    if [[ -n "${STATE_VOLUME}" ]]; then
        echo "[run.sh]   state:   ${STATE_VOLUME} -> /home/forgather/.config/forgather" >&2
    else
        echo "[run.sh]   state:   <ephemeral; auth token will not persist across docker rm>" >&2
    fi
    if [[ -n "${EXTRA_MOUNTS}" ]]; then
        echo "[run.sh]   extra:   ${EXTRA_MOUNTS}" >&2
    fi
    if [[ -n "${DEV_PATH}" ]]; then
        cat >&2 <<EOF

[run.sh] *** WARNING: DEV mode is enabled ***
[run.sh]   bind-mount: ${DEV_PATH} -> /opt/forgather/repo
[run.sh]
[run.sh]   The runtime image is intended to be IMMUTABLE and IDENTICAL
[run.sh]   across a distribution. The supported deployment model is
[run.sh]   "build once, distribute, run on N nodes" — host-side edits
[run.sh]   bypass that model entirely.
[run.sh]
[run.sh]   Use --dev / DEV= to test a fix WITHOUT rebuilding the image.
[run.sh]   For production, rebuild and redistribute the image instead.

EOF
    fi
    if [[ -n "${CLUSTER}" ]]; then
        if [[ -n "${CLUSTER_ADDRESS}" ]]; then
            echo "[run.sh]   cluster: ${CLUSTER} +address ${CLUSTER_ADDRESS}" >&2
        else
            echo "[run.sh]   cluster: ${CLUSTER}" >&2
        fi
        if [[ "${NETWORK}" != "host" ]]; then
            cat >&2 <<EOF
[run.sh] warning: --cluster is set but the network is ${NETWORK}. Forgather's
[run.sh]   cluster discovery uses mDNS / multicast, which doesn't
[run.sh]   traverse docker bridge networks. Peers on other nodes
[run.sh]   will not see this server. Use --network host for multi-node.
[run.sh]   See docs/guides/multi-node-training.md.
EOF
        fi
    fi

    # --hostname is incompatible with --network host (docker rejects
    # the combination), so only set it under bridge networking.
    HOSTNAME_ARGS=()
    if [[ "${NETWORK}" != "host" ]]; then
        HOSTNAME_ARGS=(--hostname "forgather")
    fi

    # Under host networking, EXTRA_PORTS was already warned about and
    # is intentionally dropped from the docker run line.
    EXTRA_PORTS_FINAL="${EXTRA_PORTS}"
    if [[ "${NETWORK}" == "host" ]]; then
        EXTRA_PORTS_FINAL=""
    fi

    # When CLUSTER, NO_AUTH, INSECURE or TLS_INIT is set, override the image's
    # default CMD so the server starts with the right flags (and TLS
    # state, if applicable). We replicate the default arguments
    # (-H 0.0.0.0 -p 8765) so operators don't have to think about the
    # base CMD; they only care about --cluster / address / auth / tls.
    CMD_ARGS=()
    if [[ -n "${CLUSTER}" || -n "${NO_AUTH}" || -n "${INSECURE}" || -n "${TLS_INIT}" ]]; then
        local server_args=(forgather server -H 0.0.0.0 -p 8765)
        if [[ -n "${CLUSTER}" ]]; then
            server_args+=(--cluster "${CLUSTER}")
            if [[ -n "${CLUSTER_ADDRESS}" ]]; then
                server_args+=(--cluster-address "${CLUSTER_ADDRESS}")
            fi
        fi
        if [[ -n "${NO_AUTH}" ]]; then
            server_args+=(--no-auth)
            echo "[run.sh]   auth: DISABLED (NO_AUTH=${NO_AUTH}); trusted-LAN only" >&2
        fi
        if [[ -n "${INSECURE}" ]]; then
            server_args+=(--insecure)
            echo "[run.sh]   transport: plaintext HTTP (INSECURE=${INSECURE}); protected-LAN only" >&2
        fi
        if [[ -n "${TLS_INIT}" ]]; then
            # Wrap server launch with a one-shot `tls init` if no TLS
            # state exists yet in the (mounted) state volume. Idempotent:
            # subsequent starts find the cert already present and skip.
            # The server argv rides through as "$@" so no argument is
            # re-split or re-quoted.
            CMD_ARGS=(
                sh -c
                'set -e
                 if [ ! -f "$HOME/.config/forgather/tls/server.crt" ]; then
                     forgather tls init
                 else
                     echo "[entrypoint] TLS state already present; skipping tls init"
                 fi
                 exec "$@"'
                sh
                "${server_args[@]}"
            )
            echo "[run.sh]   tls:  TLS_INIT=${TLS_INIT}; will run 'forgather tls init' on first start if needed" >&2
        else
            CMD_ARGS=("${server_args[@]}")
        fi
    fi

    # ``--init`` puts Docker's bundled tini in front of the entrypoint
    # so PID 1 properly reaps orphan grandchildren. The Forgather
    # server spawns training subprocesses (torchrun + workers) that can
    # outlive their immediate parent on a hung save-stop or crash; if
    # they get re-parented to PID 1 and nobody waitpid()s them, they
    # pile up as zombies. The dev image's run wrapper passes --init
    # for the same reason. See docs/guides/multi-node-training.md for
    # the full rationale (the multi-node hang debug session is where
    # this shape of bug surfaces).
    #
    # lib_docker_run_create removes a half-created container on failure
    # and diagnoses GPU errors (see docker/_lib.sh).
    lib_docker_run_create "./fgd --runtime recreate --gpus none" \
        -d \
        --init \
        --name "${NAME}" \
        "${HOSTNAME_ARGS[@]}" \
        "${GPU_ARGS[@]}" \
        "${NET_ARGS[@]}" \
        --shm-size=8g \
        --ipc=host \
        "${PORT_ARGS[@]}" \
        -e "PUID=$(id -u)" \
        -e "PGID=$(id -g)" \
        "${VOLUME_ARGS[@]}" \
        ${EXTRA_PORTS_FINAL} \
        ${EXTRA_MOUNTS} \
        "${IMAGE}" \
        "${CMD_ARGS[@]}"

    echo "[run.sh] container started; waiting for the server..." >&2
    # 2 = the server exited (already explained); 1 = no token yet.
    local rc=0
    print_url_banner 30 || rc=$?
    if [[ "${rc}" == 2 ]]; then
        exit 1
    fi
}

# Print the clickable logged-in URL for the running container. Host +
# port come from the container itself (network mode / published port),
# not from this invocation's env, so the answer is right however the
# container was created. Waits up to ${1:-10}s for the auth token;
# returns non-zero if it never appears.
#
# The operator gets a URL with the token embedded and doesn't have to
# chase it down. The token file is created by the server on first
# start and persists in the state volume across restarts.
# Wait until the server answers its health endpoint, or the container
# exits (the server is its main process). On exit, show why and the
# usual remedy. Returns non-zero unless the server answered.
wait_for_server() {
    local wait="${1:-30}" i scheme
    scheme="$(detect_scheme_in_container 2> /dev/null || echo http)"
    for ((i = 0; i < wait; i++)); do
        if [[ "$(docker inspect -f '{{.State.Running}}' "${NAME}" 2> /dev/null)" != true ]]; then
            cat >&2 <<EOF

[run.sh] the server exited during startup (container ${NAME} stopped).
[run.sh] last lines of its log:
EOF
            local log
            log="$(docker logs --tail 15 "${NAME}" 2>&1)"
            sed 's/^/    /' <<< "${log}" >&2
            # The server's TLS policy refusal: the expected first-start
            # outcome until the container is told which way to go.
            if grep -q "refusing to bind non-loopback host" <<< "${log}"; then
                cat >&2 <<EOF

[run.sh] The container's server listens on 0.0.0.0, which it refuses
[run.sh] without TLS. Recreate the container with one of (plus any
[run.sh] other options you use):
  ./fgd --runtime recreate --tls-init    # HTTPS with a local CA
  ./fgd --runtime recreate --insecure    # plaintext; protected LAN only
EOF
            fi
            return 2
        fi
        if docker exec "${NAME}" python -c '
import ssl, sys, urllib.request
ctx = ssl.create_default_context()
ctx.check_hostname = False
ctx.verify_mode = ssl.CERT_NONE
urllib.request.urlopen(sys.argv[1] + "/api/health", timeout=2, context=ctx)
' "${scheme}://127.0.0.1:8765" > /dev/null 2>&1; then
            return 0
        fi
        sleep 1
    done
    return 1
}

print_url_banner() {
    local wait="${1:-10}"
    local url_host url_port netmode published
    local rc=0
    wait_for_server $((wait > 30 ? wait : 30)) || rc=$?
    if [[ "${rc}" == 2 ]]; then
        return 2
    fi
    netmode="$(docker inspect -f '{{.HostConfig.NetworkMode}}' "${NAME}" 2>/dev/null || echo bridge)"
    if [[ "${netmode}" == "host" ]]; then
        # The server binds 0.0.0.0:8765 directly on the host.
        url_host="127.0.0.1"
        url_port="8765"
    else
        published="$(docker port "${NAME}" 8765/tcp 2>/dev/null | head -n1 || true)"
        if [[ -n "${published}" ]]; then
            url_host="${published%:*}"
            url_port="${published##*:}"
        else
            url_host="${HOST_BIND}"
            url_port="${PORT}"
        fi
        if [[ "${url_host}" == "0.0.0.0" ]]; then
            url_host="127.0.0.1"
        fi
    fi

    local token="" scheme
    if token="$(read_auth_token "${wait}")"; then
        # Pick the scheme the server is actually serving. The server
        # picks TLS up from the shared config inside the container —
        # we report what's there so the clickable URL doesn't 400
        # with "TLS-required" or hit a TLS handshake on a plain HTTP
        # server.
        scheme="$(detect_scheme_in_container)"
        cat >&2 <<EOF

[run.sh] forgather server is up.

  url (clickable):  ${scheme}://${url_host}:${url_port}/?token=${token}
  url (plain):      ${scheme}://${url_host}:${url_port}/
  auth token:       ${token}

Re-fetch later:   ./fgd --runtime url
Diagnostic shell: ./fgd --runtime shell
Server logs:      ./fgd --runtime logs
EOF
        if [[ "${scheme}" == "https" ]]; then
            cat >&2 <<EOF

[run.sh] Note: TLS is enabled. To trust the container's CA on the
[run.sh] host, run:
  docker exec ${NAME} cat /home/forgather/.config/forgather/tls/ca/ca.crt > /tmp/forgather-ca.crt
  # then import /tmp/forgather-ca.crt into your browser or system trust store
[run.sh] See docs/operations/tls.md for the full distribution flow.
EOF
        fi
        return 0
    fi
    scheme="$(detect_scheme_in_container 2>/dev/null || echo http)"
    cat >&2 <<EOF

[run.sh] container is running but the auth token file hasn't appeared yet.
[run.sh] Re-check with:
  ./fgd --runtime url
  ./fgd --runtime logs

  url:    ${scheme}://${url_host}:${url_port}/
EOF
    return 1
}

# ---------- pre-parse: --dev [PATH] -------------------------------
# Recognized anywhere in the argv up to `--exec`, whose arguments are
# the command to run (typical positions: before `--recreate` or alone). Sets DEV; the rest of the dispatch logic
# operates on the unchanged subcommand position (--recreate, --shell,
# etc.). DEV may also have come from the env or the docker.env config
# file — the flag just provides a CLI shortcut.
PARSED_ARGS=()
while [[ $# -gt 0 ]]; do
    case "$1" in
        --dev)
            shift
            if [[ $# -gt 0 && "$1" != --* ]]; then
                DEV="$1"
                shift
            else
                DEV=1
            fi
            ;;
        --exec)
            PARSED_ARGS+=("$@")
            break
            ;;
        *)
            PARSED_ARGS+=("$1")
            shift
            ;;
    esac
done
set -- "${PARSED_ARGS[@]}"

# ---------- subcommand dispatch -----------------------------------
# Common subcommands (--status, --stop, --rm) are handled by the
# shared lib; image-specific ones live below.

if lib_handle_common_subcommand "${1:-}"; then
    exit 0
fi

case "${1:-}" in
    --logs)
        lib_ensure_running
        exec docker logs -f "${NAME}"
        ;;
    --shell)
        lib_ensure_running
        # Block until the entrypoint's PUID remap completes so the
        # ``-u forgather`` resolution below doesn't race against
        # ``usermod`` and land at the pre-remap UID.
        lib_wait_for_entrypoint_remap
        exec docker exec -it \
            -u forgather \
            -e "TERM=${TERM:-xterm-256color}" \
            "${NAME}" \
            bash -l
        ;;
    --token)
        lib_ensure_running
        if ! read_auth_token 10; then
            echo "[run.sh] timed out waiting for auth token; check './fgd --runtime logs'" >&2
            exit 1
        fi
        ;;
    --url)
        lib_ensure_running
        print_url_banner 10
        ;;
    --exec)
        # Run a command as the in-image user (fgd's `exec`). Allocate a
        # TTY only when attached to one, so it also works in scripts.
        shift
        if [[ $# -eq 0 ]]; then
            echo "[run.sh] --exec needs a command" >&2
            exit 2
        fi
        lib_ensure_running
        lib_wait_for_entrypoint_remap
        TTY_ARGS=(-i)
        if [[ -t 0 && -t 1 ]]; then
            TTY_ARGS=(-it -e "TERM=${TERM:-xterm-256color}")
        fi
        exec docker exec "${TTY_ARGS[@]}" -u forgather "${NAME}" "$@"
        ;;
    --recreate)
        if [[ "$(lib_container_state)" != "absent" ]]; then
            echo "[run.sh] removing existing ${NAME}" >&2
            docker rm -f "${NAME}" > /dev/null
        fi
        do_create_container
        ;;
    -h|--help)
        sed -n '2,115p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
        ;;
    "")
        lib_ensure_running
        ;;
    *)
        echo "unknown subcommand: $1 (try --help)" >&2
        exit 2
        ;;
esac
