#!/bin/bash
# Shared scaffolding for the per-image scripts behind ./fgd (docker/run and
# docker/runtime/run.sh). NOT a standalone script — sourced by the
# wrappers via `. "$(dirname "${BASH_SOURCE[0]}")/_lib.sh"` (or with
# the appropriate relative path).
#
# What lives here:
#   - lib_load_config           load $XDG_CONFIG_HOME/forgather/docker.env
#                               (or ~/.config/forgather/docker.env) so
#                               operators can persist env-overrides
#   - lib_container_state       prints "running" / "stopped" / "absent"
#                               for ${NAME}
#   - lib_ensure_running        the create-or-start dispatch shared by
#                               both wrappers; calls do_create_container
#                               (image-specific, defined by the caller)
#                               on the absent path
#   - lib_docker_run_create <retry-hint> <docker-run-args...>
#                               `docker run` for do_create_container:
#                               on failure, removes the half-created
#                               container and prints a diagnosis of
#                               GPU (NVIDIA / CDI) errors
#   - lib_handle_common_subcommand <subcommand>
#                               returns 0 (handled, caller should exit)
#                               or 1 (unhandled, caller's own logic
#                               should take over) for the subcommands
#                               the two wrappers share verbatim:
#                               --status, --stop, --rm
#
# Caller contract:
#   - Define ${NAME} (container name) before calling these.
#   - Define a `do_create_container` shell function for
#     lib_ensure_running to call. The function takes no args.
#
# Image-specific subcommands (--recreate / --logs / --shell / --token /
# --help and the wrapper-specific defaults) stay in the per-image
# script; the lib doesn't try to abstract everything.

# -------- env-override config file --------
# Source $FORGATHER_DOCKER_CONFIG (or the default
# ~/.config/forgather/docker.env) so operators can persist EXTRA_MOUNTS,
# GPUS, NETWORK, etc., across invocations. Any var the caller wants to
# pick up from the config file must use the `: "${VAR:=default}"`
# pattern *after* this returns, so a command-line `VAR=... ./run`
# (or `VAR=... runtime/run.sh`) still wins over the file.
lib_load_config() {
    local config_file="${FORGATHER_DOCKER_CONFIG:-${XDG_CONFIG_HOME:-$HOME/.config}/forgather/docker.env}"
    if [[ -f "${config_file}" ]]; then
        # shellcheck disable=SC1090
        source "${config_file}"
    fi
}

# -------- container state inspection --------
lib_container_state() {
    # Prints "running", "stopped", or "absent" for ${NAME}.
    local s
    s="$(docker inspect -f '{{.State.Status}}' "${NAME}" 2>/dev/null || true)"
    case "${s}" in
        running) echo running ;;
        "") echo absent ;;
        *) echo stopped ;;
    esac
}

# -------- start-or-create dispatch --------
# Caller must have defined `do_create_container`. We call it on the
# absent path; the existing-but-stopped path just `docker start`s.
#
# Callers that need to wait for the entrypoint's PUID remap before
# attaching (i.e. the runtime image, which usermods at container
# start) should call ``lib_wait_for_entrypoint_remap`` themselves
# after this returns. The dev image bakes the host user directly
# and does no runtime remap, so it doesn't need the wait.
lib_ensure_running() {
    local state
    state="$(lib_container_state)"
    case "${state}" in
        running)
            ;;
        stopped)
            echo "[${0##*/}] starting existing container ${NAME}" >&2
            docker start "${NAME}" > /dev/null
            ;;
        absent)
            do_create_container
            ;;
    esac
}

# -------- create the container, diagnosing failures --------
# Usage: lib_docker_run_create <retry-cmd> <docker run args...>
#
# Runs ``docker run <args>`` (stdout discarded; stderr streamed live,
# so image-pull progress and warnings still show). On failure,
# ``docker rm -f``s the half-created ${NAME}, prints a hint for GPU
# errors, and exits with docker's status. <retry-cmd> is the fgd
# command line to suggest for a CPU-only retry (e.g.
# "./fgd recreate --gpus none").
#
# Why the cleanup: ``docker run -d`` can fail AFTER docker has
# registered the container (GPU errors surface at task-create time).
# A leftover would be ``docker start``ed by the next invocation with
# its original, broken create-time options. A name conflict is the
# exception: then ${NAME} is someone else's (possibly running)
# container and is left alone.
#
# Why the diagnosis: recent Docker releases resolve ``--gpus`` through
# the host's NVIDIA CDI spec (/etc/cdi/nvidia.yaml or
# /var/run/cdi/nvidia.yaml) and inject the devices, libraries and
# sockets it lists. The spec is a snapshot taken when it was
# generated. After a driver upgrade, rollback or reinstall it can name
# files that no longer exist -- typically
# /run/nvidia-persistenced/socket, which disappears when the upgrade
# stops nvidia-persistenced -- and every ``--gpus`` container on the
# host then fails with "failed to fulfil mount request: open <path>:
# no such file or directory". The toolkit's nvidia-cdi-refresh service
# normally regenerates the spec, but it gives up if it runs while the
# driver and its libraries mismatch mid-upgrade (and its .path
# watcher then stays failed). Nothing about the image is wrong, so
# rebuilding and recreating doesn't help; the spec must be
# regenerated on the host.
lib_docker_run_create() {
    local retry_cmd="$1"
    shift
    local tag="[${0##*/}]" err rc=0
    # Show docker's stderr as it arrives while keeping a copy for the
    # diagnosis below (no temp file to leak on Ctrl-C). Not
    # ``tee /dev/stderr``: on Linux that reopens the target and
    # truncates it when stderr is redirected to a file.
    local line
    err="$(
        set +e
        docker run "$@" 2>&1 > /dev/null | while IFS= read -r line || [[ -n "${line}" ]]; do
            printf '%s\n' "${line}" >&2
            printf '%s\n' "${line}"
        done
        exit "${PIPESTATUS[0]}"
    )" || rc=$?
    if [[ "${rc}" -eq 0 ]]; then
        return 0
    fi

    if grep -q 'is already in use by container' <<< "${err}"; then
        echo "${tag} docker run failed (exit ${rc}): a container named ${NAME} already exists; leaving it alone" >&2
        exit "${rc}"
    fi
    echo "${tag} docker run failed (exit ${rc}); removing partially-created container" >&2
    docker rm -f "${NAME}" > /dev/null 2>&1 || true

    # Only GPU-injection failures get a hint; match docker's / the
    # toolkit's own messages rather than bare words like "nvidia",
    # which can appear in an image or mount path.
    if [[ "${GPUS:-all}" == "none" ]] || ! grep -qE \
        'failed to fulfil mount request|CDI|could not select device driver|nvidia-container|nvidia-persistenced' \
        <<< "${err}"; then
        exit "${rc}"
    fi

    # The checks below inspect this machine; they mean nothing for a
    # remote daemon.
    if [[ -n "${DOCKER_HOST:-}" && "${DOCKER_HOST}" != unix://* ]]; then
        echo "${tag} hint: GPU setup failed on the Docker host (${DOCKER_HOST})." >&2
        echo "${tag}   See Troubleshooting in docs/getting-started/docker.md," >&2
        echo "${tag}   or run without GPUs: ${retry_cmd}" >&2
        exit "${rc}"
    fi

    if ! timeout 20 nvidia-smi -L > /dev/null 2>&1; then
        echo "${tag} hint: the host's NVIDIA driver isn't working (nvidia-smi fails)." >&2
        echo "${tag}   Fix the driver (a reboot often does, after an upgrade)," >&2
        echo "${tag}   or run without GPUs: ${retry_cmd}" >&2
        exit "${rc}"
    fi

    if grep -q 'could not select device driver' <<< "${err}" \
        || ! command -v nvidia-ctk > /dev/null 2>&1; then
        echo "${tag} hint: the driver works, but Docker can't hand GPUs to containers:" >&2
        echo "${tag}   the NVIDIA Container Toolkit is missing or not configured. Install" >&2
        echo "${tag}   nvidia-container-toolkit, then on the host:" >&2
        echo "${tag}     sudo nvidia-ctk runtime configure --runtime=docker" >&2
        echo "${tag}     sudo systemctl restart docker" >&2
        echo "${tag}   Or run without GPUs: ${retry_cmd}" >&2
        exit "${rc}"
    fi

    # Driver and toolkit are present, so the spec is stale or missing.
    local spec specs=()
    for spec in /etc/cdi/nvidia.yaml /var/run/cdi/nvidia.yaml; do
        [[ -f "${spec}" ]] && specs+=("${spec}")
    done
    if (( ${#specs[@]} )); then
        echo "${tag} hint: nvidia-smi works, so the NVIDIA CDI spec (${specs[*]}) is most" >&2
        echo "${tag}   likely stale -- common after a driver upgrade or rollback." >&2
    else
        echo "${tag} hint: nvidia-smi works, but there is no NVIDIA CDI spec" >&2
        echo "${tag}   (/etc/cdi/nvidia.yaml or /var/run/cdi/nvidia.yaml)." >&2
    fi
    echo "${tag}   Regenerate it on the host, then retry:" >&2
    if systemctl cat nvidia-cdi-refresh.service > /dev/null 2>&1; then
        echo "${tag}     sudo systemctl restart nvidia-cdi-refresh.service nvidia-cdi-refresh.path" >&2
        echo "${tag}   (this also re-arms the watcher that refreshes it on driver changes;" >&2
        echo "${tag}   a reboot works too). Without that service:" >&2
    fi
    echo "${tag}     sudo nvidia-ctk cdi generate --output=${specs[0]:-/var/run/cdi/nvidia.yaml}" >&2
    if grep -q 'nvidia-persistenced' <<< "${err}"; then
        echo "${tag}   Or restart the persistence daemon whose socket the spec names:" >&2
        echo "${tag}     sudo systemctl start nvidia-persistenced" >&2
    fi
    echo "${tag}   To run without GPUs instead: ${retry_cmd}" >&2
    exit "${rc}"
}

# -------- wait for the entrypoint's privilege-drop --------
# Only relevant for images whose entrypoint does a runtime UID remap
# (i.e. ``Dockerfile.runtime``). The entrypoint runs as root, does
# usermod to PUID, then execs gosu to drop privileges. ``docker run
# -d`` returns as soon as PID 1 starts, BEFORE the entrypoint has
# had a chance to run usermod — so a follow-up ``docker exec -u
# <name>`` can race against the entrypoint and resolve the username
# to its pre-remap UID. After the remap that pre-remap UID is no
# longer in /etc/passwd, leaving the attached shell at an orphaned
# UID it can't look up (whoami fails, sudo refuses, $HOME is
# inaccessible).
#
# Poll the in-image user's /etc/passwd entry via a one-shot
# ``docker exec`` until ``id -u <name>`` reports the target PUID
# — that's the unambiguous signal the entrypoint has finished
# usermod. Using docker exec (rather than reading PID 1's UID from
# /proc) keeps the check tini-agnostic: ``--init`` puts tini at PID
# 1 (always root), so PID-1-UID polling would never converge.
#
# Caller must set ``USER_NAME_IN_IMAGE`` to the build-time username
# (e.g. ``forgather`` for the runtime image) before invoking.
lib_wait_for_entrypoint_remap() {
    local user="${USER_NAME_IN_IMAGE:?USER_NAME_IN_IMAGE must be set}"
    local expected="${PUID:-$(id -u)}"
    local elapsed=0 actual
    while (( elapsed < 100 )); do  # 10s total at 100ms granularity
        actual="$(docker exec "${NAME}" id -u "${user}" 2>/dev/null || true)"
        if [[ "${actual}" == "${expected}" ]]; then
            return 0
        fi
        sleep 0.1
        elapsed=$((elapsed + 1))
    done
    echo "[${0##*/}] warning: container entrypoint did not complete UID remap within 10s — attached shell may land at the wrong UID" >&2
}

# -------- shared subcommand handler --------
# Returns 0 if the subcommand was handled (caller should exit 0).
# Returns 1 if the subcommand was not one of the shared set (caller
# falls through to its own dispatch).
lib_handle_common_subcommand() {
    case "${1:-__unset__}" in
        --status)
            echo "container: ${NAME}"
            echo "state:     $(lib_container_state)"
            if [[ "$(lib_container_state)" != "absent" ]]; then
                docker inspect -f \
                    'image:     {{.Config.Image}}{{"\n"}}network:   {{.HostConfig.NetworkMode}}{{"\n"}}started:   {{.State.StartedAt}}' \
                    "${NAME}" 2>/dev/null || true
            fi
            return 0
            ;;
        --stop)
            if [[ "$(lib_container_state)" == "running" ]]; then
                echo "[${0##*/}] stopping ${NAME}" >&2
                docker stop "${NAME}" > /dev/null
            else
                echo "[${0##*/}] container ${NAME} is not running" >&2
            fi
            return 0
            ;;
        --rm)
            if [[ "$(lib_container_state)" != "absent" ]]; then
                echo "[${0##*/}] removing ${NAME}" >&2
                docker rm -f "${NAME}" > /dev/null
            else
                echo "[${0##*/}] container ${NAME} does not exist" >&2
            fi
            return 0
            ;;
    esac
    return 1
}
