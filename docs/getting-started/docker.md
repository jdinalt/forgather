# Forgather Docker images

Two images, distinct roles:

| | **Dev image** (`Dockerfile`) | **Runtime image** (`Dockerfile.runtime`) |
| - | - | - |
| **Audience** | Forgather developers, release testing | Operators, end users, cluster deployments |
| **Source code** | Bind-mounted from your host clone | Cloned from git at build time, baked into `/opt/forgather/repo` |
| **Default command** | `bash -l` | `forgather server -H 0.0.0.0 -p 8765` |
| **Mutability** | Mutable (host-clone bind-mount, edits go live) | **Immutable by design** (build once, distribute identical) |
| **Networking default** | `--network host` (Linux only) | Bridge with `-p 8765:8765` (portable) |
| **Multi-node** | `--network host` works out of the box | `NETWORK=host` opt-in required |
| **User identity** | Host operator's UID/GID/name baked in at build time via `./fgd build` build args | Fixed in-container user (`forgather`, UID 1000), remapped to host's PUID/PGID at container start via `gosu` |
| **Distributable** | **No** — scoped to the user who built it (single-host, single-user) | Yes — build once, deploy anywhere |

The two images share the entrypoint script (`docker/entrypoint.sh`)
and a shared shell library for run-script scaffolding
(`docker/_lib.sh`), but they pursue different user-identity stories:
the dev image is built per-operator so the in-container user IS the
host operator from the first instant (no usermod, no gosu drop, no
race); the runtime image is portable and does the PUID/PGID-via-gosu
remap at container start.

**Which to pick:**

- Hacking on Forgather — **dev image**.
- Running Forgather as a server on your machine for actual training,
  with no plan to modify the source — **runtime image**.
- Distributing a fixed Forgather build to a multi-machine cluster —
  **runtime image**, definitively. Build once, push, run on N nodes.
- Iterating on the Docker tooling itself — both, but most changes
  start with the dev image.

---

## Quick start

```bash
./fgd build              # build the dev image (forgather-dev:<your-host-username>)
./fgd server             # start the container + Forgather server; prints a logged-in URL
```

Open the printed `http://127.0.0.1:8765/?token=...` URL in a browser.
The server keeps running in the background; `./fgd shell` opens a shell
in the same container (the repo is bind-mounted at the same path, the
venv is on `PATH`, GPUs are visible), and `./fgd server stop` /
`./fgd down` stop the server / the container.

For the runtime image, add `--runtime`:

```bash
./fgd --runtime build               # build forgather:latest
./fgd --runtime server --tls-init   # start the container (the server is its main process); prints the URL
```

The runtime container's server listens on `0.0.0.0`, which the server
refuses without TLS. The first start chooses: `--tls-init` serves HTTPS
with a local CA, `--insecure` serves plaintext HTTP for a protected
LAN. Without either (and no TLS state already in the state volume) the
server exits at startup, and `./fgd` shows its log and these two
options.

The first build of either image pulls ~3 GB of dependencies (PyTorch
and friends); rebuilds reuse the layer cache.

---

## CLI reference

`./fgd` (repo root) is the single entry point for both images. It
calls the per-image scripts under `docker/` (`docker/build`,
`docker/run`, `docker/runtime/build.sh`, `docker/runtime/run.sh`),
which are internal: invoked directly they still work but print a
deprecation note. This section lists every command, flag and env var.
For the conceptual context behind each (e.g. why the PUID/PGID remap
exists, why mDNS needs `--network host`, why the runtime image is
immutable by design), see [Shared concerns](#shared-concerns),
[Dev image specifics](#dev-image-specifics), and
[Runtime image specifics](#runtime-image-specifics) below.

```text
./fgd [--runtime] <command> [args...]
./fgd help
```

`--runtime` selects the runtime image; the default is the dev image.
Set `FGD_IMAGE=runtime` (e.g. in the
[persistent overrides file](#persistent-overrides)) to make the
runtime image the default; `--dev-image` then selects the dev image.

### Commands

| Command | Dev image | Runtime image |
| - | - | - |
| `build [ARGS...]` | Build the dev image; ARGS go to the [dev build](#build-the-dev-image). | Build the runtime image; ARGS go to the [runtime build](#build-the-runtime-image). |
| `server [start] [-- SERVER_ARGS...]` | Create/start the container if needed, run `forgather server` in it in the background, wait until it answers, print its URL. Left alone if already running. With no `SERVER_ARGS` this is exactly `forgather server` run inside the container, configured by its [config file](#configuring-the-dev-image-server); `SERVER_ARGS` override it, mainly for debugging. | Create/start the container (the server is its main process) and print its URL. Server settings are [container options](#runtime-container-settings) (`--cluster`, `--no-auth`, ...), applied at creation. |
| `server stop` | Stop the server; the container keeps running. | Stop the container. |
| `server restart [-- SERVER_ARGS...]` | Stop, then start the server (e.g. to pick up code changes). | Stop and start the container. |
| `server status` | Is the server running? | Container state. |
| `url` | Print the logged-in URL of the running server. | Same. |
| `logs [-f]` | Show (`-f`: follow) the server log, `~/.local/state/forgather/fgd-server-<container>.log` (owner-only: it contains the login URL). | `docker logs -f` — server and entrypoint output. |
| `shell` | Interactive `bash -l` at the repo path. | Diagnostic `bash -l` as the in-image `forgather` user. |
| `exec CMD [ARGS...]` | Run a command in the container (a TTY is allocated only when attached to one, so it also works in scripts). | Same, as the `forgather` user. |
| `up` | Create or start the container without starting a server or a shell. | Create or start the container. |
| `down` | Stop the container (and the server in it); the filesystem is kept. | Same; the state volume persists. |
| `rm` | Stop and remove the container. | Same. The state volume is NOT removed — destroy that explicitly with `docker volume rm forgather-state`. |
| `recreate` | Remove and create the container afresh. Accepts the [container options](#dev-container-settings); required for a change of options to take effect, and to roll forward to a rebuilt image. | Same. |
| `tls-init [ARGS...]` | Set up TLS (see [Serving HTTPS](#serving-https)): runs `forgather tls init ARGS` in the container — creates a local CA and a server certificate for the host's auto-detected names and IPs, and turns TLS on. ARGS: `--hostname NAME` / `--ip IP` (extra names, repeatable), `--force` (replace the CA). Takes effect at the next server start. | Same, in the state volume; restart with `./fgd --runtime server restart`. |
| `status` | Container state, image, network mode, started-at; plus server state. | Container state, image, network mode, started-at. |
| `help` | Print usage. | |

#### Configuring the dev-image server

`./fgd server` runs `forgather server`, which reads its settings from
`~/.config/forgather/server/server_config.yaml` (created with commented
defaults on first start; the dev container shares your home directory,
so it is the same file inside and outside the container). Set the
server's options there — host, port, cluster name, auth, and so on —
rather than on the `./fgd` command line. `./fgd` reads the host and
port from the same file to find the server and print its URL.
Arguments after `--` (`./fgd server -- --log-level DEBUG`) are passed
to `forgather server` and override the file for that run, as they
would on its own command line.

The dev container is long-lived: its main process is `sleep infinity`,
so logging out of a shell does not stop it, and a server started with
`./fgd server` keeps running across shells. A server started by hand
from `./fgd shell` works too; `./fgd server` detects a server
already answering on its port and leaves it alone, but `server stop`
only stops servers that `./fgd server` started.

Under bridge networking (`--network bridge`) the dev-image server must
bind `0.0.0.0` inside the container for the port forward to reach it,
and `./fgd server` passes `-H 0.0.0.0` unless the server's config file
(or its arguments) sets a host. The server refuses a non-loopback bind
without TLS; set up TLS (`./fgd tls-init`, below) or opt into
plaintext explicitly (`insecure: true` in the config file, or
`./fgd server -- --insecure`).
The default host networking binds loopback and needs neither.

#### Serving HTTPS

Out of the box the dev-image server listens on `127.0.0.1:8765` over
HTTP: reachable from a browser on the same machine only. To reach it
from other machines, serve HTTPS on the network:

```bash
./fgd tls-init           # once: local CA + server certificate, TLS on
# in ~/.config/forgather/server/server_config.yaml:
#   args:
#     host: 0.0.0.0
./fgd server restart     # the printed URL is now https://
```

The certificate covers the names and IPs `forgather tls init` detects
in the container — this machine's, under the default host networking.
Under bridge networking `./fgd tls-init` adds this machine's hostname;
add any other name browsers will use with `--hostname` / `--ip`.
Browsers warn until they trust the CA; copy
`~/.config/forgather/tls/ca/ca.crt` (public, no key) to the browser's
machine and install it — see
[Trusting the CA from a browser](../operations/tls.md#trusting-the-ca-from-a-browser).
The [server walkthrough](../guides/forgather-server-walkthrough.md#reaching-a-remote-host)
covers remote access step by step, including the SSH-tunnel
alternative.

### Build the dev image

```text
./fgd build [TAG] [--claude] [--cpu] [-- DOCKER_BUILD_ARGS...]
./fgd build --help
```

Build the dev image (`Dockerfile`). The image is **single-user and
host-scoped**: the build reads `id -u` / `id -g` / `id -un` from the
calling shell and passes them as `USER_UID` / `USER_GID` / `USER_NAME`
build args, baking the host operator's identity directly into the
image. There's no runtime usermod / gosu drop — the in-container user
IS the host user from container start. (For the
build-once-deploy-everywhere, user-agnostic story, use the runtime
image instead.)

After the docker build succeeds, the build runs `./build-webui.sh` in a
transient container against your host clone so the SPA `dist/` is
ready before the server starts. Skip with `SKIP_WEBUI_BUILD=1` (e.g.
when iterating on the SPA via `npm run dev`).

The post-step renames the inactive platform's install to
`tools/forgather_server/webui/.node_modules-<that-platform>/` and
renames the matching platform's sibling (if any) back into
`node_modules/`, which is always a real directory at npm-install time.
The mechanism is two `mv` calls — no git stash, no symlinks. On a
multi-platform host pool sharing one checkout — including the NFS
pattern the multi-node smoke test uses — `linux-x86_64`,
`linux-aarch64`, etc. keep separate installs side-by-side and don't
have to re-run `npm install` when you switch hosts. The
`.node_modules-*/` siblings are gitignored.

The default tag is `forgather-dev:<host-username>` so multiple
operators on a shared host don't collide on a single
`forgather-dev:latest` tag.

The build refuses to run as `uid 0` — baking root into the image would
collide with the existing in-image root account. Re-run as a regular
user, or use the runtime image which is user-agnostic.

**Positional argument**

| Arg | Default | Notes |
| - | - | - |
| `TAG` | `forgather-dev:<host-username>` | Image tag. Combine with `IMAGE=` when creating the container to use a non-default build. |

**Flags**

| Flag | Effect |
| - | - |
| `--claude` | Bake in Claude Code (`@anthropic-ai/claude-code`) via npm global. Off by default; the bind-mounted `$HOME` already exposes a host-side install if you have one. |
| `--cpu` | CPU-only torch: a much smaller image with no `nvidia-*` libraries, for CI, docs, or GPU-less hosts. Pair with `GPUS=none`. |
| `--` | Separator: everything after passes through to `docker build` (e.g. `--no-cache`, `--progress=plain`). |
| `-h` / `--help` | Print usage and exit. |

**Env vars**

| Var | Default | Effect |
| - | - | - |
| `SKIP_WEBUI_BUILD` | _unset_ | Skip the post-build `./build-webui.sh` step. Use when you'll run Vite via `npm run dev` instead of consuming the static `dist/`. |

**Examples**

```bash
./fgd build                                    # default tag
./fgd build forgather-dev:experiment           # custom tag
./fgd build --claude                           # bake in Claude Code
./fgd build --cpu                              # CPU-only image
./fgd build -- --no-cache                      # force a clean rebuild
./fgd build forgather-dev:claude --claude -- --no-cache
SKIP_WEBUI_BUILD=1 ./fgd build                 # no SPA post-step
```

### Dev container settings

Options of `./fgd up`, `./fgd server` and `./fgd recreate` (`--name`
goes before the command). They apply when the container is created —
use `./fgd recreate <options>` to change an existing container; `./fgd`
warns when options are given for a container that already exists. The
`docker.env` column names the variable that sets the same default in
the [persistent overrides file](#persistent-overrides); an option on
the command line wins over it.

| Option | `docker.env` | Default | Effect |
| - | - | - | - |
| `--name NAME` *(before the command)* | `NAME` | `forgather-dev-${USER}` | Container name. Useful when running multiple variants side-by-side — pass the same `--name` to every `./fgd` command for that container. |
| `--image TAG` | `IMAGE` | `forgather-dev:<host-username>` | Image to run. Combine with `./fgd build TAG` to test a different build. |
| `--gpus SPEC` | `GPUS` | `all` | `all`, `none` (no GPU access; required on hosts without an NVIDIA driver), or a device list such as `0,1`. In `docker.env`, a device list needs the quoting `docker --gpus` expects: `'"device=0,1"'`. |
| `--network MODE` | `NETWORK` | `host` | `host` or `bridge`. Host networking is Linux-only and the most ergonomic; bridge publishes the service ports (8765, 8137, 6006, 8000) explicitly. |
| `--bind ADDR` | `HOST_BIND` | `127.0.0.1` | Bridge mode only — host address the ports are published on. `0.0.0.0` exposes them on the LAN. |
| `--port [ADDR:]HOST:CTR` or `--port PORT` | `EXTRA_PORTS` (raw `-p` args) | _none_ | Bridge mode only — publish an extra port, e.g. `--port 5173` for a Vite dev server (`PORT` alone publishes the same number on both sides). Repeatable. `ADDR` defaults to the `--bind` address. Ignored, with a warning, under host networking. |
| `--mount SRC[:DST]` | `EXTRA_MOUNTS` (raw `-v` args) | _none_ | Bind-mount a host path, e.g. `--mount /scratch`. A relative `SRC` is resolved against the current directory; `DST` (absolute) defaults to `SRC`. Repeatable; adds to the `docker.env` mounts. Paths can't contain whitespace. |

**Examples**

```bash
./fgd server                                   # container + server, prints URL
./fgd server -- --log-level DEBUG              # override the config file (debugging)
./fgd shell                                    # interactive shell
./fgd exec forgather ls -r                     # one-shot command
./fgd status                                   # state probe
./fgd recreate                                 # roll forward to a new image

./fgd recreate --gpus none                      # CPU only
./fgd recreate --gpus 0,1                       # subset of GPUs
./fgd recreate --mount /mnt/rust
./fgd recreate --network bridge --bind 0.0.0.0
./fgd recreate --image forgather-dev:experiment
```

### Build the runtime image

```text
./fgd --runtime build [TAG] [--cpu] [-- DOCKER_BUILD_ARGS...]
./fgd --runtime build --help
```

Build the runtime image (`Dockerfile.runtime`). Source comes from
git (default `dev` branch); the SPA is built inside the image, so
nothing has to be present on the host beyond the `Dockerfile.runtime`
itself. The result is generic and immutable — distribute identical
copies to N nodes.

**Positional argument**

| Arg | Default | Notes |
| - | - | - |
| `TAG` | `forgather:latest` | Image tag. Use a versioned tag for distribution (e.g. `ghcr.io/jdinalt/forgather:1.3.0`). |

**Env vars**

| Var | Default | Effect |
| - | - | - |
| `FORGATHER_GIT_URL` | `https://github.com/jdinalt/forgather.git` | Repo to clone. Override to build from a fork. |
| `FORGATHER_GIT_REF` | `dev` | Branch / tag / SHA to check out. Pin to a release tag (e.g. `v1.0.0`) for reproducible distribution. |
| `FORGATHER_SOURCE_DIR` | _unset_ | Air-gap mode: instead of `git clone`, copy the source from this path inside the build context. Threaded through only when invoking `docker build` directly (`./fgd` does not pass it). |

**Flags / passthrough**

| Flag | Effect |
| - | - |
| `--cpu` | CPU-only torch (smaller image, no `nvidia-*` libraries). |
| `--` | Separator: everything after passes through to `docker build`. |
| `-h` / `--help` | Print usage and exit. |

**Examples**

```bash
./fgd --runtime build                                         # default tag, dev branch
./fgd --runtime build ghcr.io/me/forgather:1.1.0              # custom tag
FORGATHER_GIT_REF=v1.0.0 ./fgd --runtime build                # pin a release
FORGATHER_GIT_REF=feature/foo ./fgd --runtime build           # iterate on a branch
./fgd --runtime build -- --no-cache                           # force clean rebuild

# Air-gapped (no git access from the build context):
docker build -t forgather:offline \
    --build-arg FORGATHER_SOURCE_DIR=. \
    -f Dockerfile.runtime .
```

### Runtime container settings

The container's command is `forgather server -H 0.0.0.0 -p 8765`
(the container exits if this returns). The server refuses that bind
without TLS, so a container needs `--tls-init`, `--insecure`, or TLS
state already in its state volume (shared with the host, or baked into
the image — see [TLS](../operations/tls.md#docker-runtime-image)).
When the container is created, `./fgd` waits for the server to answer
and prints a clickable token URL, or, if the server exits, its log and
the remedy; `./fgd --runtime url` prints the URL again later.

Options of `./fgd --runtime up`, `server` and `recreate`, applied when
the container is created (as for the dev image; the `docker.env`
column names the matching [persistent override](#persistent-overrides)):

| Option | `docker.env` | Default | Effect |
| - | - | - | - |
| `--name NAME` *(before the command)* | `NAME` | `forgather-server` | Container name. |
| `--image TAG` | `IMAGE` | `forgather:latest` | Image to run (e.g. `ghcr.io/me/forgather:1.1.0` for a versioned release). |
| `--network MODE` | `NETWORK` | `bridge` | `bridge` (publishing `--bind`:`--server-port` → 8765) or `host`. **Use `host` for multi-node** — Forgather's mDNS multicast cluster discovery doesn't traverse Docker bridge networks. Under host networking, `--server-port`, `--bind` and `--port` are ignored. |
| `--server-port N` | `PORT` | `8765` | Bridge only — host port published for the server. |
| `--bind ADDR` | `HOST_BIND` | `127.0.0.1` | Bridge only — host address the ports are published on. `0.0.0.0` exposes them on the LAN; the auth token still gates. |
| `--gpus SPEC` | `GPUS` | `all` | `all`, `none`, or a device list such as `0,1`. |
| `--hf-cache [PATH]` | `HF_CACHE_HOST` | _off_ | Bind-mount a host HuggingFace cache (default `~/.cache/huggingface`) at `/home/forgather/.cache/huggingface`, creating it if needed — to share downloads with a host-side install. |
| `--state-volume VOL` | `STATE_VOLUME` | `forgather-state` (named volume) | Mounted at `/home/forgather/.config/forgather` for auth-token / queue / GPU policy. A host path bind-mounts it (e.g. to share state with the dev image); `''` means none — ephemeral state, and the token rotates on every recreate. |
| `--mount SRC[:DST]` | `EXTRA_MOUNTS` | _none_ | Bind-mount a host path, as for the dev image. Repeatable. |
| `--port [ADDR:]HOST:CTR` or `--port PORT` | `EXTRA_PORTS` | _none_ | Bridge only — publish an extra port (e.g. `--port 6006` for tensorboard). Repeatable. |
| `--cluster NAME` | `CLUSTER` | _unset_ | Start the server with `--cluster NAME`. **Use with `--network host`** — bridge networking breaks mDNS discovery; a warning is printed otherwise. |
| `--cluster-address IP` | `CLUSTER_ADDRESS` | _unset_ | With `--cluster`: the address advertised to peers over mDNS, overriding the auto-detected interface IP. Useful behind NAT or with multiple network interfaces. |
| `--no-auth` | `NO_AUTH=1` | _off_ | Start the server with `--no-auth` (no bearer-token gate). **Trusted-LAN only** — any host on the network can hit the API. Used by the multi-node smoke test to avoid token-fetching across N containers. |
| `--insecure` | `INSECURE=1` | _off_ | Start the server with `--insecure`: plaintext HTTP on its `0.0.0.0` bind. **Protected-LAN only** — the token and all traffic cross the network in cleartext. The alternative to `--tls-init` for a container without TLS state. |
| `--tls-init` | `TLS_INIT=1` | _off_ | Run `forgather tls init` in the container on first start (a no-op if TLS state is already in the state volume). One-shot HTTPS bring-up. Full reference: [TLS](../operations/tls.md#docker-runtime-image). |
| `--dev [PATH]` | `DEV` | _off_ | DEBUG ONLY. Mount this clone (or `PATH`) over `/opt/forgather/repo`; a prominent warning is printed at container create. See [`--dev`](#testing-fixes-without-rebuilding-dev-debug-only) below. |

**Examples**

```bash
# Single-node, default networking:
./fgd --runtime server --tls-init                 # create + start (HTTPS); prints token URL
./fgd --runtime server --insecure                 # ... or plaintext, on a protected LAN
./fgd --runtime status                            # state probe
./fgd --runtime url                               # print the URL again
./fgd --runtime shell                             # diagnostic shell
./fgd --runtime recreate                          # roll forward to a new image
./fgd --runtime logs                              # follow server logs

# Multi-node (each node also needs TLS state or --insecure; see the
# TLS guide for sharing one CA across nodes):
./fgd --runtime server --network host --cluster lab --insecure
./fgd --runtime server --network host --cluster lab --insecure \
    --cluster-address 192.168.1.27

# Trusted-LAN testing without a token gate:
./fgd --runtime server --network host --no-auth --insecure

# Share state with the dev image (same auth token, queue, configs):
./fgd --runtime server --state-volume $HOME/.config/forgather

# Debug-only: mount a fork over the baked-in source and recreate:
./fgd --runtime recreate --dev /home/me/forgather-fork

# Custom port + LAN exposure:
./fgd --runtime server --server-port 8888 --bind 0.0.0.0 --tls-init

# Versioned release image:
./fgd --runtime server --image ghcr.io/jdinalt/forgather:1.3.0 --tls-init
```

### Persistent overrides

`./fgd` sources `$FORGATHER_DOCKER_CONFIG` (default
`$XDG_CONFIG_HOME/forgather/docker.env`, falling back to
`~/.config/forgather/docker.env`) before applying defaults, for both
images. The file is shell-sourced and sets the defaults for the
container options, using the variable names in the `docker.env`
columns of the settings tables above. Options on the command line win
over it (`--mount` adds to its mounts). Use the `: "${VAR:=default}"`
pattern so a variable set in the environment also wins:

```bash
# ~/.config/forgather/docker.env

# Applies to both images:
: "${EXTRA_MOUNTS:=-v /mnt/rust:/mnt/rust -v /scratch:/scratch}"
: "${GPUS:=all}"
: "${NETWORK:=host}"

# Runtime-image specific (silently ignored by the dev image):
: "${HF_CACHE_HOST:=$HOME/.cache/huggingface}"
: "${STATE_VOLUME:=$HOME/.config/forgather}"

# Make the runtime image the default for ./fgd:
# : "${FGD_IMAGE:=runtime}"
```

Any var that's relevant to only one image is silently ignored by the
other. Override the path entirely with
`FORGATHER_DOCKER_CONFIG=/path/to/file`.

**When to use it.** Any time an option hits muscle-memory friction
("I always need `--mount /mnt/rust`"). Persisting it removes the
foot-gun of forgetting to pass it on `./fgd recreate`.

### Equivalent raw `docker` commands

`./fgd` is a thin layer over `docker` — drop straight to it if you'd
rather:

```bash
NAME=forgather-dev-$USER          # or 'forgather-server' for runtime
docker ps -a --filter "name=${NAME}"
docker logs ${NAME}
docker stop ${NAME}
docker start ${NAME}
docker restart ${NAME}
docker rm -f ${NAME}
docker exec -it ${NAME} bash -l
```

`docker logs` is particularly useful when something goes wrong at
container start — entrypoint output (the `nvidia-smi` probe, the
editable-install re-link on the dev image, etc.) prints there, not
into your interactive shell.

---

## Shared concerns

Topics that apply to both images.

### User identity

The two images take opposite approaches here. Pick whichever fits
your deployment story.

**Dev image — host operator baked in at build time.** `./fgd build`
reads `id -u` / `id -g` / `id -un` from the calling shell and passes
them to `docker build` as the `USER_UID` / `USER_GID` / `USER_NAME`
build args. The Dockerfile uses those to create the in-container user
with the operator's exact identity. The final `USER ${USER_NAME}`
directive makes that user the default for `docker exec`, so files
written from inside the container land on bind-mounted host paths
with host-correct ownership *without* any runtime remap. The
entrypoint's privilege-drop block is guarded on `id -u == 0` and is
naturally skipped because the container starts as the operator, not
as root.

There's no race window, no usermod, no gosu. The trade-off: one
image per operator on a shared host — the default tag is
`forgather-dev:<host-username>` for exactly this reason.

**Runtime image — fixed in-image UID, remapped at start via PUID/PGID.**
The runtime image is distributable, so it can't bake any single
operator's UID in. It ships with a fixed in-container user (`forgather`,
UID/GID 1000); at container start the entrypoint reads `PUID` / `PGID`
env vars (forwarded automatically by `./fgd --runtime server` from
`id -u` / `id -g`), `usermod`s the in-container **uid only** (see
below), chowns the small in-image home, then drops privileges via
`gosu` before exec'ing the server. One image, any operator.

If you launch the runtime image with `docker run --user $(id -u):$(id -g)`
(rootless podman, container-with-no-root scenarios), the entrypoint
detects it isn't running as root and skips the remap entirely.

#### Runtime image: why only the uid is remapped (and the gid stays at 1000)

The in-image venv at `/opt/forgather/venv` is built with files owned
by uid 1000 / gid 1000, with `umask 0002` set during venv-building
RUNs so newly created directories land at mode 0775 (group writable).
At runtime the entrypoint changes the in-container user's **uid** to
PUID but leaves the primary **gid** at 1000. That keeps the venv
group-writable for the remapped user without any recursive chown —
cold-start is fast even when host UID != 1000 (an earlier version
did `chown -R /opt/forgather` on every container start with a
different UID, which ran over thousands of files and added tens of
seconds).

This implicitly assumes **gid 1000 inside the container has no
load-bearing meaning on your host**. On a typical single-user Linux
box the host's gid 1000 is just the first interactive user's primary
group — files created in your bind-mounted home will land with gid
1000 on the host side, which is fine if you're the only user. On a
shared host where gid 1000 belongs to a different user / service,
inspect ownership of files written from the container before
assuming the default is right; ACLs or a different bind-mount
strategy can fix it if needed.

### GPUs

Both run scripts default to `--gpus all`. Override with
`--gpus` (see [CLI reference](#cli-reference)).
The unified entrypoint runs a one-line `nvidia-smi` probe at
container start: prints `nvidia-smi: driver=<ver>, N device(s)
visible` on success, warns when `nvidia-smi` is missing or reports
zero devices. Non-fatal — operators run CPU-only sometimes — but
loud enough that an obvious GPU misconfiguration shows up
immediately.

### Networking

The dev image defaults to `--network host` (Linux only); the runtime
image defaults to bridge, publishing the server on
`--bind`:`--server-port` (default `127.0.0.1:8765`). Both switch with
`--network host` / `--network bridge`.

**For multi-node operation**, use `--network host` on both images.
Forgather's cluster discovery uses mDNS, which depends on multicast
that doesn't traverse Docker bridge networks. See
[`docs/guides/multi-node-training.md`](../guides/multi-node-training.md)
for the full multi-node setup.

### Persistent state

Forgather's per-user state lives at `~/.config/forgather/` inside the
container — auth token, queue index, GPU policy, generation configs,
hardware FLOPS cache, cluster node id (if multi-node). The two
images get there differently:

- **Dev image** bind-mounts `$HOME` wholesale, so `~/.config/forgather/`
  inside the container *is* the host's `~/.config/forgather/`.
- **Runtime image** mounts a docker-managed named volume
  `forgather-state` at `/home/forgather/.config/forgather/`, isolated from
  the host filesystem (preferred for release deployments).

To make the runtime image read/write the same on-disk state as the
dev image (useful when iterating between the two), point the
runtime's state volume at the host path:

```bash
./fgd --runtime server --state-volume $HOME/.config/forgather
```

To opt out of state persistence on the runtime image (ephemeral —
fresh auth token on every recreate), pass `--state-volume ''`.

### Container is long-lived

Both run scripts create a detached container; subsequent invocations
re-attach via `docker exec`. Logging out of an interactive shell does
not stop the container, so `forgather server` (or any training job)
started in one session keeps running. Re-attach from a new terminal
to inspect or control it.

Container options (`--image`, `--gpus`, `--network`, ports, mounts)
are fixed when the container is created; given for an existing
container, `./fgd` warns and leaves it as it is. Use `./fgd recreate`
(with the options) to change them, or to pick up an image that
`./fgd build` rebuilt.

### Container init (zombie reaping)

Both images run with Docker's `--init` flag, which puts `tini`
in front of the entrypoint as PID 1. Without this, when torchrun
gets killed and its worker subprocesses get re-parented to PID 1
(= sleep, on the dev image), nobody calls `wait()` on them and they
pile up as zombies. `tini` reaps orphans regardless of parentage —
the only layer that can see grandchildren of the Forgather server.

This bit operators on the multi-node cluster after a hung save-stop;
see [`docs/guides/multi-node-training.md`](../guides/multi-node-training.md)
for the full story.

---

## Dev image specifics

### Layout

| File | Purpose |
| ---- | ------- |
| `Dockerfile` | Image definition |
| `.dockerignore` | Build-context filter |
| `fgd` | Front-end for both images (`./fgd build`, `./fgd server`, ...) |
| `docker/build` | Builds the image (`./fgd build`); passes host `id -u`/`id -g`/`id -un` as build args |
| `docker/run` | Creates / attaches the long-lived container with `$HOME` bind-mounted (`./fgd up`, `./fgd shell`, ...) |
| `docker/entrypoint.sh` | **Shared with runtime image** — `nvidia-smi` probe, editable-install when `FORGATHER_REPO` is set. The phase-1 PUID/PGID remap block is skipped on the dev image because the container starts as the host operator already. |
| `docker/_lib.sh` | **Shared with runtime image** — common run-script scaffold |

### Editable install against your host clone

The venv at `/opt/forgather/venv` carries every Forgather dependency
but **not** the Forgather package itself. `run.sh` sets
`FORGATHER_REPO` to your host-side checkout's path; the entrypoint
installs Forgather in editable mode against that tree on first start
(and re-runs the install if you point it at a different checkout).

Your edits show up immediately without a rebuild. There is no
in-image copy of the repo to drift, mirror, or chown.

If `FORGATHER_REPO` is unset (or doesn't point at a Forgather
checkout) the entrypoint prints a warning — the venv is still usable
for arbitrary Python work, but the `forgather` command won't be
available until you install the package against a real source tree.

### Upgrading Forgather inside the container

The dev image's venv is mutable, and the source tree is bind-mounted
from your host clone — so most updates don't need a rebuild. The
smallest hammer:

```bash
# On the host: pull the new revision.
cd "$FORGATHER_REPO" && git pull

# Inside the running container: refresh deps + re-run editable install.
uv pip install -e "$FORGATHER_REPO"

# If the SPA changed, rebuild the static bundle too.
cd "$FORGATHER_REPO" && ./build-webui.sh

# Restart any long-running services (forgather server, training jobs)
# so they pick up the new code.
```

`uv pip install` here updates whatever's drifted in `pyproject.toml`
(new pinned versions, new dependencies) without re-downloading the
whole venv.

**When you do need to rebuild the image:** dependency surgery that
needs a fresh apt layer (new system packages, a Python minor-version
bump), changes to `Dockerfile` itself, or a venv that's accumulated
enough cruft that a clean slate is faster than untangling it. In
those cases:

```bash
./fgd build                  # incremental rebuild
./fgd build -- --no-cache    # full rebuild from scratch
./fgd recreate               # discard the old container, create one from the new image
```

### Web UI bundle (build on the host)

The dev image does **not** prebuild the SPA. The bundle is
checkout-local: it lives at
`tools/forgather_server/webui/dist/` inside your host clone, where
the FastAPI app finds it at runtime. Build it once before starting
the Forgather server:

```bash
# On the host (or inside the container — same checkout, same result):
cd "$FORGATHER_REPO" && ./build-webui.sh
```

`./fgd build` runs `./build-webui.sh` automatically as a post-
step against your host clone (`SKIP_WEBUI_BUILD=1` to skip when you
plan to use Vite hot-reload via `npm run dev` instead).

The entrypoint prints a one-line reminder when `webui/dist/` is
missing.

### Bundled developer tools

Beyond the venv + base CLI tools (vim, tmux, ripgrep, jq, htop, ssh,
sudo, ...), the dev image bakes in:

- `gh` (GitHub CLI) — for `gh pr`, `gh repo`, `gh auth login` from
  inside the container without re-installing on every rebuild.

Optional, opt-in at build time:

- **Claude Code** (`@anthropic-ai/claude-code`) — pass `--claude`
  to `./fgd build` to install it globally via npm. Lands at
  `/usr/bin/claude`, world-executable so the in-container user can
  invoke it. Off by default; the average operator doesn't need it
  baked in.

  Note that if you already have Claude Code installed in your
  host's `~/.local/bin/` or via npm under `~/`, the dev image's
  bind-mounted `$HOME` makes that install available inside the
  container — so most developers won't need `--claude` either.
  It's a convenience for users who don't have a host install.

```bash
# Build without Claude Code (default):
./fgd build

# Build with Claude Code baked in:
./fgd build --claude

# Combine with a custom tag and docker passthrough:
./fgd build forgather-dev:claude --claude
./fgd build --claude -- --no-cache
```

### Cross-device symlinks

`run.sh` only bind-mounts `$HOME`. If anything under your home is a
symlink whose target lives on a different filesystem (a RAID volume,
a separate `/data` mount, etc.), the symlink is visible inside the
container but its target isn't — every dereference dangles. Common
pattern:

```text
~/ai_assets/forgather -> /home/dinalt/rust/forgather
/home/dinalt/rust     -> /mnt/rust/home/dinalt/rust    # RAID
```

Inside the container `/mnt/rust` doesn't exist, so the link breaks.
Bind-mount the underlying mountpoint at the same path so symlinks
resolve identically:

```bash
./fgd recreate --mount /mnt/rust
```

Use `./fgd recreate --mount ...` — mount config is fixed at container
creation, not on `docker exec`.

`run.sh` validates this at create-time:

- **Fatal (exit 2)** if the forgather repo path itself resolves
  through a symlink to an uncovered location. Without a bind-mount
  Docker fails with a confusing `mkdir: file exists` OCI error;
  bailing early gives a suggested `./fgd recreate --mount` line.
- **Warning** for any other `$HOME`-rooted symlink whose target is
  uncovered. Non-fatal — those only matter if you actually
  dereference them inside the container.

### Release-testing workflow

Use the dev image as a clean sandbox by building with `--no-cache`
and bind-mounting a freshly cloned tree:

```bash
./fgd build forgather-dev:release-test -- --no-cache

# In a clean directory:
git clone https://github.com/jdinalt/forgather.git fresh-forgather
cd fresh-forgather
# A separate container, so your usual one is left alone:
./fgd --name forgather-release-test up --image forgather-dev:release-test
./fgd --name forgather-release-test exec bash -lc \
    "forgather ls -r && \
     cd examples/tutorials/tiny_llama && \
     forgather -t v2.yaml train"
```

`--no-cache` verifies the Dockerfile and dependency graph from
scratch; the fresh clone verifies the source tree itself runs
end-to-end. Together that's exactly what an end user gets from
a fresh `pip install -e .`.

---

## Runtime image specifics

### Design philosophy: immutable by design

The runtime image is **intended to be light-weight, identical across
a distribution**. The supported deployment model is:

1. Develop in the dev image.
2. Bake a commit and push it.
3. `./fgd --runtime build` once.
4. Distribute the image (via registry push, `docker save`, etc.).
5. Run identical copies on N nodes.

This avoids redundant downloads and ensures every node runs the same
"everything" — torch wheels, tokenizers, generated kernels, the
forgather code itself. Mutating a runtime container in production
breaks this contract.

The image enforces this by not bundling any in-container build tools
for the SPA, keeping `/opt/forgather/repo` install-time-static, and
documenting the immutability contract clearly. **The `--dev` opt-in
below is a debugging affordance, not the workflow.**

### Layout

| File | Purpose |
| ---- | ------- |
| `Dockerfile.runtime` | Image definition |
| `fgd` | Front-end for both images (`./fgd --runtime build`, `./fgd --runtime server`, ...) |
| `docker/runtime/build.sh` | Builds the image (`./fgd --runtime build`) |
| `docker/runtime/run.sh` | Launches the server container, prints the auth-token URL (`./fgd --runtime server`, ...) |
| `docker/entrypoint.sh` | **Shared with dev image** — `nvidia-smi` probe, PUID/PGID remap via `usermod`+`gosu` (only the runtime image takes this branch — the dev image starts as the host operator and skips it), and an editable-install branch that's a no-op when `FORGATHER_REPO` is unset |
| `docker/_lib.sh` | **Shared with dev image** — common run-script scaffold |

### Source tree comes from `git`, not from your local checkout

`Dockerfile.runtime` clones from `FORGATHER_GIT_URL` at the ref
`FORGATHER_GIT_REF` (default `dev` — moves to `main` once a stable
release ships with this docker tooling). That keeps the build
reproducible and decoupled from whatever stray state happens to sit
in the publisher's working directory.

```bash
# Pin a release tag:
FORGATHER_GIT_REF=v1.0.0 ./fgd --runtime build

# Iterate on an unmerged branch:
FORGATHER_GIT_REF=feature/my-change ./fgd --runtime build
```

For air-gapped builds (offline CI, isolated lab):

```bash
docker build -t forgather:offline \
    --build-arg FORGATHER_SOURCE_DIR=. \
    -f Dockerfile.runtime .
```

`FORGATHER_SOURCE_DIR` (default empty) tells the Dockerfile to `cp`
the source from inside the build context instead of running `git
clone`. `./fgd --runtime build` does not currently thread this arg
through; invoke `docker build` directly when needed.

### Volumes

`./fgd --runtime server` is **conservative about exposing your host
filesystem**. By default it mounts only one thing, and that thing is
a docker-managed named volume — no host paths at all:

| Source | Container | Purpose | Default? |
| - | - | - | - |
| `forgather-state` (named volume) | `/home/forgather/.config/forgather` | Server state (auth token, queue, GPU policy, ...) | ✓ enabled |
| `--hf-cache` host path | `/home/forgather/.cache/huggingface` | Bind-mount, share HF cache with host install | opt-in |
| `--mount` (repeatable) | wherever you say | scratch, data, output dirs, ... | opt-in |

The state volume keeps the auth token across `docker rm`. Reset by
`docker volume rm forgather-state`, or pass `--state-volume ''`
to opt out entirely.

```bash
# Share HF cache with host:
./fgd --runtime server --hf-cache

# Share state with the dev image (see "Persistent state" above):
./fgd --runtime server --state-volume $HOME/.config/forgather
```

### Multi-node operation

Two options compose the cluster CMD:

```bash
# Single-node (default — bridge with port forward):
./fgd --runtime server --tls-init

# Cluster mode — mDNS multicast needs host networking:
./fgd --runtime server --network host --cluster lab --insecure

# Cluster with explicit advertised address (useful inside a
# container without --network host, or behind NAT):
./fgd --runtime server --network host --cluster lab --insecure \
    --cluster-address 192.168.1.27
```

`--cluster <name>` appends `--cluster <name>` to the server CMD;
`--cluster-address <ip>` adds `--cluster-address <ip>`. `./fgd` warns
loudly when `--cluster` is given without `--network host`, since
bridge networking breaks mDNS discovery.

For the broader multi-node setup (peer discovery, distributed-job
launching, hang diagnosis), see
[`docs/guides/multi-node-training.md`](../guides/multi-node-training.md).

### Healthcheck

The image declares a Docker `HEALTHCHECK` that probes
`http://127.0.0.1:8765/api/cluster/self` every 30 seconds (5s
timeout, 20s start-period grace, 3 retries). The endpoint returns
200 in both standalone and cluster modes, so a passing check means
FastAPI is up and serving.

```bash
docker inspect --format '{{.State.Health.Status}}' forgather-server
```

Orchestration layers (compose, swarm, k8s readiness probes) can use
this to gate traffic or trigger restarts. Works the same under
bridge networking and `--network host`.

### Diagnostic shell

```bash
./fgd --runtime shell
# or:
docker exec -u forgather -ti forgather-server bash
```

The diagnostic shell has the venv on `PATH`, so `forgather`,
`python`, and the rest of the CLI work as expected. Useful for
`forgather job list`, `forgather logs summary`, and ad-hoc
Python work.

### Testing fixes without rebuilding (`--dev`, debug only)

The runtime image is intended to be **immutable and identical
across a distribution** (see [Design philosophy](#design-philosophy-immutable-by-design)
above). If you've found a bug in a deployed runtime image and want to
test a fix without going through a full rebuild + redistribute cycle,
create the container with `--dev`: it bind-mounts a host-side
forgather clone over the image's baked-in `/opt/forgather/repo`. Because the image installs forgather editable
from that path, host-side edits go live the next container restart.

```bash
# Use this clone (works when you run ./fgd from the clone you want
# to test):
./fgd --runtime recreate --dev

# Or point at a specific clone:
./fgd --runtime recreate --dev /home/me/forgather-fork
```

A prominent multi-line WARNING is printed when `--dev` is
active so it's obvious in the operator's terminal that the container
is off the golden path. **Please rebuild the image for production
deployment; do not ship a runtime image that depends on a host-side
clone.**

### Distributing the image

Tag and push as usual:

```bash
docker tag forgather:latest ghcr.io/jdinalt/forgather:1.3.0
docker push ghcr.io/jdinalt/forgather:1.3.0
```

Multi-arch builds (`linux/arm64`) are out of scope for this
Dockerfile; if you need them, drive `docker buildx build --platform
linux/amd64,linux/arm64` against `Dockerfile.runtime` directly.

---

## Troubleshooting

**Server won't start, `docker logs` shows a permission error.**
If you opted into a host-path bind-mount and the host directory
contains files owned by a different user than the one running the
script, the in-container forgather user (remapped to your host UID)
won't be able to write. The entrypoint never chowns bind-mounted
host paths — that would be slow and pointless on populated caches.
Either chown the host directory yourself or point the env var at a
different writable directory.

**Webui shows "missing dist" warning at start.**
Dev image only — the runtime image bakes the SPA at image build.
On the dev image, run `./build-webui.sh` from your host clone (or
inside the container against the bind-mounted repo).

**Auth token rotates on every restart.**
Runtime image: the token only persists if `~/.config/forgather/` is on a
persistent volume. By default `./fgd --runtime server` mounts the
named volume `forgather-state`; if you `docker volume rm` that
volume between runs, the token is regenerated. Dev image: token
lives on the bind-mounted host home, so it persists across
container recreate.

**Different host user wants to use the same image.**
Only the **runtime image** supports this without a rebuild —
`./fgd --runtime server` forwards `PUID=$(id -u)` and `PGID=$(id -g)`
automatically, and the in-image user is remapped at container start
via `gosu`. The **dev image** bakes a single host operator's
identity in at build time; a second user needs to run
`./fgd build` from their own account to produce their own image
(the default tag includes their username, so the two coexist).

**Container won't start: `failed to fulfil mount request: open /run/nvidia-persistenced/socket: no such file or directory`** (or another NVIDIA path).
The host's NVIDIA CDI spec (`/etc/cdi/nvidia.yaml` or
`/var/run/cdi/nvidia.yaml`) is stale. Recent Docker releases resolve
`--gpus` through that spec and mount every file it lists. After a
driver upgrade, rollback or reinstall, the spec can name files that no
longer exist: most often the `nvidia-persistenced` socket, which goes
away when the upgrade stops that daemon. The toolkit's
`nvidia-cdi-refresh` service normally regenerates the spec, but it
fails if it runs while the driver and its libraries are mismatched
mid-upgrade, and its file watcher (`nvidia-cdi-refresh.path`) then
stays failed. Rebuilding the image doesn't help. Regenerate the spec
on the host, then recreate the container:

```bash
sudo systemctl restart nvidia-cdi-refresh.service nvidia-cdi-refresh.path
./fgd recreate              # or: ./fgd --runtime recreate
```

Restarting both units also re-arms the watcher for the next driver
change. On hosts without that service, run
`sudo nvidia-ctk cdi generate --output=<spec path>` instead. A reboot
also works, because `nvidia-cdi-refresh` runs at boot, before Docker
starts. For the persistence-daemon socket in particular,
`sudo systemctl start nvidia-persistenced` also works.

When `docker run` fails with a GPU error, `./fgd` prints the matching
fix: these commands for a stale or missing spec, install steps when
the NVIDIA Container Toolkit is missing, and `--gpus none` when the
host's NVIDIA driver isn't working (`nvidia-smi` fails).

Containers started with `--runtime=nvidia` instead of `--gpus` compute
their mounts from the live driver at each start, so a stale spec
doesn't affect them. That's why other GPU containers on the same host
can keep working while this one fails. Both approaches use the host's
driver libraries (`libcuda`, NVML), so both fail while the host driver
itself is broken (`nvidia-smi` reports "Driver/library version
mismatch"); a reboot fixes that.

**Multi-node hang or "no peer discovery."**
mDNS doesn't traverse Docker bridge networks. Use
`./fgd --runtime recreate --network host` (plus your other options)
on every node. Also check
[`docs/guides/multi-node-training.md`](../guides/multi-node-training.md)
for the full troubleshooting cookbook including faulthandler / SIGUSR1
live-stack-dump.

---

## Script structure

`./fgd` is the one interface to both images; it dispatches to the
per-image scripts under `docker/`, which share code where the images
agree and stay deliberately divergent on user identity:

- `docker/_lib.sh` — shared shell library, sourced by both run
  scripts. `container_state`, `lib_ensure_running`, common
  subcommand dispatch, persistent overrides loading. Also provides
  `lib_wait_for_entrypoint_remap`, which the runtime image's
  `--shell` path calls before `docker exec -u forgather` to defeat
  the race against the entrypoint's `usermod`. Both scripts create
  their container through `lib_docker_run_create`, which removes a
  half-created container when `docker run` fails and explains GPU
  failures (no working driver, missing NVIDIA Container Toolkit, or a
  stale NVIDIA CDI spec).
- `docker/entrypoint.sh` — single entrypoint script used by both
  images. Branches on `FORGATHER_REPO` for the editable install, and
  the phase-1 PUID/PGID remap block is guarded on `id -u == 0` so
  only the runtime image takes it (the dev image starts as the host
  operator). The `nvidia-smi` probe runs for both. Build-time env
  vars (`UV_CACHE_DIR` etc.) are scrubbed unconditionally at the top
  of the script so both flows behave correctly.
- User identity — **deliberately not unified.** The dev image bakes
  the host operator's UID/GID/name in at build time (one image per
  operator, no runtime remap, no race). The runtime image keeps the
  fixed-UID + PUID-remap pattern (one image, any operator). The two
  scripts are written so the same shared lib handles both stories
  without each having to know about the other.

What stays per-image:
- `Dockerfile` vs `Dockerfile.runtime` — different sources of the
  forgather tree (bind-mount vs git clone), different default CMD,
  different webui handling.
- Server management: in the dev container `./fgd server` runs
  `forgather server` as a background process next to the container's
  `sleep infinity`; in the runtime container the server is the main
  process, so `server` / `down` map to container start / stop.
- The runtime image's `HEALTHCHECK` is on by default; both containers
  run with `--init`.
