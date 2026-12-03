# Dependency refresh / Docker build fix — handoff notes

> **DO NOT MERGE THIS FILE TO `dev`.** It is force-added to the
> `fix/docker-deps-refresh` branch only so the work can be picked up on another
> machine (`.claude_notes/` is gitignored for a reason). Before opening or
> merging the PR, remove it and `.claude_notes/deps_refresh_gen_ppl.py`:
> `git rm --cached .claude_notes/DEPS_REFRESH_HANDOFF.md .claude_notes/deps_refresh_gen_ppl.py`
> and commit (or drop the commits that added them).

Last updated 2026-12-02. Branch `fix/docker-deps-refresh`, from `origin/dev` @
70b5d419. Pushed; no PR yet (ask the user before opening one).

## User's goals (condensed)

1. Make the Docker image build again (`docker/build`; docs in
   `docs/getting-started/docker.md`).
2. Find out whether the latest torch and transformers work; triage if not.
3. Pin: **transformers exact (`==`)**; torch and the rest at patch level (`~= X.Y.Z`).
   Changes to other packages should not be able to break us, while patch fixes
   still arrive.
4. One commit per fix.
5. Workarounds must not break unexpectedly when upstream changes.

## Current pins (pyproject.toml)

- torch `~= 2.10.0`, torchvision `~= 0.25.0`, torchao `~= 0.16.0`
- transformers `== 5.24.1`
- numpy `>= 2, < 3` (current pyarrow via datasets needs numpy 2)
- tensorboard `>= 2.21`
- cut-cross-entropy: git commit `b7a02791` (25.9.3); PyPI still has only 25.1.1

Still loose (`~=` with two components allows minor bumps): `datasets ~= 4.3`,
`accelerate ~= 1.11`, `tokenizers ~= 0.22` (resolves to 0.23). Not tightened:
**ask the user** whether to go beyond torch and transformers.

## Commits on the branch (oldest first)

1. `1f3716f1` Docker build fix: tensorboard >= 2.21 replaces the pkg_resources
   patch script; cut-cross-entropy pinned to a git commit.
2. `5bc0d993` `wikitext` -> `Salesforce/wikitext` (new huggingface_hub rejects
   un-namespaced ids).
3. `db856bda` docs_build: griffe ParameterKind read by `.name` (rendered signatures
   had lost `/`, `*`, `*args`).
4. `9630b5b0` test_auth_coverage handles FastAPI's lazy `_IncludedRouter`.
5. `e9167dc3` Stale diloco test (default base dir is `small`).
6. `3c54d444` hf_causal: skip top-level `_pp_plan` keys in `v_layers` (newer
   transformers caused a RecursionError on the first forward).
7. `debdcc4c` hf_causal: alias `cache` -> `past_key_values` (newer generate()
   passes `cache=`; the KV cache was silently dropped and output was garbage).
8. `7e08621b` numpy >= 2.
9. `48a9dfb7` Remove the stale `tiny_experiment_v2_packed_smoke` spec (its config
   was deleted in #80) and its README row.
10. `68fed634` Pins: transformers == 5.24.1, torchvision ~= 0.25.0.
11. `7e1a0044` canon `nope.yaml`: null the renamed `&rotary_emb` /
    `&apply_rotary_pos_emb` anchors (it was a `forgather ls` PARSE ERROR).
12. `8907a48b` test_loss large-vocab: the losses are bf16 scalars (1 ulp = 0.0625
    at ~12), so `places=3` failed about 6% of the time; now uses rtol=1e-2.
13. `92e05bbb` test_loss: the softcapped tests hardcoded `/home/dinalt/code/...`
    on sys.path, so they failed when the file ran alone.

**Tell the user:** existing trained models carry their own generated copy of
hf_causal-derived code (e.g. `output_models/*/llama.py`). Fixes 6 and 7 don't
reach them until they are regenerated; under the pinned transformers they hit the
RecursionError and degraded generation.

## Verification on the single-3090 host (pinned versions, fresh image)

- Image `forgather-dev` rebuilt from the pinned branch: OK
  (`SKIP_WEBUI_BUILD=1 docker/build -- --progress=plain`).
- Unit: 4252 passed, 16 skipped, 4 xfailed; the only failure was the bf16 flake,
  now fixed (commit 12).
- Integration (`-m integration -k "not lm_callbacks"`): 6 passed, 4 skipped
  (2-GPU specs).
- `forgather ls -r` over `examples/`: no PARSE ERRORs after commit 11.

## Verification on the 2x3090 host (2026-12-03, pinned versions)

- Dev image rebuilt from scratch (`docker/build -- --no-cache --pull`, WebUI
  post-step included): OK. Container needs
  `EXTRA_MOUNTS="-v /mnt/rust:/mnt/rust"` on this host (repo is a symlink target).
- Unit: 4253 passed, 16 skipped (FP8 needs SM 8.9; models/tiny dir absent),
  4 xfailed, 0 failed.
- Integration (everything): 10 passed incl. `base_lm_ddp`, `base_lm_fsdp2`,
  `base_lm_pp`. 1 failed: `lm_callbacks_smoke` (final loss 7.4223 > 7.0).
  - Deterministic (identical on re-run) and bit-identical with transformers
    5.12.1 swapped in, so NOT caused by this branch. Likely the spec's April
    threshold predates the packed-dataset rework (#62); the 260-step run ends
    deep in the 3598-step warmup. Awaiting the user's decision.
- Zero-bubble PP with flex attention, 2 GPUs, 150 steps, both OK, no tracebacks:
  `ScheduleInterleavedZeroBubble` (loop stages) and `ScheduleZBVZeroBubble`
  (v stages); losses 9.445 -> 7.659. `_torch_patches` zero-bubble path active.
- Runtime image `forgather:deps-refresh` built from scratch from the pushed
  branch (`FORGATHER_GIT_REF=fix/docker-deps-refresh docker/runtime/build.sh
  forgather:deps-refresh -- --no-cache --pull`): OK; pinned versions, CUDA on
  both GPUs, `forgather ls` and the baked WebUI dist present.
- The vLLM container (`vllm`, restart=unless-stopped) on this host was stopped
  by the user for testing; restart it with `docker start vllm`.

## Remaining work for the multi-GPU machine (items 1-3 done above)

1. **Multi-GPU tests**: `base_lm_ddp`, `base_lm_fsdp2`, `base_lm_pp` integration
   specs (they skip on 1 GPU). Pipeline parallel matters most to the user.
2. **`lm_callbacks_smoke`** (needs fineweb-edu / smollm-corpus; log into HF first,
   and check disk space).
3. **Runtime image** (`docker/runtime/build.sh`, `Dockerfile.runtime`): never built.
   It clones from git, so it can only build the branch once pushed:
   `FORGATHER_GIT_REF=fix/docker-deps-refresh docker/runtime/build.sh`.
4. **DEFERRED by user: torch 2.15 upgrade.** Candidate set: torch 2.15.0,
   torchvision 0.29.2, torchao 0.18.0, transformers 5.25.1. On the single 3090 it
   imports and runs CUDA matmul and torch.compile; the unit suite was NOT run to
   completion. Blocker: pipeline parallel (unstable upstream API) needs multi-GPU
   testing. Facts:
   - torch 2.15 ships only **cu132** wheels (PyPI and the PyTorch index, x86_64 and
     aarch64): host driver >= 580, no GPUs below sm_75 (no V100/P100/GTX 10xx).
     2.14.1 has cu126/cu130/cu132; 2.13.0 and 2.12.1 also have cu126/cu129.
   - torchvision 0.29 requires torch >= 2.14; torchao 0.18 needs torch >= 2.11
     for its C++ extensions.
   - Move together with it: the `torch==2.10.0+cu128` / `+cpu` pre-install lines and
     the cu128 index URL in `Dockerfile` and `Dockerfile.runtime` (aarch64/cpu paths),
     the torch-2.10 comment in `Dockerfile`, and the torch 2.10/cu128 note in
     `docs/trainers/fp8-training.md`.
   - Watch for: `modelsrc/transformer/causal_mask.py:98` passes `past_key_values`
     to `create_causal_mask`. transformers warns that this is deprecated in favour
     of `cache`, with removal in 5.40.0.
5. Before the PR: remove both notes files from the branch (see the top).

## Test notes

- Skip tests needing fineweb-edu or other 1T+ datasets, and tests needing more
  than one GPU, unless on the right machine.
- Pytest timeouts can orphan torchrun processes: `pgrep -af train_script`.
- Unit: `pytest tests/unit -q -p no:cacheprovider -o addopts="" --tb=line -rf` (~8 min).
- Integration: `pytest tests/integration -m integration -k "not lm_callbacks" ...`
  (~7-12 min; run it in the background).
- Harmless: the torchao SyntaxWarning (invalid escape '\.'), and the transformers
  "`loss_type=None` ... unrecognized" warning.

## For the Claude picking this up on the multi-GPU machine

### Getting started

1. `git fetch origin && git checkout fix/docker-deps-refresh` (tracks
   `origin/fix/docker-deps-refresh`). Read `CLAUDE.md`, `docker/README.md`, and
   `docs/development/testing.md`.
2. Build and enter the dev image: `SKIP_WEBUI_BUILD=1 docker/build -- --progress=plain`,
   then `NAME=fg-deps-test docker/run`. `docker/run` needs a TTY; from a non-interactive
   tool, create the container with `NAME=fg-deps-test script -qec "docker/run true" /dev/null`
   and then use `docker exec fg-deps-test bash -lc '...'`. The repo is bind-mounted at
   the same path and installed editable (`$FORGATHER_REPO`), so code edits apply live.
3. Check GPUs with `forgather gpu status`, not `nvidia-smi` (see CLAUDE.md).
4. For `lm_callbacks_smoke`, the user logs into HF first (`huggingface-cli login`) so
   fineweb-edu downloads aren't throttled. Confirm disk space with them.
5. If you change the container venv by hand (e.g. to trial torch 2.15), write down
   what you changed here: the venv then no longer matches the image or the pins.
   Rebuild the image after changing pins, and test from the fresh image before
   committing.

### Full test pass (the main job)

- Unit: `pytest tests/unit -q -p no:cacheprovider -o addopts="" --tb=short -rf`, from
  the repo root. Some tests insert cwd-relative paths such as `modelsrc/transformer`.
- Integration, everything: `pytest tests/integration -m integration -q -p
  no:cacheprovider -o addopts="" --tb=short -rfs` (drop the `-k "not lm_callbacks"`
  used here). The 2-GPU specs are `base_lm_ddp`, `base_lm_fsdp2`, and `base_lm_pp`
  (`examples/base_lm_project`, configs `ddp/fsdp2/pp.yaml`). It takes longer than
  the 10-minute tool timeout, so run it in the background.
- The single-GPU results to compare against are in "Verification" above.

### Pipeline parallel specifics

- Fix 6 (`3c54d444`) changed how `DynamicCasualLM.v_layers` handles `_pp_plan`.
  `_pp_plan` exists for pipeline parallel, and that path has never run with the
  fix. **The `base_lm_pp` spec is the first real test of it.** If PP splitting
  can't find `lm_head`, or proxies break, look there first.
- PP code: `src/forgather/ml/trainer/pipeline/` (`pipeline_trainer.py`,
  `model_splitter.py`, `manual_splitter.py`, `schedule_multi_eval.py`).
  `_torch_patches.py` monkeypatches private `torch.distributed.pipelining` internals
  (`_backward.stage_backward_input`, `stage`) for non-tensor kwargs such as
  flex_attention's BlockMask on zero-bubble schedules. That is the code most likely
  to break on a torch upgrade, so test a zero-bubble schedule (`ScheduleInterleavedZeroBubble`
  / `ScheduleZBVZeroBubble`) with flex attention, not only the default PP config.
- Also see `src/forgather/ml/trainer/torchtitan/validate.py`.

### Torch upgrade trial (deferred item 4)

- Trial in the container without touching pins:
  `uv pip install --python /opt/forgather/venv/bin/python "torch==2.15.0" "torchvision==0.29.2" "torchao==0.18.0"`
  (add `"transformers==5.25.1"` to test both). It also pulls the cu13 NVIDIA libs,
  triton 3.9, huggingface-hub 2.5.0, and `kernels`. To undo it, recreate the
  container from the image.
- If 2.15 breaks PP, triage by effort and present options to the user. Fallbacks:
  2.14.1 (cu126/cu130/cu132 wheels), or 2.12.x/2.13.x (the ~June 2026 rollback target
  from the original task; cu126/cu129 available). Pair torchvision to torch through
  its `Requires-Dist: torch` metadata. Keep the pin style: `~= X.Y.Z` for torch,
  torchvision, and torchao, and `==` for transformers.
- The user decides whether to adopt an upgrade; present findings, don't just bump.

### Generation A/B harness

`.claude_notes/deps_refresh_gen_ppl.py <model_dir> [n]` loads a forgather checkpoint
(trust_remote_code), prints the deterministic loss on a fixed text, then generates
n samples and reports their GPT-2 perplexity. Use it to compare the same checkpoint
across library versions; the fixed-text loss should match exactly.
Reference numbers from this machine (a tiny_llama-style model trained here; those
checkpoints were not transferred, so train your own, e.g.
`examples/tutorials/tiny_llama`, `train_tiny_llama.yaml`):
- transformers 5.12.1: GPT-2 ppl median ~51.
- 5.24.1 before fix 7 (cache dropped): median ~331, which is what broken generation looks like.
- 5.24.1 with fix 7: median ~46-55, and fixed-text loss 0.80078 on every version.

### Process rules from the user

- One commit per fix, with an explanatory message; commit as you go.
- Docs ship with the change (CLAUDE.md conventions); run `forgather ls` after any
  template or config edit.
- Don't open a PR or merge without asking. The PR targets `dev`; remove the notes
  files first.
- Workarounds must not break silently when upstream changes: prefer an explicit pin or a
  loud failure.
