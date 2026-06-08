# Vendored llama-cpp-rs — Permanent Local Fork

This directory is our **permanent local fork** of [llama-cpp-rs]
(which itself vendors the llama.cpp C++ source tree). It is not
a git submodule, not a checkout, not a cargo-managed `crates.io`
dependency. It is a fully committed copy that lives inside this
repository's git history.

[llama-cpp-rs]: https://github.com/utilityai/llama-cpp-rs

## Why a fork and not a dependency

Upstream llama.cpp evolves fast (several breaking changes per
month) and does not land new model architectures in any stable
schedule. We need:

1. **Qwen3.5 hybrid SSM+attention patches** that upstream hasn't
   accepted yet (per-layer KV heads, ssm_dt optional bias, rope
   sections 3/4). See `llama-cpp-sys-2/llama.cpp/src/models/qwen35.cpp`
   and `llama-cpp-sys-2/llama.cpp/src/models/qwen35moe.cpp`.
2. **Defensive bounds checks and null-guards** from iter-4 audit
   that upstream considers "the caller's responsibility" (we
   disagree). See `llama-cpp-sys-2/llama.cpp/src/llama-model.cpp`
   and `llama-cpp-sys-2/llama.cpp/src/llama-model-loader.cpp`.
3. **Reproducibility.** The same `git clone` of ena-chat on any
   machine, any day, any year, compiles against the exact same
   llama.cpp source. No network fetch, no version drift, no
   "works on my laptop."

## What is redirected to this copy

The root `Cargo.toml` has a `[patch.crates-io]` block:

```toml
[patch.crates-io]
llama-cpp-2     = { path = "vendor/llama-cpp-rs/llama-cpp-2" }
llama-cpp-sys-2 = { path = "vendor/llama-cpp-rs/llama-cpp-sys-2" }
```

Every transitive consumer of these crates in the dep graph is
rewired to read source from this directory instead of pulling
from crates.io. Cargo does not follow git remotes for path
dependencies — there is no automatic update.

## Rules for editing

1. **Edit in place.** All C++ / Rust / CMake files under this
   tree are canonical. There is no "original" upstream copy to
   diff against; the source here IS the truth.
2. **Commit your changes.** Any edit to this tree MUST be
   committed to the ena-chat git history. Uncommitted changes
   here have no safety net — no `cargo clean` touches them, but
   `rm -rf` does, and there is no upstream to re-pull from.
3. **Never `git clone` upstream into here.** Fetching fresh
   upstream source would overwrite the Qwen3.5 patches and the
   defensive guards. If an agent or tool suggests "let me
   refresh llama-cpp-sys-2 from crates.io" — refuse. The
   `[patch.crates-io]` block in the root Cargo.toml makes that
   a no-op anyway, but resist the suggestion out of principle.

## What we cut from the original distribution

Two things were removed before the initial commit to keep the
tracked tree small (~82 MB instead of ~183 MB):

1. `llama-cpp-sys-2/llama.cpp/.git/` — llama.cpp's own upstream
   git history (33 MB). We're forking, not tracking upstream,
   so the history is useless here. The `cmake/build-info.cmake`
   file gracefully handles its absence (sets
   `BUILD_COMMIT="unknown"`).
2. `llama-cpp-sys-2/llama.cpp/models/*.gguf` — vocab test
   fixtures used by llama.cpp's own unit-test binaries
   (69 MB). Ena does not run those tests, and they are not
   referenced by any production build target.

If you ever need to rebase onto a newer upstream, clone llama.cpp
fresh into a temporary directory, manually port our patches on
top, then replace this tree. Do NOT merge — the histories are
intentionally disconnected.

## Why `patches/llama-cpp/` no longer exists

It used to. Four of our patched C++ files were duplicated under
`patches/llama-cpp/` with an `apply.sh` script that copied them
back onto `vendor/`. The idea was "if vendor/ ever gets wiped,
apply.sh restores the Qwen patches." In practice this protected
4 files out of ~10,000 — the other 99.9% of llama.cpp would
still be lost. Once the whole tree landed in git, `apply.sh`
became worse than useless (a second source of truth that could
drift from `vendor/`), so it was deleted.
