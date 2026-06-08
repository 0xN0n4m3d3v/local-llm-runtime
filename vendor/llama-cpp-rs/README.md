# Vendored `llama-cpp-rs` (v0.1.143)

This directory is a **flat, committed copy** of the `llama-cpp-rs` Rust
wrapper around `llama.cpp`. The point is to make the underlying C/C++
source code **editable and persistent** — changes survive `cargo clean`,
survive `git clone`, and CI builds pick them up with no extra machinery.

The audit [`audit_reports/hacker_audit_report_part4_upstream.md`](../../audit_reports/hacker_audit_report_part4_upstream.md)
explains the rationale: without vendoring, `llama.cpp` lives in
`~/.cargo/registry/src/...`, every edit gets wiped on the next
`cargo update` or fresh checkout, and any security hardening applied
to the C++ never makes it into the binary other people build.

## What's in here

```
vendor/llama-cpp-rs/
├── llama-cpp-2/            — safe Rust wrapper (~1.1 MB)
│   ├── Cargo.toml
│   └── src/                — LlamaModel, LlamaContext, LlamaBatch, …
│
└── llama-cpp-sys-2/        — unsafe FFI layer + full C++ source (~22 MB)
    ├── Cargo.toml
    ├── build.rs            — orchestrates cmake + bindgen
    ├── wrapper*.{h,cpp}    — C++ shims bridged through bindgen
    └── llama.cpp/          — upstream llama.cpp source tree
        ├── src/            — 169 *.cpp / *.h  (core inference)
        │   ├── llama-context.cpp
        │   ├── llama-model-loader.cpp
        │   ├── llama-sampling.cpp
        │   ├── llama-kv-cache.cpp
        │   ├── llama-batch.cpp
        │   └── ...
        ├── ggml/           — 281 *.c / *.cpp / *.cu / *.h  (tensor engine)
        │   ├── include/    — public ggml API
        │   └── src/        — CPU/CUDA/Metal/Vulkan/HIP backends
        ├── common/         — sampling helpers, tokenizer utilities
        ├── include/
        │   ├── llama.h     — the public C API everything talks to
        │   └── llama-cpp.h — C++ helpers
        └── CMakeLists.txt  — top-level build orchestrator
```

## How Cargo picks this up

`ena-chat/Cargo.toml` has:

```toml
[patch.crates-io]
llama-cpp-2     = { path = "vendor/llama-cpp-rs/llama-cpp-2" }
llama-cpp-sys-2 = { path = "vendor/llama-cpp-rs/llama-cpp-sys-2" }
```

This tells Cargo that **every** occurrence of `llama-cpp-2 = "0.1"` or
`llama-cpp-sys-2 = "0.1.143"` in the dependency graph should resolve
to the local path instead of the crates.io tarball. The redirect is
transitive, so if any other crate also depends on `llama-cpp-2`, it
ALSO gets our patched copy.

Verify at any time with:

```bash
cargo metadata --features ollama-inference --format-version 1 \
  | python -c "import sys, json; [print(p['name'], '=', p.get('source') or 'LOCAL') for p in json.loads(sys.stdin.read())['packages'] if 'llama-cpp' in p['name']]"
```

Expected output:

```
llama-cpp-2 = LOCAL
llama-cpp-sys-2 = LOCAL
```

## Why it works on CI too

`vendor/llama-cpp-rs/` is committed to git (see repo-root `.gitignore`
explicitly NOT excluding it). Any clone — local dev machine, GitHub
Actions runner, a colleague's laptop — gets the exact same sources
byte-for-byte, including whatever security hardening we've added.

The only external requirement is still the **C++ toolchain + CMake**
needed to compile `llama.cpp` itself. On Windows that means Visual
Studio 2022 (or Build Tools 2022) with the "Desktop development with
C++" workload. On Linux/macOS any recent gcc/clang + cmake ≥ 3.14
works.

## Build it

From the repo root:

```bash
# Default CLI build — doesn't touch llama.cpp at all (ollama-inference
# is off by default, `NullEngine` is used instead).
cargo build

# GUI Tauri build — still doesn't compile llama.cpp.
cargo build --features gui

# Full build with in-process inference via our vendored llama.cpp.
# First build takes 5-15 minutes as CMake compiles the entire tree.
# Subsequent builds are incremental via CMake's dependency tracking,
# and Cargo's `rerun-if-changed` list in build.rs ensures that editing
# any C++ file under vendor/llama-cpp-rs/llama-cpp-sys-2/llama.cpp/
# triggers a rebuild of just the affected TUs.
cargo build --features ollama-inference

# With GPU acceleration (opt in one of these, not all):
cargo build --features gpu-cuda    # NVIDIA
cargo build --features gpu-metal   # Apple Silicon
cargo build --features gpu-sycl    # Intel oneAPI/SYCL
cargo build --features gpu-vulkan  # AMD / Intel Arc / portable
```

Environment knobs honored by `llama-cpp-sys-2/build.rs`:

| Env var                    | Default    | Effect                                          |
|----------------------------|------------|-------------------------------------------------|
| `LLAMA_LIB_PROFILE`        | `Release`  | CMake build type (`Release` / `Debug` / `RelWithDebInfo`) |
| `LLAMA_BUILD_SHARED_LIBS`  | `0`        | `1` = build `libllama.so` / `llama.dll` instead of static |
| `LLAMA_STATIC_CRT`         | `0`        | `1` = link MSVC static runtime (Windows only)   |
| `CMAKE_GENERATOR`          | (auto)     | Override cmake generator — useful when the auto-guesser picks a nonexistent Visual Studio version |

## How to edit the C++ code

1. **Find the file** under `llama-cpp-sys-2/llama.cpp/`. The interesting
   surfaces for security hardening are:

   - `llama.cpp/src/llama-model-loader.cpp` — GGUF parser. All
     zero-trust validation against adversarial `.gguf` files should
     layer extra bounds checks here.
   - `llama.cpp/src/llama-context.cpp` — context allocation, batch
     submission. Defensive bounds on `n_ctx`, `n_batch`, `n_seq_max`.
   - `llama.cpp/src/llama-kv-cache.cpp` — KV cache. Integer-overflow
     prone in the cache index math on >4G contexts.
   - `llama.cpp/src/llama-sampling.cpp` — sampler. Float edge cases
     (NaN / denormal) can poison the top-p/top-k pipeline.
   - `llama.cpp/ggml/src/ggml.c` — core tensor ops. DoS via extreme
     shapes.
   - `llama.cpp/ggml/src/ggml-cuda/*.cu` — CUDA kernels. Out-of-bounds
     indexing crashes the whole driver.

2. **Edit the file directly** using your editor. No fork-and-submodule
   dance needed — it's a regular file on disk, inside `ena-chat/`.

3. **Document the change**. Append an entry to `LOCAL_PATCHES.md` in
   this directory (see template below). This is what you rebase when
   you move to a newer upstream release.

4. **Rebuild**. `cargo build --features ollama-inference`. The `rerun-if-changed`
   list in `build.rs` already walks every file under `src/`, `ggml/src/`
   and `common/` on every invocation, so Cargo knows to re-run cmake.
   CMake then recompiles just the affected TUs.

5. **Test**. Run the ena binary or the existing Rust tests. If you
   touched anything invasive, also run the `llama-cpp-2` crate's own
   tests:
   ```bash
   cargo test -p llama-cpp-2 --features ollama-inference
   ```

## `LOCAL_PATCHES.md` format

Every modification to the vendored source should be listed in
`LOCAL_PATCHES.md` (create it when the first patch lands) with this
structure:

```markdown
## <one-line summary>

**File:** `llama-cpp-sys-2/llama.cpp/<path>`
**Upstream line(s) at time of patch:** <N-M>
**Applied:** YYYY-MM-DD
**Audit reference:** <link to audit_reports/ file if applicable>

### Problem
<what upstream gets wrong>

### Fix
<what we changed and why>

### Diff
```diff
- old line
+ new line
```

### Rebase notes
<known conflicts when moving to upstream>
```

A running log of patches makes rebasing onto newer upstream releases
mechanical instead of archaeological.

## How to rebase onto a newer upstream

When a new `llama-cpp-rs` release ships a fresh `llama.cpp` snapshot
with interesting upstream fixes we want, the workflow is:

1. Find the new release on
   [`utilityai/llama-cpp-rs`](https://github.com/utilityai/llama-cpp-rs/releases)
   and note the version (e.g. `0.2.0`).
2. Temporarily remove the `[patch.crates-io]` block from `ena-chat/Cargo.toml`
   and bump the version in `[dependencies]`:
   ```toml
   llama-cpp-2 = { version = "0.2", default-features = false, optional = true }
   ```
3. `cargo fetch` — Cargo downloads the new tarball into
   `~/.cargo/registry/src/...`.
4. Rename the old vendor dir out of the way:
   ```bash
   mv vendor/llama-cpp-rs vendor/llama-cpp-rs.old
   ```
5. Copy the freshly-downloaded crate sources into the vendor path:
   ```bash
   cp -r ~/.cargo/registry/src/index.crates.io-*/llama-cpp-2-0.2.0     vendor/llama-cpp-rs/llama-cpp-2
   cp -r ~/.cargo/registry/src/index.crates.io-*/llama-cpp-sys-2-0.2.0 vendor/llama-cpp-rs/llama-cpp-sys-2
   ```
6. For each entry in `LOCAL_PATCHES.md`, reapply the patch to the new
   tree. `git diff vendor/llama-cpp-rs.old vendor/llama-cpp-rs` against
   the patched paths shows exactly what's different.
7. Restore the `[patch.crates-io]` block in `ena-chat/Cargo.toml`.
8. `cargo check --features ollama-inference` — verify the build still
   works.
9. Run the full test suite: `cargo test`.
10. Delete the `.old` dir: `rm -rf vendor/llama-cpp-rs.old`.
11. Commit the refresh with a message listing which patches
    conflicted and how they were reresolved.

## What NOT to do

- **Don't add `/vendor/` or `/vendor/llama-cpp-rs/` to `.gitignore`.**
  The whole point is that these files are committed. The repo-root
  `.gitignore` deliberately does not exclude them.
- **Don't edit files in `~/.cargo/registry/src/...`.** Those are the
  unpatched upstream tarballs. Edits there get wiped on `cargo clean`
  and don't propagate to anyone else.
- **Don't delete `llama-cpp-sys-2/Cargo.toml.orig`.** It's the
  pre-normalization manifest from the upstream workspace; it's useful
  when diffing against a fresh upstream release.
- **Don't `cargo publish`** any of the vendored crates. They're
  consumer-only path deps.

## Security model

Per the audit's **Boundary Defense-In-Depth** doctrine:

1. **FFI Barrier** — `src/ollama/engine.rs` clamps every parameter
   (`num_ctx`, `num_batch`, prompt length) into safe ranges *before*
   calling into `llama-cpp-2`. Any C++ bug triggered by adversarial
   inputs first has to bypass those clamps.
2. **Hermetic Execution** — `LlamaBackend` and `LlamaModel` are
   wrapped in `tokio::sync::Mutex` at the call site so no two threads
   ever touch the C++ global state concurrently. `llama_backend_init`
   is called exactly once at engine construction.
3. **Zero-Trust GGUF** — `src/ollama/gguf.rs` is a pure-Rust GGUF
   metadata reader that runs BEFORE the file is handed to the C++
   loader. Any GGUF that fails the Rust validator is rejected before
   a single byte reaches `llama-cpp-sys-2`.

Hardening applied directly to the vendored C++ (belt-and-braces
layer) is additive to those three Rust layers, not a replacement
for them.
