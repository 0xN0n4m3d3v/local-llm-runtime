# Local Patches

This file tracks all modifications made to the vendored `llama-cpp-rs/llama-cpp-sys-2/llama.cpp` tree.
Append new patches here to ensure they survive upstream rebases!

---

### Patch 1: ggml.c Tensor Shape Math Overflow (Security)
- **File:** `llama-cpp-sys-2/llama.cpp/ggml/src/ggml.c`
- **Issue:** 32-bit math operations in `ggml_nelements`/`ggml_nrows` risk integer overflow for massive models, wrapping sizes into bounds failures and causing random OOB access.
- **Fix:** Switched integer mathematics in `ggml_nelements()` and `ggml_nrows()` loops to `uint64_t` precision with explicit `INT64_MAX` checks that trigger `GGML_ABORT` rather than silently wrapping.

### Patch 2: GGUF Parsing OOM Protection (Security)
- **File:** `llama-cpp-sys-2/llama.cpp/src/llama-model-loader.cpp`
- **Issue:** `llama-model-loader.cpp` parses external `gguf` files unconditionally, reading `arr_info.length` out of the headers before executing `result.resize(arr_info.length)` internally. Specially crafted models allocate arbitrarily large `std::vector` inside the host RAM.
- **Fix:** Appended safety caps inside the `GKV_Base::getter` parsing logic for both C++ `std::string` and array reads. Parsing metadata strings beyond `1<<22` length, or matrices beyond `1<<22` bounds throws a C++ `std::runtime_error("GGUF parsed size exceeds limits")`.

### Patch 3: KV Cache Index Math Safety (Security)
- **File:** `llama-cpp-sys-2/llama.cpp/src/llama-kv-cache.cpp` & `llama-kv-cache-iswa.cpp`
- **Issue:** 32-bit `uint32_t` multiplication overflows in memory sizing logics (like `hparams.n_swa*(unified ? n_seq_max : 1)` and `size_t(2u*(1 + n_stream)*n_layer_kv...)`) causing undersized contiguous caches.
- **Fix:** Cast internal integer logic constants and operands up to `uint64_t` or `size_t` prior to multiplier chains to prevent truncated sizing parameters passed to allocators.

### Patch 4: NaN Poisoning in Token Data Sorting (Stability/Security)
- **File:** `llama-cpp-sys-2/llama.cpp/src/llama-sampler.cpp`
- **Issue:** `std::partial_sort` and `std::sort` internally use strict weak ordering (`a.logit > b.logit`). If a generated Logit array collapses entirely to `std::isnan(logit)`, subsequent executions of standard sorting functions produce segfault/UB.
- **Fix:** Inserted preprocessing loops immediately ahead of `std::partial_sort/sort` inside `llama_token_data_array_partial_sort_inplace` to evaluate `std::isnan(logit)` and safely collapse invalid outputs to `-INFINITY`.
