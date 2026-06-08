//! Hardware Auto-Balancer — picks `num_gpu` so inference doesn't OOM.
//!
//! # Why this exists
//!
//! `llama.cpp`'s default for `num_gpu` (`-1` = "as many as possible")
//! lies to the user when the model is bigger than VRAM: it tries to
//! upload everything, hits a CUDA OOM mid-load, and either crashes the
//! driver or silently falls back to CPU with no signal. The balancer
//! sits in front of every chat and rewrites `-1` / `None` into a
//! concrete layer count that **fits** on the user's actual hardware,
//! keeping a safety margin for the OS and the per-token KV cache.
//!
//! # Detection chain
//!
//! VRAM detection is best-effort and tries each backend in order:
//!   1. `nvidia-smi --query-gpu=memory.total` — works on Windows /
//!      Linux / macOS when the NVIDIA driver is installed. Output is
//!      a single decimal MiB value per GPU; we take the MAX so a
//!      multi-GPU host doesn't double-count Intel iGPU + dGPU.
//!   2. `rocm-smi --showmeminfo vram --csv` — AMD on Linux/Windows.
//!   3. `system_profiler SPDisplaysDataType` — macOS Apple Silicon.
//!      Returns "Metal Family" + unified memory; we just read system
//!      RAM since Apple Silicon has no separate VRAM pool.
//!   4. Fallback: 0 → balancer forces `num_gpu = 0` (CPU only) which
//!      is the safe direction.
//!
//! Every backend invocation runs through `run_with_timeout` (default
//! 3 s) so a hung subprocess on a corporate locked-down machine
//! doesn't block the chat hot path forever.
//!
//! Iter-50 rewrite removed the legacy PowerShell + WMI path. The old
//! `Win32_VideoController.AdapterRAM` field is `uint32` and silently
//! truncates at 4 GB on modern GPUs, which gave RTX 4090 owners a
//! `total_vram == 0` reading and disabled the balancer entirely.
//!
//! # Result caching
//!
//! Hardware doesn't hot-plug between chat calls, so the entire
//! `HardwareSpecs` is computed exactly once per process via
//! `OnceLock`. Subsequent calls are pointer-loads, not subprocess
//! spawns. The first call (during the first chat) eats the ~100-200ms
//! `nvidia-smi` warm-up; everything after is free.
//!
//! # Memory math
//!
//! `calculate_optimal_layer_count` walks this decision tree:
//!
//! ```text
//! 1. Subtract OS reserve from VRAM            (~512 MB by default)
//! 2. Subtract estimated KV cache footprint    (depends on n_ctx)
//! 3. If model_size <= remaining → all layers (-1)
//! 4. Else compute fit_layers = remaining / bytes_per_layer
//! 5. If fit_layers == 0 AND model_size <= free_RAM → CPU mode (0)
//! 6. Else return fit_layers (split across CPU/GPU)
//! ```
//!
//! Every branch is unit-tested below.
//!
//! # Known limitations
//!
//! **Dynamic `num_ctx` during a running conversation is not
//! possible.** `llama.cpp` allocates the KV cache at model-load
//! time against a fixed `n_ctx`; growing it later would require a
//! full `llama_free` + `llama_model_load_from_file` cycle, which
//! destroys the conversation's KV cache and forces re-prefill of
//! the entire transcript (cost scales with transcript length and
//! model size — easily minutes on a long session). The balancer
//! therefore fixes `num_ctx` at first inference and treats it as
//! immutable for the lifetime of the loaded model. Callers that
//! detect context pressure should signal the user to reload rather
//! than ask the balancer to resize live — that is a
//! chat-loop / UI concern, not a balancer one.

use std::process::{Command, Stdio};
use std::sync::mpsc;
use std::sync::OnceLock;
use std::thread;
use std::time::Duration;

use sysinfo::System;
use tracing::{debug, warn};
// `tracing::info!` is used via full-path in the balancer's
// one-line summary log so the import list stays minimal — the
// macro resolution at the call site tracks the crate path, not
// the imported alias.

use super::gguf::GgufMetadata;

// ─────────────────────────────────────────────────────────────────────────────
// Tunables
// ─────────────────────────────────────────────────────────────────────────────

/// VRAM kept aside for the OS / window manager / framebuffer. Tunable
/// via `KIT_VRAM_RESERVE_MB` in the env so a user with a discrete GPU
/// dedicated to compute (no display attached) can reclaim it.
const DEFAULT_VRAM_RESERVE_BYTES: u64 = 512 * 1024 * 1024;

/// Subprocess timeout. Hardware probes that don't respond inside this
/// window get killed; the balancer falls through to the next backend.
const PROBE_TIMEOUT: Duration = Duration::from_secs(3);

/// Default bytes-per-element for the budgeted KV cache — aligned
/// with the engine's actual allocation, which is unconditionally
/// `KvCacheType::Q8_0` for both K and V (see `engine.rs::load` /
/// `::generate_speculative`). Q8_0 packs 32 int8 values plus a
/// single fp16 scale per 32-element block → 34 bytes / 32 elements
/// ≈ 1.0625 bytes / element; we round DOWN to 1 for the budget
/// math, which slightly under-estimates actual footprint (≈ 6%
/// optimistic, absorbed by the OS reserve).
///
/// Before this landed the default was 2 (fp16), which was correct
/// for the per-element *logical* representation but WRONG for the
/// engine's actual allocation — the balancer was budgeting the KV
/// cache at 2× its real cost, which halved the context window it
/// was willing to approve. On a laptop with 16 GB RAM and a typical
/// Qwen3.5 2B model, this directly doubles the auto-selected
/// num_ctx from ~4K to ~8K with zero quality regression (Q8_0 KV
/// has <1% quality drop vs fp16 and Qwen3.5 is documented robust).
///
/// Override via `KIT_KV_BYTES_PER_ELEM` env var — power users
/// launching llama.cpp with a different `--cache-type-k` /
/// `--cache-type-v` can set this to 1 (Q8_0-ish, current default),
/// 2 (fp16), or 4 (fp32). Anything else logs a warning and falls
/// back to the default.
///
/// INVARIANT: this constant MUST match the `KvCacheType` used in
/// `engine.rs`. If the engine's choice ever changes, update this
/// value in the same commit or the balancer will mis-budget.
const DEFAULT_KV_CACHE_BYTES_PER_ELEM: u64 = 1;

/// Minimum OS reserve floor when computing adaptive num_ctx — the
/// OS, browser, IDE, and background services need somewhere to
/// breathe even on tiny boxes.
const OS_RAM_RESERVE_FLOOR: u64 = 1024 * 1024 * 1024; // 1 GB

/// Maximum OS reserve ceiling. At ≥100 GB RAM there's no
/// legitimate reason to hold back more than this — the classic
/// "6% of total" rule would give 6+ GB on a 128 GB workstation,
/// which is wasteful.
const OS_RAM_RESERVE_CEILING: u64 = 4 * 1024 * 1024 * 1024; // 4 GB

/// Compute the OS RAM reserve as a fraction of total system RAM,
/// clamped to `[OS_RAM_RESERVE_FLOOR, OS_RAM_RESERVE_CEILING]`.
///
/// The old fixed 2 GB reserve was wrong on both ends of the
/// spectrum:
///   * 8 GB laptop: 2 GB fixed = 25% of RAM held back → too
///     aggressive; 6% of 8 GB = 492 MB, clamped to 1 GB floor
///     → still reasonable but leaves much more for KV cache
///   * 64 GB workstation: 2 GB fixed = 3% of RAM → too lenient,
///     browser + IDE + ML jobs eat 8+ GB routinely; 6% of 64 GB
///     = ~4 GB, clamped to 4 GB ceiling → safer
///
/// 6% chosen empirically from typical Windows / Linux / macOS
/// committed-memory patterns observed at idle with a user
/// desktop session (browser + messaging + a few tools). Below
/// this the OS starts paging to disk under normal load.
fn os_ram_reserve_bytes(total_ram: u64) -> u64 {
    let percent = total_ram / 16; // ~6.25%, cheap to compute
    percent.clamp(OS_RAM_RESERVE_FLOOR, OS_RAM_RESERVE_CEILING)
}

const GB: u64 = 1024 * 1024 * 1024;

// ─────────────────────────────────────────────────────────────────────────────
// Public API
// ─────────────────────────────────────────────────────────────────────────────

/// Snapshot of the host's relevant hardware. All values are bytes.
#[derive(Debug, Clone, Copy)]
pub struct HardwareSpecs {
    /// Free RAM at the time of detection. Used by the CPU-fallback
    /// path when the model doesn't fit in VRAM.
    pub free_system_ram: u64,
    /// Total system RAM.
    pub total_system_ram: u64,
    /// Currently-available VRAM in bytes on the largest single GPU.
    /// Named `total_vram` for historical reasons; semantically this
    /// is `memory.free` at detection time, NOT installed capacity.
    /// Accounts for concurrent consumers (browser / other ML jobs).
    /// Single-device by default; set `KIT_VRAM_SUM_MULTI=1` to
    /// aggregate across GPUs when tensor_split is wired up.
    pub total_vram: u64,
    /// Which backend produced the VRAM number. Useful for logs and
    /// for the GUI "Auto-balanced via nvidia-smi" tooltip.
    pub vram_source: VramSource,
    /// Physical CPU core count (not hyperthreads).
    pub physical_cores: u32,
    /// NVIDIA CUDA compute capability when known — `(8, 6)` for Ampere
    /// RTX 30xx, `(7, 5)` for Turing RTX 20xx, `(6, 1)` for Pascal
    /// GTX 10xx, `(5, x)` for Maxwell, etc. `None` when detection
    /// couldn't report it (NVML feature disabled, nvidia-smi timeout,
    /// non-NVIDIA host). Consumed by `flash_attn_policy_for_specs` to
    /// disable flash attention on Pascal / Maxwell / Volta-consumer
    /// silicon where the tensor-core FA path doesn't exist and the
    /// vector fallback either crashes on mismatched head_dim or loses
    /// 30-50 % throughput (llama.cpp Discussion #15650). BUG-1 in
    /// `docs/wiki/subsystems/ollama_balancer.md`.
    pub compute_cap: Option<(u8, u8)>,
    /// AMD GPU `gfx` target parsed as a numeric code — `1010` for
    /// Navi 10 (RDNA1 RX 5700 XT), `1030` for Navi 21 (RDNA2
    /// RX 6900 XT), `1100` for Navi 31 (RDNA3 RX 7900 XTX), `908`
    /// for CDNA1 (MI100), `90` for CDNA2 (MI200, `gfx90a` with the
    /// trailing letter stripped), etc. `None` for non-AMD hosts or
    /// probe failure. Kept as `u16` so `HardwareSpecs` stays `Copy`
    /// (avoids the unergonomic `Option<String>`). Consumed by
    /// `flash_attn_policy_for_specs` to disable FA on RDNA1
    /// (`1010..=1012`) where upstream ROCm lacks the FA kernel.
    /// BUG-1 / `docs/wiki/subsystems/ollama_balancer.md`.
    pub amd_gfx: Option<u16>,
    /// Number of GPUs detected by the probe that selected
    /// `vram_source`. `1` on single-GPU hosts (common case),
    /// `≥ 2` on multi-GPU rigs. Consumed by `compute_hardware_profile`
    /// to set `split_mode = Row` when multiple GPUs are present —
    /// Row-split beats the default Layer for matmul-heavy workloads
    /// (2× 4090 at ~1.6-1.8× single-card throughput vs ~1.0× Layer).
    /// `0` only on CPU-only hosts. BUG-9 in
    /// `docs/wiki/subsystems/ollama_balancer.md`.
    pub gpu_count: u32,
    /// Physical performance cores (P-cores on Intel 12+/Apple Silicon,
    /// all cores on non-hybrid CPUs). Populated via `sysctlbyname`
    /// on macOS (`hw.perflevel0.physicalcpu`). On Windows/Linux this
    /// defaults to `physical_cores` until `GetLogicalProcessorInformationEx`
    /// parsing is wired. Consumed by `optimal_num_thread_with_specs`
    /// so we thread-pool only on P-cores — E-cores hurt throughput on
    /// matmul-bound kernels. Part of the HardwareProbe schema
    /// extension in `docs/wiki/subsystems/ollama_balancer.md`.
    pub perf_cores: u32,
    /// Physical efficiency cores (E-cores on Intel 12+/Apple Silicon).
    /// `0` on non-hybrid CPUs. Logged only today; reserved for future
    /// KV-offload / batch-prefill scheduling that can actually use
    /// E-cores without thrashing the matmul threads.
    pub eff_cores: u32,
    /// Apple Silicon generation family (1 = M1, 2 = M2, 3 = M3,
    /// 4 = M4, 5 = M5+). `None` on non-Apple hosts or when
    /// `system_profiler` detection failed. Populated on macOS only
    /// for now. Intended to drive per-family model recommendations
    /// in the POLICY_MATRIX dispatch (M1 Air 8 GB → Qwen3.5-2B,
    /// M4 Max 128 GB → Qwen3.5-72B).
    pub metal_family: Option<u8>,
    /// CPU instruction-set flags — AVX2 / AVX-512 / AMX / NEON / SVE.
    /// Populated via `raw-cpuid` on x86/x86_64 and the built-in
    /// `is_aarch64_feature_detected!` macro on aarch64. Consumed
    /// (eventually) by the sampler picker to choose kernel variants
    /// that exploit AMX-Int8 on Sapphire Rapids, AVX-VNNI on Alder
    /// Lake+, or SVE on Graviton / Ampere Altra. HardwareProbe
    /// extension in `docs/wiki/subsystems/ollama_balancer.md`.
    pub cpu_isa: CpuIsa,
    /// `true` when the laptop is currently running on battery power
    /// (Windows: `GetSystemPowerStatus`, Linux:
    /// `/sys/class/power_supply/BAT*/status`, macOS: `pmset -g batt`).
    /// Live-probed every `discover_hardware()` call — unlike other
    /// fields this one can change mid-session when the user
    /// unplugs / replugs the AC adapter. Reserved for future
    /// battery-aware model picks (smaller quant when unplugged).
    pub on_battery: bool,
}

/// CPU instruction-set capability flags. All fields are `Copy` so
/// `HardwareSpecs` stays `Copy`. `Default` is "all false" — what you
/// get on cross-architecture hosts the balancer can't introspect.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CpuIsa {
    /// x86 AVX2 — the floor for every llama.cpp CUDA-free kernel.
    pub avx2: bool,
    /// x86 AVX-512 Foundation. Skylake-X / Ice Lake-SP / Zen 4.
    pub avx512f: bool,
    /// x86 AVX-512 VNNI (Vector Neural Network Instructions).
    /// Cascade Lake / Alder Lake+ / Zen 4 — significant speedup on
    /// 8-bit quantised matmul.
    pub avx512_vnni: bool,
    /// x86 AMX-Int8 — the big Intel matmul extension on Sapphire
    /// Rapids and later. Requires llama.cpp's AMX backend when
    /// compiled in.
    pub amx_int8: bool,
    /// AArch64 NEON (Advanced SIMD). Mandatory on ARMv8, so `true`
    /// on any modern ARM64 host (Apple Silicon / Snapdragon X /
    /// Graviton / Ampere Altra).
    pub neon: bool,
    /// AArch64 SVE (Scalable Vector Extension). Present on Graviton 3,
    /// Fujitsu A64FX, some ARM Neoverse designs; absent on Apple
    /// Silicon through M4.
    pub sve: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VramSource {
    NvidiaSmi,
    /// Windows WMI `Win32_VideoController` fallback for discrete
    /// GPUs when `nvidia-smi` / `rocm-smi` / `vulkaninfo` are all
    /// missing from PATH. Capped at 4 GiB because the WMI
    /// AdapterRAM field is uint32; the real GPU may have more.
    WmiDiscrete,
    RocmSmi,
    AppleUnified,
    Vulkan,
    IntelShared,
    None,
}

impl std::fmt::Display for VramSource {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            VramSource::NvidiaSmi => write!(f, "nvidia-smi"),
            VramSource::WmiDiscrete => write!(f, "wmi-discrete"),
            VramSource::RocmSmi => write!(f, "rocm-smi"),
            VramSource::AppleUnified => write!(f, "apple-unified"),
            VramSource::Vulkan => write!(f, "vulkan"),
            VramSource::IntelShared => write!(f, "intel-shared"),
            VramSource::None => write!(f, "none"),
        }
    }
}

/// Hardware tier classification — drives the per-tier parameter table.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HardwareTier {
    /// < 8GB RAM, no discrete GPU, 2-4 cores
    Potato,
    /// 8-16GB RAM, iGPU or weak dGPU, 4-8 cores
    Laptop,
    /// 16-32GB, mid-range GPU (4-12GB VRAM), 8-16 cores
    Desktop,
    /// 32-64GB, strong GPU (16-24GB VRAM), 16+ cores
    Workstation,
    /// 64GB+, multi-GPU or 48GB+ VRAM
    Server,
}

impl std::fmt::Display for HardwareTier {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            HardwareTier::Potato => write!(f, "Potato"),
            HardwareTier::Laptop => write!(f, "Laptop"),
            HardwareTier::Desktop => write!(f, "Desktop"),
            HardwareTier::Workstation => write!(f, "Workstation"),
            HardwareTier::Server => write!(f, "Server"),
        }
    }
}

/// Full hardware-adaptive inference profile. Every field is a
/// computed optimal value for the detected hardware + model
/// combination. Replaces the old bare `num_gpu: i32` return.
#[derive(Debug, Clone)]
pub struct HardwareProfile {
    pub tier: HardwareTier,
    pub num_gpu: i32,
    pub num_ctx: u32,
    pub num_batch: u32,
    pub num_thread: u32,
    pub use_mmap: bool,
    /// Flash-attention policy forwarded to llama-cpp-2's
    /// `LlamaContextParams::with_flash_attention_policy`. 0 = off,
    /// 1 = on. Picked by `flash_attn_policy_for_specs`. BUG-1 /
    /// `docs/wiki/subsystems/ollama_balancer.md`.
    pub flash_attn_policy: i32,
    /// When `true`, the engine should push Mixture-of-Experts FFN
    /// weight tensors to the CPU buffer type via llama.cpp's
    /// `tensor_buft_override` ("exps" pattern). Set by the balancer
    /// only for MoE models where fewer than all layers fit in VRAM.
    /// Keeps the small shared attention tensors on GPU while exiling
    /// the large FFN experts — 2-3× throughput vs naive layer-split
    /// on a 24 GB card running Mixtral-8x7B Q4_K_M. BUG-3 /
    /// `docs/wiki/subsystems/ollama_balancer.md`.
    pub tensor_override_ffn_cpu: bool,
    /// llama.cpp `split_mode` integer: `Some(0)` → None, `Some(1)` →
    /// Layer (default), `Some(2)` → Row. `None` means "engine default"
    /// (Layer). Balancer sets `Some(2)` when multiple GPUs are
    /// detected — Row-split outperforms Layer-split on matmul-heavy
    /// workloads (2× 4090 → ~1.6-1.8× single-card vs ~1.0× Layer).
    /// BUG-9 in `docs/wiki/subsystems/ollama_balancer.md`.
    pub split_mode: Option<i32>,
    /// llama.cpp `main_gpu` index — primary device for scratch and
    /// small tensors. `None` lets llama.cpp pick (usually index 0).
    /// Populated by the balancer primarily for symmetry with the
    /// other multi-GPU knobs; the existing `with_devices` pin in
    /// `engine.rs` usually makes `main_gpu = 0` the right default.
    /// BUG-9.
    pub main_gpu: Option<i32>,
    /// Structured recommendation for which model + quantization
    /// this host can comfortably run. Derived via
    /// `recommend_model_for_specs` from the `POLICY_MATRIX.md` table.
    /// `None` for hosts the matrix doesn't cover.
    ///
    /// Pairs with the locally-installed resolution step
    /// [`suggest_model_switch`] so the GUI / `chat.rs` can offer the
    /// user a one-click switch to the installed variant that matches
    /// the balancer's pick. Pure advisory — the auto-balancer does
    /// NOT force a switch; that remains a caller decision gated on
    /// the `KIT_AUTO_MODEL=1` env var.
    pub recommended_model: Option<ModelRecommendation>,
    /// Path to a small draft model for speculative decoding.
    /// `None` when no suitable candidate was found or when the
    /// tier is too strong to benefit (speculation helps most on
    /// CPU-bound machines). Set via `find_draft_model`.
    pub draft_model_path: Option<std::path::PathBuf>,
    /// Human-readable explanations of each decision, for logs.
    pub notes: Vec<String>,
}

/// Classify hardware into a tier using BOTH VRAM and RAM budgets.
///
/// The prior classifier was VRAM-only, which systematically
/// under-tiered the extremely common "VRAM-poor + RAM-rich" laptop
/// (e.g. 2 GB discrete GPU + 32 GB system RAM, 6 cores) — labelled
/// it `Laptop` (tier cap 2048 ctx) when in practice such a machine
/// can comfortably host 16-32K context in CPU-resident KV cache.
/// The user's own 2.1 GB VRAM / 33.6 GB RAM laptop hit this exact
/// trap and produced 2048 ctx against a Qwen3.5 model with 262144
/// native ctx — a 128× under-allocation relative to what the
/// hardware could support.
///
/// Rewrite: Apple unified memory and "RAM-rich/VRAM-poor" systems
/// get a **combined-pool** view. The tier is picked from the
/// larger signal (VRAM for GPU-capable, RAM for CPU-capable),
/// scaled by cores. Physical layout separations (VRAM vs RAM) are
/// material to the downstream layer-split math but not to the
/// tier abstraction, which represents overall capability.
///
/// Decision order (first match wins):
///   1. Apple unified memory → pool = system RAM; tier by pool
///   2. Server class: big VRAM and big RAM
///   3. Workstation: capable discrete GPU + decent RAM
///   4. Desktop (GPU-based): mid-range discrete GPU
///   5. Desktop (RAM-rich): compensates VRAM-poverty with ≥32 GB RAM
///   6. Laptop: modest RAM (8-16 GB) + at least 4 cores
///   7. Potato: anything less
pub fn classify_tier(specs: &HardwareSpecs) -> HardwareTier {
    let vram_gb = specs.total_vram / GB;
    let ram_gb = specs.total_system_ram / GB;
    let cores = specs.physical_cores;

    // Apple unified memory — VRAM and RAM are literally the same
    // silicon. Classifier takes the combined pool as the signal.
    //
    // Thresholds use 30 / 60 instead of 32 / 64 because integer
    // division via `total_system_ram / GB` truncates — a "32 GB"
    // MacBook typically reports 30-32 GB of installed memory
    // depending on how much the firmware / GPU reserves. Using 32
    // as the boundary misclassified every "32 GB" spec'd Mac in
    // the field. Same principle as the discrete-memory branch
    // below.
    if specs.vram_source == VramSource::AppleUnified {
        // On Apple the `total_vram` value is ALREADY
        // available_memory (see detect_vram macos branch), so use
        // system RAM as the authoritative pool signal and avoid
        // double-counting.
        return if ram_gb >= 60 {
            HardwareTier::Server
        } else if ram_gb >= 30 {
            HardwareTier::Workstation
        } else if ram_gb >= 14 {
            HardwareTier::Desktop
        } else if ram_gb >= 7 && cores >= 4 {
            HardwareTier::Laptop
        } else {
            HardwareTier::Potato
        };
    }

    // Server: workstation-class GPU + server-class RAM.
    if vram_gb >= 24 && ram_gb >= 60 {
        return HardwareTier::Server;
    }
    // Workstation: strong discrete GPU + comfortable RAM.
    if vram_gb >= 12 && ram_gb >= 30 {
        return HardwareTier::Workstation;
    }
    // Desktop via GPU: any credible discrete card — RTX 3050 (4 GB),
    // GTX 1650 (4 GB), RX 6500 (4 GB) all qualify. 4 GB fits a 7B
    // model at Q4 quantisation with room for a decent KV cache, so
    // this is a meaningful capability tier, not an edge case.
    if vram_gb >= 4 && ram_gb >= 14 {
        return HardwareTier::Desktop;
    }
    // Desktop via RAM — KEY NEW BRANCH. A system with plenty of
    // system RAM (~32 GB advertised, typically 30-33 reported
    // depending on iGPU shared allocation + firmware reserve) can
    // host a meaningful KV cache even on a weak / missing GPU.
    // The 30 threshold (not 32) catches every "32 GB" sticker-spec
    // machine — u64 integer division of e.g. 33_550_577_664 bytes
    // by 1 GiB gives 31, not 32, so requiring `>= 32` silently
    // excluded ALL real-world 32 GB laptops. This was the exact
    // regression that gave the operator 2048 ctx on a 33 GB box.
    if ram_gb >= 30 && cores >= 4 {
        return HardwareTier::Desktop;
    }
    // Laptop: normal 8-16 GB notebook with at least quad-core CPU.
    if ram_gb >= 8 && cores >= 4 {
        return HardwareTier::Laptop;
    }
    // Potato: everything below — netbooks, old 2-core boxes,
    // <8 GB RAM, etc. Still functional for tiny models, just slow.
    HardwareTier::Potato
}

/// Practical ceiling on num_ctx for GPU-capable runs. Beyond this,
/// even capable hardware grinds — attention cost scales quadratically
/// with sequence length, and for roleplay / conversation there's no
/// benefit past ~64K tokens (~50 pages of transcript). Workstation
/// / Server tiers that COULD host more get clamped here to protect
/// latency. Power users who actually want 128K+ can override via
/// `KIT_NUM_CTX`.
const PRACTICAL_CTX_CEILING: u32 = 65536;

/// Lower ceiling when the layer split forces CPU-only inference
/// (no discrete GPU, Intel iGPU with shared memory, or total_vram
/// = 0). Full 65K ctx on pure CPU allocates ~3 GB of KV cache for
/// Qwen3.5 (49 KB/token × 65536) that stays resident for the
/// entire session — wasteful when a roleplay conversation rarely
/// exceeds 8-16K tokens in practice. 32K is a balanced ceiling:
/// gives ~1.5 GB KV footprint on CPU and enough room for long
/// multi-turn sessions without thrashing.
const CPU_ONLY_CTX_CEILING: u32 = 32768;

/// Absolute minimum num_ctx — anything below this is unusable for
/// real conversations (a Stanislavski actor preamble alone is
/// ~1500 tokens; with a character cartridge and 3-4 turns of chat
/// we need at least 2048 room for it to be coherent). When hardware
/// genuinely can't support this, we still return 2048 and let
/// llama.cpp paging mechanisms handle the overflow — better than
/// silently giving a 512-token ceiling that produces gibberish
/// context after the first paragraph.
const MIN_USABLE_CTX: u32 = 2048;

/// Compute optimal num_ctx via direct KV-budget math.
///
/// The math:
///   budget = (VRAM pool after model + OS reserve)
///          + (free RAM after model + OS reserve, KV-suitable fraction)
///   max_ctx = budget / kv_bytes_per_token
///
/// Then clamp to the native training ctx of the model (exceeding it
/// breaks positional embeddings) and to the practical ceiling above.
/// Finally round DOWN to the nearest power of 2 (llama.cpp's KV
/// cache allocator prefers powers of 2 — avoids internal re-sharding
/// at runtime).
///
/// The old code capped num_ctx at a per-tier constant (2048 for
/// Laptop) regardless of how much RAM was actually free. For a
/// Qwen3.5 model with 49152 KV bytes/token, 8 GB of free RAM
/// mathematically supports `8GB / 49152 = 163K tokens` of context —
/// the tier cap threw all that away. New logic uses the real
/// budget, falls back to the tier cap only when the model doesn't
/// expose a KV-per-token estimate (pre-Phase-2 metadata paths).
///
/// Parameters:
/// - `tier` — used only for the KV-unknown fallback path
/// - `specs` — drives the VRAM + RAM budget calculation
/// - `model_size` — subtracted from available pool before KV math
/// - `kv_per_token` — from `kv_bytes_per_token(metadata)`, 0 if unknown
/// - `model_native_ctx` — from `metadata.context_length()`; we never
///   exceed the training ctx even if memory would allow it
pub fn optimal_num_ctx(
    tier: HardwareTier,
    specs: &HardwareSpecs,
    model_size: u64,
    kv_per_token: u64,
    model_native_ctx: Option<u64>,
) -> u32 {
    // KV-unknown fallback path. Metadata parser returned 0 for the
    // model's KV layout (GGUF without block_count / embedding
    // metadata — rare but possible on hand-patched models). Fall
    // back to tier-based caps that at least err on the usable side.
    if kv_per_token == 0 {
        let tier_cap: u32 = match tier {
            HardwareTier::Potato => 2048,
            HardwareTier::Laptop => 4096,
            HardwareTier::Desktop => 8192,
            HardwareTier::Workstation => 16384,
            HardwareTier::Server => 32768,
        };
        let native = model_native_ctx.unwrap_or(tier_cap as u64) as u32;
        return round_down_mult(tier_cap.min(native), 1024).max(MIN_USABLE_CTX);
    }

    // Compute the KV-budget memory pool.
    //
    // Apple unified memory special case: VRAM and RAM are the same
    // physical silicon. The `total_vram` field on Apple already
    // equals `available_memory` from sysinfo (see `detect_vram`
    // macos branch), so we must NOT add it to `free_system_ram` —
    // that would double-count. For Apple, the pool is simply
    // `free_system_ram - model - OS reserve`.
    //
    // Everyone else: GPU VRAM and CPU RAM are separate pools. KV
    // cache can live in either, though with different bandwidth
    // characteristics. For the budget we add them; the layer-split
    // math separately computes how many layers go to GPU so the
    // VRAM portion ends up holding the KV for those layers.
    let os_reserve = os_ram_reserve_bytes(specs.total_system_ram);
    let pool_after_model = if specs.vram_source == VramSource::AppleUnified {
        specs
            .free_system_ram
            .saturating_sub(model_size)
            .saturating_sub(os_reserve)
    } else {
        let vram_pool = specs.total_vram.saturating_sub(vram_reserve_bytes(specs));
        let ram_pool = specs
            .free_system_ram
            .saturating_sub(model_size.saturating_sub(specs.total_vram))
            .saturating_sub(os_reserve);
        vram_pool.saturating_add(ram_pool)
    };

    let max_ctx_from_budget = (pool_after_model / kv_per_token) as u32;

    // Clamp to model's training ctx — can't exceed training without
    // destroying positional embedding coherence. RoPE scaling /
    // YaRN extensions exist but that's a per-model decision not
    // the balancer's business.
    let native = model_native_ctx.unwrap_or(PRACTICAL_CTX_CEILING as u64) as u32;

    // Pick the practical ceiling. CPU-only / iGPU setups get a
    // lower cap to prevent multi-GB KV cache allocations that the
    // user's actual conversation will never reach.
    //
    // CPU-only heuristic: no discrete GPU (`None`), Intel shared
    // memory (`IntelShared` — really just RAM), or total_vram
    // smaller than what the model itself needs. Anything else
    // gets the GPU ceiling — even if the layer math later decides
    // to split (partial GPU offload), the KV budget planning uses
    // the hopeful upper bound.
    let is_cpu_bound = matches!(
        specs.vram_source,
        VramSource::None | VramSource::IntelShared
    ) || specs.total_vram < model_size;
    let ceiling = if is_cpu_bound {
        CPU_ONLY_CTX_CEILING
    } else {
        PRACTICAL_CTX_CEILING
    };

    // Round down to a multiple of 1 024 — llama.cpp's batch granularity.
    // Unlike the prior pow2 round this doesn't collapse 47 000 → 32 768
    // on the unlucky side of each boundary. BUG-5 /
    // `docs/wiki/subsystems/ollama_balancer.md`.
    let rounded = round_down_mult(max_ctx_from_budget, 1024);

    rounded.min(native).min(ceiling).max(MIN_USABLE_CTX)
}

/// Round `n` down to the nearest multiple of `m`. `round_down_mult(0, _)`
/// is 0; `round_down_mult(n, 0)` passes `n` through (div-by-zero guard);
/// otherwise `(n / m) * m`.
///
/// Replaces the prior `round_down_pow2`. llama.cpp's KV allocator
/// accepts any positive integer — the pow2 rule was folklore from
/// mmap-alignment days and silently threw away up to 49 % of the
/// `num_ctx` budget on the unlucky side of each power-of-two boundary
/// (e.g. a 47 000-token feasible budget collapsed to 32 768). Multiples
/// of 1 024 match llama.cpp's internal batch granularity without the
/// pow2 waste. See BUG-5 in `docs/wiki/subsystems/ollama_balancer.md`.
fn round_down_mult(n: u32, m: u32) -> u32 {
    if m == 0 {
        return n;
    }
    (n / m) * m
}

/// Compute optimal batch size based on tier + core count.
///
/// `num_batch` is the prompt-processing chunk size — how many
/// tokens llama.cpp decodes in parallel during the initial prefill
/// pass. Larger batch → faster prefill on capable hardware, at the
/// cost of a brief memory spike. Doesn't affect streaming tok/s
/// during generation.
///
/// Bumped across the board vs the original 2023-era values:
/// modern models (Qwen3.5, Llama3.1, DeepSeek-v3) have huge system
/// prompts once you add a persona + preamble (4K-6K tokens easily),
/// so prefill latency is visible to the user on every turn. Wider
/// batch halves that wait on hardware that can absorb it.
pub fn optimal_num_batch(tier: HardwareTier, cores: u32) -> u32 {
    let base: u32 = match tier {
        HardwareTier::Potato => 256,
        HardwareTier::Laptop => 512,
        HardwareTier::Desktop => 1024,
        HardwareTier::Workstation => 2048,
        HardwareTier::Server => 4096,
    };
    // Cap to 64*cores so CPU-bound machines don't thrash L3 cache.
    // Bumped from 32*cores because modern CPUs have much bigger L3
    // (32-64 MB common) than the 2019-era parts the original was
    // tuned for — we can push harder before cache pressure dominates.
    base.min(cores.max(1) * 64)
}

/// GPU-aware num_batch sizing.
///
/// The legacy `optimal_num_batch(tier, cores)` caps at `cores * 64` to
/// keep CPU-only systems from thrashing L3. That cap was wrongly
/// applied on GPU-capable machines where prefill happens on the GPU,
/// silently dropping a 6-core + RTX 4070 desktop's batch from 2 048 to
/// 384 — a 30-50 % prefill-throughput loss. This variant inspects the
/// `VramSource` and drops the L3 cap when the box has a real discrete
/// or unified GPU. See BUG-11 in
/// `docs/wiki/subsystems/ollama_balancer.md`.
///
/// Policy:
///   - Potato tier: capped at 256 regardless (weak HW, weak GPU).
///   - GPU-capable `VramSource` (NVIDIA / AMD / Apple / Vulkan) with
///     `total_vram > 1 GB`: larger base, and the L3 cap is dropped.
///   - Everything else: identical to `optimal_num_batch`.
pub fn optimal_num_batch_with_specs(tier: HardwareTier, specs: &HardwareSpecs) -> u32 {
    let gpu_capable = matches!(
        specs.vram_source,
        VramSource::NvidiaSmi
            | VramSource::WmiDiscrete
            | VramSource::RocmSmi
            | VramSource::AppleUnified
            | VramSource::Vulkan
    ) && specs.total_vram > GB;
    let base: u32 = match tier {
        HardwareTier::Potato => 256,
        HardwareTier::Laptop => {
            if gpu_capable {
                1024
            } else {
                512
            }
        }
        HardwareTier::Desktop => {
            if gpu_capable {
                2048
            } else {
                1024
            }
        }
        HardwareTier::Workstation => 2048,
        HardwareTier::Server => 4096,
    };
    if gpu_capable {
        base
    } else {
        base.min(specs.physical_cores.max(1) * 64)
    }
}

/// Structured form of the POLICY_MATRIX recommendation. Downstream
/// consumers (model-store resolver, GUI "switch model" prompt)
/// parse the three fields independently rather than regex-parsing
/// the `Display` string.
///
/// Example:
/// ```
/// # use local_llm_runtime::llm::balancer::ModelRecommendation;
/// let r = ModelRecommendation {
///     family: "Qwen3.5".into(),
///     size:   "14B".into(),
///     quant:  "Q4_K_M".into(),
/// };
/// assert_eq!(r.to_string(), "Qwen3.5-14B Q4_K_M");
/// ```
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelRecommendation {
    /// Model family name, e.g. `"Qwen3.5"`. Should match the
    /// conventional HuggingFace / Ollama family prefix so the
    /// installed-model resolver can match it against
    /// `InstalledModel.display_name` substrings.
    pub family: String,
    /// Parameter size label, e.g. `"7B"`, `"14B"`, `"72B"`. Matched
    /// against `InstalledModel.parameter_size` (which comes from
    /// GGUF `general.size_label`).
    pub size: String,
    /// Quantization label, e.g. `"Q4_K_M"`, `"Q5_K_M"`, `"IQ4_XS"`.
    /// Matched against `InstalledModel.quantization` (GGUF
    /// `general.quantization`).
    pub quant: String,
}

impl std::fmt::Display for ModelRecommendation {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}-{} {}", self.family, self.size, self.quant)
    }
}

/// Recommend a model + quantization for the detected hardware.
/// Derived from `agent_critique_runs/ollama_balancer_audit/POLICY_MATRIX.md`
/// — each arm corresponds to one or more rows of that table.
/// Assumes the runtime's Qwen3.5 target family (the operator's
/// documented primary target); callers doing generic inference
/// can ignore the recommendation.
///
/// Decision rules (in order of specificity):
///   1. Apple unified memory — pick by total RAM (75 % usable rule
///      baked in by the matrix).
///   2. Discrete GPU — pick by VRAM bytes, downgrade quantization
///      tier when flash-attn is disabled (Pascal / RDNA1), shrink
///      one model size on battery to conserve wattage.
///   3. Intel iGPU / generic Vulkan — assume low throughput, pick
///      by RAM.
///   4. CPU-only — pick by RAM.
///
/// Returns `None` only when the hardware falls outside every tier
/// (essentially zero VRAM + zero RAM — ill-formed input).
pub fn recommend_model_for_specs(specs: &HardwareSpecs) -> Option<ModelRecommendation> {
    let vram_gb = specs.total_vram / GB;
    let ram_gb = specs.total_system_ram / GB;
    // Flash-attn availability steers the quant choice: FA-off hosts
    // (Pascal, RDNA1) benefit from IQ4_XS (smaller) over Q4_K_M
    // (higher quality but memory-heavier).
    let no_flash_attn = specs.compute_cap.map_or(false, |(major, _)| major < 7)
        || matches!(specs.amd_gfx, Some(g) if (1010..=1012).contains(&g));
    let base_quant = if no_flash_attn { "IQ4_XS" } else { "Q4_K_M" };
    // Battery mode: shave one tier off the pick to save wattage.
    let size_shift: i32 = if specs.on_battery { -1 } else { 0 };

    // Integer "size ticket": 0 = 2B, 1 = 4B, 2 = 7B, 3 = 14B,
    // 4 = 32B, 5 = 72B. Pick from VRAM / RAM, then clamp after shift.
    let raw_ticket: i32 = match specs.vram_source {
        VramSource::AppleUnified => {
            // Unified memory — 75 % of RAM is the usable KV+weights budget.
            match ram_gb {
                0..=7 => 0,
                8..=15 => 2,  // M1 Pro 16G → 7B
                16..=31 => 3, // M1/M2 Max 32G → 14B
                32..=47 => 3,
                48..=63 => 4, // M3/M4 48G → 32B
                64..=95 => 4,
                96..=127 => 5, // M4 Max / Ultra → 72B
                _ => 5,
            }
        }
        VramSource::NvidiaSmi | VramSource::WmiDiscrete | VramSource::RocmSmi => {
            match vram_gb {
                0..=5 => 0,   // GTX 1060 6GB / RTX 2060 6GB → 4B (ticket 1 via upgrade) — start low
                6..=7 => 1,   // 8GB class → 4B-7B
                8..=11 => 2,  // RTX 3070 / 4060 / RX 7600 → 7B
                12..=15 => 3, // RTX 3060 12GB / 4070 → 14B
                16..=22 => 3, // RTX 4080 → 14B
                23..=35 => 4, // RTX 3090/4090, RX 7900 XTX → 32B
                36..=79 => 5, // A100/40-80 → 72B
                _ => 5,
            }
        }
        VramSource::Vulkan => {
            // Intel Arc / APU / other Vulkan — treat as mid-tier GPU.
            match vram_gb {
                0..=5 => 0,
                6..=7 => 1,
                8..=11 => 2,
                12..=15 => 3,
                _ => 3,
            }
        }
        VramSource::IntelShared => {
            // Shared-memory iGPU — pick by RAM, one tier below CPU-only.
            match ram_gb {
                0..=7 => 0,
                8..=15 => 1,
                _ => 2,
            }
        }
        VramSource::None => {
            // Pure-CPU.
            match ram_gb {
                0..=7 => 0,
                8..=15 => 1,
                16..=31 => 2,
                32..=63 => 3,
                _ => 3,
            }
        }
    };
    let ticket = (raw_ticket + size_shift).clamp(0, 5);
    let size_label = match ticket {
        0 => "2B",
        1 => "4B",
        2 => "7B",
        3 => "14B",
        4 => "32B",
        5 => "72B",
        _ => unreachable!(),
    };
    // Quantization polish: bigger cards (24 GB / 48 GB+) can afford
    // Q5_K_M without sacrificing speed. H100 80 GB can run Q8_0 on
    // the 72B class.
    let quant = if vram_gb >= 70 && ticket == 5 {
        "Q5_K_M"
    } else if vram_gb >= 22 && ticket >= 3 {
        "Q5_K_M"
    } else {
        base_quant
    };
    Some(ModelRecommendation {
        family: "Qwen3.5".to_string(),
        size: size_label.to_string(),
        quant: quant.to_string(),
    })
}

/// Locally-installed match for a `ModelRecommendation`. Scans the
/// model store for an installed model whose family + parameter size
/// match the recommendation; prefers an exact quantization match,
/// otherwise returns the closest family+size match with a
/// non-exact-quant flag so the caller can log the discrepancy.
///
/// Returns `None` when nothing matching the family+size is
/// installed — that's the signal to suggest `ollama pull` to the
/// user rather than silently auto-switching.
///
/// Matching rules:
///   - `InstalledModel.architecture` equal-ci-comparison against a
///     lower-cased family prefix (`qwen3`, `qwen3.5`, etc.).
///   - `InstalledModel.parameter_size` equal-ci to `rec.size`.
///   - Prefer exact `quantization == rec.quant`; fall back to any
///     match if no exact quant is installed.
pub fn resolve_recommendation_locally(
    installed: &[super::list::InstalledModel],
    rec: &ModelRecommendation,
) -> Option<ResolvedRecommendation> {
    let fam_lower = rec.family.to_lowercase();
    // Qwen3.5 arch strings: `qwen3`, `qwen35`, `qwen3.5`, etc. —
    // accept any arch that starts with the family's normalised
    // lowercase prefix.  This is a shallow family match, not a
    // tokenizer-compat check (that's `arch_family_matches` for the
    // speculative-decoding path).
    let fam_norm = fam_lower.replace('.', "");
    let size_lower = rec.size.to_lowercase();
    let quant_lower = rec.quant.to_lowercase();

    // First pass: exact family+size+quant.
    for m in installed {
        if model_family_matches(m, &fam_norm)
            && param_size_matches(m, &size_lower)
            && quant_matches(m, &quant_lower)
        {
            return Some(ResolvedRecommendation {
                model: m.clone(),
                exact_quant: true,
            });
        }
    }
    // Second pass: family+size, any quant.
    for m in installed {
        if model_family_matches(m, &fam_norm) && param_size_matches(m, &size_lower) {
            return Some(ResolvedRecommendation {
                model: m.clone(),
                exact_quant: false,
            });
        }
    }
    None
}

/// A locally-installed model that matches a `ModelRecommendation`.
/// `exact_quant` is `false` when only the family+size matched but
/// the quantization differs — callers surface that as a soft
/// warning so the user knows there's a better quant available
/// (they'd `ollama pull` it).
#[derive(Debug, Clone)]
pub struct ResolvedRecommendation {
    pub model: super::list::InstalledModel,
    pub exact_quant: bool,
}

fn model_family_matches(m: &super::list::InstalledModel, fam_norm: &str) -> bool {
    let arch = m
        .architecture
        .as_deref()
        .map(|s| s.to_lowercase().replace('.', ""))
        .unwrap_or_default();
    if arch.is_empty() {
        // Architecture unknown — fall back to display_name prefix
        // match. This handles manifests with a broken / stripped
        // GGUF header but a real tag.
        return m
            .display_name
            .to_lowercase()
            .replace('.', "")
            .contains(fam_norm);
    }
    // `qwen3` should match `qwen3`, `qwen3moe`, `qwen35`, etc.
    arch.starts_with(fam_norm)
}

fn param_size_matches(m: &super::list::InstalledModel, size_lower: &str) -> bool {
    match m.parameter_size.as_deref() {
        Some(ps) => ps.to_lowercase() == size_lower,
        None => false,
    }
}

fn quant_matches(m: &super::list::InstalledModel, quant_lower: &str) -> bool {
    match m.quantization.as_deref() {
        Some(q) => q.to_lowercase() == quant_lower,
        None => false,
    }
}

/// Suggest a model switch to match the balancer's recommendation.
/// Calls `list::list_models` + `resolve_recommendation_locally`
/// and returns `Some(ResolvedRecommendation)` when an installed
/// model matches the recommendation AND its `display_name` differs
/// from `current_model` (the chat request's target).
///
/// When `KIT_AUTO_MODEL=1` is set, callers treat `Some(...)` as a
/// hard switch; without the env var it's logged but not applied.
///
/// Returns `None` when either the balancer had no recommendation,
/// there's no local store, or the recommendation already matches
/// `current_model`.
pub fn suggest_model_switch(
    current_model: &str,
    rec: &ModelRecommendation,
) -> Option<ResolvedRecommendation> {
    let store = super::model_store::ModelStore::default_from_env()?;
    let installed = super::list::list_models(&store).ok()?;
    let resolved = resolve_recommendation_locally(&installed, rec)?;
    // Don't suggest switching to the model you're already running.
    // Compare against both `name` (fully qualified) and
    // `display_name` (user-facing) so short or FQDN forms both
    // short-circuit. The match is case-insensitive on the
    // display_name — Ollama tags are canonically lower-case but
    // users occasionally type mixed-case.
    let cur_lower = current_model.to_lowercase();
    if resolved.model.name == current_model
        || resolved.model.display_name.to_lowercase() == cur_lower
    {
        return None;
    }
    Some(resolved)
}

/// `true` when the operator opted into automatic model switching
/// via `KIT_AUTO_MODEL=1`. Default: off — auto-switching loads
/// a different GGUF blob than the user asked for, which is a
/// surprise by default. The opt-in is reserved for power users /
/// GUIs that want to A/B balancer picks without clicking through.
pub fn auto_model_enabled() -> bool {
    env_truthy("KIT_AUTO_MODEL")
}

/// Compute optimal thread count based on tier + core count.
pub fn optimal_num_thread(tier: HardwareTier, cores: u32) -> u32 {
    let c = cores.max(1);
    match tier {
        HardwareTier::Potato | HardwareTier::Laptop => c.saturating_sub(1).max(1),
        _ => c,
    }
}

/// Hybrid-CPU-aware num_thread. On Intel 12+/Apple Silicon hosts
/// with a P/E split (`specs.perf_cores > 0 && specs.eff_cores > 0`),
/// pools on P-cores only — E-cores hurt matmul throughput because
/// they share DRAM bandwidth with the P-cores but run at a lower
/// clock, so adding them spreads the same compute across more
/// threads without more throughput. On non-hybrid CPUs behaves
/// identically to `optimal_num_thread`. HardwareProbe extension in
/// `docs/wiki/subsystems/ollama_balancer.md`.
pub fn optimal_num_thread_with_specs(tier: HardwareTier, specs: &HardwareSpecs) -> u32 {
    let cores = if specs.perf_cores > 0 && specs.eff_cores > 0 {
        // Hybrid CPU — pool on P-cores only.
        specs.perf_cores
    } else {
        specs.physical_cores
    };
    optimal_num_thread(tier, cores)
}

/// Compute whether mmap should be enabled (good for cold start on
/// machines with limited RAM, bad for inference on machines with
/// plenty of RAM where we want weights pinned in memory).
///
/// Env override: `KIT_USE_MMAP=1` forces on, `KIT_USE_MMAP=0`
/// forces off. Anything else (unset, garbage) falls back to the
/// tier-based heuristic. Matches the shape of the other
/// `KIT_NUM_*` / `KIT_VRAM_*` escape hatches the balancer
/// already exposes.
pub fn should_use_mmap(tier: HardwareTier) -> bool {
    if let Ok(raw) = std::env::var("KIT_USE_MMAP") {
        let trimmed = raw.trim();
        // Fold to lowercase so `TRUE`, `True`, `ON`, `OFF` etc.
        // all route into the expected arms — identical to the
        // normalisation `env_truthy()` does elsewhere. Pre-fix a
        // `KIT_USE_MMAP=TRUE` (caps) export fell into the
        // `INVALID:TRUE` arm and then defaulted to the tier
        // heuristic, silently ignoring the operator's intent.
        let lower = trimmed.to_ascii_lowercase();
        match lower.as_str() {
            "1" | "true" | "yes" | "on" => {
                announce_env_override_once("KIT_USE_MMAP", "ON");
                return true;
            }
            "0" | "false" | "no" | "off" => {
                announce_env_override_once("KIT_USE_MMAP", "OFF");
                return false;
            }
            _ => {
                // Invalid value — reuse the same dedup helper with
                // the raw string so an operator who mis-typed
                // `KIT_USE_MMAP=maybe` gets the WARN once per
                // session, not once per chat turn.
                announce_env_override_once("KIT_USE_MMAP", &format!("INVALID:{trimmed}"));
            }
        }
    }
    matches!(tier, HardwareTier::Potato | HardwareTier::Laptop)
}

/// KV cache bytes **per token** (the part that scales linearly
/// with num_ctx).
///
/// For classical transformer models (Llama, Mistral, Qwen2, etc.)
/// every layer is an attention layer and the formula is the
/// familiar `2 * n_layer * n_kv_heads * head_dim * bytes_per_elem`.
///
/// For **hybrid** architectures that mix attention and state-space
/// layers (Qwen3.5, Jamba, Zamba, Mamba-2), only the attention
/// layers pay a per-token cost — SSM layers hold a **fixed-size**
/// recurrent state regardless of context length, which this
/// function does NOT include (see `kv_fixed_state_bytes` for that
/// component).
///
/// Detection: when `attention.head_count_kv` is published as an
/// ARRAY (Qwen3.5's GGUF does exactly this), each element is that
/// layer's KV head count. Per upstream llama.cpp convention, a
/// layer with `n_head_kv == 0` is an SSM layer and contributes no
/// per-token KV. We count and sum the attention-layer heads and
/// use that instead of the bare `n_layer * n_kv_heads` product.
///
/// Impact on Qwen3.5: ~1/3 of layers are attention, so long-context
/// budgets get ~3× more KV room than the flat formula would give.
/// On the user's 33 GB machine with a Qwen3.5 model, that's
/// potentially gigabytes freed up for conversation context.
pub fn kv_bytes_per_token(metadata: &GgufMetadata) -> u64 {
    let block_count = metadata.block_count().unwrap_or(0);
    let embedding = metadata.embedding_length().unwrap_or(0);
    let n_heads = metadata.attention_head_count().unwrap_or(0);
    if block_count == 0 || embedding == 0 || n_heads == 0 {
        return 0;
    }
    let head_dim = embedding / n_heads;
    if head_dim == 0 {
        return 0;
    }

    // Hybrid-aware layer count: if the model publishes the per-layer
    // n_head_kv array, sum only the attention layers (n_head_kv > 0).
    // Otherwise fall back to the uniform scalar path.
    let attention_kv_heads_sum: u64 = match metadata.attention_head_count_kv_arr() {
        Some(arr) => arr.iter().filter(|&&kv| kv > 0).sum(),
        None => {
            let n_kv_heads = metadata.attention_head_count_kv().unwrap_or(n_heads);
            block_count.saturating_mul(n_kv_heads)
        }
    };

    // Per-token KV: 2 (K+V) * Σ kv_heads_across_attn_layers * head_dim * bytes
    2u64.saturating_mul(attention_kv_heads_sum)
        .saturating_mul(head_dim)
        .saturating_mul(kv_bytes_per_elem())
}

/// Fixed-size KV contribution from SSM layers — does NOT scale
/// with num_ctx. Returns 0 for non-hybrid models.
///
/// Each SSM layer holds two state tensors per sequence:
///   * Recurrent state:  d_state × d_inner × bytes_per_elem
///   * Conv buffer:      conv_kernel × d_inner × bytes_per_elem
///
/// The count of SSM layers is the number of entries in the
/// per-layer `n_head_kv` array that are zero. Qwen3.5's GGUF
/// publishes all three SSM hyperparameters and the per-layer
/// array, so this resolves cleanly.
///
/// The balancer adds this constant to the per-token × num_ctx
/// product when computing total KV footprint — it's only a few
/// MB per layer but on a 48-layer hybrid model it adds up to
/// hundreds of MB of real memory demand that the old formula
/// silently ignored.
pub fn kv_fixed_state_bytes(metadata: &GgufMetadata) -> u64 {
    let d_state = metadata.ssm_state_size().unwrap_or(0);
    let d_inner = metadata.ssm_inner_size().unwrap_or(0);
    let conv_k = metadata.ssm_conv_kernel().unwrap_or(0);
    if d_state == 0 || d_inner == 0 {
        return 0;
    }
    // Number of SSM layers — entries where n_head_kv == 0.
    let ssm_layer_count: u64 = match metadata.attention_head_count_kv_arr() {
        Some(arr) => arr.iter().filter(|&&kv| kv == 0).count() as u64,
        None => 0, // scalar n_head_kv means uniform (all attention)
    };
    if ssm_layer_count == 0 {
        return 0;
    }
    // Per SSM layer: (d_state * d_inner + conv_k * d_inner) * bytes_per_elem
    let per_layer = d_state
        .saturating_add(conv_k)
        .saturating_mul(d_inner)
        .saturating_mul(kv_bytes_per_elem());
    ssm_layer_count.saturating_mul(per_layer)
}

/// Caller-supplied hints the balancer should respect when sizing the
/// profile. Defaults to a no-op (`persona_active = false`, `min_ctx = 0`)
/// so existing callers keep the same behaviour.
///
/// The main driver today is `persona_active`: a persona's Stanislavski
/// 3-block prompt is ~3 000+ tokens, so a raw `num_ctx = 2 048` starves
/// the user message + generation budget. Prior to BUG-12 the fix was
/// `chat.rs` flooring at 4 096 — which bypassed the balancer's budget
/// calculation and OOM'd at load time when the hardware couldn't hold
/// the larger KV cache. The hints path lets the balancer be honest:
/// if `min_ctx > auto_ctx`, it keeps `auto_ctx` and emits a warning
/// (logged + added to `HardwareProfile.notes`) so the caller knows the
/// persona may not fully fit. See BUG-12 in
/// `docs/wiki/subsystems/ollama_balancer.md`.
#[derive(Debug, Clone, Copy, Default)]
pub struct BalancerHints {
    /// `true` when the caller has an active persona with a character
    /// sheet loaded. Not (yet) used as a signal to reserve extra KV
    /// headroom — currently only shapes the warning message.
    pub persona_active: bool,
    /// Minimum `num_ctx` the caller would like. Clamped to the
    /// balancer's computed value if the hardware budget falls short.
    pub min_ctx: u32,
}

/// Compute a full hardware-adaptive profile with caller hints.
/// Callers without special requirements keep using
/// [`compute_hardware_profile`]. See [`BalancerHints`] for the
/// current hint surface.
pub fn compute_hardware_profile_with_hints(
    metadata: &GgufMetadata,
    model_size_bytes: u64,
    hints: BalancerHints,
) -> HardwareProfile {
    let specs = discover_hardware();
    let mut profile = compute_hardware_profile_with_specs(&specs, metadata, model_size_bytes);
    if hints.min_ctx > profile.num_ctx {
        let note = format!(
            "min_ctx hint {} exceeds balancer budget {} (persona_active={}); keeping balancer value — persona may not fully fit",
            hints.min_ctx, profile.num_ctx, hints.persona_active
        );
        log::warn!(target: "kit::ollama::balancer", "{note}");
        profile.notes.push(note);
    }
    profile
}

/// Compute a full hardware-adaptive profile for a given model.
/// This is the primary entry point for Phase 2 balancer.
pub fn compute_hardware_profile(metadata: &GgufMetadata, model_size_bytes: u64) -> HardwareProfile {
    let specs = discover_hardware();
    compute_hardware_profile_with_specs(&specs, metadata, model_size_bytes)
}

/// Pure-math core — testable with synthetic specs.
pub fn compute_hardware_profile_with_specs(
    specs: &HardwareSpecs,
    metadata: &GgufMetadata,
    model_size_bytes: u64,
) -> HardwareProfile {
    let tier = classify_tier(specs);
    let kv_per_tok = kv_bytes_per_token(metadata);
    let ssm_fixed = kv_fixed_state_bytes(metadata);
    let model_ctx = metadata.context_length();

    // Fold the fixed SSM state (zero for non-hybrid models) into
    // the non-scaling footprint passed to optimal_num_ctx. From the
    // budget-planning perspective it behaves like extra model
    // weight: resident for the entire session, doesn't change with
    // num_ctx. For a typical 48-layer Qwen3.5 hybrid with
    // d_state=64, d_inner=2048, conv_kernel=4 and 32 SSM layers,
    // this is ~8 MB — small but correct. The real win from the
    // hybrid-aware path is in `kv_bytes_per_token` dropping the
    // SSM layers from the per-token product.
    let effective_footprint = model_size_bytes.saturating_add(ssm_fixed);

    // Env overrides — power-user escape hatches. Each override
    // bypasses the auto-math entirely for that one parameter and
    // emits a WARN so the effect is visible in logs. The rest of
    // the profile still auto-computes normally.
    //
    // Used for:
    //   * experimentation on unusual hardware (VRAM-less servers,
    //     multi-GPU with tensor_split already wired)
    //   * debugging balancer mis-classification without rebuild
    //   * temporarily forcing a value while the balancer is in
    //     active development (this very moment — user wants
    //     16K ctx while we rewrite the classifier)
    // `.filter(|&n| n > 0)` on the two knobs where zero is a
    // load-time failure (num_ctx, num_batch). `env_override_u32`
    // itself still accepts zero because `KIT_NUM_THREADS=0` is a
    // legitimate "let runtime decide" signal per the params
    // defaults — so the filter has to live at the specific call
    // sites where zero is semantically invalid.
    //
    // Pre-fix `KIT_NUM_CTX=0` (typo / broken arithmetic /
    // empty-variable-expansion in a launcher) used to pass
    // through as `Some(0)`, bypass the optimal_num_ctx fallback,
    // and hand llama.cpp a num_ctx=0 that it rejects with an
    // obscure "invalid context size" error on load. Same for
    // `KIT_NUM_BATCH=0` — a zero batch makes prefill decode no
    // progress at all.
    let num_ctx = env_override_u32("KIT_NUM_CTX")
        .filter(|&n| n > 0)
        .unwrap_or_else(|| {
            optimal_num_ctx(tier, specs, effective_footprint, kv_per_tok, model_ctx)
        });

    let sycl_intel_shared =
        gpu_backend_compiled() == "sycl" && matches!(specs.vram_source, VramSource::IntelShared);
    let num_gpu = env_override_i32("KIT_NUM_GPU_LAYERS").unwrap_or_else(|| {
        if sycl_intel_shared {
            // Intel integrated GPUs share memory bandwidth with the CPU.
            // Full GPU offloading (-1) or heavy offloading degrades performance to ~5.7 t/s
            // due to memory bandwidth constraints and package power limits.
            // Offloading 1 layer (NGL=1) keeps the computation hybrid: CPU streams weights
            // while GPU handles computation spikes, yielding optimal ~11.0-12.0 t/s.
            1
        } else {
            calculate_optimal_layer_count_with_specs(specs, metadata, model_size_bytes, num_ctx)
                .unwrap_or(0)
        }
    });

    let num_batch = env_override_u32("KIT_NUM_BATCH")
        .filter(|&n| n > 0)
        .unwrap_or_else(|| optimal_num_batch_with_specs(tier, &specs));

    let num_thread = env_override_u32("KIT_NUM_THREADS").unwrap_or_else(|| {
        if sycl_intel_shared {
            specs
                .physical_cores
                .max(1)
                .min((specs.perf_cores.max(1) * 4).max(4))
        } else {
            optimal_num_thread_with_specs(tier, specs)
        }
    });

    let use_mmap = should_use_mmap(tier);

    // Draft model for speculative decoding — only beneficial
    // when there's a real bandwidth / compute gap between the
    // draft and primary model. On pure-CPU runs the two models
    // share L3 cache and memory bandwidth, so the draft's
    // forward pass competes with the primary instead of
    // amortising it.
    //
    // Bench evidence (Qwen3.5 4B q4_k_m, 6-core laptop,
    // 2 GB Intel iGPU + 33 GB RAM, model too big for VRAM
    // so num_gpu=0 CPU-only):
    //   * with speculation:   6.31 tok/s  (commit f89727d)
    //   * without speculation: 7.45 tok/s (+18 %)
    //
    // The earlier comment on this block claimed speculation
    // "amortises the primary model's expensive per-token
    // decode on CPU-bound tiers", but that's only true when
    // the primary's per-token decode is compute-bound — on
    // memory-bandwidth-bound hardware (any modern CPU running
    // a 4B+ model) the draft's weights compete for the same
    // DRAM bandwidth as the primary's and the two halves
    // serialise. Gate on `num_gpu != 0` so speculation
    // stays on only when at least one primary layer is
    // offloaded to GPU — that's what opens the bandwidth
    // gap speculation needs to be net-positive.
    let draft_model_path = if should_try_speculation(tier, num_gpu) {
        let primary_arch = metadata.architecture().unwrap_or_default();
        find_draft_model(primary_arch, model_size_bytes)
    } else {
        None
    };

    let mut notes = Vec::new();
    notes.push(format!(
        "tier={tier} (vram={:.1}GB ram={:.1}GB cores={})",
        specs.total_vram as f64 / 1e9,
        specs.total_system_ram as f64 / 1e9,
        specs.physical_cores,
    ));
    notes.push(format!(
        "gpu={num_gpu} ctx={num_ctx} batch={num_batch} threads={num_thread} mmap={use_mmap}"
    ));
    if kv_per_tok > 0 {
        notes.push(format!(
            "kv_per_token={} bytes, model_native_ctx={:?}",
            kv_per_tok, model_ctx
        ));
    }
    if let Some(ref dp) = draft_model_path {
        notes.push(format!("draft_model={}", dp.display()));
    }

    // One-line structured summary — this is the log entry operators
    // grep for when debugging "why did my 32 GB RAM box get 2K ctx?".
    // Deliberately info-level (not debug) because auto-balancer
    // decisions materially affect generation quality and it must be
    // visible in the default log view, not behind a debug flag.
    //
    // Dedup by (arch + model_size + key knobs) — the decision is
    // deterministic for a given (model, hardware) combo, so
    // logging it N times across a 50-turn session just bloats
    // kit.jsonl. Same once-per-configuration pattern as the
    // env-override dedup sweeps from commits
    // `9b54bca`/`dd24bdb`/`98aece2`/`1abd11f`. Switching models
    // mid-session produces a fresh token → logs again.
    let profile_signature = format!(
        "{arch}|{model_mb}|{chosen}|{gpu}|{batch}|{threads}|{mmap}|{draft}",
        arch = metadata.architecture().unwrap_or("?"),
        model_mb = model_size_bytes / (1024 * 1024),
        chosen = num_ctx,
        gpu = num_gpu,
        batch = num_batch,
        threads = num_thread,
        mmap = use_mmap,
        draft = draft_model_path
            .as_ref()
            .map(|p| p.display().to_string())
            .unwrap_or_default(),
    );
    {
        use std::collections::HashSet;
        use std::sync::{Mutex, OnceLock};
        static ANNOUNCED: OnceLock<Mutex<HashSet<String>>> = OnceLock::new();
        let set = ANNOUNCED.get_or_init(|| Mutex::new(HashSet::new()));
        let mut guard = set.lock().unwrap_or_else(|e| e.into_inner());
        if guard.insert(profile_signature.clone()) {
            tracing::info!(
                target: "kit::ollama::balancer",
                tier = %tier,
                arch = metadata.architecture().unwrap_or("?"),
                model_mb = model_size_bytes / (1024 * 1024),
                native_ctx = model_ctx.unwrap_or(0),
                kv_per_token = kv_per_tok,
                chosen_ctx = num_ctx,
                gpu_layers = num_gpu,
                batch = num_batch,
                threads = num_thread,
                mmap = use_mmap,
                vram_mb = specs.total_vram / (1024 * 1024),
                ram_mb = specs.total_system_ram / (1024 * 1024),
                free_ram_mb = specs.free_system_ram / (1024 * 1024),
                cores = specs.physical_cores,
                vram_source = %specs.vram_source,
                gpu_backend = gpu_backend_compiled(),
                draft = draft_model_path.as_ref().map(|p| p.display().to_string()).unwrap_or_default(),
                "balancer: hardware profile computed"
            );

            // Operator-visible warning: if a discrete GPU is
            // detected but no GPU backend is compiled into the
            // binary, num_gpu will silently degrade to 0 at
            // llama.cpp runtime and the user wonders why
            // generation is CPU-speed despite their card sitting
            // at 0% usage. Diagnose once per session (the same
            // dedup guard this branch is inside gates it).
            let has_gpu_worth_using = !matches!(specs.vram_source, VramSource::None);
            if has_gpu_worth_using && gpu_backend_compiled() == "cpu" {
                // Tailor the "how to unlock" hint to the actual
                // hardware we detected. A Mac user being told to
                // install CUDA is worse than silent — it derails
                // them into a dead end.
                let recommendation = match specs.vram_source {
                    VramSource::AppleUnified => "`--features gpu-metal` (Apple Silicon)",
                    VramSource::NvidiaSmi | VramSource::WmiDiscrete => {
                        "`--features gpu-cuda` (NVIDIA / fastest) \
                         or `--features gpu-vulkan` (universal)"
                    }
                    VramSource::RocmSmi => "`--features gpu-vulkan` (AMD / universal)",
                    VramSource::IntelShared => {
                        "`--features gpu-sycl` / `build-sdk.cmd sycl` \
                         (Intel native oneAPI/SYCL) or `--features gpu-vulkan` \
                         (fallback)"
                    }
                    VramSource::Vulkan => {
                        "`--features gpu-vulkan` (universal), or `--features gpu-sycl` \
                         on Intel GPUs when oneAPI is available"
                    }
                    _ => {
                        "`--features gpu-cuda` (NVIDIA), `--features gpu-sycl` \
                         (Intel) or `--features gpu-vulkan` (universal)"
                    }
                };
                tracing::warn!(
                    target: "kit::ollama::balancer",
                    vram_source = %specs.vram_source,
                    "GPU detected (vram_source={}) but this local-llm-runtime build was compiled \
                     WITHOUT a GPU backend — llama.cpp will fall back to CPU \
                     inference regardless of the balancer's num_gpu={} hint. \
                     Rebuild with {} to unlock offload.",
                    specs.vram_source,
                    num_gpu,
                    recommendation,
                );
            }
        }
    }

    // BUG-3: MoE-aware FFN offload. When balancer picked partial GPU
    // offload for an MoE model, push the large FFN expert tensors to
    // CPU via llama.cpp's `tensor_buft_override` mechanism. Keeps the
    // small shared attention on GPU where it actually benefits; this
    // is the "exps=CPU" policy upstream llama.cpp recommends for
    // partial-offload MoE. Does nothing on dense models (no tensors
    // match the "exps" regex). See
    // `docs/wiki/subsystems/ollama_balancer.md`.
    let tensor_override_ffn_cpu = metadata.is_moe()
        && num_gpu > 0
        && metadata
            .block_count()
            .map(|bc| (num_gpu as u64) < bc)
            .unwrap_or(false);
    if tensor_override_ffn_cpu {
        notes.push(format!(
            "MoE partial-offload detected ({} of {} layers on GPU) — enabling FFN→CPU tensor override",
            num_gpu,
            metadata.block_count().unwrap_or(0)
        ));
    }

    // POLICY_MATRIX recommendation — advisory model+quant hint
    // surfaced in `notes` and exposed via `HardwareProfile.recommended_model`
    // for UI display. Does NOT change the loaded model (that's the
    // "quantization as a variable" rework). BUG-polish.
    let recommended_model = recommend_model_for_specs(&specs);
    if let Some(ref rec) = recommended_model {
        let battery_tag = if specs.on_battery {
            " (on battery)"
        } else {
            ""
        };
        notes.push(format!(
            "recommended model for this hardware: {rec}{battery_tag}"
        ));
    }

    // BUG-9: on multi-GPU rigs, switch from the default Layer split
    // (put whole layers on one card each) to Row split (split matmul
    // output dim across cards). Row is faster for dense matmul and
    // the default for >= 2 GPUs in upstream llama-bench comparisons.
    // `split_mode` values match llama.cpp's `LLAMA_SPLIT_MODE_*`:
    //   0 → None (single GPU), 1 → Layer, 2 → Row.
    // `main_gpu = 0` is the usual default; we set it explicitly so
    // logs show the decision. See
    // `docs/wiki/subsystems/ollama_balancer.md`.
    // Intel SYCL is the exception: upstream documents Row as
    // unsupported, so SYCL defaults to None on one GPU and Layer on
    // multiple GPUs.
    let (split_mode, main_gpu) = if gpu_backend_compiled() == "sycl" && num_gpu != 0 {
        if specs.gpu_count >= 2 {
            notes.push(format!(
                "Intel SYCL multi-GPU detected ({} devices) - setting split_mode=Layer, main_gpu=0 because SYCL Row is unsupported",
                specs.gpu_count
            ));
            (Some(1i32), Some(0i32))
        } else if specs.gpu_count >= 1 {
            notes.push(
                "Intel SYCL GPU detected - setting split_mode=None, main_gpu=0 for single-device Level Zero path"
                    .to_string(),
            );
            (Some(0i32), Some(0i32))
        } else {
            (None, None)
        }
    } else if specs.gpu_count >= 2 && num_gpu != 0 {
        notes.push(format!(
            "multi-GPU detected ({} devices) — setting split_mode=Row, main_gpu=0",
            specs.gpu_count
        ));
        (Some(2i32), Some(0i32))
    } else {
        (None, None)
    };

    HardwareProfile {
        tier,
        num_gpu,
        num_ctx,
        num_batch,
        num_thread,
        use_mmap,
        flash_attn_policy: flash_attn_policy_for_specs(&specs),
        tensor_override_ffn_cpu,
        split_mode,
        main_gpu,
        recommended_model,
        draft_model_path,
        notes,
    }
}

/// Resolve the `flash_attention_policy` value passed to llama-cpp-2's
/// `LlamaContextParams::with_flash_attention_policy` based on detected
/// hardware. Returns 0 (off) on CPU-only / Intel-shared iGPU hosts
/// where the flash-attn kernel has nothing to accelerate, and 1 (on)
/// otherwise.
///
/// Escape hatch: `KIT_FLASH_ATTN=0` / `1` / `on` / `off` / `auto`
/// wins over the auto policy. Intended for Pascal (GTX 10xx) and
/// RDNA1 (RX 5700) owners until compute-cap / gfx-target detection
/// lands in `HardwareSpecs` — both hardware families lack the
/// tensor-core FA path and crash or run 30-50 % slower than FA-off
/// (llama.cpp Discussion #15650). See BUG-1 in
/// `docs/wiki/subsystems/ollama_balancer.md`.
pub fn flash_attn_policy_for_specs(specs: &HardwareSpecs) -> i32 {
    if let Ok(v) = std::env::var("KIT_FLASH_ATTN") {
        match v.trim().to_ascii_lowercase().as_str() {
            "0" | "off" | "false" | "no" => return 0,
            "1" | "on" | "true" | "yes" => return 1,
            "auto" | "" => {} // fall through to the auto policy below
            other => {
                log::warn!(
                    target: "kit::ollama::balancer",
                    "KIT_FLASH_ATTN={other:?} not recognised; falling back to auto policy"
                );
            }
        }
    }
    match specs.vram_source {
        // Pure-CPU and Intel shared-VRAM iGPU — nothing to accelerate.
        VramSource::None | VramSource::IntelShared => 0,
        // NVIDIA — gate by compute capability when known. Pascal
        // (sm 6.x) and earlier lack the tensor-core FA kernel; the
        // vector fallback either crashes on mismatched head_dim or
        // loses 30-50 % throughput vs FA-off (llama.cpp Discussion
        // #15650). When cap is `None` (feature off, timeout, stale
        // driver), assume modern silicon (Turing+, the overwhelming
        // majority of users) and keep FA on — Pascal owners set
        // `KIT_FLASH_ATTN=0` as the documented escape hatch.
        VramSource::NvidiaSmi | VramSource::WmiDiscrete => match specs.compute_cap {
            Some((major, _)) if major < 7 => 0,
            _ => 1,
        },
        // AMD via ROCm — gate on `gfx` target. RDNA1 (gfx1010..=1012)
        // lacks the tensor-core FA kernel in upstream ROCm and either
        // crashes at context-build time or falls back to the slow
        // vector path. Newer RDNA2+ / CDNA parts are safe. Unknown
        // gfx → permissive 1; RDNA1 owners can always set
        // `KIT_FLASH_ATTN=0` as a belt-and-suspenders fallback.
        // BUG-1.
        VramSource::RocmSmi => match specs.amd_gfx {
            Some(gfx) if (1010..=1012).contains(&gfx) => 0,
            _ => 1,
        },
        // Apple Metal + generic Vulkan — FA on (no known bad arch).
        VramSource::AppleUnified | VramSource::Vulkan => 1,
    }
}

/// Should the balancer look for a draft model? Speculation only
/// benefits scenarios with a real bandwidth / compute gap between
/// the draft and primary models.
///
/// The gate has two legs (tier exclusion removed — see BUG-6 in
/// `docs/wiki/subsystems/ollama_balancer.md`; the old exclusion
/// denied Workstation/Server tiers the 1.5-2.5× throughput win on
/// 70B primaries with properly-sized drafts, based on a measurement
/// taken on a 4B primary / 6-core laptop that did not generalise):
///   1. `KIT_NO_SPECULATIVE=1` — operator kill switch for debugging.
///   2. **`num_gpu != 0`** — at least one primary layer offloaded to
///      GPU. On pure-CPU runs (num_gpu == 0) the draft's forward
///      pass serialises with the primary's across shared DRAM
///      bandwidth, so instead of speeding the primary up it
///      doubles the memory pressure. Measured -18 % throughput on
///      Qwen3.5 4B q4_k_m / 6-core laptop / 2 GB iGPU (too small
///      for offload) — see commit message + perf-log/baseline.jsonl.
///
/// `num_gpu == -1` means "all layers on GPU" per llama.cpp
/// convention; that counts as offloaded.
///
/// Downstream gates still provide safety:
///   - `find_draft_model` rejects pairs that fail `arch_family_matches`
///     (prevents MoE/dense cross-pairing — BUG-7) or exceed the 2 GB
///     size cap.
///   - Runtime `SPEC_MIN_ACCEPTANCE` in `engine.rs` self-disables the
///     speculative path if the first ~20 tokens show < 30 % acceptance.
///
/// `_tier` is kept in the signature for log/debug use but no longer
/// participates in the decision.
fn should_try_speculation(_tier: HardwareTier, num_gpu: i32) -> bool {
    if env_truthy("KIT_NO_SPECULATIVE") {
        return false;
    }
    if num_gpu == 0 {
        return false;
    }
    true
}

/// Scan the local Ollama model store for a small model of the same
/// architecture family that can serve as a speculative draft.
///
/// Selection criteria:
/// - Same architecture (llama → llama, qwen2 → qwen2)
/// - File size <= 2 GB (small enough to co-reside in RAM)
/// - File size < primary model size (no point drafting with a
///   bigger model)
/// - Smallest candidate wins (cheapest forward pass)
///
/// Returns the GGUF blob file path of the best candidate, or None.
fn find_draft_model(primary_arch: &str, primary_size: u64) -> Option<std::path::PathBuf> {
    let store = super::model_store::ModelStore::default_from_env()?;
    let models = super::list::list_models(&store).ok()?;

    let max_draft_size: u64 = 2 * GB;

    // Filter to eligible candidates (cheap in-memory checks only)
    // then sort ascending by size. The blob `exists()` stat call
    // is the expensive step — doing it at the end means we only
    // pay it for the smallest matching candidate, not for every
    // same-family model in the store. With ~30 installed models
    // and cold disk cache that trims find_draft_model's p99 from
    // ~30 ms of `stat` syscalls to ~1 ms.
    let mut candidates: Vec<(u64, &str, &super::list::InstalledModel)> = models
        .iter()
        .filter_map(|m| {
            // Compare blob-only sizes so the match is apples-to-
            // apples with `primary_size` (which comes from the
            // primary GGUF file size, not its manifest-total).
            // Falling back to `total_size` when `model_size` is
            // absent covers older manifests that didn't publish
            // per-layer sizes — the extra bytes of template +
            // params + system layers are typically <100 KB, well
            // inside the 2 GB cap's noise margin.
            let size = m
                .model_size
                .filter(|s| *s > 0)
                .map(|s| s as u64)
                .unwrap_or(m.total_size as u64);
            if size >= primary_size || size > max_draft_size || size == 0 {
                return None;
            }
            let arch = m.architecture.as_deref().unwrap_or("");
            if !arch_family_matches(primary_arch, arch) {
                return None;
            }
            let digest = m.model_digest.as_deref().filter(|d| !d.is_empty())?;
            Some((size, digest, m))
        })
        .collect();
    candidates.sort_by_key(|(size, _, _)| *size);

    // Walk smallest-first and early-return on the first candidate
    // whose blob actually exists on disk. `list_models` only
    // guarantees the manifest is readable; the blob itself could
    // be missing (half-pulled, partially GC'd) so we still have to
    // verify before handing the path to the engine loader.
    for (size, digest, _m) in candidates {
        if let Some(blob_path) = store.blob_path(digest) {
            if blob_path.exists() {
                debug!(
                    target: "kit::ollama::balancer",
                    draft_model = %blob_path.display(),
                    draft_size_mb = size / (1024 * 1024),
                    "auto-detected draft model for speculative decoding"
                );
                return Some(blob_path);
            }
        }
    }
    None
}

/// Check if two architecture strings are in the same family for
/// draft-model compatibility. Speculative decoding requires the
/// same tokenizer, which is generally guaranteed within a family.
/// Explicit architecture family groups. Models within the same
/// group share a tokenizer and are safe to use as draft/primary
/// pairs for speculative decoding.
///
/// Each inner slice is one compatible family. The matching logic
/// normalises both strings and checks if they fall in the same
/// group. If neither is in any group, we fall back to a
/// conservative base-name comparison.
const ARCH_FAMILIES: &[&[&str]] = &[
    &["llama", "llama2", "llama3", "llama3.1", "llama3.2"],
    &["qwen2", "qwen2.5", "qwen2moe", "qwen2vl"],
    // Qwen3 family — split into FOUR groups. The monolithic list
    // widened under `ff1fb29` (so MoE / vision variants could *enter*
    // `find_draft_model` at all) opened the opposite bug: dense and
    // MoE variants share a tokenizer but *not* hidden-state geometry,
    // so pairing a dense Qwen3.5 as draft for a Qwen3.5-MoE primary
    // either crashes or produces 0 % accept rate (LM Studio bug #1597).
    // The narrow grouping below keeps draft/primary pairs inside the
    // same geometry bucket while still allowing all dense↔dense and
    // all MoE↔MoE pairings. BUG-7 /
    // `docs/wiki/subsystems/ollama_balancer.md`.
    //
    // Dense Qwen3 / Qwen3.5 — compatible with each other.
    &["qwen3", "qwen35", "qwen3.5"],
    // Qwen3 MoE variants — MoE↔MoE only.
    &["qwen3moe", "qwen35moe"],
    // Qwen3-Next — separate hidden-state geometry; no cross-pair.
    &["qwen3next"],
    // Qwen3-VL — vision variants, their own tokenizer + geometry.
    &["qwen3vl", "qwen3vlmoe"],
    &["phi", "phi3", "phi4"],
    &["gemma", "gemma2", "gemma3"],
    &["mistral", "mistral2"],
    &["deepseek", "deepseek2", "deepseek3"],
];

fn arch_family_matches(primary: &str, candidate: &str) -> bool {
    if primary.is_empty() || candidate.is_empty() {
        return false;
    }
    let p = primary.to_lowercase();
    let c = candidate.to_lowercase();
    if p == c {
        return true;
    }
    // Check explicit family groups first — these are curated and
    // safe. Prevents false matches like qwen2 ↔ qwen3.5 which
    // have incompatible tokenizers despite sharing the "qwen" stem.
    for group in ARCH_FAMILIES {
        let p_in = group.iter().any(|g| *g == p);
        let c_in = group.iter().any(|g| *g == c);
        if p_in && c_in {
            return true;
        }
        if p_in || c_in {
            // One is in a known group but the other isn't in the
            // SAME group — they're different families.
            return false;
        }
    }
    // Neither is in a known group — conservative base-name match.
    let p_base = p.trim_end_matches(|ch: char| ch.is_ascii_digit() || ch == '.');
    let c_base = c.trim_end_matches(|ch: char| ch.is_ascii_digit() || ch == '.');
    p_base == c_base && !p_base.is_empty()
}

/// Cached snapshot of STATIC hardware specs — total RAM, total VRAM,
/// CPU cores, VRAM source. These values don't change during a process
/// lifetime, so caching them avoids repeated subprocess spawns
/// (nvidia-smi / wmic / vulkaninfo) on every chat turn.
///
/// The `free_system_ram` field is NOT part of this cache — it's
/// queried live on every `discover_hardware()` call below. Memory
/// pressure fluctuates constantly (browser tabs open/close, other
/// ML jobs finish, the OS page cache grows/shrinks), and caching
/// free RAM at process startup would make the balancer compute KV
/// budgets based on a stale "plenty of free RAM" snapshot even when
/// the user later ran the app in a memory-pressured state.
///
/// Operator reported 2026-04-17: laptop with 16 GB total RAM hit
/// 98 % usage during generation; the cached free_system_ram from
/// process start showed ~10 GB free, so the balancer thought it
/// had room for a 32 K-token KV cache when actually it was paging
/// to disk. Querying live restores the correct budget.
#[derive(Debug, Clone, Copy)]
/// Static hardware fields cached for the process lifetime. Does NOT
/// include `total_vram` (the misleadingly-named "free VRAM at detect")
/// because that changes turn-to-turn as other apps claim or release
/// GPU memory. Free VRAM is live-probed by `discover_hardware` via
/// `probe_free_vram` on every call. BUG-2 in
/// `docs/wiki/subsystems/ollama_balancer.md`.
struct StaticHardwareSpecs {
    total_system_ram: u64,
    vram_source: VramSource,
    physical_cores: u32,
    compute_cap: Option<(u8, u8)>,
    amd_gfx: Option<u16>,
    gpu_count: u32,
    perf_cores: u32,
    eff_cores: u32,
    metal_family: Option<u8>,
    cpu_isa: CpuIsa,
    // NOTE: `on_battery` is NOT cached here — it's live-probed per
    // `discover_hardware()` call because the user may plug/unplug
    // mid-session. The audit specifically calls out battery as a
    // dynamic field (see HARDWARE_PROBE_SPEC.md).
}

static HARDWARE_CACHE: OnceLock<StaticHardwareSpecs> = OnceLock::new();

/// Return a hardware snapshot — cached static fields + live-queried
/// `free_system_ram`. First call populates the cache via
/// `detect_hardware_uncached`; subsequent calls reuse the cache for
/// static fields and only re-query available memory via sysinfo.
pub fn discover_hardware() -> HardwareSpecs {
    let static_specs = *HARDWARE_CACHE.get_or_init(|| {
        let full = detect_hardware_uncached();
        StaticHardwareSpecs {
            total_system_ram: full.total_system_ram,
            vram_source: full.vram_source,
            physical_cores: full.physical_cores,
            compute_cap: full.compute_cap,
            amd_gfx: full.amd_gfx,
            gpu_count: full.gpu_count,
            perf_cores: full.perf_cores,
            eff_cores: full.eff_cores,
            metal_family: full.metal_family,
            cpu_isa: full.cpu_isa,
        }
    });
    // Live-query free RAM on every call. sysinfo's refresh_memory is
    // cheap (single syscall on all three platforms; no subprocess).
    let mut sys = System::new();
    sys.refresh_memory();
    let free_system_ram = sys.available_memory();
    // Live-probe free VRAM too — prior versions cached the first
    // reading and kept using it for the lifetime of the process, so
    // a chat turn taken after the user opened Chrome tabs or started
    // another GPU workload OOM'd on load because the balancer thought
    // it had ~10 GB when it really had ~2 GB. Uses the ALREADY-KNOWN
    // `vram_source` to avoid re-running the full detection cascade —
    // only the matching backend runs. BUG-2 in
    // `docs/wiki/subsystems/ollama_balancer.md`.
    let total_vram = probe_free_vram(static_specs.vram_source);
    // Battery state — live-probed each call; the user may unplug
    // between turns and the balancer should notice. Cheap on all
    // platforms (one Win32 call / one /sys read / one `pmset`
    // subprocess) and harmless on hosts without a battery.
    let on_battery = detect_battery_status();
    HardwareSpecs {
        free_system_ram,
        total_system_ram: static_specs.total_system_ram,
        total_vram,
        vram_source: static_specs.vram_source,
        physical_cores: static_specs.physical_cores,
        compute_cap: static_specs.compute_cap,
        amd_gfx: static_specs.amd_gfx,
        gpu_count: static_specs.gpu_count,
        perf_cores: static_specs.perf_cores,
        eff_cores: static_specs.eff_cores,
        metal_family: static_specs.metal_family,
        cpu_isa: static_specs.cpu_isa,
        on_battery,
    }
}

/// Force-clear the cache. Test-only; production code never re-detects.
#[cfg(test)]
pub fn reset_cache_for_test() {
    // OnceLock doesn't expose a public reset, but tests don't actually
    // share state — they construct synthetic specs and call the
    // pure-math `calculate_optimal_layer_count_with_specs` helper
    // directly. This function exists as a documentation hook so
    // future maintainers don't try to reset_cache and get confused.
}

// ─────────────────────────────────────────────────────────────────────────────
// Detection
// ─────────────────────────────────────────────────────────────────────────────

fn detect_hardware_uncached() -> HardwareSpecs {
    let mut sys = System::new();
    sys.refresh_memory();
    sys.refresh_cpu_list(sysinfo::CpuRefreshKind::nothing());
    let free_system_ram = sys.available_memory();
    let total_system_ram = sys.total_memory();
    // sysinfo 0.38+ exposes `System::physical_core_count()` as an
    // associated function — returns the true physical-core count on
    // Intel 12th-gen+ hybrids (P+E with only P-cores SMT'd), Apple
    // Silicon (P+E, no SMT), and SMT-off Xeons. Falls back to
    // `logical / 2` when the kernel can't introspect topology (older
    // Linux kernels, constrained CI). See BUG-4 in
    // `docs/wiki/subsystems/ollama_balancer.md`.
    let logical = sys.cpus().len() as u32;
    let physical_cores = sysinfo::System::physical_core_count()
        .map(|c| (c as u32).max(1))
        .unwrap_or_else(|| (logical / 2).max(1));

    let (total_vram, vram_source, compute_cap, amd_gfx, gpu_count) = detect_vram();
    let (perf_cores, eff_cores) = detect_pe_core_split(physical_cores);
    let metal_family = probe_apple_metal_family();
    let cpu_isa = detect_cpu_isa();
    let on_battery = detect_battery_status();

    debug!(
        target: "kit::ollama::balancer",
        free_ram_gb = free_system_ram as f64 / 1e9,
        total_ram_gb = total_system_ram as f64 / 1e9,
        total_vram_gb = total_vram as f64 / 1e9,
        source = ?vram_source,
        cores = physical_cores,
        perf_cores,
        eff_cores,
        metal_family = ?metal_family,
        cpu_isa = ?cpu_isa,
        on_battery,
        compute_cap = ?compute_cap,
        amd_gfx = ?amd_gfx,
        gpu_count,
        "hardware detected (cached for process lifetime)"
    );

    HardwareSpecs {
        free_system_ram,
        total_system_ram,
        total_vram,
        vram_source,
        physical_cores,
        compute_cap,
        amd_gfx,
        gpu_count,
        perf_cores,
        eff_cores,
        metal_family,
        cpu_isa,
        on_battery,
    }
}

/// Detect performance vs efficiency core split on hybrid CPUs.
/// Returns `(perf_cores, eff_cores)` where `perf_cores` can feed
/// `optimal_num_thread_with_specs` so inference pools on fast cores
/// only.
///
/// Per-platform paths:
///   - macOS: `sysctlbyname("hw.perflevel{0,1}.physicalcpu")`.
///   - Windows: `GetLogicalProcessorInformationEx(RelationProcessorCore)`
///     with per-core `EfficiencyClass` inspection.
///   - Linux: not yet wired (would parse `/sys/devices/system/cpu/cpu*/cpu_capacity`);
///     defaults to `(physical_cores, 0)`.
///
/// On non-hybrid CPUs (every core same class) all cores are reported
/// as perf. HardwareProbe extension in
/// `docs/wiki/subsystems/ollama_balancer.md`.
fn detect_pe_core_split(physical_cores: u32) -> (u32, u32) {
    #[cfg(target_os = "macos")]
    {
        if let Some((p, e)) = sysctl_pe_cores_macos() {
            if p > 0 {
                return (p, e);
            }
        }
    }
    #[cfg(target_os = "windows")]
    {
        if let Some((p, e)) = detect_pe_cores_windows() {
            if p > 0 {
                return (p, e);
            }
        }
    }
    #[cfg(target_os = "linux")]
    {
        if let Some((p, e)) = detect_pe_cores_linux() {
            if p > 0 {
                return (p, e);
            }
        }
    }
    (physical_cores, 0)
}

/// Linux P/E-core split via `/sys/devices/system/cpu/cpu*/cpu_capacity`.
///
/// ARM big.LITTLE and Intel hybrid kernels (6.1+) populate per-CPU
/// `cpu_capacity` with a scalar that's proportional to single-thread
/// performance — P-cores get the maximum value, E-cores a lower one.
/// Non-hybrid CPUs report the same value on every CPU.
///
/// Returns logical-CPU counts (not physical), so on SMT hosts the
/// numbers are roughly double the physical. The P/E ratio stays
/// correct, which is what `optimal_num_thread_with_specs` actually
/// cares about. Returns `None` when the `cpu_capacity` files don't
/// exist (older kernels, non-hybrid x86 without the capacity
/// feature).
#[cfg(target_os = "linux")]
fn detect_pe_cores_linux() -> Option<(u32, u32)> {
    use std::fs;
    let dir = fs::read_dir("/sys/devices/system/cpu").ok()?;
    let mut capacities: Vec<u32> = Vec::new();
    for entry in dir.flatten() {
        let name_os = entry.file_name();
        let name = name_os.to_string_lossy();
        // Accept only `cpu<N>` where <N> is a positive integer.
        // Filters out `cpuidle`, `cpufreq`, `cpu_capacity` top-level,
        // and similar non-CPU directories.
        let Some(rest) = name.strip_prefix("cpu") else {
            continue;
        };
        if rest.is_empty() || !rest.chars().all(|c| c.is_ascii_digit()) {
            continue;
        }
        let cap_path = entry.path().join("cpu_capacity");
        if let Ok(contents) = fs::read_to_string(&cap_path) {
            if let Ok(cap) = contents.trim().parse::<u32>() {
                capacities.push(cap);
            }
        }
    }
    if capacities.is_empty() {
        return None;
    }
    // Non-hybrid: every CPU reports the same capacity → collapse to
    // all perf (matches the contract of the macOS / Windows helpers).
    let max = *capacities.iter().max()?;
    let min = *capacities.iter().min()?;
    if max == min {
        return Some((capacities.len() as u32, 0));
    }
    let perf = capacities.iter().filter(|&&c| c == max).count() as u32;
    let eff = capacities.iter().filter(|&&c| c != max).count() as u32;
    Some((perf, eff))
}

/// Windows P/E-core split via `GetLogicalProcessorInformationEx`.
///
/// Walks the variable-length `SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX`
/// buffer filtering `RelationProcessorCore` records. Each record's
/// `EfficiencyClass` is a byte: `0` is the lowest-performance class
/// (E-cores on Alder Lake+), non-zero values are higher-performance
/// tiers (P-cores). On non-hybrid CPUs every core reports the same
/// class so the caller collapses them all into `perf_cores`.
///
/// Safe wrapper around the unsafe COM call. Returns `None` on API
/// failure (unsupported Windows version, unlikely on Win10+).
/// BUG: HardwareProbe item in `docs/wiki/subsystems/ollama_balancer.md`.
#[cfg(target_os = "windows")]
fn detect_pe_cores_windows() -> Option<(u32, u32)> {
    use windows::Win32::System::SystemInformation::{
        GetLogicalProcessorInformationEx, RelationProcessorCore,
        SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX,
    };

    // First call: probe required buffer size. Documented to fail
    // with `ERROR_INSUFFICIENT_BUFFER` when passed null + &length,
    // writing the needed byte count into `length`.
    let mut length: u32 = 0;
    let _ = unsafe { GetLogicalProcessorInformationEx(RelationProcessorCore, None, &mut length) };
    if length == 0 {
        return None;
    }

    // Second call: allocate + actually read.
    let mut buffer = vec![0u8; length as usize];
    let ptr = buffer.as_mut_ptr() as *mut SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX;
    let result =
        unsafe { GetLogicalProcessorInformationEx(RelationProcessorCore, Some(ptr), &mut length) };
    if result.is_err() {
        return None;
    }

    // Walk the buffer. Each record has a `Size` header that tells us
    // how far to advance to the next record — records can be different
    // sizes if Microsoft adds a new relationship variant in a future
    // Windows release.
    let mut perf: u32 = 0;
    let mut eff: u32 = 0;
    let mut offset: usize = 0;
    while offset + std::mem::size_of::<SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>() <= length as usize
    {
        let record = unsafe {
            &*(buffer.as_ptr().add(offset) as *const SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX)
        };
        if record.Relationship == RelationProcessorCore {
            // SAFETY: when Relationship == RelationProcessorCore the
            // union's `Processor` variant is active.
            let proc_info = unsafe { &record.Anonymous.Processor };
            if proc_info.EfficiencyClass > 0 {
                perf += 1;
            } else {
                eff += 1;
            }
        }
        let step = record.Size as usize;
        if step == 0 {
            break; // defensive — shouldn't happen
        }
        offset += step;
    }
    // Non-hybrid CPU: every core has EfficiencyClass = 0, so all
    // counted as eff. Collapse to perf to match the non-hybrid
    // contract of this helper.
    if perf == 0 && eff > 0 {
        perf = eff;
        eff = 0;
    }
    if perf == 0 {
        None
    } else {
        Some((perf, eff))
    }
}

/// Detect CPU instruction-set flags. Uses `raw-cpuid` on x86 /
/// x86_64 and the `is_aarch64_feature_detected!` macro on aarch64.
/// Every other architecture returns `CpuIsa::default()` (all false).
/// HardwareProbe item.
fn detect_cpu_isa() -> CpuIsa {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        use raw_cpuid::CpuId;
        let cpuid = CpuId::new();
        let ext = cpuid.get_extended_feature_info();
        return CpuIsa {
            avx2: ext.as_ref().map_or(false, |f| f.has_avx2()),
            avx512f: ext.as_ref().map_or(false, |f| f.has_avx512f()),
            avx512_vnni: ext.as_ref().map_or(false, |f| f.has_avx512vnni()),
            amx_int8: ext.as_ref().map_or(false, |f| f.has_amx_int8()),
            neon: false,
            sve: false,
        };
    }
    #[cfg(target_arch = "aarch64")]
    {
        // NEON (Advanced SIMD) is mandatory on ARMv8, so always true.
        // SVE needs a runtime detect; the std macro is stable for this.
        return CpuIsa {
            avx2: false,
            avx512f: false,
            avx512_vnni: false,
            amx_int8: false,
            neon: true,
            sve: std::arch::is_aarch64_feature_detected!("sve"),
        };
    }
    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64", target_arch = "aarch64")))]
    {
        CpuIsa::default()
    }
}

/// Detect whether the host is currently on battery power.
/// Per-OS implementations:
///   - Windows: `GetSystemPowerStatus` (in-process Win32 call).
///   - Linux: read `/sys/class/power_supply/BAT*/status`.
///   - macOS: parse `pmset -g batt` (subprocess, ~20 ms cached).
/// Returns `false` on hosts without a battery (desktops, servers) —
/// that's the correct no-change-of-behaviour default. HardwareProbe
/// item.
fn detect_battery_status() -> bool {
    #[cfg(target_os = "windows")]
    {
        use windows::Win32::System::Power::{GetSystemPowerStatus, SYSTEM_POWER_STATUS};
        let mut status = SYSTEM_POWER_STATUS::default();
        if unsafe { GetSystemPowerStatus(&mut status) }.is_ok() {
            // ACLineStatus: 0 = offline (on battery), 1 = online (AC),
            // 255 = unknown. Treat "unknown" as plugged-in (the
            // conservative default).
            return status.ACLineStatus == 0;
        }
        false
    }
    #[cfg(target_os = "linux")]
    {
        if let Ok(dir) = std::fs::read_dir("/sys/class/power_supply") {
            for entry in dir.flatten() {
                let name = entry.file_name();
                let n = name.to_string_lossy();
                if n.starts_with("BAT") {
                    let status_path = entry.path().join("status");
                    if let Ok(contents) = std::fs::read_to_string(&status_path) {
                        return contents.trim().eq_ignore_ascii_case("Discharging");
                    }
                }
            }
        }
        false
    }
    #[cfg(target_os = "macos")]
    {
        if let Some(output) = run_command_with_timeout("pmset", &["-g", "batt"]) {
            if output.status.success() {
                let stdout = String::from_utf8_lossy(&output.stdout);
                // `pmset -g batt` prints lines like
                // "  -InternalBattery-0 (id=…) 100%; discharging; …"
                return stdout.contains("discharging");
            }
        }
        false
    }
    #[cfg(not(any(target_os = "windows", target_os = "linux", target_os = "macos")))]
    {
        false
    }
}

/// macOS sysctl helper for `hw.perflevel{N}.physicalcpu`. Apple
/// Silicon exposes one perflevel per core cluster — level 0 is the
/// performance cluster, level 1 is efficiency. Returns `None` on
/// Intel Macs (no perflevel keys) so the caller falls back to
/// `physical_cores`.
#[cfg(target_os = "macos")]
fn sysctl_pe_cores_macos() -> Option<(u32, u32)> {
    fn sysctl_u32(name: &str) -> Option<u32> {
        let c = std::ffi::CString::new(name).ok()?;
        let mut value: u32 = 0;
        let mut size = std::mem::size_of::<u32>();
        let ret = unsafe {
            libc::sysctlbyname(
                c.as_ptr(),
                &mut value as *mut _ as *mut libc::c_void,
                &mut size,
                std::ptr::null_mut(),
                0,
            )
        };
        if ret == 0 {
            Some(value)
        } else {
            None
        }
    }
    let perf = sysctl_u32("hw.perflevel0.physicalcpu")?;
    let eff = sysctl_u32("hw.perflevel1.physicalcpu").unwrap_or(0);
    Some((perf, eff))
}

/// Detect Apple Silicon family (M1/M2/M3/M4/M5). Uses
/// `system_profiler SPDisplaysDataType` (a ~300 ms subprocess — paid
/// once at cold start, cached for process lifetime like the rest of
/// the static fields). Returns `None` on non-Apple hosts or when the
/// subprocess fails.
fn probe_apple_metal_family() -> Option<u8> {
    #[cfg(target_os = "macos")]
    {
        let output = run_command_with_timeout("system_profiler", &["SPDisplaysDataType"])?;
        if !output.status.success() {
            return None;
        }
        let stdout = String::from_utf8_lossy(&output.stdout);
        // Look for the first line mentioning an Apple M-series chip.
        // Real `system_profiler` output contains lines like
        // `      Chipset Model: Apple M3 Pro`. A simple substring
        // check beats the JSON parse overhead for this one question.
        for line in stdout.lines() {
            let lower = line.to_ascii_lowercase();
            for family in (1u8..=9u8).rev() {
                // Reverse so "Apple M10" (hypothetical) doesn't
                // match "Apple M1" first. Use word-boundary guard
                // via surrounding whitespace / punctuation.
                let token = format!("apple m{family}");
                if lower.contains(&token) {
                    return Some(family);
                }
            }
        }
        None
    }
    #[cfg(not(target_os = "macos"))]
    {
        None
    }
}

fn detect_vram() -> (u64, VramSource, Option<(u8, u8)>, Option<u16>, u32) {
    // 0. NVIDIA via direct NVML binding — same library
    //    `nvidia-smi` wraps, but with no subprocess / fork / CSV
    //    parse overhead. Typical cold-start saving: 100-500 ms
    //    on Windows (subprocess creation is slow on NT),
    //    50-150 ms on Linux. Gated behind the `nvml` cargo
    //    feature so non-NVIDIA hosts don't need `nvml.dll` /
    //    `libnvidia-ml.so` at runtime. Classified under the
    //    existing `VramSource::NvidiaSmi` variant so every
    //    downstream display ("Auto-balanced via nvidia-smi")
    //    stays consistent regardless of which path reported
    //    the number.
    //
    //    NVML also exposes `cuda_compute_capability` which this
    //    path returns alongside the free VRAM so
    //    `flash_attn_policy_for_specs` can gate FA off on Pascal
    //    (sm 6.x) without a second probe. BUG-1.
    #[cfg(feature = "nvml")]
    if let Some((bytes, cap, count)) = probe_nvml() {
        return (bytes, VramSource::NvidiaSmi, cap, None, count);
    }

    // 1. NVIDIA via nvidia-smi — works on every OS the driver supports.
    //    When NVML isn't available we run a second, cheap subprocess to
    //    fetch compute_cap. Cached behind the same `OnceLock` in
    //    `discover_hardware` so it runs once per process.
    if let Some(bytes) = probe_nvidia_smi() {
        let cap = probe_nvidia_smi_compute_cap();
        let count = probe_nvidia_smi_gpu_count().unwrap_or(1);
        return (bytes, VramSource::NvidiaSmi, cap, None, count);
    }

    // 2. AMD via rocm-smi. Also query the `gfx` target via
    //    `rocm_agent_enumerator` so `flash_attn_policy_for_specs`
    //    can auto-disable FA on RDNA1. BUG-1.
    if let Some(bytes) = probe_rocm_smi() {
        let gfx = probe_rocm_gfx();
        let count = probe_rocm_gpu_count().unwrap_or(1);
        return (bytes, VramSource::RocmSmi, None, gfx, count);
    }

    // 3. Vulkan — catches Intel Arc, Intel UHD, AMD APU, any GPU with
    //    a Vulkan driver that nvidia-smi/rocm-smi miss.
    if let Some(bytes) = probe_vulkan_gpu() {
        return (bytes, VramSource::Vulkan, None, None, 1);
    }

    // 4a-DXGI. Windows discrete-GPU detection via DXGI — in-process
    //     COM (windows crate) querying `IDXGIAdapter1::GetDesc1` for
    //     `DedicatedVideoMemory` (uint64 — no 4 GiB truncation). ~10 µs
    //     vs ~100-500 ms for the CIM subprocess below. Populates
    //     gpu_count from the same call. BUG-8.
    #[cfg(target_os = "windows")]
    if let Some(bytes) = probe_discrete_gpu_dxgi() {
        let count = probe_discrete_gpu_count_dxgi().max(1);
        return (bytes, VramSource::WmiDiscrete, None, None, count);
    }

    // 4a-CIM. Windows discrete-GPU detection via PowerShell CIM —
    //     modern replacement for `wmic` on Win11 23H2+ (which ships
    //     without `wmic.exe` by default). CIM exposes
    //     `DedicatedVideoMemory` as uint64, so discrete cards ≥ 4 GiB
    //     report accurately instead of being truncated to the `wmic`
    //     `AdapterRAM` uint32 ceiling. BUG-8.
    #[cfg(target_os = "windows")]
    if let Some(bytes) = probe_discrete_gpu_windows_cim() {
        return (bytes, VramSource::WmiDiscrete, None, None, 1);
    }

    // 4a-WMI. Windows discrete-GPU detection via WMI — kept as the
    //     fallback when PowerShell / CIM is unavailable (locked-down
    //     corporate boxes, ancient Windows, or PS execution policy
    //     denies the `-Command` form). AdapterRAM's uint32 cap means
    //     any GPU ≥ 4 GiB reports as `4_294_967_295` — still better
    //     than the Intel iGPU fallback.
    #[cfg(target_os = "windows")]
    if let Some(bytes) = probe_discrete_gpu_windows_wmi() {
        return (bytes, VramSource::WmiDiscrete, None, None, 1);
    }

    // 4b-DXGI. Windows Intel iGPU via DXGI — prefers
    //     SharedSystemMemory (iGPU's real budget) when
    //     DedicatedVideoMemory is the nominal 128 MB carve-out. BUG-8.
    #[cfg(target_os = "windows")]
    if let Some(bytes) = probe_intel_igpu_dxgi() {
        return (bytes, VramSource::IntelShared, None, None, 1);
    }

    // 4b-CIM. Windows Intel iGPU via PowerShell CIM — same rationale
    //     as 4a-CIM for the shared-memory branch. On Intel parts
    //     `DedicatedVideoMemory` is usually 0; the helper falls back
    //     to `AdapterRAM`. BUG-8.
    #[cfg(target_os = "windows")]
    if let Some(bytes) = probe_intel_igpu_windows_cim() {
        return (bytes, VramSource::IntelShared, None, None, 1);
    }

    // 4b-WMI. Windows Intel iGPU via WMI — shared-memory GPUs that
    //     Vulkan might not have detected (no Vulkan driver installed).
    //     Fallback when PowerShell / CIM is unavailable.
    #[cfg(target_os = "windows")]
    if let Some(bytes) = probe_intel_igpu_windows() {
        return (bytes, VramSource::IntelShared, None, None, 1);
    }

    // 5. macOS Apple Silicon — unified memory means VRAM == system
    //    RAM. Report the available RAM so layer math behaves sanely.
    #[cfg(target_os = "macos")]
    {
        let mut sys = System::new();
        sys.refresh_memory();
        return (
            sys.available_memory(),
            VramSource::AppleUnified,
            None,
            None,
            1,
        );
    }

    // 6. Fallback: nothing detected. The math path will force CPU mode.
    #[allow(unreachable_code)]
    (0, VramSource::None, None, None, 0)
}

/// Cheap re-probe of free VRAM for a host whose `VramSource` is
/// already known. Called every `discover_hardware()` after the first
/// (which ran the full detection cascade) to keep the `total_vram`
/// field in `HardwareSpecs` responsive to other GPU consumers joining
/// or leaving. Uses only the matching backend — no fallback cascade —
/// so the typical cost is one NVML call (~50 µs once init'd) or one
/// `nvidia-smi`/`rocm-smi`/`vulkaninfo` subprocess (100-500 ms cold,
/// cheaper when the kernel's page cache is warm).
///
/// Returns 0 on probe failure; callers clamp via `.max(MIN_*)`.
/// BUG-2 in `docs/wiki/subsystems/ollama_balancer.md`.
fn probe_free_vram(source: VramSource) -> u64 {
    match source {
        VramSource::NvidiaSmi => {
            #[cfg(feature = "nvml")]
            if let Some((bytes, _cap, _count)) = probe_nvml() {
                return bytes;
            }
            probe_nvidia_smi().unwrap_or(0)
        }
        VramSource::RocmSmi => probe_rocm_smi().unwrap_or(0),
        VramSource::Vulkan => probe_vulkan_gpu().unwrap_or(0),
        VramSource::AppleUnified => {
            // On macOS unified memory the VRAM budget tracks
            // available system RAM — consistent with the cold-detect
            // path inside `detect_vram`.
            let mut sys = System::new();
            sys.refresh_memory();
            sys.available_memory()
        }
        VramSource::WmiDiscrete => {
            #[cfg(target_os = "windows")]
            {
                // DXGI (in-process, ~10 µs) → CIM subprocess
                // (Win11 23H2+ compatible) → WMI `wmic` subprocess
                // (old-Windows / PS-restricted fallback). BUG-8.
                return probe_discrete_gpu_dxgi()
                    .or_else(probe_discrete_gpu_windows_cim)
                    .or_else(probe_discrete_gpu_windows_wmi)
                    .unwrap_or(0);
            }
            #[allow(unreachable_code)]
            0
        }
        VramSource::IntelShared => {
            #[cfg(target_os = "windows")]
            {
                return probe_intel_igpu_dxgi()
                    .or_else(probe_intel_igpu_windows_cim)
                    .or_else(probe_intel_igpu_windows)
                    .unwrap_or(0);
            }
            #[allow(unreachable_code)]
            0
        }
        VramSource::None => 0,
    }
}

/// Direct NVML query for free VRAM. Only compiled when the
/// `nvml` cargo feature is enabled (otherwise the crate is not
/// in the dep graph and attempting to link would fail on
/// non-NVIDIA hosts).
///
/// Returns the summed-or-max free VRAM across all visible
/// CUDA devices in bytes, going through the same
/// `reduce_multi_gpu` helper the `nvidia-smi` path uses so the
/// `KIT_VRAM_SUM_MULTI=1` override semantics stay identical.
///
/// Returns `None` — causing `detect_vram` to fall through to
/// the `nvidia-smi` subprocess path — on any of:
///   * `Nvml::init()` failure (driver missing / nvml.dll not
///     loaded / permission denied)
///   * `device_count()` failure (driver crashed mid-query)
///   * zero devices (library loaded but no visible cards)
///   * all per-device `memory_info()` calls failed
///
/// The `init()` call is the expensive step (~50-150 ms on
/// first load). We pay it exactly once per process because
/// `detect_vram` runs behind `compute_hardware_profile`'s
/// `OnceLock` cache — subsequent chat turns hit the cached
/// result and don't re-enter this function.
#[cfg(feature = "nvml")]
fn probe_nvml() -> Option<(u64, Option<(u8, u8)>, u32)> {
    let nvml = match nvml_wrapper::Nvml::init() {
        Ok(n) => n,
        Err(e) => {
            debug!(
                target: "kit::ollama::balancer",
                error = %e,
                "NVML init failed; falling back to nvidia-smi subprocess path"
            );
            return None;
        }
    };
    let device_count = nvml.device_count().ok()?;
    if device_count == 0 {
        return None;
    }
    let mut sizes_mib: Vec<u64> = Vec::with_capacity(device_count as usize);
    // Compute capability from the first device that reports one. A
    // mixed-generation rig is rare; when the user pinned a card via
    // `CUDA_VISIBLE_DEVICES` the first visible device IS the one
    // llama.cpp will load onto, so its cap is what the flash-attn
    // policy should track. BUG-1.
    let mut compute_cap: Option<(u8, u8)> = None;
    for i in 0..device_count {
        let device = match nvml.device_by_index(i) {
            Ok(d) => d,
            Err(_) => continue,
        };
        if compute_cap.is_none() {
            if let Ok(cap) = device.cuda_compute_capability() {
                // `CudaComputeCapability { major: i32, minor: i32 }`;
                // real values are 2..=10 so u8 fits comfortably.
                compute_cap = Some((cap.major as u8, cap.minor as u8));
            }
        }
        let meminfo = match device.memory_info() {
            Ok(m) => m,
            Err(_) => continue,
        };
        // `meminfo.free` is bytes. Convert to MiB to match the
        // nvidia-smi path's reduce_multi_gpu input unit.
        sizes_mib.push(meminfo.free / (1024 * 1024));
    }
    if sizes_mib.is_empty() {
        return None;
    }
    let count = sizes_mib.len() as u32;
    reduce_multi_gpu(&sizes_mib).map(|mib| (mib * 1024 * 1024, compute_cap, count))
}

/// Count NVIDIA GPUs visible to `nvidia-smi`. Used by the subprocess
/// detection path (when NVML isn't available) to populate
/// `HardwareSpecs.gpu_count` so the balancer can emit
/// `split_mode = Row` on ≥ 2 GPU rigs. `nvidia-smi --list-gpus` prints
/// one line per visible device, e.g. `GPU 0: NVIDIA GeForce RTX 4090 (UUID: ...)`.
/// BUG-9 in `docs/wiki/subsystems/ollama_balancer.md`.
fn probe_nvidia_smi_gpu_count() -> Option<u32> {
    const NVIDIA_SMI_PATHS: &[&str] = &[
        "nvidia-smi",
        #[cfg(target_os = "windows")]
        r"C:\Windows\System32\nvidia-smi.exe",
        #[cfg(target_os = "windows")]
        r"C:\Program Files\NVIDIA Corporation\NVSMI\nvidia-smi.exe",
    ];
    for program in NVIDIA_SMI_PATHS {
        if let Some(output) = run_command_with_timeout(program, &["--list-gpus"]) {
            if output.status.success() {
                let stdout = String::from_utf8_lossy(&output.stdout);
                let count = stdout.lines().filter(|l| !l.trim().is_empty()).count() as u32;
                if count > 0 {
                    return Some(count);
                }
            }
        }
    }
    None
}

/// Count AMD GPUs visible via `rocm_agent_enumerator` (falls back to
/// `rocminfo`). Filters out the host CPU pseudo-agent (`gfx000`).
/// BUG-9.
fn probe_rocm_gpu_count() -> Option<u32> {
    if let Some(output) = run_command_with_timeout("rocm_agent_enumerator", &[]) {
        if output.status.success() {
            let stdout = String::from_utf8_lossy(&output.stdout);
            let count = stdout
                .lines()
                .filter(|l| {
                    let t = l.trim();
                    t.starts_with("gfx") && t != "gfx000"
                })
                .count() as u32;
            if count > 0 {
                return Some(count);
            }
        }
    }
    if let Some(output) = run_command_with_timeout("rocminfo", &[]) {
        if output.status.success() {
            let stdout = String::from_utf8_lossy(&output.stdout);
            let count = stdout
                .lines()
                .filter_map(|l| l.trim().strip_prefix("Name:"))
                .filter(|name| {
                    let name = name.trim();
                    name.starts_with("gfx") && name != "gfx000"
                })
                .count() as u32;
            if count > 0 {
                return Some(count);
            }
        }
    }
    None
}

/// Query NVIDIA compute capability via `nvidia-smi` when NVML isn't
/// available (feature off or library missing). Cheap second subprocess —
/// runs once per process behind the `OnceLock` cache in
/// `discover_hardware`, complementing `probe_nvidia_smi`'s VRAM query.
///
/// `--query-gpu=compute_cap --format=csv,noheader` prints e.g. `7.5`
/// per visible device; we take the first line and split on `.`.
/// Returns `None` if the query fails or the output isn't parseable.
/// See BUG-1 in `docs/wiki/subsystems/ollama_balancer.md`.
fn probe_nvidia_smi_compute_cap() -> Option<(u8, u8)> {
    const NVIDIA_SMI_PATHS: &[&str] = &[
        "nvidia-smi",
        #[cfg(target_os = "windows")]
        r"C:\Windows\System32\nvidia-smi.exe",
        #[cfg(target_os = "windows")]
        r"C:\Program Files\NVIDIA Corporation\NVSMI\nvidia-smi.exe",
    ];
    for program in NVIDIA_SMI_PATHS {
        if let Some(output) = run_command_with_timeout(
            program,
            &["--query-gpu=compute_cap", "--format=csv,noheader"],
        ) {
            if !output.status.success() {
                continue;
            }
            let stdout = String::from_utf8_lossy(&output.stdout);
            let first = stdout.lines().next()?.trim();
            let (major, minor) = first.split_once('.')?;
            let major: u8 = major.trim().parse().ok()?;
            let minor: u8 = minor.trim().parse().ok()?;
            return Some((major, minor));
        }
    }
    None
}

fn probe_nvidia_smi() -> Option<u64> {
    // Query `memory.free` (not `memory.total`). `free` is the
    // currently-available VRAM at detection time — automatically
    // accounting for browser, Discord, other ML processes, or any
    // other concurrent VRAM consumer. Using `total` ignored them and
    // produced optimistic layer counts that OOM'd on real machines
    // where the user wasn't running only the runtime.
    //
    // Side effect: on a cold driver with no other consumers, `free`
    // ≈ `total` minus the ~100 MB CUDA context overhead — still the
    // realistic budget.
    //
    // Path resolution: try PATH first, then fall back to the two
    // common Windows install locations. Operator reported the case
    // on 2026-04-17: a laptop with RTX 4070 where the driver was
    // installed correctly but nvidia-smi wasn't on PATH, so the
    // balancer incorrectly picked the Intel iGPU. `Command::new`
    // does a PATH lookup by default; an explicit path ending in
    // `.exe` bypasses PATH and goes straight to the file.
    const NVIDIA_SMI_PATHS: &[&str] = &[
        "nvidia-smi",
        #[cfg(target_os = "windows")]
        r"C:\Windows\System32\nvidia-smi.exe",
        #[cfg(target_os = "windows")]
        r"C:\Program Files\NVIDIA Corporation\NVSMI\nvidia-smi.exe",
    ];
    for program in NVIDIA_SMI_PATHS {
        if let Some(output) = run_command_with_timeout(
            program,
            &["--query-gpu=memory.free", "--format=csv,noheader,nounits"],
        ) {
            if !output.status.success() {
                continue;
            }
            let stdout = String::from_utf8_lossy(&output.stdout);
            let sizes_mib: Vec<u64> = stdout
                .lines()
                .filter_map(|line| line.trim().parse::<u64>().ok())
                .collect();
            if sizes_mib.is_empty() {
                continue;
            }
            return reduce_multi_gpu(&sizes_mib).map(|mib| mib * 1024 * 1024);
        }
    }
    None
}

/// Collapse a multi-GPU VRAM reading into a single number.
///
/// Default: the MAX across devices. `llama-cpp` picks one CUDA device
/// per process by default; loading enough layers to fill the largest
/// one is the safe ceiling. Summing across GPUs would mislead the
/// layer math — without explicit `tensor_split` the extra GPUs stay
/// idle and the model still has to fit on a single device.
///
/// Opt-in via `KIT_VRAM_SUM_MULTI=1` — for users who have wired up
/// tensor-split / `--split-mode row` themselves at the llama.cpp
/// level and know the layer count should consider the full pool.
/// A loud WARN is emitted whenever sum mode triggers so misuse is
/// visible in logs.
fn reduce_multi_gpu(sizes_mib: &[u64]) -> Option<u64> {
    if sizes_mib.is_empty() {
        return None;
    }
    if sizes_mib.len() > 1 {
        let sum: u64 = sizes_mib.iter().copied().sum();
        let max: u64 = sizes_mib.iter().copied().max().unwrap_or(0);
        let sum_mode = env_truthy("KIT_VRAM_SUM_MULTI");
        if sum_mode {
            warn!(
                target: "kit::ollama::balancer",
                gpu_count = sizes_mib.len(),
                sum_mib = sum,
                max_mib = max,
                "KIT_VRAM_SUM_MULTI=1 set; summing VRAM across GPUs. \
                 Layer math will assume tensor_split is wired — if it isn't, \
                 the model will be allocated as if the extra GPUs contribute \
                 memory they cannot actually share, risking OOM. \
                 Unset this env var to restore the default MAX reduction."
            );
            return Some(sum);
        }
        debug!(
            target: "kit::ollama::balancer",
            gpu_count = sizes_mib.len(),
            picked_max_mib = max,
            sum_mib = sum,
            "multi-GPU detected; using MAX (single-device layer budget). \
             Set KIT_VRAM_SUM_MULTI=1 to sum instead (only if tensor_split is configured)."
        );
        return Some(max);
    }
    Some(sizes_mib[0])
}

/// Detect AMD GPU `gfx` target via `rocm_agent_enumerator` (the
/// lightweight enumerator that ships with ROCm), falling back to
/// `rocminfo` for ROCm installs that shipped the verbose-only tool.
/// Both tools are subprocess-based; the primary tool has a tiny
/// output (one token per line) so parsing is trivial.
///
/// Returns the numeric gfx code (stripping trailing letters so
/// `gfx90a` → 90). Skips `gfx000` — that's the host CPU pseudo-agent.
/// Used only when `detect_vram` has already selected
/// `VramSource::RocmSmi`. BUG-1 in
/// `docs/wiki/subsystems/ollama_balancer.md`.
fn probe_rocm_gfx() -> Option<u16> {
    // Primary: `rocm_agent_enumerator` prints one `gfxNNNN` token per
    // visible agent — one line for the CPU host (`gfx000`) plus one
    // per GPU.
    if let Some(output) = run_command_with_timeout("rocm_agent_enumerator", &[]) {
        if output.status.success() {
            let stdout = String::from_utf8_lossy(&output.stdout);
            for line in stdout.lines() {
                let trimmed = line.trim();
                if let Some(tail) = trimmed.strip_prefix("gfx") {
                    if let Some(gfx) = parse_gfx_digits(tail) {
                        if gfx != 0 {
                            return Some(gfx);
                        }
                    }
                }
            }
        }
    }
    // Fallback: `rocminfo` verbose output includes `Name: gfxNNNN`
    // inside each agent block. Scan for the first one that isn't the
    // host pseudo-agent.
    if let Some(output) = run_command_with_timeout("rocminfo", &[]) {
        if output.status.success() {
            let stdout = String::from_utf8_lossy(&output.stdout);
            for line in stdout.lines() {
                let trimmed = line.trim();
                if let Some(rest) = trimmed.strip_prefix("Name:") {
                    let name = rest.trim();
                    if let Some(tail) = name.strip_prefix("gfx") {
                        if let Some(gfx) = parse_gfx_digits(tail) {
                            if gfx != 0 {
                                return Some(gfx);
                            }
                        }
                    }
                }
            }
        }
    }
    None
}

/// Parse the numeric tail of a `gfxNNNN` string, stripping any
/// trailing letters (e.g. `90a` → 90). Returns `None` if the prefix
/// doesn't start with a digit.
fn parse_gfx_digits(s: &str) -> Option<u16> {
    let digits: String = s.chars().take_while(|c| c.is_ascii_digit()).collect();
    if digits.is_empty() {
        None
    } else {
        digits.parse().ok()
    }
}

fn probe_rocm_smi() -> Option<u64> {
    // `rocm-smi --showmeminfo vram --csv` prints:
    //   device,VRAM Total Memory (B),VRAM Total Used Memory (B)
    //   card0,17163091968,123456
    //
    // We parse BOTH columns and compute per-card free = total - used,
    // same rationale as nvidia-smi: concurrent ROCm workloads and
    // the OS compositor can already be holding VRAM; "total" paints
    // an optimistic picture and leads to OOM.
    //
    // Multi-GPU reduction goes through `reduce_multi_gpu` so the
    // MAX / SUM selection matches nvidia-smi behaviour.
    let output = run_command_with_timeout("rocm-smi", &["--showmeminfo", "vram", "--csv"])?;
    if !output.status.success() {
        return None;
    }
    let stdout = String::from_utf8_lossy(&output.stdout);
    let sizes_mib: Vec<u64> = stdout
        .lines()
        .skip(1) // header
        .filter_map(|line| {
            let cols: Vec<&str> = line.split(',').map(str::trim).collect();
            let total = cols.get(1).and_then(|s| s.parse::<u64>().ok())?;
            let used = cols.get(2).and_then(|s| s.parse::<u64>().ok()).unwrap_or(0);
            let free = total.saturating_sub(used);
            Some(free / (1024 * 1024))
        })
        .collect();
    reduce_multi_gpu(&sizes_mib).map(|mib| mib * 1024 * 1024)
}

/// Vulkan GPU detection via `vulkaninfo --summary`. Catches Intel
/// UHD/Arc, AMD APU, any GPU with a Vulkan driver. Parses the
/// device heap size from the summary output.
fn probe_vulkan_gpu() -> Option<u64> {
    let output = run_command_with_timeout("vulkaninfo", &["--summary"])?;
    if !output.status.success() {
        return None;
    }
    let stdout = String::from_utf8_lossy(&output.stdout);
    parse_vulkan_summary_max_heap(&stdout)
}

/// Parse `vulkaninfo --summary` output and return the largest
/// `deviceLocalHeapSize` (in bytes). See the sibling comment in
/// `probe_vulkan_gpu` for the dual-GPU laptop context. Extracted as a
/// pure function so parsing edge cases can be unit-tested without a
/// live Vulkan driver.
fn parse_vulkan_summary_max_heap(stdout: &str) -> Option<u64> {
    // `vulkaninfo --summary` lists one GPU block per device. On dual-GPU
    // laptops both the NVIDIA dGPU and the Intel iGPU appear, and their
    // order depends on driver load order, not physical capability. The
    // earlier "return on first match" logic silently picked whichever
    // device Vulkan enumerated first — on reported hardware that was
    // the Intel iGPU (~2 GB) rather than the RTX 4070 (~8 GB), and the
    // balancer then sized KV / layer split for the iGPU even though
    // the dGPU was present. Fix: scan EVERY `deviceLocalHeapSize` line
    // and return the MAX. On a discrete-only host we get the single
    // heap; on a hybrid host we get the dGPU's; on an iGPU-only host
    // we still get the iGPU's — all correct.
    //
    // Format varies; look for lines like:
    //   deviceLocalHeapSize = 1073741824  (1.00 GiB)
    //   or: VRAM = 1024 MB
    let mut best: u64 = 0;
    for line in stdout.lines() {
        let trimmed = line.trim();
        if trimmed.starts_with("deviceLocalHeapSize") {
            if let Some(eq_pos) = trimmed.find('=') {
                let after = trimmed[eq_pos + 1..].trim();
                let num_str: String = after.chars().take_while(|c| c.is_ascii_digit()).collect();
                if let Ok(bytes) = num_str.parse::<u64>() {
                    if bytes > best {
                        best = bytes;
                    }
                }
            }
        }
    }
    if best > 0 {
        return Some(best);
    }
    // Fallback: look for any memory heap size (broader patterns for
    // older vulkaninfo output variants).
    let mut fallback: u64 = 0;
    for line in stdout.lines() {
        if line.contains("heapSize") || line.contains("memorySize") {
            let nums: Vec<u64> = line
                .split(|c: char| !c.is_ascii_digit())
                .filter_map(|s| s.parse::<u64>().ok())
                .filter(|n| *n > 1024 * 1024) // > 1MB to exclude tiny values
                .collect();
            if let Some(&m) = nums.iter().max() {
                if m > fallback {
                    fallback = m;
                }
            }
        }
    }
    if fallback > 0 {
        Some(fallback)
    } else {
        None
    }
}

/// Windows-only: detect a discrete NVIDIA / AMD GPU via WMI when
/// `nvidia-smi` / `rocm-smi` / `vulkaninfo` all failed. This is the
/// "driver is installed but the CLI tool isn't in PATH" recovery
/// path — common on laptops where the NVIDIA installer drops
/// `nvidia-smi.exe` in a directory the stock PATH doesn't cover.
///
/// AdapterRAM is a uint32 field so any GPU with >= 4 GiB of VRAM
/// reports exactly 4_294_967_295 bytes (the max). That's an
/// underestimate — the real card might have 8 / 12 / 16 GiB — but
/// 4 GiB is still a much bigger layer budget than the Intel iGPU's
/// shared-memory allocation, so the balancer still picks the
/// discrete card for offload.
///
/// Keyword match: the WMI `Name` column for NVIDIA cards contains
/// "NVIDIA" or "GeForce" or "Quadro" or "Tesla"; AMD discrete
/// cards contain "Radeon" (excluding "Radeon Graphics" which is
/// the APU integrated variant) or "AMD FirePro". `Name` is the
/// last CSV column after `wmic /format:csv` so parsing is simple.
/// One row of the DXGI adapter enumeration. Populated by
/// `enumerate_dxgi_adapters` via `IDXGIFactory1::EnumAdapters1` +
/// `IDXGIAdapter1::GetDesc1`. The `DedicatedVideoMemory` field is
/// `SIZE_T` (uint64 on x64) so discrete cards of any size report
/// accurately, unlike the WMI `AdapterRAM` uint32 cap or the CIM
/// subprocess round-trip. Used by the Windows detection path as the
/// primary probe, with CIM + WMI kept as fallbacks.
#[cfg(target_os = "windows")]
#[derive(Debug, Clone)]
struct DxgiAdapter {
    name: String,
    /// PCI vendor ID — 0x10DE NVIDIA, 0x1002 AMD, 0x8086 Intel,
    /// 0x1414 Microsoft Basic Render Driver (software).
    vendor_id: u32,
    dedicated_video_memory: u64,
    shared_system_memory: u64,
    is_software: bool,
}

/// Enumerate all visible GPU adapters via DXGI. Runs in-process
/// through the `windows` crate's COM bindings — ~10 µs cold vs the
/// 100-500 ms `Get-CimInstance` subprocess. Returns `None` only if
/// the DXGI factory itself fails to create (driverless host or
/// headless container); the caller's CIM / WMI fallbacks cover that.
/// BUG-8 in `docs/wiki/subsystems/ollama_balancer.md`.
#[cfg(target_os = "windows")]
fn enumerate_dxgi_adapters() -> Option<Vec<DxgiAdapter>> {
    use windows::Win32::Graphics::Dxgi::{
        CreateDXGIFactory1, IDXGIAdapter1, IDXGIFactory1, DXGI_ADAPTER_FLAG,
        DXGI_ADAPTER_FLAG_SOFTWARE,
    };

    // SAFETY: `CreateDXGIFactory1` is a COM entrypoint; windows-rs
    // wraps the HRESULT into a Result and the returned interface
    // pointer is RAII-managed (Drop calls Release). On driverless
    // hosts this fails with `DXGI_ERROR_NOT_FOUND` and we propagate
    // None so the caller falls back to CIM / WMI.
    let factory: IDXGIFactory1 = match unsafe { CreateDXGIFactory1::<IDXGIFactory1>() } {
        Ok(f) => f,
        Err(e) => {
            debug!(
                target: "kit::ollama::balancer",
                error = %e,
                "CreateDXGIFactory1 failed; falling back to CIM / WMI"
            );
            return None;
        }
    };

    let mut adapters = Vec::new();
    let mut i: u32 = 0;
    loop {
        // SAFETY: `EnumAdapters1` returns `DXGI_ERROR_NOT_FOUND` to
        // signal "no more adapters" — we treat any Err as the end of
        // iteration. The returned `IDXGIAdapter1` is RAII-managed.
        let adapter: IDXGIAdapter1 = match unsafe { factory.EnumAdapters1(i) } {
            Ok(a) => a,
            Err(_) => break,
        };
        // SAFETY: `GetDesc1` writes into a caller-provided struct on
        // the stack (we pass `&mut desc`). Returns HRESULT wrapped as
        // Result. The returned `DXGI_ADAPTER_DESC1` contains `[u16; 128]`
        // UTF-16 description buffer, vendor/device IDs, memory counts.
        if let Ok(desc) = unsafe { adapter.GetDesc1() } {
            let name_end = desc
                .Description
                .iter()
                .position(|&c| c == 0)
                .unwrap_or(desc.Description.len());
            let name = String::from_utf16_lossy(&desc.Description[..name_end])
                .trim()
                .to_string();
            let flags = DXGI_ADAPTER_FLAG(desc.Flags as i32);
            let is_software = (flags.0 & DXGI_ADAPTER_FLAG_SOFTWARE.0) != 0;
            adapters.push(DxgiAdapter {
                name,
                vendor_id: desc.VendorId,
                dedicated_video_memory: desc.DedicatedVideoMemory as u64,
                shared_system_memory: desc.SharedSystemMemory as u64,
                is_software,
            });
        }
        i += 1;
    }
    if adapters.is_empty() {
        None
    } else {
        Some(adapters)
    }
}

#[cfg(target_os = "windows")]
const PCI_VENDOR_NVIDIA: u32 = 0x10DE;
#[cfg(target_os = "windows")]
const PCI_VENDOR_AMD: u32 = 0x1002;
#[cfg(target_os = "windows")]
const PCI_VENDOR_INTEL: u32 = 0x8086;

/// Discrete-GPU VRAM detection via DXGI — primary Windows probe.
/// Returns the max `DedicatedVideoMemory` across NVIDIA / AMD
/// discrete adapters, filtering out software rasterizers.
#[cfg(target_os = "windows")]
fn probe_discrete_gpu_dxgi() -> Option<u64> {
    enumerate_dxgi_adapters()?
        .iter()
        .filter(|a| !a.is_software)
        .filter(|a| a.vendor_id == PCI_VENDOR_NVIDIA || a.vendor_id == PCI_VENDOR_AMD)
        .filter(|a| a.dedicated_video_memory > 0)
        .map(|a| a.dedicated_video_memory)
        .max()
}

/// Intel iGPU detection via DXGI. Intel integrated parts usually
/// report `DedicatedVideoMemory = 128 MB` (carve-out) while
/// `SharedSystemMemory` is the real available budget. Prefer the
/// larger of the two, matching the shared-memory balancer semantics.
#[cfg(target_os = "windows")]
fn probe_intel_igpu_dxgi() -> Option<u64> {
    enumerate_dxgi_adapters()?
        .iter()
        .filter(|a| !a.is_software && a.vendor_id == PCI_VENDOR_INTEL)
        .map(|a| a.dedicated_video_memory.max(a.shared_system_memory))
        .filter(|&v| v > 0)
        .max()
}

/// Count DXGI-visible discrete GPUs (NVIDIA or AMD). Used by
/// `detect_vram`'s Windows branch to populate
/// `HardwareSpecs.gpu_count` so the balancer can emit
/// `split_mode=Row` on multi-GPU rigs. BUG-9.
#[cfg(target_os = "windows")]
fn probe_discrete_gpu_count_dxgi() -> u32 {
    enumerate_dxgi_adapters()
        .map(|adapters| {
            adapters
                .iter()
                .filter(|a| !a.is_software)
                .filter(|a| a.vendor_id == PCI_VENDOR_NVIDIA || a.vendor_id == PCI_VENDOR_AMD)
                .filter(|a| a.dedicated_video_memory > 0)
                .count() as u32
        })
        .unwrap_or(0)
}

/// One row of `Get-CimInstance Win32_VideoController` output. Used by
/// the CIM-based probes below as the modern replacement for the
/// `wmic` subprocess path. CIM exposes `DedicatedVideoMemory` as a
/// uint64 (vs `wmic`'s `AdapterRAM` uint32 — truncated at 4 GiB),
/// which matters for every discrete GPU ≥ 4 GB.
#[cfg(target_os = "windows")]
#[derive(Debug, Clone)]
struct CimVideoController {
    name: String,
    /// `AdapterRAM` field — uint32, capped at 4 GiB. Kept as the
    /// fallback when `DedicatedVideoMemory` is zero (shared-memory
    /// iGPUs with no dedicated VRAM).
    adapter_ram: u64,
    /// `DedicatedVideoMemory` field — uint64, the accurate figure
    /// for discrete GPUs. Zero on Intel / AMD iGPUs that don't carve
    /// out a dedicated block.
    dedicated_vram: u64,
}

/// Windows 11 23H2+ ships without `wmic.exe` by default, so the
/// `probe_discrete_gpu_windows_wmi` + `probe_intel_igpu_windows`
/// paths below silently fail on fresh installs. This function uses
/// PowerShell's `Get-CimInstance` — the officially-supported WMI
/// replacement, present on every Windows version since PS 3.0 — and
/// emits tab-separated values so no CSV-quoting parser is required.
///
/// BUG-8 in `docs/wiki/subsystems/ollama_balancer.md`. Uses
/// `DedicatedVideoMemory` (uint64) as the primary reading with
/// `AdapterRAM` (uint32) as fallback for shared-memory iGPUs. Cached
/// behind the same `OnceLock` in `discover_hardware` as the WMI
/// path — one subprocess per process lifetime.
#[cfg(target_os = "windows")]
fn probe_via_powershell_cim() -> Option<Vec<CimVideoController>> {
    let output = run_command_with_timeout(
        "powershell",
        &[
            "-NoProfile",
            "-NonInteractive",
            "-WindowStyle",
            "Hidden",
            "-Command",
            // Tab-separated output sidesteps CSV-quoting edge cases
            // (commas in device names) and parses in five lines of
            // Rust below. Force `[uint64]` cast on the numeric fields
            // so `AdapterRAM` on large cards doesn't stringify to a
            // scientific-notation form.
            "Get-CimInstance Win32_VideoController | \
             ForEach-Object { \
                 \"$($_.Name)`t$([uint64]($_.AdapterRAM))`t$([uint64]($_.DedicatedVideoMemory))\" \
             }",
        ],
    )?;
    if !output.status.success() {
        return None;
    }
    let stdout = String::from_utf8_lossy(&output.stdout);
    let mut rows = Vec::new();
    for line in stdout.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let parts: Vec<&str> = trimmed.splitn(3, '\t').collect();
        if parts.len() < 3 {
            continue;
        }
        let name = parts[0].trim().to_string();
        let adapter_ram = parts[1].trim().parse::<u64>().unwrap_or(0);
        let dedicated_vram = parts[2].trim().parse::<u64>().unwrap_or(0);
        if name.is_empty() {
            continue;
        }
        rows.push(CimVideoController {
            name,
            adapter_ram,
            dedicated_vram,
        });
    }
    if rows.is_empty() {
        None
    } else {
        Some(rows)
    }
}

/// Discrete GPU detection via PowerShell CIM — modern replacement for
/// the `wmic`-based `probe_discrete_gpu_windows_wmi` (which doesn't
/// exist on Win11 23H2+). Uses `DedicatedVideoMemory` (uint64) so
/// cards ≥ 4 GiB aren't truncated. BUG-8.
#[cfg(target_os = "windows")]
fn probe_discrete_gpu_windows_cim() -> Option<u64> {
    let rows = probe_via_powershell_cim()?;
    let mut max_discrete: u64 = 0;
    for row in &rows {
        let lower = row.name.to_lowercase();
        let is_nvidia = lower.contains("nvidia")
            || lower.contains("geforce")
            || lower.contains("quadro")
            || lower.contains("tesla");
        let is_amd_discrete = lower.contains("radeon")
            && !lower.contains("radeon graphics")
            && !lower.contains("radeon(tm) graphics");
        if !(is_nvidia || is_amd_discrete) {
            continue;
        }
        // Prefer DedicatedVideoMemory (uint64) over AdapterRAM (uint32).
        let bytes = if row.dedicated_vram > 0 {
            row.dedicated_vram
        } else {
            row.adapter_ram
        };
        if bytes > max_discrete {
            max_discrete = bytes;
        }
    }
    if max_discrete > 0 {
        Some(max_discrete)
    } else {
        None
    }
}

/// Intel iGPU detection via PowerShell CIM — mirror of
/// `probe_discrete_gpu_windows_cim` for the shared-memory branch.
/// `DedicatedVideoMemory` is usually 0 on Intel integrated parts;
/// we fall back to `AdapterRAM` for the reading in that case.
/// BUG-8.
#[cfg(target_os = "windows")]
fn probe_intel_igpu_windows_cim() -> Option<u64> {
    let rows = probe_via_powershell_cim()?;
    let mut max_intel: u64 = 0;
    for row in &rows {
        let lower = row.name.to_lowercase();
        if !lower.contains("intel") {
            continue;
        }
        let bytes = if row.dedicated_vram > 0 {
            row.dedicated_vram
        } else {
            row.adapter_ram
        };
        if bytes > max_intel {
            max_intel = bytes;
        }
    }
    if max_intel > 0 {
        Some(max_intel)
    } else {
        None
    }
}

#[cfg(target_os = "windows")]
fn probe_discrete_gpu_windows_wmi() -> Option<u64> {
    let output = run_command_with_timeout(
        "wmic",
        &[
            "path",
            "Win32_VideoController",
            "get",
            "Name,AdapterRAM",
            "/format:csv",
        ],
    )?;
    if !output.status.success() {
        return None;
    }
    let stdout = String::from_utf8_lossy(&output.stdout);
    let mut max_discrete: u64 = 0;
    for line in stdout.lines() {
        let lower = line.to_lowercase();
        let is_nvidia = lower.contains("nvidia")
            || lower.contains("geforce")
            || lower.contains("quadro")
            || lower.contains("tesla");
        // AMD discrete match excludes the "Radeon Graphics" APU
        // integrated variant — that one is shared-memory and
        // should go through the iGPU branch, not here.
        let is_amd_discrete = lower.contains("radeon")
            && !lower.contains("radeon graphics")
            && !lower.contains("radeon(tm) graphics");
        if !(is_nvidia || is_amd_discrete) {
            continue;
        }
        let cols: Vec<&str> = line.split(',').collect();
        for col in &cols {
            if let Ok(ram) = col.trim().parse::<u64>() {
                if ram > max_discrete {
                    max_discrete = ram;
                }
            }
        }
    }
    if max_discrete > 0 {
        Some(max_discrete)
    } else {
        None
    }
}

/// Windows-only: detect Intel integrated GPU via WMI. Shared-memory
/// GPUs report AdapterRAM which is typically half of system RAM,
/// capped at 4 GB (uint32 field). We take it as-is and let the
/// balancer's layer math handle the cap.
#[cfg(target_os = "windows")]
fn probe_intel_igpu_windows() -> Option<u64> {
    let output = run_command_with_timeout(
        "wmic",
        &[
            "path",
            "Win32_VideoController",
            "get",
            "Name,AdapterRAM",
            "/format:csv",
        ],
    )?;
    if !output.status.success() {
        return None;
    }
    let stdout = String::from_utf8_lossy(&output.stdout);
    // CSV format: Node,AdapterRAM,Name
    // Look for "Intel" in the Name column, parse AdapterRAM.
    let mut max_intel: u64 = 0;
    for line in stdout.lines() {
        let lower = line.to_lowercase();
        if lower.contains("intel") {
            let cols: Vec<&str> = line.split(',').collect();
            // AdapterRAM is typically column 1 (after Node)
            for col in &cols {
                if let Ok(ram) = col.trim().parse::<u64>() {
                    if ram > max_intel {
                        max_intel = ram;
                    }
                }
            }
        }
    }
    if max_intel > 0 {
        Some(max_intel)
    } else {
        None
    }
}

/// Spawn a subprocess and reap it within `PROBE_TIMEOUT`. Returns
/// `None` on spawn failure, on the deadline tripping, or on any I/O
/// error reading the child's output. Intentionally swallows errors —
/// the caller treats `None` as "this backend isn't available, try the
/// next one".
///
/// The thread-based implementation isn't free (one OS thread per
/// failed probe), but it only runs at most a handful of times per
/// process lifetime thanks to `HARDWARE_CACHE`.
fn run_command_with_timeout(program: &str, args: &[&str]) -> Option<std::process::Output> {
    let program = program.to_string();
    let args: Vec<String> = args.iter().map(|s| s.to_string()).collect();
    run_with_timeout(
        move || {
            let mut cmd = Command::new(program);
            cmd.args(&args)
                .stdin(Stdio::null())
                .stdout(Stdio::piped())
                .stderr(Stdio::null());
            // On Windows, suppress the brief console-window flash that
            // `Command::spawn` causes by default. Without this, every
            // hardware probe (nvidia-smi / rocm-smi / vulkaninfo / ...)
            // pops a black cmd window for ~50 ms next to the Wails app.
            // CREATE_NO_WINDOW = 0x08000000 (winbase.h).
            #[cfg(target_os = "windows")]
            {
                use std::os::windows::process::CommandExt;
                cmd.creation_flags(0x0800_0000);
            }
            cmd.output().ok()
        },
        PROBE_TIMEOUT,
    )
    .flatten()
}

/// Run `f` in a worker thread and return its result if it finishes
/// within `timeout`. Returns `None` if the worker is still running
/// when the deadline hits. The worker thread is intentionally
/// detached on timeout — killing a thread mid-syscall isn't safe in
/// std Rust, so we let it linger and leak its few bytes. Since the
/// caller is `discover_hardware` which only runs once, the worst
/// case is one leaked thread per process lifetime.
fn run_with_timeout<T, F>(f: F, timeout: Duration) -> Option<T>
where
    T: Send + 'static,
    F: FnOnce() -> T + Send + 'static,
{
    let (tx, rx) = mpsc::sync_channel(1);
    thread::spawn(move || {
        let _ = tx.send(f());
    });
    rx.recv_timeout(timeout).ok()
}

// ─────────────────────────────────────────────────────────────────────────────
// Math
// ─────────────────────────────────────────────────────────────────────────────

/// Compute `num_gpu` for a model that's about to be loaded. The
/// caller passes the GGUF metadata, the on-disk size of the model
/// blob, and the resolved `num_ctx` (the context length the chat
/// session is going to use — needed for KV-cache estimation).
///
/// Return values:
///   - `Some(-1)` — "all layers fit, load everything to GPU"
///   - `Some(N)` — "load exactly N layers to GPU, rest on CPU"
///   - `Some(0)` — "no GPU offload; pure CPU inference"
///   - `None`  — "I have no opinion; let llama.cpp decide"
///     Returned when block_count is missing AND VRAM is also unknown
///     so the caller falls through to upstream defaults.
pub fn calculate_optimal_layer_count(
    metadata: &GgufMetadata,
    model_size_bytes: u64,
    num_ctx: u32,
) -> Option<i32> {
    let specs = discover_hardware();
    calculate_optimal_layer_count_with_specs(&specs, metadata, model_size_bytes, num_ctx)
}

/// Pure-math core, separated from hardware detection so the unit
/// tests can drive it with synthetic `HardwareSpecs` instead of
/// shelling out to nvidia-smi at test time.
pub fn calculate_optimal_layer_count_with_specs(
    specs: &HardwareSpecs,
    metadata: &GgufMetadata,
    model_size_bytes: u64,
    num_ctx: u32,
) -> Option<i32> {
    let vram_reserve = vram_reserve_bytes(specs);

    // No VRAM detected and no model layout to reason about → bail.
    if specs.total_vram == 0 && metadata.block_count().is_none() {
        warn!(
            target: "kit::ollama::balancer",
            "no VRAM detected and no block_count in GGUF — yielding to upstream defaults"
        );
        return None;
    }

    // No VRAM detected → CPU mode is the only safe choice. Don't
    // confuse llama.cpp by pretending we know better.
    if specs.total_vram == 0 {
        warn!(
            target: "kit::ollama::balancer",
            free_ram_gb = specs.free_system_ram as f64 / 1e9,
            "no GPU detected — forcing CPU-only mode (num_gpu = 0)"
        );
        return Some(0);
    }
    let usable_vram = specs.total_vram.saturating_sub(vram_reserve);
    if usable_vram == 0 {
        warn!(
            target: "kit::ollama::balancer",
            total_vram_gb = specs.total_vram as f64 / 1e9,
            reserve_mb = vram_reserve / (1024 * 1024),
            "VRAM smaller than OS reserve — forcing CPU mode"
        );
        return Some(0);
    }

    // Estimate KV cache for this context length.
    let kv_estimate = estimate_kv_cache_bytes(metadata, num_ctx);
    let usable_after_kv = usable_vram.saturating_sub(kv_estimate);

    debug!(
        target: "kit::ollama::balancer",
        usable_vram_gb = usable_vram as f64 / 1e9,
        kv_cache_mb = kv_estimate / (1024 * 1024),
        model_size_gb = model_size_bytes as f64 / 1e9,
        n_ctx = num_ctx,
        "balancer: VRAM budget after OS reserve + KV cache"
    );

    // Whole model fits comfortably → load everything.
    if model_size_bytes > 0 && model_size_bytes <= usable_after_kv {
        return Some(-1);
    }

    // KV cache itself ate the budget. We'd be putting layers on the
    // GPU only to evict them once context fills up — pointless.
    if usable_after_kv == 0 {
        warn!(
            target: "kit::ollama::balancer",
            n_ctx = num_ctx,
            "KV cache estimate fills the entire VRAM budget — falling back to CPU"
        );
        return Some(0);
    }

    // Need to split. We need block_count to compute bytes_per_layer.
    let Some(block_count) = metadata.block_count() else {
        warn!(
            target: "kit::ollama::balancer",
            "GGUF has no block_count — can't split safely, forcing CPU mode"
        );
        return Some(0);
    };
    if block_count == 0 {
        return Some(0);
    }

    let bytes_per_layer = model_size_bytes / block_count;
    if bytes_per_layer == 0 {
        return Some(0);
    }

    let fit_layers = (usable_after_kv / bytes_per_layer) as i32;

    // If we can't even fit one layer, see if the whole model fits in
    // RAM. If yes, pure CPU mode is faster than a single-layer split
    // (no PCIe round-trip per token). If no, the user is in trouble
    // anyway — log it and keep `Some(0)` so llama.cpp at least mmaps
    // the weights from disk.
    if fit_layers <= 0 {
        if model_size_bytes <= specs.free_system_ram {
            debug!(
                target: "kit::ollama::balancer",
                "GPU too small to host even one layer; model fits in RAM, going CPU-only"
            );
        } else {
            warn!(
                target: "kit::ollama::balancer",
                model_size_gb = model_size_bytes as f64 / 1e9,
                free_ram_gb = specs.free_system_ram as f64 / 1e9,
                "model larger than both VRAM and free RAM — expect heavy disk I/O"
            );
        }
        return Some(0);
    }

    debug!(
        target: "kit::ollama::balancer",
        layers = fit_layers,
        of = block_count,
        "balancer: split decision"
    );
    Some(fit_layers)
}

/// Estimate total KV cache in bytes for a given context length.
///
/// Delegates to `kv_bytes_per_token` (which is hybrid-SSM aware —
/// it reads the per-layer `attention.head_count_kv` array when
/// present and sums kv-heads only across the attention layers)
/// and multiplies by `num_ctx`. Pre-refactor this function ran
/// its OWN flat formula over the scalar `attention.head_count_kv`
/// value, which Qwen3.5-style hybrids don't publish as a scalar
/// (they publish an array) so the `unwrap_or(n_heads)` fallback
/// kicked in and estimated every layer as full-attention KV. On
/// the layer-fit code path (the only caller) that 3× over-estimate
/// pushed layers off the GPU unnecessarily — the ctx-budget path
/// in `compute_hardware_profile_with_specs` already used
/// `kv_bytes_per_token`, so the two sites disagreed on how big KV
/// actually is. Consolidating lets the hybrid-aware math drive
/// both decisions.
///
/// Returns 0 on degenerate metadata (no block_count / embedding /
/// heads / zero num_ctx) — the caller gates on `kv_estimate == 0`
/// to short-circuit, so this matches the old behaviour.
fn estimate_kv_cache_bytes(metadata: &GgufMetadata, num_ctx: u32) -> u64 {
    if num_ctx == 0 {
        return 0;
    }
    kv_bytes_per_token(metadata).saturating_mul(num_ctx as u64)
}

/// VRAM reserve — memory kept aside for the OS / compositor /
/// driver overhead that the model cannot use. `KIT_VRAM_RESERVE_MB`
/// overrides everything else; otherwise the reserve depends on the
/// VRAM source:
///
///   * `IntelShared` — aggressive 1 GB reserve. Intel iGPU VRAM is
///     system RAM carved out dynamically; driver allocates and
///     releases on demand. If we fill the "VRAM" budget, the iGPU
///     starts evicting surface/compositor buffers that the OS
///     needs, causing system-wide thrashing. Leaving 1 GB
///     breathing room prevents this.
///
///   * `AppleUnified` — minimal 512 MB reserve. Apple's MPS
///     allocator handles eviction gracefully and the GPU ring
///     buffers are small; no thrashing risk.
///
///   * Discrete GPUs (`NvidiaSmi` / `RocmSmi` / `Vulkan`) — 512 MB
///     reserve for driver context + window compositor. Enough on
///     modern drivers without being wasteful.
///
///   * `None` — 0. No VRAM to reserve from.
fn vram_reserve_bytes(specs: &HardwareSpecs) -> u64 {
    if let Some(mb) = std::env::var("KIT_VRAM_RESERVE_MB")
        .ok()
        .and_then(|s| s.trim().parse::<u64>().ok())
    {
        // Saturating mul so a power-user who sets something silly
        // (`KIT_VRAM_RESERVE_MB=99999999999999`) gets a capped
        // `u64::MAX` reserve rather than a wrapping-overflow to
        // garbage. Downstream `saturating_sub` against total_vram
        // then clamps to 0 and the balancer falls back to CPU
        // mode — noisy but not UB.
        return mb.saturating_mul(1024 * 1024);
    }
    match specs.vram_source {
        VramSource::IntelShared => 1024 * 1024 * 1024, // 1 GB
        VramSource::None => 0,
        _ => DEFAULT_VRAM_RESERVE_BYTES, // 512 MB default
    }
}

/// Read a u32-valued env override for a balancer parameter.
/// Returns `Some(n)` only when the env var is both set AND parses
/// cleanly to u32. Emits a WARN-level log on success so the
/// operator sees the override in effect — silent overrides cause
/// long debugging sessions when the auto-balancer appears
/// "broken" but is in fact honouring an env var the operator
/// forgot they set.
/// Per-process announcement ledger. Each `(key, value)` pair we've
/// already WARN'd about goes in here so subsequent calls with the
/// same pair emit DEBUG instead — operators set an env override
/// once at session start and then run 50+ chat turns, and the
/// first pattern flooded `kit.jsonl` with the same WARN line once
/// per turn per set variable. First occurrence still WARNs so the
/// operator sees the override was picked up; subsequent occurrences
/// drop to DEBUG.
fn announce_env_override_once(key: &str, value: &str) {
    use std::collections::HashSet;
    use std::sync::{Mutex, OnceLock};
    static ANNOUNCED: OnceLock<Mutex<HashSet<String>>> = OnceLock::new();
    let set = ANNOUNCED.get_or_init(|| Mutex::new(HashSet::new()));
    let mut guard = set.lock().unwrap_or_else(|e| e.into_inner());
    let token = format!("{key}={value}");
    if guard.insert(token) {
        warn!(
            target: "kit::ollama::balancer",
            key = %key,
            value = %value,
            "env override applied — auto-balancer result for this field is ignored"
        );
    } else {
        debug!(
            target: "kit::ollama::balancer",
            key = %key,
            value = %value,
            "env override still active (WARN logged on first occurrence)"
        );
    }
}

fn env_override_u32(key: &str) -> Option<u32> {
    let raw = std::env::var(key).ok()?;
    let value: u32 = raw.trim().parse().ok()?;
    announce_env_override_once(key, &value.to_string());
    Some(value)
}

/// Same as `env_override_u32` but for signed integer parameters —
/// currently only `KIT_NUM_GPU_LAYERS` (which accepts `-1` for
/// "all layers on GPU", matching the llama.cpp convention).
fn env_override_i32(key: &str) -> Option<i32> {
    let raw = std::env::var(key).ok()?;
    let value: i32 = raw.trim().parse().ok()?;
    announce_env_override_once(key, &value.to_string());
    Some(value)
}

/// Name of the GPU compute backend compiled into this binary, or
/// `"cpu"` when no accelerator feature is enabled. The string is
/// logged by the balancer so operators can tell at a glance whether
/// `num_gpu > 0` will actually offload tensors to a device or
/// silently fall back to CPU inference.
///
/// The balancer uses a mutually-exclusive precedence here because
/// llama-cpp-2's CUDA / Metal / SYCL / Vulkan features are mutually
/// exclusive at the C++ build layer — you pick one. If a future
/// config accidentally enables two, the Debug-log a warning and
/// reports the first match.
pub fn gpu_backend_compiled() -> &'static str {
    // Precedence: CUDA > Metal > SYCL > Vulkan > CPU. CUDA is the
    // fastest NVIDIA path, Metal the only Apple path, SYCL the native
    // Intel path, and Vulkan the broad fallback. On a misconfigured
    // build with multiple enabled, the reported backend matches the
    // order llama.cpp actually uses at runtime for a primary device
    // selection.
    #[cfg(feature = "gpu-cuda")]
    {
        return "cuda";
    }
    #[cfg(feature = "gpu-metal")]
    {
        return "metal";
    }
    #[cfg(feature = "gpu-sycl")]
    {
        return "sycl";
    }
    #[cfg(feature = "gpu-vulkan")]
    {
        return "vulkan";
    }
    #[cfg(not(any(
        feature = "gpu-cuda",
        feature = "gpu-metal",
        feature = "gpu-sycl",
        feature = "gpu-vulkan"
    )))]
    {
        "cpu"
    }
}

/// Read an env var and interpret its value as a boolean flag.
/// Accepts the common truthy spellings (`1` / `true` / `yes` /
/// `on`, case-insensitive, whitespace-tolerant). An absent var, a
/// falsy spelling, or an unparseable value all return `false` —
/// the conservative default for every `KIT_*` boolean we currently
/// gate on ("no by default, opt in explicitly").
///
/// Centralises the shape that was duplicated at each
/// `std::env::var(K).map_or(false, |v| v == "1")` call site —
/// three different sites pre-consolidation, three different
/// strictness profiles, only one of which accepted whitespace.
/// Now every `KIT_*` boolean follows the same rule.
pub fn env_truthy(key: &str) -> bool {
    std::env::var(key)
        .ok()
        .map(|v| {
            let trimmed = v.trim().to_ascii_lowercase();
            matches!(trimmed.as_str(), "1" | "true" | "yes" | "on")
        })
        .unwrap_or(false)
}

/// KV cache bytes-per-element, honouring `KIT_KV_BYTES_PER_ELEM`.
/// Only accepts 1 / 2 / 4 — any other value reverts to the default
/// with a loud warning so a typo doesn't silently break the
/// layer-fit math.
fn kv_bytes_per_elem() -> u64 {
    let Ok(raw) = std::env::var("KIT_KV_BYTES_PER_ELEM") else {
        return DEFAULT_KV_CACHE_BYTES_PER_ELEM;
    };
    match raw.trim().parse::<u64>() {
        Ok(n @ (1 | 2 | 4)) => n,
        _ => {
            // Once-per-(key, value) WARN — pre-fix this fired on
            // every call and kv_bytes_per_elem is invoked from 3
            // balancer sites per chat turn. A misconfigured
            // KIT_KV_BYTES_PER_ELEM=3 would flood kit.jsonl with
            // 3 identical WARN lines every turn. Same dedup
            // contract as `announce_env_override_once` uses for
            // the happy-path overrides.
            use std::collections::HashSet;
            use std::sync::{Mutex, OnceLock};
            static COMPLAINED: OnceLock<Mutex<HashSet<String>>> = OnceLock::new();
            let set = COMPLAINED.get_or_init(|| Mutex::new(HashSet::new()));
            let mut guard = set.lock().unwrap_or_else(|e| e.into_inner());
            if guard.insert(raw.clone()) {
                warn!(
                    target: "kit::ollama::balancer",
                    raw = %raw,
                    default = DEFAULT_KV_CACHE_BYTES_PER_ELEM,
                    "KIT_KV_BYTES_PER_ELEM must be 1/2/4 (fp8/fp16/fp32 or q8_0/f16/f32); \
                     falling back to default"
                );
            }
            DEFAULT_KV_CACHE_BYTES_PER_ELEM
        }
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// Tests
// ─────────────────────────────────────────────────────────────────────────────

#[cfg(test)]
#[allow(clippy::identity_op)]
// Test fixtures use `N * GB` arithmetic even when N == 1 so the
// series (1 * GB / 2 * GB / 4 * GB / 8 * GB / 16 * GB / 32 * GB)
// reads at a glance. Rewriting `1 * GB` to just `GB` would break the
// visual alignment of hardware-profile test cases.
mod tests {
    use super::*;
    use crate::llm::gguf::Value;
    use std::collections::BTreeMap;

    /// Synthetic GGUF metadata for tests. We don't need to construct
    /// a real file — the math path only reads via the public
    /// accessors, all of which are pure lookups.
    fn synthetic_metadata(
        arch: &str,
        block_count: Option<u64>,
        embedding: Option<u64>,
        n_heads: Option<u64>,
        n_kv_heads: Option<u64>,
    ) -> GgufMetadata {
        let mut kv: BTreeMap<String, Value> = BTreeMap::new();
        kv.insert(
            "general.architecture".to_string(),
            Value::String(arch.to_string()),
        );
        if let Some(bc) = block_count {
            kv.insert(format!("{arch}.block_count"), Value::U(bc));
        }
        if let Some(em) = embedding {
            kv.insert(format!("{arch}.embedding_length"), Value::U(em));
        }
        if let Some(h) = n_heads {
            kv.insert(format!("{arch}.attention.head_count"), Value::U(h));
        }
        if let Some(hkv) = n_kv_heads {
            kv.insert(format!("{arch}.attention.head_count_kv"), Value::U(hkv));
        }
        GgufMetadata {
            version: 3,
            tensor_count: 0,
            kv_count: kv.len() as u64,
            kv,
        }
    }

    fn specs(free_ram: u64, vram: u64) -> HardwareSpecs {
        HardwareSpecs {
            free_system_ram: free_ram,
            total_system_ram: free_ram + 4 * 1024 * 1024 * 1024, // assume 4GB used by OS
            total_vram: vram,
            vram_source: if vram == 0 {
                VramSource::None
            } else {
                VramSource::NvidiaSmi
            },
            physical_cores: 8,
            compute_cap: None,
            amd_gfx: None,
            gpu_count: if vram == 0 { 0 } else { 1 },
            perf_cores: 8,
            eff_cores: 0,
            metal_family: None,
            cpu_isa: CpuIsa::default(),
            on_battery: false,
        }
    }

    #[test]
    fn no_vram_no_block_count_yields_none() {
        // No GPU, no architecture info to reason about.
        let meta = synthetic_metadata("llama", None, None, None, None);
        let r = calculate_optimal_layer_count_with_specs(&specs(8 * GB, 0), &meta, GB, 2048);
        assert_eq!(r, None);
    }

    #[test]
    fn no_vram_with_metadata_forces_cpu() {
        // GPU absent but we know the model layout — forcing 0 is
        // safer than handing the decision back to llama.cpp which
        // might still try to grab a phantom GPU.
        let meta = synthetic_metadata("llama", Some(32), Some(4096), Some(32), Some(8));
        let r = calculate_optimal_layer_count_with_specs(&specs(64 * GB, 0), &meta, 4 * GB, 2048);
        assert_eq!(r, Some(0));
    }

    #[test]
    fn whole_model_fits_returns_minus_one() {
        // 8 GB VRAM, 4 GB model, tiny ctx → KV is small, model fits.
        let meta = synthetic_metadata("llama", Some(32), Some(4096), Some(32), Some(8));
        let r =
            calculate_optimal_layer_count_with_specs(&specs(16 * GB, 8 * GB), &meta, 4 * GB, 2048);
        assert_eq!(r, Some(-1));
    }

    #[test]
    fn model_just_barely_fits_returns_minus_one() {
        // 8 GB VRAM minus 512 MB reserve = 7.5 GB. Model 7 GB. KV
        // small. Should return -1 (whole model fits).
        let meta = synthetic_metadata("llama", Some(32), Some(4096), Some(32), Some(8));
        let r =
            calculate_optimal_layer_count_with_specs(&specs(16 * GB, 8 * GB), &meta, 7 * GB, 2048);
        assert_eq!(r, Some(-1));
    }

    #[test]
    fn model_overflow_splits_proportionally() {
        // 6 GB VRAM, 12 GB model, 32 layers → 0.375 GB per layer
        // budget after reserve+KV is small → ~12-15 layers depending
        // on KV. Just assert it's positive and < block_count.
        let meta = synthetic_metadata("llama", Some(32), Some(4096), Some(32), Some(8));
        let r =
            calculate_optimal_layer_count_with_specs(&specs(32 * GB, 6 * GB), &meta, 12 * GB, 2048)
                .unwrap();
        assert!(r > 0 && r < 32, "expected partial split, got {r}");
    }

    #[test]
    fn block_count_zero_returns_zero() {
        let meta = synthetic_metadata("llama", Some(0), Some(4096), Some(32), Some(8));
        let r =
            calculate_optimal_layer_count_with_specs(&specs(8 * GB, 6 * GB), &meta, 8 * GB, 2048);
        assert_eq!(r, Some(0));
    }

    #[test]
    fn vram_smaller_than_reserve_forces_cpu() {
        // 256 MB VRAM (some onboard chip), 512 MB reserve → 0 budget.
        let meta = synthetic_metadata("llama", Some(32), Some(4096), Some(32), Some(8));
        let r =
            calculate_optimal_layer_count_with_specs(&specs(8 * GB, 256 * MB), &meta, 4 * GB, 2048);
        assert_eq!(r, Some(0));
    }

    #[test]
    fn huge_context_kv_eats_budget_falls_to_cpu() {
        // Tiny VRAM (~700 MB usable after reserve) + huge ctx → KV
        // estimate dwarfs model layers → CPU.
        let meta = synthetic_metadata("llama", Some(32), Some(4096), Some(32), Some(8));
        let r = calculate_optimal_layer_count_with_specs(
            &specs(8 * GB, GB + 200 * MB),
            &meta,
            4 * GB,
            128_000, // 128k context
        );
        assert_eq!(r, Some(0));
    }

    #[test]
    fn missing_block_count_with_vram_forces_cpu() {
        // GPU present, model layout incomplete → can't split, but
        // we DO have VRAM info. Forcing CPU is safer than upstream
        // defaults that might try to allocate everything.
        let meta = synthetic_metadata("llama", None, Some(4096), Some(32), Some(8));
        let r =
            calculate_optimal_layer_count_with_specs(&specs(16 * GB, 8 * GB), &meta, 4 * GB, 2048);
        // Whole model fits in usable_vram (8 GB - 0.5 GB reserve = 7.5 GB > 4 GB)
        // so the early -1 path triggers BEFORE block_count is consulted.
        assert_eq!(r, Some(-1));
    }

    #[test]
    fn split_with_no_block_count_falls_to_cpu() {
        // Model bigger than VRAM AND no block_count to split with.
        let meta = synthetic_metadata("llama", None, Some(4096), Some(32), Some(8));
        let r =
            calculate_optimal_layer_count_with_specs(&specs(16 * GB, 4 * GB), &meta, 12 * GB, 2048);
        assert_eq!(r, Some(0));
    }

    #[test]
    fn kv_cache_estimate_zero_when_metadata_missing() {
        let meta = synthetic_metadata("llama", None, None, None, None);
        assert_eq!(estimate_kv_cache_bytes(&meta, 4096), 0);
    }

    #[test]
    fn kv_cache_estimate_uses_gqa_when_present() {
        // Same env-isolation rationale as the fallback-variant
        // test below — `KIT_KV_BYTES_PER_ELEM` leaked from sibling
        // tests pushes the estimate above the 350 MB ceiling.
        let _g = test_env_guard();

        // Llama-3 8B: 32 layers, 4096 emb, 32 attention heads, 8 KV heads.
        // head_dim = 4096/32 = 128
        // KV per token = 2 * 32 * 8 * 128 * 1 = 65536 bytes per token
        //   (bytes_per_elem = 1 because DEFAULT_KV_CACHE_BYTES_PER_ELEM
        //    tracks the engine's Q8_0 KV cache, not fp16)
        // ctx 4096 → ~256 MB
        let meta = synthetic_metadata("llama", Some(32), Some(4096), Some(32), Some(8));
        let kv = estimate_kv_cache_bytes(&meta, 4096);
        // Order of magnitude: should be in the 200-350 MB range.
        assert!(
            kv > 200 * MB && kv < 350 * MB,
            "GQA KV estimate out of expected range: {} MB",
            kv / MB
        );
    }

    #[test]
    fn engine_still_uses_kv_q8_0_assumed_by_balancer() {
        // Drift-lock: `DEFAULT_KV_CACHE_BYTES_PER_ELEM = 1` assumes
        // that both primary and draft contexts support Q8_0
        // KV cache type (1 byte per element) in llama-cpp-rs. If
        // engine.rs drops Q8_0 support, the balancer math will be invalid.
        let src = std::fs::read_to_string("src/llm/engine.rs")
            .expect("read engine.rs")
            .replace("\r\n", "\n");
        assert!(
            src.contains("KvCacheType::Q8_0"),
            "engine must support KvCacheType::Q8_0 for the balancer's DEFAULT_KV_CACHE_BYTES_PER_ELEM=1 math to be valid"
        );
    }

    #[test]
    fn kv_cache_estimate_falls_back_to_full_when_no_gqa_key() {
        // Isolate from `KIT_KV_BYTES_PER_ELEM` / `KIT_VRAM_RESERVE_MB`
        // that neighbouring tests set — the ratio here is invariant
        // under bytes-per-elem, but the assertion window (`kv <=
        // kv_gqa * 5`) tightens or loosens depending on the constant,
        // and a stale env var from a sibling test was dropping the
        // fallback estimate above the window. Guard clears them.
        let _g = test_env_guard();

        // Same model but without `head_count_kv` → fall back to all
        // heads being KV heads → 4× larger estimate.
        let meta = synthetic_metadata("llama", Some(32), Some(4096), Some(32), None);
        let kv = estimate_kv_cache_bytes(&meta, 4096);
        let kv_gqa = estimate_kv_cache_bytes(
            &synthetic_metadata("llama", Some(32), Some(4096), Some(32), Some(8)),
            4096,
        );
        // 32/8 = 4× more without GQA
        assert!(
            kv >= kv_gqa * 3 && kv <= kv_gqa * 5,
            "expected ~4x larger fallback ({kv}) vs gqa ({kv_gqa})"
        );
    }


    #[test]
    fn kv_bytes_per_token_matches_estimate_kv_formula_at_1_token() {
        // Same env-isolation as the other kv_cache_estimate tests —
        // `KIT_KV_BYTES_PER_ELEM` leaked from a sibling flakes the
        // exact-math assertion further down the test body.
        let _g = test_env_guard();
        // Drift-lock pinning the relationship between the
        // per-token accessor and the full estimate:
        //   kv_bytes_per_token(meta) * num_ctx == estimate_kv_cache_bytes(meta, num_ctx)
        // — when the metadata doesn't publish a per-layer
        // head_count_kv array (i.e. uniform attention, not
        // hybrid). Both functions must use the same math,
        // otherwise the balancer's context-ceiling calculation
        // disagrees with its total-KV estimate and the two
        // diverge on the same hardware.
        //
        // Uses Llama-3 8B shapes because they're the most
        // common non-hybrid test fixture in this file.
        let meta = synthetic_metadata("llama", Some(32), Some(4096), Some(32), Some(8));
        let per_token = kv_bytes_per_token(&meta);
        // Non-zero for a well-formed model.
        assert!(
            per_token > 0,
            "kv_bytes_per_token returned 0 on valid Llama-3 shape"
        );
        // Exact math: 2 * 32 * 8 * 128 * 1 = 65536 bytes/token.
        assert_eq!(
            per_token, 65536,
            "kv_bytes_per_token(llama3-8b) expected 65536, got {per_token}"
        );
        // And the full estimate is a clean multiple of the per-token value.
        let num_ctx = 4096;
        let total = estimate_kv_cache_bytes(&meta, num_ctx);
        assert_eq!(
            total,
            per_token * num_ctx as u64,
            "estimate_kv_cache_bytes ≠ kv_bytes_per_token × num_ctx on uniform-attention model"
        );
    }

    #[test]
    fn kv_fixed_state_bytes_returns_zero_on_pure_attention_arch() {
        // Pure-attention models (llama / mistral / phi / gemma)
        // have NO state-space layers, so their GGUF metadata
        // doesn't carry `ssm.state_size` / `ssm.inner_size` /
        // `ssm.conv_kernel` keys. `kv_fixed_state_bytes` must
        // return 0 — the balancer's total-KV math uses the
        // scalar per-token × num_ctx branch alone on these
        // models. A future refactor that made this default to
        // a non-zero placeholder would shift every
        // non-hybrid model's layer budget downward.
        let meta = synthetic_metadata("llama", Some(32), Some(4096), Some(32), Some(8));
        assert_eq!(
            kv_fixed_state_bytes(&meta),
            0,
            "pure-attention Llama must have zero SSM fixed-state bytes"
        );
        // Even more minimal: no dims at all.
        let empty = synthetic_metadata("llama", None, None, None, None);
        assert_eq!(kv_fixed_state_bytes(&empty), 0);
    }

    /// Build a GGUF metadata fixture for a hybrid SSM+attention
    /// architecture (Qwen3.5 / Jamba / Zamba). `kv_heads_per_layer`
    /// is written as a GGUF ARRAY under
    /// `<arch>.attention.head_count_kv` — every zero entry marks an
    /// SSM layer, every non-zero entry an attention layer. SSM
    /// hyperparams are written under `<arch>.ssm.*`.
    fn synthetic_hybrid_metadata(
        arch: &str,
        embedding: u64,
        n_heads: u64,
        kv_heads_per_layer: &[u64],
        d_state: u64,
        d_inner: u64,
        conv_kernel: u64,
    ) -> GgufMetadata {
        let mut kv: BTreeMap<String, Value> = BTreeMap::new();
        kv.insert(
            "general.architecture".to_string(),
            Value::String(arch.to_string()),
        );
        kv.insert(
            format!("{arch}.block_count"),
            Value::U(kv_heads_per_layer.len() as u64),
        );
        kv.insert(format!("{arch}.embedding_length"), Value::U(embedding));
        kv.insert(format!("{arch}.attention.head_count"), Value::U(n_heads));
        kv.insert(
            format!("{arch}.attention.head_count_kv"),
            Value::Array {
                element_type: crate::llm::gguf::ValueType::U64,
                values: kv_heads_per_layer.iter().map(|&h| Value::U(h)).collect(),
            },
        );
        kv.insert(format!("{arch}.ssm.state_size"), Value::U(d_state));
        kv.insert(format!("{arch}.ssm.inner_size"), Value::U(d_inner));
        kv.insert(format!("{arch}.ssm.conv_kernel"), Value::U(conv_kernel));
        GgufMetadata {
            version: 3,
            tensor_count: 0,
            kv_count: kv.len() as u64,
            kv,
        }
    }

    #[test]
    fn estimate_kv_cache_bytes_delegates_to_hybrid_aware_path() {
        // Drift-lock: `estimate_kv_cache_bytes` MUST route through
        // `kv_bytes_per_token` so both its callers agree on the
        // KV footprint for hybrid Qwen3.5. Before the consolidation
        // (commit de3d686 neighbour), this function ran its own
        // scalar-n_kv_heads math and fell back to full-attention
        // on hybrids — pushing layers off the GPU that could have
        // fit. This test proves the new path gets the same
        // attention-only sum that `kv_bytes_per_token` computes.
        let _g = test_env_guard();
        let meta = synthetic_hybrid_metadata(
            "qwen35",
            1024,
            16,
            &[2, 0, 0, 2, 0, 0], // 2 attention layers, 4 SSM
            64,
            2048,
            4,
        );
        let per_token = kv_bytes_per_token(&meta);
        assert_eq!(per_token, 512, "hybrid per-token must be 512 (sanity)");
        for num_ctx in [1u32, 1024, 32_768, 65_536] {
            assert_eq!(
                estimate_kv_cache_bytes(&meta, num_ctx),
                per_token * num_ctx as u64,
                "estimate_kv_cache_bytes({num_ctx}) must equal per_token × num_ctx on hybrid arch"
            );
        }
    }

    #[test]
    fn kv_bytes_per_token_counts_only_attention_layers_on_hybrid_arch() {
        // Qwen3.5-like hybrid: 6 layers, pattern = [attention, SSM,
        // SSM, attention, SSM, SSM]. Only 2 of 6 layers contribute
        // per-token KV. With embedding=1024, n_heads=16, head_dim=64,
        // attention-layer n_kv_heads=2 and DEFAULT_KV_CACHE_BYTES_PER_ELEM=1:
        //   per_token = 2 (K+V) * (2+2) kv-heads * 64 head_dim * 1 byte
        //             = 512 bytes/token
        // If the hybrid-aware path regressed to the uniform formula
        // (block_count * n_kv_heads treated scalar), we'd get
        // 6 * 2 * 2 * 64 * 1 = 1536 bytes/token — 3× overestimate
        // that would starve the KV budget on long-context hybrid
        // chats and force unnecessary CPU fallback on laptops whose
        // VRAM would otherwise fit the real usage.
        let _g = test_env_guard();
        let meta = synthetic_hybrid_metadata(
            "qwen35",
            1024,
            16,
            &[2, 0, 0, 2, 0, 0], // 2 attention layers, 4 SSM
            64,
            2048,
            4,
        );
        assert_eq!(
            kv_bytes_per_token(&meta),
            512,
            "hybrid kv_bytes_per_token must sum ONLY attention-layer kv-heads"
        );
    }

    #[test]
    fn kv_fixed_state_bytes_sums_ssm_layers_on_hybrid_arch() {
        // Same fixture as above: 4 SSM layers, d_state=64, d_inner=2048,
        // conv_kernel=4, DEFAULT_KV_CACHE_BYTES_PER_ELEM=1. Per-layer fixed state:
        //   (d_state + conv_kernel) * d_inner * bytes_per_elem
        //   = (64 + 4) * 2048 * 1 = 139_264 bytes
        // Total across 4 SSM layers: 557_056 bytes.
        // If the SSM-layer counter regressed to counting all layers
        // (or zero layers), this fixed state would either balloon by
        // 3× or disappear entirely — both of which miscompute the
        // model's resident footprint in `compute_hardware_profile_with_specs`.
        let _g = test_env_guard();
        let meta = synthetic_hybrid_metadata("qwen35", 1024, 16, &[2, 0, 0, 2, 0, 0], 64, 2048, 4);
        let fixed = kv_fixed_state_bytes(&meta);
        let expected_per_layer = (64u64 + 4) * 2048;
        let expected_total = 4 * expected_per_layer;
        assert_eq!(
            fixed, expected_total,
            "hybrid kv_fixed_state_bytes: expected 4 × {expected_per_layer} = {expected_total}, got {fixed}"
        );
    }

    #[test]
    fn kv_bytes_per_token_falls_back_to_scalar_on_missing_per_layer_array() {
        // If only the scalar `attention.head_count_kv` is present
        // (no array), the formula must use the uniform path:
        //   per_token = 2 * block_count * n_kv_heads * head_dim * bytes
        // This path is the legacy Llama/Mistral shape the fixture
        // in `kv_bytes_per_token_matches_estimate_kv_formula_at_1_token`
        // already exercises — we add a smaller-dims variant here so
        // the scalar-vs-array branch selection is pinned independently
        // of any specific model size.
        let _g = test_env_guard();
        let meta = synthetic_metadata("llama", Some(4), Some(256), Some(4), Some(2));
        // head_dim = 256 / 4 = 64. DEFAULT_KV_CACHE_BYTES_PER_ELEM = 1.
        // per_token = 2 * 4 * 2 * 64 * 1 = 1024
        assert_eq!(kv_bytes_per_token(&meta), 1024);
    }

    #[test]
    fn kv_bytes_per_token_returns_zero_when_metadata_missing() {
        // Defensive zero on incomplete metadata — matches
        // estimate_kv_cache_bytes's degenerate-input behaviour.
        // Balancer callers gate on `if per_token == 0` to skip
        // context math, so this path must resolve reliably.
        let meta = synthetic_metadata("llama", None, None, None, None);
        assert_eq!(kv_bytes_per_token(&meta), 0);
        // Missing any single dimension also returns 0.
        let no_blocks = synthetic_metadata("llama", None, Some(4096), Some(32), Some(8));
        assert_eq!(kv_bytes_per_token(&no_blocks), 0);
        let no_embedding = synthetic_metadata("llama", Some(32), None, Some(32), Some(8));
        assert_eq!(kv_bytes_per_token(&no_embedding), 0);
        let no_heads = synthetic_metadata("llama", Some(32), Some(4096), None, Some(8));
        assert_eq!(kv_bytes_per_token(&no_heads), 0);
    }

    #[test]
    fn kv_bytes_per_elem_default_matches_engine_q8_0_allocation() {
        // INVARIANT: the balancer's budgeted bytes-per-element must
        // match what the engine actually allocates. Engine uses
        // `KvCacheType::Q8_0` unconditionally in `engine.rs::load`
        // and `::generate_speculative` — which is ≈ 1.0625 bytes
        // per element, rounded down to 1 here.
        //
        // If this guard fails the engine's KvCacheType has drifted
        // from the balancer's assumption. Fix direction:
        //   - Engine now uses fp16  → set this constant to 2
        //   - Engine now uses fp32  → set to 4
        //   - Engine still Q8_0     → investigate why the test was
        //                              changed (probably wrong)
        let _g = test_env_guard();
        unsafe {
            std::env::remove_var("KIT_KV_BYTES_PER_ELEM");
        }
        assert_eq!(
            kv_bytes_per_elem(),
            1,
            "balancer KV budget default is out of sync with engine's \
             KvCacheType::Q8_0 allocation"
        );
    }

    #[test]
    fn kv_bytes_per_elem_env_override_wins_over_default() {
        // Power-user escape hatch: override the budgeted
        // bytes-per-element independently of the engine's actual
        // cache type. Used when operator has patched engine.rs
        // locally to fp16 and wants the balancer to match.
        let _g = test_env_guard();
        for (raw, expected) in [("1", 1u64), ("2", 2u64), ("4", 4u64)] {
            unsafe {
                std::env::set_var("KIT_KV_BYTES_PER_ELEM", raw);
            }
            assert_eq!(kv_bytes_per_elem(), expected);
        }
        // Garbage input falls back to default (= 1), not panics.
        unsafe {
            std::env::set_var("KIT_KV_BYTES_PER_ELEM", "banana");
        }
        assert_eq!(kv_bytes_per_elem(), DEFAULT_KV_CACHE_BYTES_PER_ELEM);
        // 3 is also invalid (Q4_0 KV quant isn't wired) → default.
        unsafe {
            std::env::set_var("KIT_KV_BYTES_PER_ELEM", "3");
        }
        assert_eq!(kv_bytes_per_elem(), DEFAULT_KV_CACHE_BYTES_PER_ELEM);
        unsafe {
            std::env::remove_var("KIT_KV_BYTES_PER_ELEM");
        }
    }

    #[test]
    fn kv_bytes_per_elem_env_handles_padded_values() {
        // Sister drift-lock to vram_reserve_env_override_handles_padded_values
        // (6f45eff) and env_override_u32_trims_whitespace_around_value
        // (b927d2b). `KIT_KV_BYTES_PER_ELEM="  2  "` / `"\t4\n"`
        // from heredocs / bracketed-paste must parse to the
        // integer value after the `.trim()` at line 1973. A
        // revert dropping that `.trim()` would hit the fallback
        // (DEFAULT_KV_CACHE_BYTES_PER_ELEM=1) and silently
        // ignore the operator's override — double-booking KV
        // cache memory against the actual engine allocation
        // would then OOM at high num_ctx.
        let _g = test_env_guard();
        for (raw, expected) in [("  2  ", 2u64), ("\t4\n", 4u64), (" 1 ", 1u64)] {
            unsafe {
                std::env::set_var("KIT_KV_BYTES_PER_ELEM", raw);
            }
            assert_eq!(
                kv_bytes_per_elem(),
                expected,
                "KIT_KV_BYTES_PER_ELEM={raw:?} should parse to {expected} after trim"
            );
        }
        // Padded-invalid still falls back (not the same as "garbage"
        // on the prior test — verify the two-step trim+validate order).
        unsafe {
            std::env::set_var("KIT_KV_BYTES_PER_ELEM", "  3  ");
        }
        assert_eq!(
            kv_bytes_per_elem(),
            DEFAULT_KV_CACHE_BYTES_PER_ELEM,
            "padded `3` must still hit the invalid-value arm"
        );
        unsafe {
            std::env::remove_var("KIT_KV_BYTES_PER_ELEM");
        }
    }

    #[test]
    fn vram_reserve_env_override_is_honored() {
        let _g = test_env_guard();
        unsafe {
            std::env::set_var("KIT_VRAM_RESERVE_MB", "2048");
        }
        let specs = full_specs(16 * GB, 8 * GB, 8);
        let r = vram_reserve_bytes(&specs);
        unsafe {
            std::env::remove_var("KIT_VRAM_RESERVE_MB");
        }
        assert_eq!(r, 2 * GB);
    }

    #[test]
    fn vram_reserve_env_override_zero_disables_reserve() {
        // `KIT_VRAM_RESERVE_MB=0` is the explicit "disable the
        // reserve" knob — operators with headless NVIDIA rigs
        // who know the compositor / driver aren't using any
        // VRAM use this to hand every last byte to the model.
        // `mb.saturating_mul(1024 * 1024) == 0` resolves
        // cleanly in the env-override branch.
        let _g = test_env_guard();
        unsafe {
            std::env::set_var("KIT_VRAM_RESERVE_MB", "0");
        }
        let specs = full_specs(16 * GB, 8 * GB, 8);
        let r = vram_reserve_bytes(&specs);
        unsafe {
            std::env::remove_var("KIT_VRAM_RESERVE_MB");
        }
        assert_eq!(
            r, 0,
            "KIT_VRAM_RESERVE_MB=0 must disable the reserve entirely"
        );
    }

    #[test]
    fn vram_reserve_env_override_garbage_falls_back_to_source_default() {
        // Malformed env value — parse fails and the function
        // falls through to the VramSource match arm. An
        // operator with a typo (`KIT_VRAM_RESERVE_MB=512mb`
        // — the suffix isn't accepted, only the integer) gets
        // the default instead of an unhelpful "0 reserve"
        // that would quietly allocate all VRAM and OOM.
        let _g = test_env_guard();
        unsafe {
            std::env::set_var("KIT_VRAM_RESERVE_MB", "not-a-number");
        }
        let specs = full_specs(16 * GB, 8 * GB, 8); // NvidiaSmi
        let r = vram_reserve_bytes(&specs);
        unsafe {
            std::env::remove_var("KIT_VRAM_RESERVE_MB");
        }
        assert_eq!(
            r,
            512 * MB,
            "malformed override must fall back to source default, not silently disable"
        );
    }

    #[test]
    fn vram_reserve_env_override_handles_padded_values() {
        // `KIT_VRAM_RESERVE_MB="  2048  "` / `"\t1024\n"` —
        // shell heredoc / bracketed-paste expansions routinely
        // carry whitespace around integer exports. The
        // `.trim().parse::<u64>()` chain inside vram_reserve_bytes
        // (line 1840) handles it; drift-lock the trim so a
        // future refactor that dropped `.trim()` would silently
        // hit `parse::<u64>()` on `"  2048  "`, fail, and
        // fall back to the source default — ignoring the
        // operator's explicit override.
        let _g = test_env_guard();
        let specs = full_specs(16 * GB, 8 * GB, 8);
        for (raw, expected_gib) in [("  2048  ", 2u64), ("\t1024\n", 1u64), (" 4096 ", 4u64)] {
            unsafe {
                std::env::set_var("KIT_VRAM_RESERVE_MB", raw);
            }
            let r = vram_reserve_bytes(&specs);
            assert_eq!(
                r,
                expected_gib * GB,
                "KIT_VRAM_RESERVE_MB={raw:?} should parse to {expected_gib}GB after trim"
            );
        }
        unsafe {
            std::env::remove_var("KIT_VRAM_RESERVE_MB");
        }
    }

    #[test]
    fn vram_reserve_default_is_512mb_for_nvidia() {
        let _g = test_env_guard();
        unsafe {
            std::env::remove_var("KIT_VRAM_RESERVE_MB");
        }
        let specs = full_specs(16 * GB, 8 * GB, 8);
        assert_eq!(vram_reserve_bytes(&specs), 512 * MB);
    }

    #[test]
    fn vram_reserve_is_aggressive_for_intel_igpu() {
        // Intel iGPU shares memory with the OS — a tighter reserve
        // prevents filling "VRAM" at the cost of system thrashing.
        let _g = test_env_guard();
        unsafe {
            std::env::remove_var("KIT_VRAM_RESERVE_MB");
        }
        let specs = specs_for(16 * GB, 2 * GB, VramSource::IntelShared, 6);
        assert_eq!(vram_reserve_bytes(&specs), GB);
    }

    #[test]
    fn vram_reserve_is_zero_when_no_gpu() {
        let _g = test_env_guard();
        unsafe {
            std::env::remove_var("KIT_VRAM_RESERVE_MB");
        }
        let specs = specs_for(16 * GB, 0, VramSource::None, 4);
        assert_eq!(vram_reserve_bytes(&specs), 0);
    }

    #[test]
    fn vram_reserve_for_wmi_discrete_uses_discrete_default() {
        // WmiDiscrete is the fallback detection path for NVIDIA /
        // AMD cards when nvidia-smi + vulkaninfo are both absent
        // from PATH — the laptop + RTX 4070 case the operator
        // surfaced on 2026-04-17. It's still a discrete GPU with
        // dedicated VRAM, so the reserve should match the other
        // discrete-GPU sources (NvidiaSmi / RocmSmi / Vulkan at
        // 512 MB). The `_` arm in `vram_reserve_bytes` covers
        // this today; pin the behaviour so a future edit that
        // special-cases VramSource variants doesn't accidentally
        // carve out WmiDiscrete.
        let _g = test_env_guard();
        unsafe {
            std::env::remove_var("KIT_VRAM_RESERVE_MB");
        }
        let specs = specs_for(16 * GB, 8 * GB, VramSource::WmiDiscrete, 8);
        assert_eq!(
            vram_reserve_bytes(&specs),
            512 * MB,
            "WmiDiscrete must use the 512 MB discrete-GPU default reserve",
        );
    }

    #[test]
    fn vram_reserve_for_vulkan_uses_discrete_default() {
        // Parallel test to the nvidia / wmi_discrete cases —
        // vulkan probe is how Intel Arc / AMD APU / Apple-silicon
        // non-MPS sources report. 512 MB is the compositor +
        // driver context budget.
        let _g = test_env_guard();
        unsafe {
            std::env::remove_var("KIT_VRAM_RESERVE_MB");
        }
        let specs = specs_for(16 * GB, 8 * GB, VramSource::Vulkan, 8);
        assert_eq!(vram_reserve_bytes(&specs), 512 * MB);
    }

    #[test]
    fn vram_reserve_for_apple_unified_uses_discrete_default() {
        // Apple MPS — unified memory, GPU shares system RAM
        // but the allocator handles eviction gracefully, so
        // the modest 512 MB reserve is sufficient (unlike
        // Intel iGPU's 1 GB aggressive reserve).
        let _g = test_env_guard();
        unsafe {
            std::env::remove_var("KIT_VRAM_RESERVE_MB");
        }
        let specs = specs_for(16 * GB, 8 * GB, VramSource::AppleUnified, 8);
        assert_eq!(vram_reserve_bytes(&specs), 512 * MB);
    }

    // ── Dynamic OS RAM reserve tests ──

    #[test]
    fn os_ram_reserve_scales_to_6_percent() {
        // 32 GB total → 6.25% = 2 GB (inside clamps).
        assert_eq!(os_ram_reserve_bytes(32 * GB), 2 * GB);
    }

    #[test]
    fn os_ram_reserve_hits_floor_on_small_systems() {
        // 4 GB total → 6.25% = 256 MB; clamped up to 1 GB floor.
        assert_eq!(os_ram_reserve_bytes(4 * GB), OS_RAM_RESERVE_FLOOR);
    }

    #[test]
    fn os_ram_reserve_hits_ceiling_on_big_systems() {
        // 128 GB total → 6.25% = 8 GB; clamped down to 4 GB ceiling.
        assert_eq!(os_ram_reserve_bytes(128 * GB), OS_RAM_RESERVE_CEILING);
    }

    #[test]
    fn run_with_timeout_returns_value_when_fast() {
        let r = run_with_timeout(|| 42i32, Duration::from_secs(1));
        assert_eq!(r, Some(42));
    }

    #[test]
    fn run_with_timeout_returns_none_when_slow() {
        let r = run_with_timeout(
            || {
                std::thread::sleep(Duration::from_millis(500));
                42
            },
            Duration::from_millis(50),
        );
        assert_eq!(r, None);
    }

    const KB: u64 = 1024;
    const MB: u64 = KB * 1024;
    const GB: u64 = MB * 1024;

    // ── HardwareProfile + tier tests ──

    fn full_specs(ram: u64, vram: u64, cores: u32) -> HardwareSpecs {
        HardwareSpecs {
            free_system_ram: ram,
            total_system_ram: ram + 4 * GB,
            total_vram: vram,
            vram_source: if vram == 0 {
                VramSource::None
            } else {
                VramSource::NvidiaSmi
            },
            physical_cores: cores,
            compute_cap: None,
            amd_gfx: None,
            gpu_count: if vram == 0 { 0 } else { 1 },
            perf_cores: cores,
            eff_cores: 0,
            metal_family: None,
            cpu_isa: CpuIsa::default(),
            on_battery: false,
        }
    }

    #[test]
    fn classify_tier_potato() {
        let s = full_specs(4 * GB, 0, 2);
        assert_eq!(classify_tier(&s), HardwareTier::Potato);
    }

    #[test]
    fn classify_tier_laptop() {
        let s = full_specs(8 * GB, 0, 8);
        assert_eq!(classify_tier(&s), HardwareTier::Laptop);
    }

    #[test]
    fn classify_tier_desktop() {
        let s = full_specs(16 * GB, 6 * GB, 8);
        assert_eq!(classify_tier(&s), HardwareTier::Desktop);
    }

    #[test]
    fn classify_tier_workstation() {
        let s = full_specs(32 * GB, 12 * GB, 16);
        assert_eq!(classify_tier(&s), HardwareTier::Workstation);
    }

    #[test]
    fn classify_tier_server() {
        let s = full_specs(64 * GB, 24 * GB, 32);
        assert_eq!(classify_tier(&s), HardwareTier::Server);
    }

    #[test]
    fn optimal_num_ctx_potato_respects_native_ctx_limit() {
        // Tiny system (4 GB free / 8 GB total RAM, 2 GB model,
        // no VRAM). After dynamic OS reserve (1 GB floor on an
        // 8 GB box), ~1 GB of KV budget remains; at 1 KB/token
        // that's over a million tokens of room, but the model
        // only supports 4096 natively — we MUST clamp to the
        // native ctx to avoid breaking positional embeddings.
        let specs = full_specs(4 * GB, 0, 2);
        let ctx = optimal_num_ctx(HardwareTier::Potato, &specs, 2 * GB, 1024, Some(4096));
        assert_eq!(ctx, 4096, "native ctx clamp, got {ctx}");
    }

    #[test]
    fn optimal_num_ctx_server_fills_to_native_ctx() {
        // Server (64 GB RAM, 24 GB VRAM, 32 cores): plenty of budget,
        // math hits the model's native 32768 ctx and stops there —
        // never exceeding training ctx even when memory allows it.
        let specs = full_specs(64 * GB, 24 * GB, 32);
        let ctx = optimal_num_ctx(HardwareTier::Server, &specs, 4 * GB, 1024, Some(32768));
        assert_eq!(ctx, 32768, "should fill to native ctx, got {ctx}");
    }

    #[test]
    fn optimal_num_ctx_ram_constrained_still_hits_min_usable() {
        // Laptop (4 GB RAM, 0 VRAM, 4 cores) + 3 GB model + 2 GB
        // OS reserve → pool exhausted. Old code would return 512;
        // new code floors at MIN_USABLE_CTX (2048) because anything
        // below that produces incoherent conversations.
        let specs = full_specs(4 * GB, 0, 4);
        let ctx = optimal_num_ctx(HardwareTier::Laptop, &specs, 3 * GB, 2048, Some(8192));
        assert_eq!(ctx, MIN_USABLE_CTX, "min usable floor, got {ctx}");
    }

    #[test]
    fn optimal_num_batch_potato_scales_with_cores() {
        // Potato (2 cores) — core cap = 2*64 = 128, base = 256 → min = 128.
        let batch = optimal_num_batch(HardwareTier::Potato, 2);
        assert_eq!(batch, 128);
    }

    #[test]
    fn optimal_num_batch_desktop_uses_full_budget() {
        // Desktop (8 cores) — core cap = 8*64 = 512, base = 1024 → min = 512.
        let batch = optimal_num_batch(HardwareTier::Desktop, 8);
        assert_eq!(batch, 512);
    }

    #[test]
    fn optimal_num_batch_server_hits_tier_base() {
        // Server (64 cores) — core cap = 64*64 = 4096, base = 4096 → min = 4096.
        let batch = optimal_num_batch(HardwareTier::Server, 64);
        assert_eq!(batch, 4096);
    }

    #[test]
    fn optimal_num_thread_laptop_reserves_one_core() {
        assert_eq!(optimal_num_thread(HardwareTier::Laptop, 8), 7);
    }

    #[test]
    fn optimal_num_thread_desktop_uses_all_cores() {
        assert_eq!(optimal_num_thread(HardwareTier::Desktop, 8), 8);
    }

    #[test]
    fn should_use_mmap_potato_and_laptop() {
        let _g = test_env_guard();
        unsafe {
            std::env::remove_var("KIT_USE_MMAP");
        }
        assert!(should_use_mmap(HardwareTier::Potato));
        assert!(should_use_mmap(HardwareTier::Laptop));
        assert!(!should_use_mmap(HardwareTier::Desktop));
        assert!(!should_use_mmap(HardwareTier::Workstation));
        assert!(!should_use_mmap(HardwareTier::Server));
    }

    #[test]
    fn env_truthy_accepts_common_truthy_spellings() {
        let _g = test_env_guard();
        for raw in [
            "1", "true", "yes", "on", " 1 ", "TRUE", "Yes", "ON", "true\n",
        ] {
            unsafe {
                std::env::set_var("KIT_NO_SPECULATIVE", raw);
            }
            assert!(
                env_truthy("KIT_NO_SPECULATIVE"),
                "env_truthy must accept {raw:?} as truthy"
            );
        }
        unsafe {
            std::env::remove_var("KIT_NO_SPECULATIVE");
        }
    }

    #[test]
    fn env_truthy_rejects_falsy_and_garbage() {
        let _g = test_env_guard();
        for raw in ["0", "false", "no", "off", "banana", "", "  ", "2"] {
            unsafe {
                std::env::set_var("KIT_NO_SPECULATIVE", raw);
            }
            assert!(
                !env_truthy("KIT_NO_SPECULATIVE"),
                "env_truthy must reject {raw:?} as non-truthy"
            );
        }
        unsafe {
            std::env::remove_var("KIT_NO_SPECULATIVE");
        }
    }

    #[test]
    fn reduce_multi_gpu_empty_returns_none() {
        // Degenerate input from an nvidia-smi / rocm-smi probe
        // that returned an empty line list — no GPUs reported.
        // Must surface None so the caller falls through to the
        // next detection tier (WMI, Vulkan, etc.) instead of
        // silently reporting zero VRAM as if a device existed.
        let _g = test_env_guard();
        assert_eq!(reduce_multi_gpu(&[]), None);
    }

    #[test]
    fn reduce_multi_gpu_single_device_returns_its_value() {
        // One GPU → return its size verbatim, no reduction.
        let _g = test_env_guard();
        assert_eq!(reduce_multi_gpu(&[8192]), Some(8192));
        // Zero is a legitimate report (GPU exists but all VRAM
        // is held by other processes) and must still surface
        // so the balancer's downstream "GPU present but zero
        // free" branch can decide what to do.
        assert_eq!(reduce_multi_gpu(&[0]), Some(0));
    }

    #[test]
    fn reduce_multi_gpu_defaults_to_max_across_devices() {
        // Without KIT_VRAM_SUM_MULTI, multi-GPU host must pick
        // MAX (single-device layer budget). Laptop with RTX
        // 4070 (8GB) + Intel UHD (128MB) reports as 8GB, not
        // 8128MB — layer math then fits the model on the
        // larger card alone without assuming tensor_split.
        let _g = test_env_guard();
        unsafe {
            std::env::remove_var("KIT_VRAM_SUM_MULTI");
        }
        assert_eq!(reduce_multi_gpu(&[8192, 128]), Some(8192));
        assert_eq!(reduce_multi_gpu(&[4096, 8192, 2048]), Some(8192));
        // Order-independence: max is max regardless of position.
        assert_eq!(reduce_multi_gpu(&[128, 8192]), Some(8192));
    }

    #[test]
    fn reduce_multi_gpu_sum_mode_opt_in_honours_env() {
        // KIT_VRAM_SUM_MULTI=1 → sum (caller has wired up
        // tensor_split and wants the full pool). The tradeoff
        // is documented in the WARN log: OOM risk if the env
        // is set without actually configuring tensor split.
        let _g = test_env_guard();
        unsafe {
            std::env::set_var("KIT_VRAM_SUM_MULTI", "1");
        }
        assert_eq!(reduce_multi_gpu(&[4096, 8192]), Some(12288));
        assert_eq!(reduce_multi_gpu(&[1024, 2048, 4096]), Some(7168));
        unsafe {
            std::env::remove_var("KIT_VRAM_SUM_MULTI");
        }
    }

    #[test]
    fn reduce_multi_gpu_sum_mode_single_device_still_returns_single_value() {
        // KIT_VRAM_SUM_MULTI=1 with one GPU is a degenerate
        // combination — sum(x) == max(x) == x, so the sum
        // branch isn't even taken. Verify nothing weird
        // happens (no WARN spam, single value returned).
        let _g = test_env_guard();
        unsafe {
            std::env::set_var("KIT_VRAM_SUM_MULTI", "1");
        }
        assert_eq!(reduce_multi_gpu(&[8192]), Some(8192));
        unsafe {
            std::env::remove_var("KIT_VRAM_SUM_MULTI");
        }
    }

    #[test]
    fn parse_vulkan_summary_picks_dgpu_heap_over_igpu_heap() {
        // Dual-GPU laptop: vulkaninfo lists the Intel iGPU first
        // (smaller heap), then the NVIDIA dGPU. Before the fix,
        // `probe_vulkan_gpu` returned the first heap it saw — the
        // iGPU's ~2 GB — and the balancer sized everything for a
        // 2 GB budget even though the NVIDIA dGPU was present.
        // Pin the max-scan invariant directly on the parser.
        let stdout = "\
Devices:
========
GPU0:
        apiVersion     = 1.3.0
        driverVersion  = 1.0.0
        vendorID       = 0x8086
        deviceID       = 0x9a49
        deviceType     = PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU
        deviceName     = Intel(R) UHD Graphics
        deviceLocalHeapSize = 2147483648  (2.00 GiB)
GPU1:
        apiVersion     = 1.3.0
        driverVersion  = 1.0.0
        vendorID       = 0x10de
        deviceID       = 0x2784
        deviceType     = PHYSICAL_DEVICE_TYPE_DISCRETE_GPU
        deviceName     = NVIDIA GeForce RTX 4070 Laptop GPU
        deviceLocalHeapSize = 8589934592  (8.00 GiB)
";
        assert_eq!(parse_vulkan_summary_max_heap(stdout), Some(8_589_934_592));
    }

    #[test]
    fn parse_vulkan_summary_single_gpu_still_reports_its_heap() {
        let stdout = "\
Devices:
========
GPU0:
        apiVersion     = 1.3.0
        deviceLocalHeapSize = 12884901888  (12.00 GiB)
";
        assert_eq!(parse_vulkan_summary_max_heap(stdout), Some(12_884_901_888));
    }

    #[test]
    fn parse_vulkan_summary_returns_none_on_empty_output() {
        assert_eq!(parse_vulkan_summary_max_heap(""), None);
        assert_eq!(
            parse_vulkan_summary_max_heap("no vulkan devices here"),
            None
        );
    }

    #[test]
    fn parse_vulkan_summary_fallback_handles_heapsize_variant() {
        // Older vulkaninfo builds emit `heapSize = <bytes>` inside
        // the memory-block listing without the `deviceLocal` prefix.
        // The fallback path must still catch those and pick the
        // largest heap across devices.
        let stdout = "\
Memory heaps:
        heapSize = 2147483648
Memory heaps:
        heapSize = 17179869184
";
        assert_eq!(parse_vulkan_summary_max_heap(stdout), Some(17_179_869_184));
    }

    #[test]
    fn env_override_u32_trims_whitespace_around_value() {
        // Drift-lock: `env_override_u32` is the shape every
        // KIT_NUM_* integer override threads through. A padded
        // env value like ` 4096 ` (from a shell that exported
        // the number with stray spaces, or a heredoc template
        // that left whitespace around the expansion) must parse
        // cleanly. Pre-fix this would have been a common silent
        // "override didn't apply" UX bug.
        let _g = test_env_guard();
        unsafe {
            std::env::set_var("KIT_NUM_CTX", "  4096  ");
        }
        assert_eq!(env_override_u32("KIT_NUM_CTX"), Some(4096));

        // Tab + newline padding — routine when `export
        // KIT_NUM_CTX=$(cat file)` picks up a trailing newline.
        unsafe {
            std::env::set_var("KIT_NUM_CTX", "\t2048\n");
        }
        assert_eq!(env_override_u32("KIT_NUM_CTX"), Some(2048));

        // Clean value still works (no regression on the happy path).
        unsafe {
            std::env::set_var("KIT_NUM_CTX", "8192");
        }
        assert_eq!(env_override_u32("KIT_NUM_CTX"), Some(8192));
        unsafe {
            std::env::remove_var("KIT_NUM_CTX");
        }
    }

    #[test]
    fn env_override_u32_returns_none_on_garbage() {
        // Non-numeric / malformed → None so the caller falls
        // back to the auto-detected value. Don't silently
        // pretend a typo like `KIT_NUM_CTX=eight` is a real
        // override.
        let _g = test_env_guard();
        for raw in ["", "   ", "foo", "4096.5", "-1", "eight"] {
            unsafe {
                std::env::set_var("KIT_NUM_CTX", raw);
            }
            assert_eq!(
                env_override_u32("KIT_NUM_CTX"),
                None,
                "env_override_u32 must reject {raw:?} and return None",
            );
        }
        unsafe {
            std::env::remove_var("KIT_NUM_CTX");
        }
    }

    #[test]
    fn env_override_u32_returns_none_when_var_absent() {
        let _g = test_env_guard();
        unsafe {
            std::env::remove_var("KIT_NUM_CTX");
        }
        assert_eq!(env_override_u32("KIT_NUM_CTX"), None);
    }

    #[test]
    fn env_override_i32_accepts_negative_one_for_all_layers() {
        // `KIT_NUM_GPU_LAYERS=-1` is the llama.cpp convention
        // for "all layers on GPU". env_override_i32 must accept
        // it even though env_override_u32 would reject the
        // negative.
        let _g = test_env_guard();
        unsafe {
            std::env::set_var("KIT_NUM_GPU_LAYERS", "-1");
        }
        assert_eq!(env_override_i32("KIT_NUM_GPU_LAYERS"), Some(-1));

        // Padded `-1` — same trim rationale as env_override_u32.
        unsafe {
            std::env::set_var("KIT_NUM_GPU_LAYERS", "  -1  ");
        }
        assert_eq!(env_override_i32("KIT_NUM_GPU_LAYERS"), Some(-1));

        // Positive values still parse correctly.
        unsafe {
            std::env::set_var("KIT_NUM_GPU_LAYERS", "32");
        }
        assert_eq!(env_override_i32("KIT_NUM_GPU_LAYERS"), Some(32));
        unsafe {
            std::env::remove_var("KIT_NUM_GPU_LAYERS");
        }
    }

    #[test]
    fn env_truthy_returns_false_when_var_absent() {
        let _g = test_env_guard();
        unsafe {
            std::env::remove_var("KIT_NO_SPECULATIVE");
        }
        assert!(!env_truthy("KIT_NO_SPECULATIVE"));
    }

    #[test]
    fn gpu_backend_compiled_returns_one_of_known_values() {
        // The string returned by `gpu_backend_compiled` is consumed
        // by (1) the balancer's one-shot WARN that tells operators
        // to rebuild with a GPU feature, and (2) kit.jsonl audit
        // log entries grep'd by hand during triage. Both consumers
        // assume a fixed, small set of values; a future feature
        // (e.g. opencl) that slips a new variant through
        // would silently break the warn logic and the log parser.
        let backend = gpu_backend_compiled();
        assert!(
            matches!(backend, "cpu" | "cuda" | "metal" | "sycl" | "vulkan"),
            "gpu_backend_compiled returned unexpected variant {backend:?}"
        );
    }

    #[test]
    fn gpu_backend_compiled_matches_active_feature() {
        // Pin the actual compiled feature → return value mapping.
        // If any of the feature-gates inside gpu_backend_compiled
        // gets re-ordered or accidentally dropped, this test
        // locks which variant the current build SHOULD report.
        let backend = gpu_backend_compiled();
        #[cfg(feature = "gpu-cuda")]
        assert_eq!(backend, "cuda");
        #[cfg(all(feature = "gpu-metal", not(feature = "gpu-cuda")))]
        assert_eq!(backend, "metal");
        #[cfg(all(
            feature = "gpu-sycl",
            not(feature = "gpu-cuda"),
            not(feature = "gpu-metal")
        ))]
        assert_eq!(backend, "sycl");
        #[cfg(all(
            feature = "gpu-vulkan",
            not(feature = "gpu-cuda"),
            not(feature = "gpu-metal"),
            not(feature = "gpu-sycl")
        ))]
        assert_eq!(backend, "vulkan");
        #[cfg(not(any(
            feature = "gpu-cuda",
            feature = "gpu-metal",
            feature = "gpu-sycl",
            feature = "gpu-vulkan"
        )))]
        assert_eq!(backend, "cpu");
    }

    #[test]
    fn should_use_mmap_env_override_forces_on() {
        // KIT_USE_MMAP=1 must flip Desktop/Workstation/Server to
        // mmap=true — operators running the app from a tmpfs /
        // ramdisk / network share want mmap regardless of tier.
        let _g = test_env_guard();
        for raw in ["1", "true", "yes", "on"] {
            unsafe {
                std::env::set_var("KIT_USE_MMAP", raw);
            }
            assert!(
                should_use_mmap(HardwareTier::Desktop),
                "KIT_USE_MMAP={raw:?} should force Desktop to mmap=true"
            );
            assert!(
                should_use_mmap(HardwareTier::Server),
                "KIT_USE_MMAP={raw:?} should force Server to mmap=true"
            );
        }
        unsafe {
            std::env::remove_var("KIT_USE_MMAP");
        }
    }

    #[test]
    fn should_use_mmap_env_override_forces_off() {
        // KIT_USE_MMAP=0 must flip Potato/Laptop OFF — operators
        // running off fast local NVMe who want weights fully
        // pinned in RAM regardless of tier.
        let _g = test_env_guard();
        for raw in ["0", "false", "no", "off"] {
            unsafe {
                std::env::set_var("KIT_USE_MMAP", raw);
            }
            assert!(
                !should_use_mmap(HardwareTier::Potato),
                "KIT_USE_MMAP={raw:?} should force Potato to mmap=false"
            );
            assert!(
                !should_use_mmap(HardwareTier::Laptop),
                "KIT_USE_MMAP={raw:?} should force Laptop to mmap=false"
            );
        }
        unsafe {
            std::env::remove_var("KIT_USE_MMAP");
        }
    }

    #[test]
    fn should_use_mmap_env_garbage_falls_back_to_tier() {
        let _g = test_env_guard();
        for bad in ["banana", "2", "-1", ""] {
            unsafe {
                std::env::set_var("KIT_USE_MMAP", bad);
            }
            assert!(
                should_use_mmap(HardwareTier::Laptop),
                "KIT_USE_MMAP={bad:?} must fall back to Laptop=true"
            );
            assert!(
                !should_use_mmap(HardwareTier::Server),
                "KIT_USE_MMAP={bad:?} must fall back to Server=false"
            );
        }
        unsafe {
            std::env::remove_var("KIT_USE_MMAP");
        }
    }

    #[test]
    fn should_use_mmap_env_handles_padded_values() {
        // KIT_USE_MMAP="  1  " / "\t1\n" / " TRUE " — shell
        // expansions that carry stray whitespace (common with
        // heredocs + bracketed-paste) must still route to the
        // ON / OFF arms instead of landing in the INVALID
        // default-to-tier fallback. `should_use_mmap` trims
        // before lowering at line 567; test pins that trim
        // explicitly so a future refactor doesn't accidentally
        // drop it.
        let _g = test_env_guard();
        for raw in ["  1  ", "\t1\n", " TRUE ", "   on\n"] {
            unsafe {
                std::env::set_var("KIT_USE_MMAP", raw);
            }
            assert!(
                should_use_mmap(HardwareTier::Desktop),
                "KIT_USE_MMAP={raw:?} (padded truthy) should force Desktop to mmap=true"
            );
        }
        for raw in ["  0  ", "\tfalse\n", " OFF ", "   no\n"] {
            unsafe {
                std::env::set_var("KIT_USE_MMAP", raw);
            }
            assert!(
                !should_use_mmap(HardwareTier::Laptop),
                "KIT_USE_MMAP={raw:?} (padded falsy) should force Laptop to mmap=false"
            );
        }
        unsafe {
            std::env::remove_var("KIT_USE_MMAP");
        }
    }

    #[test]
    fn should_use_mmap_env_override_case_insensitive() {
        // `KIT_USE_MMAP=TRUE` / `=On` / `=Yes` / `=FALSE` — common
        // shell export quirks (`export KIT_USE_MMAP=$VAR_UPPER`) —
        // must fold to the expected on/off arms. Pre-fix these all
        // landed in the `INVALID:*` arm and silently defaulted to
        // the tier heuristic, so the operator's `export` was
        // ignored without feedback.
        let _g = test_env_guard();
        for raw in ["TRUE", "True", "YES", "On", "ON"] {
            unsafe {
                std::env::set_var("KIT_USE_MMAP", raw);
            }
            assert!(
                should_use_mmap(HardwareTier::Server),
                "KIT_USE_MMAP={raw:?} (mixed case) must force Server to mmap=true"
            );
        }
        for raw in ["FALSE", "False", "NO", "Off", "OFF"] {
            unsafe {
                std::env::set_var("KIT_USE_MMAP", raw);
            }
            assert!(
                !should_use_mmap(HardwareTier::Potato),
                "KIT_USE_MMAP={raw:?} (mixed case) must force Potato to mmap=false"
            );
        }
        unsafe {
            std::env::remove_var("KIT_USE_MMAP");
        }
    }

    #[test]
    fn compute_profile_integrates_all_params() {
        let s = full_specs(16 * GB, 6 * GB, 8);
        let meta = synthetic_metadata("llama", Some(32), Some(4096), Some(32), Some(8));
        let profile = compute_hardware_profile_with_specs(&s, &meta, 4 * GB);
        assert_eq!(profile.tier, HardwareTier::Desktop);
        assert!(profile.num_ctx > 0);
        assert!(profile.num_batch > 0);
        assert!(profile.num_thread > 0);
        assert!(!profile.notes.is_empty());
    }

    #[test]
    fn profile_notes_contain_tier_and_params() {
        let s = full_specs(8 * GB, 0, 4);
        let meta = synthetic_metadata("llama", Some(32), Some(4096), Some(32), Some(8));
        let profile = compute_hardware_profile_with_specs(&s, &meta, 2 * GB);
        let joined = profile.notes.join(" ");
        assert!(joined.contains("Laptop"), "notes should mention tier");
        assert!(joined.contains("gpu="), "notes should mention gpu");
        assert!(joined.contains("ctx="), "notes should mention ctx");
    }

    // ── Test helpers for env-isolation ──
    //
    // cargo test parallelises by default, and the balancer reads
    // process-global env vars (KIT_NUM_CTX etc). Without a shared
    // lock any test that sets one of them would leak into every
    // other test running on a different thread. This Mutex +
    // clear_env() combo gives each profile test a clean slate
    // regardless of what ran before it.

    fn env_lock() -> &'static std::sync::Mutex<()> {
        static LOCK: std::sync::OnceLock<std::sync::Mutex<()>> = std::sync::OnceLock::new();
        LOCK.get_or_init(|| std::sync::Mutex::new(()))
    }

    fn clear_balancer_env() {
        for key in [
            "KIT_NUM_CTX",
            "KIT_NUM_GPU_LAYERS",
            "KIT_NUM_BATCH",
            "KIT_NUM_THREADS",
            "KIT_USE_MMAP",
            "KIT_VRAM_RESERVE_MB",
            "KIT_VRAM_SUM_MULTI",
            "KIT_KV_BYTES_PER_ELEM",
            "KIT_NO_SPECULATIVE",
        ] {
            std::env::remove_var(key);
        }
    }

    /// Acquire the env lock and wipe all balancer env vars. Call
    /// this as the first line of any test that either exercises
    /// the override path (set_var) or reads the auto-math path
    /// (which would otherwise see stale env from a parallel test).
    /// The returned guard lives for the remainder of the scope.
    //
    // Return type is already `#[must_use]` (stdlib MutexGuard), so
    // don't re-apply the attribute here — clippy's io_other_error
    // warns redundant must_use otherwise.
    fn test_env_guard() -> std::sync::MutexGuard<'static, ()> {
        let g = env_lock().lock().unwrap_or_else(|e| e.into_inner());
        clear_balancer_env();
        g
    }

    // ── 12 hardware profile integration tests ──
    //
    // Covers the realistic hardware spectrum from cheap 2-core
    // laptops through multi-GPU servers plus Apple unified-memory
    // systems. For each profile we assert: (a) classifier picks the
    // expected tier, (b) num_ctx is usable (≥ MIN_USABLE_CTX), (c)
    // num_gpu is a valid choice (-1 / 0 / positive within layer
    // count), (d) num_batch scales with capability.
    //
    // These tests exist because the balancer's behaviour on "weird"
    // hardware — VRAM-poor+RAM-rich laptops, Apple unified memory,
    // pure-CPU servers — had silently regressed before. Each
    // profile below is a regression guard for one real-world class.

    /// Helper: build HardwareSpecs with explicit VramSource so
    /// Apple / CPU-only / discrete-GPU classes can all be expressed.
    fn specs_for(ram: u64, vram: u64, vram_source: VramSource, cores: u32) -> HardwareSpecs {
        HardwareSpecs {
            free_system_ram: ram,
            total_system_ram: ram,
            total_vram: vram,
            vram_source,
            physical_cores: cores,
            compute_cap: None,
            amd_gfx: None,
            gpu_count: if vram == 0 { 0 } else { 1 },
            perf_cores: cores,
            eff_cores: 0,
            metal_family: None,
            cpu_isa: CpuIsa::default(),
            on_battery: false,
        }
    }

    /// Synthetic Qwen3.5-ish metadata for the profile tests.
    /// Qwen3.5 0.6B-class: 28 layers, 1024 emb, 16 heads, 2 KV heads,
    /// native ctx 262144. KV per token ≈ 7 KB (small model, small KV).
    fn qwen35_like_meta() -> GgufMetadata {
        synthetic_metadata("qwen35", Some(28), Some(1024), Some(16), Some(2))
    }

    #[test]
    fn profile_01_potato_2core_4gb_no_gpu() {
        let _g = test_env_guard();
        // Ancient netbook / Chromebook. No chance of GPU offload.
        let specs = specs_for(4 * GB, 0, VramSource::None, 2);
        assert_eq!(classify_tier(&specs), HardwareTier::Potato);
        let profile = compute_hardware_profile_with_specs(&specs, &qwen35_like_meta(), 1 * GB);
        assert_eq!(profile.num_gpu, 0, "no VRAM → CPU mode");
        assert!(profile.num_ctx >= MIN_USABLE_CTX, "ctx={}", profile.num_ctx);
        assert!(profile.use_mmap, "weak tier should mmap");
    }

    #[test]
    fn profile_02_potato_intel_igpu() {
        let _g = test_env_guard();
        // 2013-era ultrabook with integrated Intel HD graphics
        // reported as shared memory. Treated as VRAM-less for
        // layer math; profile falls back to CPU but ctx usable.
        let specs = specs_for(8 * GB, 1 * GB, VramSource::IntelShared, 4);
        // 8 GB RAM + 4 cores → Laptop, not Potato.
        assert_eq!(classify_tier(&specs), HardwareTier::Laptop);
        let profile = compute_hardware_profile_with_specs(&specs, &qwen35_like_meta(), 1 * GB);
        assert!(profile.num_ctx >= MIN_USABLE_CTX);
    }

    #[test]
    fn profile_03_classic_laptop_16gb_no_dgpu() {
        let _g = test_env_guard();
        // Standard 2020-era business laptop, Thunderbolt but no
        // external GPU. All CPU. Decent RAM lets us pick a
        // bigger context than the tier cap would suggest.
        let specs = specs_for(16 * GB, 0, VramSource::None, 4);
        assert_eq!(classify_tier(&specs), HardwareTier::Laptop);
        let profile = compute_hardware_profile_with_specs(&specs, &qwen35_like_meta(), 1 * GB);
        assert_eq!(profile.num_gpu, 0);
        // With 16 GB RAM, 1 GB model, and ~7 KB KV/token we should
        // fit well above MIN_USABLE_CTX — the new KV-budget math
        // shines here (old code would have returned 2048).
        assert!(
            profile.num_ctx >= 8192,
            "expected ≥8K ctx, got {}",
            profile.num_ctx
        );
    }

    #[test]
    fn profile_04_laptop_with_rtx3050_4gb() {
        let _g = test_env_guard();
        // Gaming laptop, weak-but-present discrete GPU.
        let specs = specs_for(16 * GB, 4 * GB, VramSource::NvidiaSmi, 8);
        assert_eq!(classify_tier(&specs), HardwareTier::Desktop);
        let profile = compute_hardware_profile_with_specs(&specs, &qwen35_like_meta(), 1 * GB);
        // Small Qwen3.5 model fits in 4 GB → all layers on GPU.
        assert_eq!(profile.num_gpu, -1, "fits → -1");
        assert!(
            profile.num_ctx >= 16384,
            "16GB RAM + 4GB VRAM → big ctx, got {}",
            profile.num_ctx
        );
    }

    #[test]
    fn profile_05_ram_rich_vram_poor_user_case() {
        let _g = test_env_guard();
        // The exact profile that surfaced the balancer bug —
        // 2.1 GB VRAM + 33.6 GB RAM + 6 cores. Old classifier →
        // Laptop → 2048 ctx cap. New classifier recognises the
        // RAM-rich case and promotes to Desktop.
        let specs = HardwareSpecs {
            free_system_ram: 33 * GB + 614 * MB,
            total_system_ram: 33 * GB + 614 * MB,
            total_vram: 2 * GB + 102 * MB,
            vram_source: VramSource::NvidiaSmi,
            physical_cores: 6,
            compute_cap: None,
            amd_gfx: None,
            gpu_count: 1,
            perf_cores: 6,
            eff_cores: 0,
            metal_family: None,
            cpu_isa: CpuIsa::default(),
            on_battery: false,
        };
        assert_eq!(
            classify_tier(&specs),
            HardwareTier::Desktop,
            "RAM ≥32 GB + cores ≥4 should promote past Laptop"
        );
        let profile =
            compute_hardware_profile_with_specs(&specs, &qwen35_like_meta(), 1_270_808_032);
        // The user's reported regression: 2048 ctx on Qwen3.5.
        // New math: should get 16K+ easily (33 GB / 7 KB = 4M
        // tokens of budget, clamped to native 262144, further
        // clamped to PRACTICAL_CTX_CEILING = 65536).
        assert!(
            profile.num_ctx >= 16384,
            "user-case regression guard: expected ≥16K ctx, got {}",
            profile.num_ctx
        );
    }

    #[test]
    fn profile_06_desktop_gaming_32gb_gtx1080_8gb() {
        let _g = test_env_guard();
        let specs = specs_for(32 * GB, 8 * GB, VramSource::NvidiaSmi, 8);
        assert_eq!(classify_tier(&specs), HardwareTier::Desktop);
        let profile = compute_hardware_profile_with_specs(&specs, &qwen35_like_meta(), 1 * GB);
        assert_eq!(profile.num_gpu, -1);
        assert!(profile.num_ctx >= 32768, "got {}", profile.num_ctx);
    }

    #[test]
    fn profile_07_desktop_modern_32gb_rtx4070_12gb() {
        let _g = test_env_guard();
        let specs = specs_for(32 * GB, 12 * GB, VramSource::NvidiaSmi, 12);
        assert_eq!(classify_tier(&specs), HardwareTier::Workstation);
        let profile = compute_hardware_profile_with_specs(&specs, &qwen35_like_meta(), 1 * GB);
        assert_eq!(profile.num_gpu, -1);
        // With Workstation tier cap + enough real memory, should
        // hit the native ctx clamp (262144 → clamped to ceiling).
        assert_eq!(
            profile.num_ctx, PRACTICAL_CTX_CEILING,
            "workstation+small model should saturate to practical ceiling"
        );
    }

    #[test]
    fn profile_08_workstation_64gb_rtx4080_16gb() {
        let _g = test_env_guard();
        let specs = specs_for(64 * GB, 16 * GB, VramSource::NvidiaSmi, 16);
        assert_eq!(classify_tier(&specs), HardwareTier::Workstation);
        let profile = compute_hardware_profile_with_specs(&specs, &qwen35_like_meta(), 1 * GB);
        assert_eq!(profile.num_gpu, -1);
        assert_eq!(profile.num_ctx, PRACTICAL_CTX_CEILING);
        // Workstation batch = min(2048 base, 64 * cores). With
        // 16 cores the cores-cap (1024) is tighter; larger-core
        // workstations hit the base cap. Assert ≥ 1024 to cover
        // both shapes of the real hardware distribution.
        assert!(
            profile.num_batch >= 1024,
            "workstation batch: got {}",
            profile.num_batch
        );
    }

    #[test]
    fn profile_09_server_128gb_rtx4090_24gb() {
        let _g = test_env_guard();
        let specs = specs_for(128 * GB, 24 * GB, VramSource::NvidiaSmi, 32);
        assert_eq!(classify_tier(&specs), HardwareTier::Server);
        let profile = compute_hardware_profile_with_specs(&specs, &qwen35_like_meta(), 1 * GB);
        assert_eq!(profile.num_gpu, -1);
        assert_eq!(profile.num_ctx, PRACTICAL_CTX_CEILING);
        // 32 cores → core-cap = 32*64 = 2048 (tighter than 4096
        // base). Real multi-socket servers with 64+ cores will
        // hit the 4096 base cap; assert ≥ 2048 to cover both.
        assert!(
            profile.num_batch >= 2048,
            "server batch: got {}",
            profile.num_batch
        );
        assert!(
            !profile.use_mmap,
            "strong tier shouldn't mmap (weights pinned)"
        );
    }

    #[test]
    fn profile_10_multi_gpu_server_256gb_a100_40gb() {
        let _g = test_env_guard();
        let specs = specs_for(256 * GB, 40 * GB, VramSource::NvidiaSmi, 64);
        assert_eq!(classify_tier(&specs), HardwareTier::Server);
        let profile = compute_hardware_profile_with_specs(&specs, &qwen35_like_meta(), 1 * GB);
        assert_eq!(profile.num_batch, 4096);
    }

    #[test]
    fn profile_11_apple_m1_8gb_unified() {
        let _g = test_env_guard();
        // Base M1 MacBook Air. Unified memory means VRAM == RAM.
        // Classifier must use the pool (not double-count).
        let specs = specs_for(8 * GB, 8 * GB, VramSource::AppleUnified, 8);
        assert_eq!(
            classify_tier(&specs),
            HardwareTier::Laptop,
            "8 GB unified = Laptop tier"
        );
        let profile = compute_hardware_profile_with_specs(&specs, &qwen35_like_meta(), 1 * GB);
        assert!(profile.num_ctx >= MIN_USABLE_CTX, "got {}", profile.num_ctx);
    }

    #[test]
    fn profile_12_apple_m3_max_96gb_unified() {
        let _g = test_env_guard();
        // Top-spec M3 Max — massive unified pool, Server tier.
        let specs = specs_for(96 * GB, 96 * GB, VramSource::AppleUnified, 16);
        assert_eq!(
            classify_tier(&specs),
            HardwareTier::Server,
            "96 GB unified = Server tier"
        );
        let profile = compute_hardware_profile_with_specs(&specs, &qwen35_like_meta(), 4 * GB);
        assert_eq!(profile.num_ctx, PRACTICAL_CTX_CEILING);
    }

    // ── Env override tests ──

    #[test]
    fn env_override_kit_num_ctx_wins_over_math() {
        let _g = test_env_guard();
        // The override exists specifically to bypass the balancer —
        // this test is the contract that guarantees it works.
        std::env::set_var("KIT_NUM_CTX", "12345");
        let specs = specs_for(16 * GB, 4 * GB, VramSource::NvidiaSmi, 8);
        let profile = compute_hardware_profile_with_specs(&specs, &qwen35_like_meta(), 1 * GB);
        std::env::remove_var("KIT_NUM_CTX");
        assert_eq!(profile.num_ctx, 12345, "env override must win");
    }

    #[test]
    fn env_override_invalid_falls_back_to_math() {
        let _g = test_env_guard();
        std::env::set_var("KIT_NUM_CTX", "not-a-number");
        let specs = specs_for(16 * GB, 4 * GB, VramSource::NvidiaSmi, 8);
        let profile = compute_hardware_profile_with_specs(&specs, &qwen35_like_meta(), 1 * GB);
        std::env::remove_var("KIT_NUM_CTX");
        assert!(
            profile.num_ctx >= MIN_USABLE_CTX,
            "invalid env → auto-math kicks in, got {}",
            profile.num_ctx
        );
    }

    #[test]
    fn round_down_mult_is_correct() {
        // `m == 0` passes the value through (div-by-zero guard).
        assert_eq!(round_down_mult(47000, 0), 47000);
        // `n < m` collapses to 0 — callers use `.max(MIN_USABLE_CTX)`
        // afterwards so this is safe for num_ctx budgets.
        assert_eq!(round_down_mult(0, 1024), 0);
        assert_eq!(round_down_mult(1023, 1024), 0);
        // Exact multiples pass through unchanged.
        assert_eq!(round_down_mult(1024, 1024), 1024);
        assert_eq!(round_down_mult(2048, 1024), 2048);
        assert_eq!(round_down_mult(65536, 1024), 65536);
        // Mid-range values round down to the next-lower multiple. The
        // BUG-5 headline case: 47 000 used to collapse to 32 768 under
        // the old pow2 rule; the 1 024-granular rule preserves 46 080.
        assert_eq!(round_down_mult(47000, 1024), 46080);
        assert_eq!(round_down_mult(65535, 1024), 64512);
        assert_eq!(round_down_mult(2047, 1024), 1024);
    }

    // ── Draft model + arch matching ──

    #[test]
    fn arch_family_matches_exact() {
        assert!(arch_family_matches("llama", "llama"));
        assert!(arch_family_matches("qwen2", "qwen2"));
    }

    #[test]
    fn arch_family_matches_version_variants() {
        assert!(arch_family_matches("llama", "llama3"));
        assert!(arch_family_matches("llama3", "llama3.2"));
        assert!(arch_family_matches("qwen2", "qwen2.5"));
        assert!(arch_family_matches("qwen3", "qwen35"));
        assert!(arch_family_matches("qwen35", "qwen3.5"));
    }

    #[test]
    fn arch_family_matches_all_qwen3_moe_and_vl_variants() {
        // Regression guard: the Qwen3 family has split compatibility groups.
        // Dense, MoE, Next, and VL must be compatible within their respective groups,
        // but incompatible across groups to avoid hidden-state geometry or tokenizer mismatches.
        let dense = ["qwen3", "qwen35", "qwen3.5"];
        let moe = ["qwen3moe", "qwen35moe"];
        let vl = ["qwen3vl", "qwen3vlmoe"];
        let next = ["qwen3next"];

        let groups = &[&dense[..], &moe[..], &vl[..], &next[..]];

        for g1_idx in 0..groups.len() {
            for g2_idx in 0..groups.len() {
                for &primary in groups[g1_idx] {
                    for &candidate in groups[g2_idx] {
                        let expected = g1_idx == g2_idx;
                        assert_eq!(
                            arch_family_matches(primary, candidate),
                            expected,
                            "Qwen3 family match expectation failed: {} ↔ {} (expected {})",
                            primary,
                            candidate,
                            expected
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn arch_family_matches_qwen2_moe_and_vl_variants() {
        // Same widening applied to Qwen2 family — qwen2moe and
        // qwen2vl share the tokenizer with qwen2 / qwen2.5.
        for primary in ["qwen2", "qwen2.5", "qwen2moe", "qwen2vl"] {
            for candidate in ["qwen2", "qwen2.5", "qwen2moe", "qwen2vl"] {
                assert!(
                    arch_family_matches(primary, candidate),
                    "Qwen2 family must match within itself: {primary} ↔ {candidate}"
                );
            }
        }
    }

    #[test]
    fn arch_family_rejects_different_families() {
        assert!(!arch_family_matches("llama", "qwen2"));
        assert!(!arch_family_matches("phi3", "llama"));
        // Critical: qwen2 and qwen3.5 have DIFFERENT tokenizers
        assert!(!arch_family_matches("qwen2", "qwen35"));
        assert!(!arch_family_matches("qwen2", "qwen3"));
        assert!(!arch_family_matches("qwen2.5", "qwen3.5"));
    }

    #[test]
    fn arch_family_rejects_empty() {
        assert!(!arch_family_matches("", "llama"));
        assert!(!arch_family_matches("llama", ""));
    }

    #[test]
    fn should_try_speculation_respects_tier() {
        // Use num_gpu = -1 (all layers on GPU) so the GPU gate
        // lets the tier gate do the talking — this test is
        // specifically about tier classification, not CPU/GPU
        // selection.
        assert!(should_try_speculation(HardwareTier::Potato, -1));
        assert!(should_try_speculation(HardwareTier::Laptop, -1));
        assert!(should_try_speculation(HardwareTier::Desktop, -1));
        assert!(should_try_speculation(HardwareTier::Workstation, -1));
        assert!(should_try_speculation(HardwareTier::Server, -1));
    }

    #[test]
    fn should_try_speculation_gates_on_gpu_offload() {
        // The second gate: num_gpu == 0 (pure-CPU run) disables
        // speculation even on tiers that otherwise qualify.
        // Measured -18 % throughput when speculation is on for
        // Qwen3.5 4B CPU-only (perf-log/baseline.jsonl row 3
        // shows 6.31 tok/s with draft, 7.45 tok/s without).
        assert!(!should_try_speculation(HardwareTier::Potato, 0));
        assert!(!should_try_speculation(HardwareTier::Laptop, 0));
        assert!(!should_try_speculation(HardwareTier::Desktop, 0));

        // Partial offload (some layers on GPU): speculation stays
        // on — the draft runs on CPU while the primary runs
        // partly on GPU, which opens the bandwidth gap
        // speculation needs.
        assert!(should_try_speculation(HardwareTier::Laptop, 10));
        assert!(should_try_speculation(HardwareTier::Desktop, 1));

        // Full offload (num_gpu == -1, llama.cpp convention for
        // "all layers on GPU") also gets speculation.
        assert!(should_try_speculation(HardwareTier::Laptop, -1));
    }

    #[test]
    fn should_try_speculation_env_kill_switch_beats_both_gates() {
        // `KIT_NO_SPECULATIVE=1` wins over any combination of
        // (tier, num_gpu). Pre-existing kill-switch contract.
        // Serialise against sibling env-mutating tests to avoid
        // flaky interference (the test sets then removes the var;
        // a parallel test could read it mid-flight).
        let _g = test_env_guard();
        unsafe {
            std::env::set_var("KIT_NO_SPECULATIVE", "1");
        }
        assert!(!should_try_speculation(HardwareTier::Desktop, -1));
        assert!(!should_try_speculation(HardwareTier::Laptop, 10));
        unsafe {
            std::env::remove_var("KIT_NO_SPECULATIVE");
        }
    }

    #[test]
    fn profile_draft_model_path_is_none_on_workstation() {
        // Workstation tier shouldn't try speculation.
        let s = full_specs(32 * GB, 12 * GB, 16);
        let meta = synthetic_metadata("llama", Some(32), Some(4096), Some(32), Some(8));
        let profile = compute_hardware_profile_with_specs(&s, &meta, 4 * GB);
        assert!(profile.draft_model_path.is_none());
    }
}
