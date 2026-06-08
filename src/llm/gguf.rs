//! GGUF file metadata reader — pure Rust port of the GGUF v3
//! format parser from `github.com/ollama/ollama/fs/gguf/gguf.go`
//! (upstream) and the canonical spec at
//! `github.com/ggerganov/ggml/blob/master/docs/gguf.md`.
//!
//! # Why this module exists
//!
//! Every pulled Ollama model lives on disk as a GGUF blob under
//! `~/.ollama/models/blobs/sha256-<hex>`. Before Phase 5b can
//! hand the file to an inference engine (candle, llama-cpp-2,
//! whatever), the runtime needs to:
//!
//! - Verify the file is actually a GGUF.
//! - Read the architecture (`general.architecture`: `llama`,
//!   `qwen2`, `phi3`, `gemma`, `mistral`, ...) so the engine
//!   picks the right model implementation.
//! - Read the declared context length
//!   (`<arch>.context_length`) so Phase 4's Options can pick a
//!   sensible default.
//! - Read the param count / name / description for the GUI
//!   model list.
//!
//! None of that needs tensor data — the metadata lives in the
//! header key-values section at the front of the file. A few
//! kilobytes of reads and we know everything needed to decide
//! whether to load the model and how to configure the context.
//!
//! # Format summary (GGUF v3)
//!
//! ```text
//! magic         : uint32 little-endian (b"GGUF" = 0x46554747)
//! version       : uint32                (supported: 2, 3)
//! tensor_count  : uint64
//! kv_count      : uint64
//! kv[kv_count]  :
//!     key    : string (uint64 len + bytes)
//!     v_type : uint32
//!     value  : depends on v_type
//! tensor_infos[tensor_count] :
//!     name   : string
//!     n_dims : uint32
//!     shape  : uint64 x n_dims
//!     t_type : uint32
//!     offset : uint64
//! (padding to `general.alignment`)
//! tensor_data   : raw bytes
//! ```
//!
//! This module reads up through the `kv[]` section only. Tensor
//! infos and raw tensor data are left for Phase 5b's inference
//! engine to consume.

use std::collections::BTreeMap;
use std::fs::File;
use std::io::{BufReader, Read};
use std::path::Path;

/// GGUF magic: ASCII "GGUF" packed as little-endian u32.
pub const GGUF_MAGIC: [u8; 4] = *b"GGUF";

/// Lowest GGUF version this reader supports. v1 pre-dated the
/// current metadata format and the upstream Go parser refuses
/// it with `ErrUnsupported`; we match that behaviour.
pub const MIN_SUPPORTED_VERSION: u32 = 2;

/// GGUF metadata value type tags. Mirrors upstream's `typeUint8`
/// through `typeFloat64` constants in
/// `fs/gguf/gguf.go`.
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ValueType {
    U8 = 0,
    I8 = 1,
    U16 = 2,
    I16 = 3,
    U32 = 4,
    I32 = 5,
    F32 = 6,
    Bool = 7,
    String = 8,
    Array = 9,
    U64 = 10,
    I64 = 11,
    F64 = 12,
}

impl ValueType {
    fn from_u32(v: u32) -> Option<Self> {
        Some(match v {
            0 => Self::U8,
            1 => Self::I8,
            2 => Self::U16,
            3 => Self::I16,
            4 => Self::U32,
            5 => Self::I32,
            6 => Self::F32,
            7 => Self::Bool,
            8 => Self::String,
            9 => Self::Array,
            10 => Self::U64,
            11 => Self::I64,
            12 => Self::F64,
            _ => return None,
        })
    }
}

/// A parsed metadata value. We collapse the numeric variants
/// into the widest Rust type for each signedness so callers
/// don't have to pattern-match on eight flavours of integer.
#[derive(Debug, Clone)]
pub enum Value {
    U(u64),
    I(i64),
    F(f64),
    Bool(bool),
    String(String),
    /// Heterogeneous array. `element_type` tells callers what
    /// shape the inner values should be; the vec itself always
    /// carries `Value` wrappers.
    Array {
        element_type: ValueType,
        values: Vec<Value>,
    },
}

impl Value {
    /// Best-effort unsigned accessor. Returns `None` when the
    /// value isn't a numeric type that fits in u64.
    pub fn as_u64(&self) -> Option<u64> {
        match self {
            Value::U(n) => Some(*n),
            Value::I(n) if *n >= 0 => Some(*n as u64),
            _ => None,
        }
    }

    /// Best-effort signed accessor.
    pub fn as_i64(&self) -> Option<i64> {
        match self {
            Value::I(n) => Some(*n),
            Value::U(n) if *n <= i64::MAX as u64 => Some(*n as i64),
            _ => None,
        }
    }

    /// String accessor — returns `None` on any non-string value.
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Value::String(s) => Some(s),
            _ => None,
        }
    }

    /// Float accessor.
    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Value::F(f) => Some(*f),
            _ => None,
        }
    }
}

/// Parsed GGUF metadata — just the header plus the key-value
/// block. No tensor info, no raw data.
#[derive(Debug, Clone)]
pub struct GgufMetadata {
    pub version: u32,
    pub tensor_count: u64,
    pub kv_count: u64,
    /// Key-value metadata map. Uses a BTreeMap so iteration is
    /// stable and deterministic — important for any
    /// fingerprinting / hashing downstream.
    pub kv: BTreeMap<String, Value>,
}

impl GgufMetadata {
    /// Lookup `key` and return the raw [`Value`]. Preserves the
    /// original type so callers who need strict type checks
    /// (e.g. expecting `string` vs `array of string`) can still
    /// distinguish.
    pub fn get(&self, key: &str) -> Option<&Value> {
        self.kv.get(key)
    }

    /// The model architecture tag (`llama`, `qwen2`, `phi3`,
    /// `gemma`, `mistral`, ...). Stored as
    /// `general.architecture`. Required by spec — every valid
    /// GGUF carries this key.
    pub fn architecture(&self) -> Option<&str> {
        self.get("general.architecture").and_then(|v| v.as_str())
    }

    /// Human-readable model name, optional. Stored as
    /// `general.name`. Upstream ollama writes this at
    /// pull-time from the Huggingface card.
    pub fn name(&self) -> Option<&str> {
        self.get("general.name").and_then(|v| v.as_str())
    }

    /// Parameter count string (e.g. `"7B"`, `"70B"`). Stored
    /// as `general.size_label` in newer GGUFs. Falls back to
    /// the older `general.parameter_count` uint64 key when
    /// the label isn't present.
    pub fn parameter_size(&self) -> Option<String> {
        if let Some(s) = self.get("general.size_label").and_then(|v| v.as_str()) {
            return Some(s.to_string());
        }
        self.get("general.parameter_count")
            .and_then(|v| v.as_u64())
            .map(|n| {
                // Format as short human string — 7000000000 → "7B",
                // 124000000 → "124M", 500000 → "500K".
                if n >= 1_000_000_000 {
                    format!("{}B", n / 1_000_000_000)
                } else if n >= 1_000_000 {
                    format!("{}M", n / 1_000_000)
                } else if n >= 1_000 {
                    format!("{}K", n / 1_000)
                } else {
                    n.to_string()
                }
            })
    }

    /// Declared context length for this model. Stored as
    /// `<architecture>.context_length`. Used by Phase 4's
    /// `Options::defaults()` when neither the user nor the
    /// params blob specified `num_ctx`.
    pub fn context_length(&self) -> Option<u64> {
        let arch = self.architecture()?;
        let key = format!("{arch}.context_length");
        self.get(&key).and_then(|v| v.as_u64())
    }

    /// Declared embedding dimension
    /// (`<architecture>.embedding_length`) — useful for model
    /// fingerprinting and GUI stat display.
    pub fn embedding_length(&self) -> Option<u64> {
        let arch = self.architecture()?;
        let key = format!("{arch}.embedding_length");
        self.get(&key).and_then(|v| v.as_u64())
    }

    /// Number of transformer blocks (`<arch>.block_count`).
    pub fn block_count(&self) -> Option<u64> {
        let arch = self.architecture()?;
        let key = format!("{arch}.block_count");
        self.get(&key).and_then(|v| v.as_u64())
    }

    /// Total number of experts in a Mixture-of-Experts model
    /// (`<arch>.expert_count`). `None` on dense architectures —
    /// absence of the key is how llama.cpp itself distinguishes
    /// MoE from dense (e.g. Mixtral 8x7B declares `llama.expert_count = 8`).
    /// See BUG-3 in `docs/wiki/subsystems/ollama_balancer.md` for the
    /// balancer's FFN-to-CPU override policy that consumes this.
    pub fn expert_count(&self) -> Option<u64> {
        let arch = self.architecture()?;
        let key = format!("{arch}.expert_count");
        self.get(&key).and_then(|v| v.as_u64())
    }

    /// Number of experts routed per token (`<arch>.expert_used_count`).
    /// For Mixtral this is 2 of 8; for Qwen3-MoE typically 2 of 60
    /// etc. Used only for logging today but could eventually drive
    /// the precise MoE VRAM-budget math.
    pub fn expert_used_count(&self) -> Option<u64> {
        let arch = self.architecture()?;
        let key = format!("{arch}.expert_used_count");
        self.get(&key).and_then(|v| v.as_u64())
    }

    /// `true` when this is a Mixture-of-Experts model (the GGUF
    /// declares a non-zero `<arch>.expert_count`). Convenience
    /// predicate — balancer uses it to decide whether to emit the
    /// `tensor_override_ffn_cpu` hint.
    pub fn is_moe(&self) -> bool {
        matches!(self.expert_count(), Some(n) if n > 1)
    }

    /// Number of attention heads (`<arch>.attention.head_count`).
    pub fn attention_head_count(&self) -> Option<u64> {
        let arch = self.architecture()?;
        let key = format!("{arch}.attention.head_count");
        self.get(&key).and_then(|v| v.as_u64())
    }

    /// Number of KV heads (`<arch>.attention.head_count_kv`).
    /// Falls back to `attention_head_count` when GQA info is absent.
    pub fn attention_head_count_kv(&self) -> Option<u64> {
        let arch = self.architecture()?;
        let key = format!("{arch}.attention.head_count_kv");
        self.get(&key)
            .and_then(|v| v.as_u64())
            .or_else(|| self.attention_head_count())
    }

    /// Per-layer KV head counts, when the model publishes them as
    /// an array (Qwen3.5 hybrid, Jamba, Mamba-2, and other models
    /// that mix attention and SSM layers). Returns `None` for the
    /// classical uniform case — scalar `head_count_kv` applies to
    /// every layer and the caller should fall back to that.
    ///
    /// Layer type decoding (from llama.cpp's llama-model.cpp):
    ///   * `n_head_kv[il] > 0` → attention layer (KV cache scales
    ///     with n_ctx)
    ///   * `n_head_kv[il] == 0` → recurrent / SSM layer (fixed-size
    ///     state, DOESN'T scale with n_ctx)
    ///
    /// For Qwen3.5 this is critical: only ~1/3 of layers are
    /// attention, so the classical "2 * n_layer * ..." KV formula
    /// overestimates the budget at long contexts by ~3×.
    pub fn attention_head_count_kv_arr(&self) -> Option<Vec<u64>> {
        let arch = self.architecture()?;
        let key = format!("{arch}.attention.head_count_kv");
        match self.get(&key)? {
            Value::Array { values, .. } => {
                let out: Vec<u64> = values.iter().filter_map(|v| v.as_u64()).collect();
                if out.is_empty() {
                    None
                } else {
                    Some(out)
                }
            }
            _ => None,
        }
    }

    /// SSM state size per layer (`<arch>.ssm.state_size`). Present
    /// only on models with state-space layers (Mamba, Qwen3.5
    /// hybrid). Used by the balancer to compute the fixed-size KV
    /// contribution from SSM blocks.
    pub fn ssm_state_size(&self) -> Option<u64> {
        let arch = self.architecture()?;
        self.get(&format!("{arch}.ssm.state_size"))
            .and_then(|v| v.as_u64())
    }

    /// SSM inner dimension (`<arch>.ssm.inner_size`). Present
    /// alongside `ssm.state_size` for SSM-capable architectures.
    pub fn ssm_inner_size(&self) -> Option<u64> {
        let arch = self.architecture()?;
        self.get(&format!("{arch}.ssm.inner_size"))
            .and_then(|v| v.as_u64())
    }

    /// SSM conv kernel size (`<arch>.ssm.conv_kernel`). Adds a
    /// small extra state chunk per SSM layer (conv buffer).
    pub fn ssm_conv_kernel(&self) -> Option<u64> {
        let arch = self.architecture()?;
        self.get(&format!("{arch}.ssm.conv_kernel"))
            .and_then(|v| v.as_u64())
    }

    /// Chat template string from tokenizer (`tokenizer.chat_template`).
    pub fn chat_template(&self) -> Option<&str> {
        self.get("tokenizer.chat_template").and_then(|v| v.as_str())
    }

    /// Quantization type string (`general.quantization`).
    pub fn quantization(&self) -> Option<&str> {
        self.get("general.quantization").and_then(|v| v.as_str())
    }
}

/// Error variants returned by [`GgufMetadata::load`] /
/// [`GgufMetadata::parse`].
#[derive(Debug)]
pub enum GgufError {
    Io(std::io::Error),
    NotGguf {
        magic: [u8; 4],
    },
    UnsupportedVersion {
        version: u32,
    },
    UnknownValueType {
        tag: u32,
    },
    StringTooLarge {
        len: u64,
    },
    ArrayTooLarge {
        len: u64,
    },
    /// The header declared an absurd number of kv entries.
    /// Caps at `MAX_KV_COUNT` = 8 K — real models ship under
    /// 200 entries, and an uncapped `u64::MAX` would spin the
    /// outer loop forever.
    KvCountTooLarge {
        count: u64,
    },
}

impl std::fmt::Display for GgufError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Io(e) => write!(f, "gguf io error: {e}"),
            Self::NotGguf { magic } => write!(
                f,
                "not a GGUF file (magic = {:?}, expected {:?})",
                magic, GGUF_MAGIC
            ),
            Self::UnsupportedVersion { version } => write!(
                f,
                "unsupported GGUF version {version} (min supported: {MIN_SUPPORTED_VERSION})"
            ),
            Self::UnknownValueType { tag } => {
                write!(f, "unknown GGUF value type tag {tag}")
            }
            Self::StringTooLarge { len } => {
                write!(
                    f,
                    "refusing to allocate {len}-byte string from GGUF (corrupt file?)"
                )
            }
            Self::ArrayTooLarge { len } => {
                write!(
                    f,
                    "refusing to allocate {len}-element array from GGUF (corrupt file?)"
                )
            }
            Self::KvCountTooLarge { count } => {
                write!(
                    f,
                    "GGUF header declares {count} kv entries — corrupt or maliciously crafted file (cap: {MAX_KV_COUNT})"
                )
            }
        }
    }
}

impl std::error::Error for GgufError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(e) => Some(e),
            _ => None,
        }
    }
}

impl From<std::io::Error> for GgufError {
    fn from(e: std::io::Error) -> Self {
        Self::Io(e)
    }
}

/// Upper bound on a string length. Any key / value string
/// larger than this is treated as corruption rather than
/// allocated — a 4 GB string in a GGUF file would almost
/// certainly be a misaligned read or a crafted file, not a
/// real metadata value.
///
/// Tightened from 16 MiB to 1 MiB after an audit flagged the
/// OOM-DoS attack surface (`audit_reports/hacker_audit_report.md`
/// finding #3): the pre-existing limit let a malicious GGUF
/// advertise a 16 MiB string per kv entry, and a tokenizer
/// array of ~200 K strings × 16 MiB/string = up to 3 TiB of
/// allocation off a ~kilobyte header. 1 MiB is still larger
/// than any real metadata string we've ever seen in upstream
/// models (the biggest real field is the jinja chat template
/// at a few KiB) and eliminates the class entirely.
const MAX_STRING_BYTES: u64 = 1024 * 1024; // 1 MiB

/// Upper bound on an array element count. Same rationale as
/// the string cap — a billion-element array in metadata is
/// always corruption. Must stay large enough to parse real
/// tokenizer vocab arrays (Llama 3 = 128K, Qwen 3 = ~150K,
/// DeepSeek V3 = ~130K) so we don't reject legitimate models.
/// 1 M leaves plenty of headroom above the biggest real-world
/// vocab while still bounding the worst-case allocation —
/// 1 M × size_of::<Value>() ≈ 40 MiB instead of the former
/// ~640 MiB worst case.
const MAX_ARRAY_LEN: u64 = 1_000_000;

/// Initial `Vec::with_capacity` cap for attacker-claimed array
/// lengths. Even with MAX_ARRAY_LEN enforced, pre-allocating
/// `len * size_of::<Value>()` bytes off a malicious header
/// lets an attacker force up to ~40 MiB of allocation per
/// opened file. Instead we cap the initial allocation at this
/// size and let `Vec` grow naturally — real GGUF files with
/// many values still hit amortized O(1) push, while a lying
/// header that never produces real bytes trips the
/// `read_exact` error path before any runaway alloc.
const ARRAY_INITIAL_CAPACITY: usize = 4096;

/// Upper bound on the kv_count field. Real GGUF files carry
/// <200 kv entries — 8 K is generous. Caps the outer metadata
/// loop that a crafted u64::MAX would otherwise spin forever.
const MAX_KV_COUNT: u64 = 8192;

impl GgufMetadata {
    /// Load a GGUF file's metadata from disk. Opens the path,
    /// buffers reads, and parses everything up through the
    /// kv[] section. Does NOT read tensor info or raw tensor
    /// data — that's Phase 5b's job.
    pub fn load(path: &Path) -> Result<Self, GgufError> {
        let file = File::open(path)?;
        let mut reader = BufReader::new(file);
        Self::parse(&mut reader)
    }

    /// Parse GGUF metadata from any `Read` source. Exposed as
    /// a separate entry point so unit tests can feed in
    /// hand-built byte slices without touching the filesystem.
    pub fn parse<R: Read>(reader: &mut R) -> Result<Self, GgufError> {
        // ── Header ──
        let mut magic = [0u8; 4];
        reader.read_exact(&mut magic)?;
        if magic != GGUF_MAGIC {
            return Err(GgufError::NotGguf { magic });
        }
        let version = read_u32(reader)?;
        if version < MIN_SUPPORTED_VERSION {
            return Err(GgufError::UnsupportedVersion { version });
        }
        let tensor_count = read_u64(reader)?;
        let kv_count = read_u64(reader)?;
        // Cap the kv_count from the header the same way we cap
        // string + array lengths: an attacker-controlled
        // `kv_count = u64::MAX` would spin the loop forever and
        // try to parse nonsense bytes as metadata (or blow up
        // the BTreeMap). MAX_KV_COUNT is generous — real GGUF
        // files ship under 200 entries in the metadata block.
        if kv_count > MAX_KV_COUNT {
            return Err(GgufError::KvCountTooLarge { count: kv_count });
        }

        // ── Key-value metadata ──
        let mut kv = BTreeMap::new();
        for _ in 0..kv_count {
            let key = read_string(reader)?;
            let value = read_value(reader)?;
            kv.insert(key, value);
        }

        Ok(GgufMetadata {
            version,
            tensor_count,
            kv_count,
            kv,
        })
    }
}

// ─────────────────────────────────────────────────────────────
// Low-level byte readers. Little-endian throughout per spec.
// ─────────────────────────────────────────────────────────────

fn read_u8<R: Read>(r: &mut R) -> Result<u8, GgufError> {
    let mut b = [0u8; 1];
    r.read_exact(&mut b)?;
    Ok(b[0])
}

fn read_u16<R: Read>(r: &mut R) -> Result<u16, GgufError> {
    let mut b = [0u8; 2];
    r.read_exact(&mut b)?;
    Ok(u16::from_le_bytes(b))
}

fn read_u32<R: Read>(r: &mut R) -> Result<u32, GgufError> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b))
}

fn read_u64<R: Read>(r: &mut R) -> Result<u64, GgufError> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)?;
    Ok(u64::from_le_bytes(b))
}

fn read_i8<R: Read>(r: &mut R) -> Result<i8, GgufError> {
    Ok(read_u8(r)? as i8)
}

fn read_i16<R: Read>(r: &mut R) -> Result<i16, GgufError> {
    Ok(read_u16(r)? as i16)
}

fn read_i32<R: Read>(r: &mut R) -> Result<i32, GgufError> {
    Ok(read_u32(r)? as i32)
}

fn read_i64<R: Read>(r: &mut R) -> Result<i64, GgufError> {
    Ok(read_u64(r)? as i64)
}

fn read_f32<R: Read>(r: &mut R) -> Result<f32, GgufError> {
    Ok(f32::from_bits(read_u32(r)?))
}

fn read_f64<R: Read>(r: &mut R) -> Result<f64, GgufError> {
    Ok(f64::from_bits(read_u64(r)?))
}

fn read_bool<R: Read>(r: &mut R) -> Result<bool, GgufError> {
    Ok(read_u8(r)? != 0)
}

/// Read a GGUF string: uint64 length + that many UTF-8 bytes.
/// Rejects absurd lengths as corruption (see MAX_STRING_BYTES).
fn read_string<R: Read>(r: &mut R) -> Result<String, GgufError> {
    let len = read_u64(r)?;
    if len > MAX_STRING_BYTES {
        return Err(GgufError::StringTooLarge { len });
    }
    let mut buf = vec![0u8; len as usize];
    r.read_exact(&mut buf)?;
    // GGUF strings are supposed to be UTF-8, but we accept
    // `from_utf8_lossy` so a model authored by a misbehaving
    // tool doesn't brick the whole read.
    Ok(String::from_utf8_lossy(&buf).into_owned())
}

/// Read a value dispatched by its type tag. Recurses into
/// `read_array` for typeArray, which shares the dispatch
/// structure with this function.
fn read_value<R: Read>(r: &mut R) -> Result<Value, GgufError> {
    let tag = read_u32(r)?;
    let vt = ValueType::from_u32(tag).ok_or(GgufError::UnknownValueType { tag })?;
    match vt {
        ValueType::U8 => Ok(Value::U(read_u8(r)? as u64)),
        ValueType::I8 => Ok(Value::I(read_i8(r)? as i64)),
        ValueType::U16 => Ok(Value::U(read_u16(r)? as u64)),
        ValueType::I16 => Ok(Value::I(read_i16(r)? as i64)),
        ValueType::U32 => Ok(Value::U(read_u32(r)? as u64)),
        ValueType::I32 => Ok(Value::I(read_i32(r)? as i64)),
        ValueType::F32 => Ok(Value::F(read_f32(r)? as f64)),
        ValueType::Bool => Ok(Value::Bool(read_bool(r)?)),
        ValueType::String => Ok(Value::String(read_string(r)?)),
        ValueType::U64 => Ok(Value::U(read_u64(r)?)),
        ValueType::I64 => Ok(Value::I(read_i64(r)?)),
        ValueType::F64 => Ok(Value::F(read_f64(r)?)),
        ValueType::Array => read_array(r),
    }
}

/// Read an array value: inner type tag + uint64 length + that
/// many values of the declared element type.
fn read_array<R: Read>(r: &mut R) -> Result<Value, GgufError> {
    let inner_tag = read_u32(r)?;
    let element_type =
        ValueType::from_u32(inner_tag).ok_or(GgufError::UnknownValueType { tag: inner_tag })?;
    let len = read_u64(r)?;
    if len > MAX_ARRAY_LEN {
        return Err(GgufError::ArrayTooLarge { len });
    }
    // Cap the pre-allocation so a crafted header can't force
    // `Vec::with_capacity(MAX_ARRAY_LEN)` = ~40 MiB of upfront
    // alloc per opened file. Vec grows amortized-O(1) on push,
    // so real inputs still land in the same final capacity and
    // a lying header trips the inner read before any runaway
    // allocation. See ARRAY_INITIAL_CAPACITY rationale above.
    let initial_cap = (len as usize).min(ARRAY_INITIAL_CAPACITY);
    let mut values = Vec::with_capacity(initial_cap);
    for _ in 0..len {
        // Arrays carry their inner type up front so each element
        // read doesn't include a per-element tag — we dispatch
        // on `element_type` directly here.
        let v = match element_type {
            ValueType::U8 => Value::U(read_u8(r)? as u64),
            ValueType::I8 => Value::I(read_i8(r)? as i64),
            ValueType::U16 => Value::U(read_u16(r)? as u64),
            ValueType::I16 => Value::I(read_i16(r)? as i64),
            ValueType::U32 => Value::U(read_u32(r)? as u64),
            ValueType::I32 => Value::I(read_i32(r)? as i64),
            ValueType::F32 => Value::F(read_f32(r)? as f64),
            ValueType::Bool => Value::Bool(read_bool(r)?),
            ValueType::String => Value::String(read_string(r)?),
            ValueType::U64 => Value::U(read_u64(r)?),
            ValueType::I64 => Value::I(read_i64(r)?),
            ValueType::F64 => Value::F(read_f64(r)?),
            ValueType::Array => {
                // Nested arrays are part of the spec but rare in
                // real GGUF files — recurse through read_array
                // which expects the INNER type tag again.
                read_array(r)?
            }
        };
        values.push(v);
    }
    Ok(Value::Array {
        element_type,
        values,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    /// Tiny hand-built GGUF byte writer for unit tests. Mirrors
    /// the format spec exactly so the reader and writer round-
    /// trip without any external fixture file.
    struct GgufWriter {
        buf: Vec<u8>,
    }

    impl GgufWriter {
        fn new() -> Self {
            GgufWriter { buf: Vec::new() }
        }
        fn write_u32(&mut self, v: u32) {
            self.buf.extend_from_slice(&v.to_le_bytes());
        }
        fn write_u64(&mut self, v: u64) {
            self.buf.extend_from_slice(&v.to_le_bytes());
        }
        fn write_string(&mut self, s: &str) {
            self.write_u64(s.len() as u64);
            self.buf.extend_from_slice(s.as_bytes());
        }
        fn write_kv_string(&mut self, key: &str, value: &str) {
            self.write_string(key);
            self.write_u32(ValueType::String as u32);
            self.write_string(value);
        }
        fn write_kv_u64(&mut self, key: &str, value: u64) {
            self.write_string(key);
            self.write_u32(ValueType::U64 as u32);
            self.write_u64(value);
        }
        fn write_kv_u32(&mut self, key: &str, value: u32) {
            self.write_string(key);
            self.write_u32(ValueType::U32 as u32);
            self.write_u32(value);
        }
        fn write_kv_bool(&mut self, key: &str, value: bool) {
            self.write_string(key);
            self.write_u32(ValueType::Bool as u32);
            self.buf.push(if value { 1 } else { 0 });
        }
        fn write_kv_f32(&mut self, key: &str, value: f32) {
            self.write_string(key);
            self.write_u32(ValueType::F32 as u32);
            self.buf.extend_from_slice(&value.to_le_bytes());
        }
        fn write_kv_array_string(&mut self, key: &str, values: &[&str]) {
            self.write_string(key);
            self.write_u32(ValueType::Array as u32);
            self.write_u32(ValueType::String as u32);
            self.write_u64(values.len() as u64);
            for v in values {
                self.write_string(v);
            }
        }
    }

    /// Build a minimal but realistic GGUF header + kv block.
    /// Architecture = llama, context length = 4096, plus a
    /// handful of metadata a real model would carry.
    fn build_minimal_llama_gguf() -> Vec<u8> {
        let mut w = GgufWriter::new();
        // Header
        w.buf.extend_from_slice(b"GGUF");
        w.write_u32(3); // version 3
        w.write_u64(0); // tensor_count — we skip tensor section for this test
        w.write_u64(5); // kv_count
                        // KV entries
        w.write_kv_string("general.architecture", "llama");
        w.write_kv_string("general.name", "Llama 3.2 3B Instruct");
        w.write_kv_u64("llama.context_length", 4096);
        w.write_kv_u64("llama.embedding_length", 3072);
        w.write_kv_u64("general.parameter_count", 3_000_000_000);
        w.buf
    }

    #[test]
    fn parse_minimal_llama_header_round_trip() {
        let bytes = build_minimal_llama_gguf();
        let mut cursor = Cursor::new(&bytes);
        let meta = GgufMetadata::parse(&mut cursor).expect("parse ok");
        assert_eq!(meta.version, 3);
        assert_eq!(meta.tensor_count, 0);
        assert_eq!(meta.kv_count, 5);
        assert_eq!(meta.architecture(), Some("llama"));
        assert_eq!(meta.name(), Some("Llama 3.2 3B Instruct"));
        assert_eq!(meta.context_length(), Some(4096));
        assert_eq!(meta.embedding_length(), Some(3072));
    }

    #[test]
    fn parameter_size_formats_large_counts() {
        let bytes = build_minimal_llama_gguf();
        let mut cursor = Cursor::new(&bytes);
        let meta = GgufMetadata::parse(&mut cursor).unwrap();
        // parameter_count = 3_000_000_000 → "3B"
        assert_eq!(meta.parameter_size().as_deref(), Some("3B"));
    }

    #[test]
    fn parameter_size_prefers_size_label_when_present() {
        let mut w = GgufWriter::new();
        w.buf.extend_from_slice(b"GGUF");
        w.write_u32(3);
        w.write_u64(0);
        w.write_u64(2);
        w.write_kv_string("general.architecture", "llama");
        w.write_kv_string("general.size_label", "3B");
        let mut cursor = Cursor::new(&w.buf);
        let meta = GgufMetadata::parse(&mut cursor).unwrap();
        // No parameter_count key — must use size_label.
        assert_eq!(meta.parameter_size().as_deref(), Some("3B"));
    }

    #[test]
    fn parameter_size_scales_formatting_for_small_counts() {
        let mut w = GgufWriter::new();
        w.buf.extend_from_slice(b"GGUF");
        w.write_u32(3);
        w.write_u64(0);
        w.write_u64(2);
        w.write_kv_string("general.architecture", "llama");
        w.write_kv_u64("general.parameter_count", 124_000_000);
        let mut cursor = Cursor::new(&w.buf);
        let meta = GgufMetadata::parse(&mut cursor).unwrap();
        assert_eq!(meta.parameter_size().as_deref(), Some("124M"));
    }

    #[test]
    fn reject_wrong_magic() {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(b"JUNK");
        bytes.extend_from_slice(&3u32.to_le_bytes());
        let mut cursor = Cursor::new(&bytes);
        match GgufMetadata::parse(&mut cursor) {
            Err(GgufError::NotGguf { magic }) => assert_eq!(&magic, b"JUNK"),
            other => panic!("expected NotGguf, got {other:?}"),
        }
    }

    #[test]
    fn reject_pre_v2() {
        let mut w = GgufWriter::new();
        w.buf.extend_from_slice(b"GGUF");
        w.write_u32(1); // v1 — rejected
        w.write_u64(0);
        w.write_u64(0);
        let mut cursor = Cursor::new(&w.buf);
        match GgufMetadata::parse(&mut cursor) {
            Err(GgufError::UnsupportedVersion { version: 1 }) => {}
            other => panic!("expected UnsupportedVersion, got {other:?}"),
        }
    }

    #[test]
    fn reject_unknown_value_type_tag() {
        let mut w = GgufWriter::new();
        w.buf.extend_from_slice(b"GGUF");
        w.write_u32(3);
        w.write_u64(0);
        w.write_u64(1);
        w.write_string("bad.key");
        w.write_u32(999); // Unknown value type
        let mut cursor = Cursor::new(&w.buf);
        match GgufMetadata::parse(&mut cursor) {
            Err(GgufError::UnknownValueType { tag: 999 }) => {}
            other => panic!("expected UnknownValueType, got {other:?}"),
        }
    }

    #[test]
    fn reject_string_size_beyond_cap() {
        let mut w = GgufWriter::new();
        w.buf.extend_from_slice(b"GGUF");
        w.write_u32(3);
        w.write_u64(0);
        w.write_u64(1);
        // A key that declares a 1 GB length — corrupt file.
        // Write the key-length prefix as 1 GB with no actual
        // bytes following.
        w.write_u64(1_000_000_000);
        let mut cursor = Cursor::new(&w.buf);
        match GgufMetadata::parse(&mut cursor) {
            Err(GgufError::StringTooLarge { len: 1_000_000_000 }) => {}
            other => panic!("expected StringTooLarge, got {other:?}"),
        }
    }

    #[test]
    fn reject_kv_count_beyond_cap() {
        // Audit #3 regression: a malicious GGUF header with
        // kv_count = u64::MAX would previously spin the outer
        // loop forever trying to read metadata that doesn't
        // exist. The explicit MAX_KV_COUNT cap now fails fast.
        let mut w = GgufWriter::new();
        w.buf.extend_from_slice(b"GGUF");
        w.write_u32(3);
        w.write_u64(0);
        // Claim 10 million kv entries (way above the 8 K cap).
        w.write_u64(10_000_000);
        let mut cursor = Cursor::new(&w.buf);
        match GgufMetadata::parse(&mut cursor) {
            Err(GgufError::KvCountTooLarge { count: 10_000_000 }) => {}
            other => panic!("expected KvCountTooLarge, got {other:?}"),
        }
    }

    #[test]
    fn reject_array_len_beyond_cap() {
        // Audit #3 regression: the old 16M cap on MAX_ARRAY_LEN
        // allowed a crafted array-of-strings to claim 16 M × 16
        // MiB ≈ 256 TiB of allocation. Even with the new 1 M
        // cap a genuinely corrupted file claiming 2 M elements
        // must still fail fast instead of trying to alloc the
        // outer Vec.
        let mut w = GgufWriter::new();
        w.buf.extend_from_slice(b"GGUF");
        w.write_u32(3);
        w.write_u64(0);
        w.write_u64(1);
        w.write_string("tokenizer.ggml.tokens");
        w.write_u32(ValueType::Array as u32);
        w.write_u32(ValueType::String as u32);
        // Declare an array of 2 million elements — above
        // MAX_ARRAY_LEN = 1 M.
        w.write_u64(2_000_000);
        let mut cursor = Cursor::new(&w.buf);
        match GgufMetadata::parse(&mut cursor) {
            Err(GgufError::ArrayTooLarge { len: 2_000_000 }) => {}
            other => panic!("expected ArrayTooLarge, got {other:?}"),
        }
    }

    #[test]
    #[allow(clippy::assertions_on_constants)]
    fn max_limits_respect_real_model_shapes() {
        // Drift-lock: the tightened caps must still be large
        // enough to parse real upstream models. The biggest
        // legitimate values we know of:
        //   - Qwen 3 tokenizer vocab ≈ 150 K strings
        //   - Jinja chat template ≈ 20–50 KB string
        //   - GPT-2 / GPT-J derivatives can hit 50 K vocab
        //   - DeepSeek V3 tokenizer ≈ 130 K strings
        // A future editor tightening the caps below these
        // thresholds would reject legitimate models. 1 M /
        // 1 MiB leaves comfortable headroom.
        assert!(
            MAX_ARRAY_LEN >= 200_000,
            "MAX_ARRAY_LEN = {MAX_ARRAY_LEN} is below the largest \
             real tokenizer vocab (~150 K for Qwen 3, ~130 K for \
             DeepSeek V3) — would reject legitimate models"
        );
        assert!(
            MAX_STRING_BYTES >= 256 * 1024,
            "MAX_STRING_BYTES = {MAX_STRING_BYTES} is below the \
             typical jinja chat-template size (~20–50 KiB) with \
             safety margin — tighten with care"
        );
        // Inverse bound: the caps shouldn't CREEP back up to
        // the old OOM-DoS values either. If a future edit
        // raises them past this ceiling, update this test
        // along with a commit message explaining why the
        // wider surface is acceptable.
        assert!(
            MAX_ARRAY_LEN <= 5_000_000,
            "MAX_ARRAY_LEN = {MAX_ARRAY_LEN} is creeping back toward \
             the old 16 M DoS ceiling"
        );
        assert!(
            MAX_STRING_BYTES <= 4 * 1024 * 1024,
            "MAX_STRING_BYTES = {MAX_STRING_BYTES} is creeping back \
             toward the old 16 MiB DoS ceiling"
        );
    }

    #[test]
    fn quantization_returns_string_when_key_present() {
        // `general.quantization` is the modern quant-tooling-written
        // string describing the quantization scheme ("Q4_K_M" etc).
        // Propagated through `ollama::list::installed_from_manifest`
        // into the GUI picker's quantization column, so it must
        // round-trip through the metadata parser.
        let mut w = GgufWriter::new();
        w.buf.extend_from_slice(b"GGUF");
        w.write_u32(3);
        w.write_u64(0);
        w.write_u64(2);
        w.write_kv_string("general.architecture", "qwen35");
        w.write_kv_string("general.quantization", "Q4_K_M");
        let mut cursor = Cursor::new(&w.buf);
        let meta = GgufMetadata::parse(&mut cursor).unwrap();
        assert_eq!(meta.quantization(), Some("Q4_K_M"));
    }

    #[test]
    fn quantization_returns_none_when_key_absent() {
        // Older GGUFs (pre-quantization-string era) only carry the
        // integer `general.file_type` enum. The accessor must return
        // None in that case, NOT mis-read file_type as a string.
        // Downstream callers use `None` as "don't display a quant
        // column for this model" rather than painting a bogus value.
        let mut w = GgufWriter::new();
        w.buf.extend_from_slice(b"GGUF");
        w.write_u32(3);
        w.write_u64(0);
        w.write_u64(1);
        w.write_kv_string("general.architecture", "llama");
        let mut cursor = Cursor::new(&w.buf);
        let meta = GgufMetadata::parse(&mut cursor).unwrap();
        assert_eq!(meta.quantization(), None);
    }

    #[test]
    fn parse_bool_and_float_kv() {
        let mut w = GgufWriter::new();
        w.buf.extend_from_slice(b"GGUF");
        w.write_u32(3);
        w.write_u64(0);
        w.write_u64(3);
        w.write_kv_string("general.architecture", "llama");
        w.write_kv_bool("general.quantization_version", true);
        w.write_kv_f32("llama.rope.freq_base", 10000.0);
        let mut cursor = Cursor::new(&w.buf);
        let meta = GgufMetadata::parse(&mut cursor).unwrap();
        match meta.get("general.quantization_version") {
            Some(Value::Bool(true)) => {}
            other => panic!("expected Bool(true), got {other:?}"),
        }
        match meta.get("llama.rope.freq_base") {
            Some(Value::F(v)) => assert!((*v - 10000.0).abs() < 1e-6),
            other => panic!("expected F, got {other:?}"),
        }
    }

    #[test]
    fn parse_array_of_strings() {
        let mut w = GgufWriter::new();
        w.buf.extend_from_slice(b"GGUF");
        w.write_u32(3);
        w.write_u64(0);
        w.write_u64(2);
        w.write_kv_string("general.architecture", "llama");
        w.write_kv_array_string("tokenizer.ggml.tokens", &["<|bos|>", "<|eos|>", "hello"]);
        let mut cursor = Cursor::new(&w.buf);
        let meta = GgufMetadata::parse(&mut cursor).unwrap();
        match meta.get("tokenizer.ggml.tokens") {
            Some(Value::Array {
                element_type,
                values,
            }) => {
                assert_eq!(*element_type, ValueType::String);
                assert_eq!(values.len(), 3);
                assert_eq!(values[0].as_str(), Some("<|bos|>"));
                assert_eq!(values[1].as_str(), Some("<|eos|>"));
                assert_eq!(values[2].as_str(), Some("hello"));
            }
            other => panic!("expected Array, got {other:?}"),
        }
    }

    #[test]
    fn context_length_uses_architecture_prefix() {
        // The same key means different things on different
        // architectures (`llama.context_length` vs
        // `qwen2.context_length`). Make sure we read the right
        // one by looking up through the `general.architecture`
        // tag.
        let mut w = GgufWriter::new();
        w.buf.extend_from_slice(b"GGUF");
        w.write_u32(3);
        w.write_u64(0);
        w.write_u64(2);
        w.write_kv_string("general.architecture", "qwen2");
        w.write_kv_u64("qwen2.context_length", 32768);
        let mut cursor = Cursor::new(&w.buf);
        let meta = GgufMetadata::parse(&mut cursor).unwrap();
        assert_eq!(meta.context_length(), Some(32768));
    }

    #[test]
    fn get_returns_none_for_missing_key() {
        let bytes = build_minimal_llama_gguf();
        let mut cursor = Cursor::new(&bytes);
        let meta = GgufMetadata::parse(&mut cursor).unwrap();
        assert!(meta.get("nonexistent.key").is_none());
    }

    #[test]
    fn value_accessors_work_across_numeric_types() {
        let v_u = Value::U(42);
        assert_eq!(v_u.as_u64(), Some(42));
        assert_eq!(v_u.as_i64(), Some(42));
        let v_i = Value::I(-5);
        assert_eq!(v_i.as_u64(), None, "negative signed cannot be u64");
        assert_eq!(v_i.as_i64(), Some(-5));
        let v_big_u = Value::U(u64::MAX);
        assert_eq!(v_big_u.as_u64(), Some(u64::MAX));
        assert_eq!(v_big_u.as_i64(), None, "overflow guard");
        // Use 2.71 instead of 3.14 so clippy's `approx_constant`
        // check doesn't think we're approximating PI.
        let v_f = Value::F(2.71);
        assert_eq!(v_f.as_u64(), None);
        assert!((v_f.as_f64().unwrap() - 2.71).abs() < 1e-9);
        let v_s = Value::String("hi".into());
        assert_eq!(v_s.as_str(), Some("hi"));
        assert_eq!(v_s.as_u64(), None);
    }

    #[test]
    fn load_from_disk_round_trip() {
        // Write a fixture to temp file, read back, assert we
        // get the same metadata. Exercises the File + BufReader
        // code path that parse-from-bytes skips.
        let tmp = std::env::temp_dir().join(format!(
            "llm-runtime-gguf-fixture-{}.gguf",
            uuid::Uuid::new_v4()
        ));
        std::fs::write(&tmp, build_minimal_llama_gguf()).unwrap();
        let meta = GgufMetadata::load(&tmp).expect("load");
        assert_eq!(meta.architecture(), Some("llama"));
        assert_eq!(meta.context_length(), Some(4096));
        let _ = std::fs::remove_file(&tmp);
    }

    #[test]
    fn ssm_getters_read_per_arch_prefixed_keys() {
        // Qwen3.5 hybrid carries state-space layers alongside
        // attention layers, and the balancer sums their fixed-size
        // KV contribution via ssm_state_size / ssm_inner_size /
        // ssm_conv_kernel. All three getters resolve through the
        // `<arch>.` prefix the same way context_length does, so a
        // qwen35 model's ssm.state_size key is
        // `qwen35.ssm.state_size`. Pin that prefix lookup so a
        // future refactor that hard-codes "qwen2" or drops the
        // prefix dispatch doesn't silently break the balancer's
        // KV-fit math on hybrid architectures.
        let mut w = GgufWriter::new();
        w.buf.extend_from_slice(b"GGUF");
        w.write_u32(3);
        w.write_u64(0);
        w.write_u64(4);
        w.write_kv_string("general.architecture", "qwen35");
        w.write_kv_u64("qwen35.ssm.state_size", 128);
        w.write_kv_u64("qwen35.ssm.inner_size", 4096);
        w.write_kv_u64("qwen35.ssm.conv_kernel", 4);
        let mut cursor = Cursor::new(&w.buf);
        let meta = GgufMetadata::parse(&mut cursor).unwrap();
        assert_eq!(meta.ssm_state_size(), Some(128));
        assert_eq!(meta.ssm_inner_size(), Some(4096));
        assert_eq!(meta.ssm_conv_kernel(), Some(4));
    }

    #[test]
    fn ssm_getters_return_none_on_pure_attention_arch() {
        // Llama / Qwen2 / Mistral have NO state-space layers,
        // so their GGUF metadata doesn't carry the `ssm.*` keys.
        // The balancer's hybrid-KV math depends on these
        // returning None to know "this is a pure-attention model,
        // use the standard KV formula". A future refactor that
        // made the getters default to 0 would silently poison
        // the balancer's layer-fit budget for every non-hybrid
        // model.
        let bytes = build_minimal_llama_gguf();
        let mut cursor = Cursor::new(&bytes);
        let meta = GgufMetadata::parse(&mut cursor).unwrap();
        assert_eq!(meta.architecture(), Some("llama"));
        assert_eq!(
            meta.ssm_state_size(),
            None,
            "pure-attention llama must not report ssm.state_size"
        );
        assert_eq!(meta.ssm_inner_size(), None);
        assert_eq!(meta.ssm_conv_kernel(), None);
    }

    /// Drift-lock: the ValueType numeric tags must match the
    /// upstream constants in fs/gguf/gguf.go. A mismatch would
    /// silently corrupt every GGUF we read.
    #[test]
    fn value_type_tags_match_upstream_spec() {
        assert_eq!(ValueType::U8 as u32, 0);
        assert_eq!(ValueType::I8 as u32, 1);
        assert_eq!(ValueType::U16 as u32, 2);
        assert_eq!(ValueType::I16 as u32, 3);
        assert_eq!(ValueType::U32 as u32, 4);
        assert_eq!(ValueType::I32 as u32, 5);
        assert_eq!(ValueType::F32 as u32, 6);
        assert_eq!(ValueType::Bool as u32, 7);
        assert_eq!(ValueType::String as u32, 8);
        assert_eq!(ValueType::Array as u32, 9);
        assert_eq!(ValueType::U64 as u32, 10);
        assert_eq!(ValueType::I64 as u32, 11);
        assert_eq!(ValueType::F64 as u32, 12);
    }
}
