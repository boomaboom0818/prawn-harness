use crate::pool::ThreadPool;
use crate::quant::{
    BlockQ8, Q8K, QK, QuantProfile, QuantWeights, attention_gqa_batch_f16, attention_gqa_f16,
    axpy_f32, convert_f32_to_f16, dot_f32_f32, gemm_q8k, gemv_gate_up_silu, gemv_q8k, gemv_q8k_add,
    gemv_qkv, pack_q4k_bf16_weighted, pack_q5k_bf16, pack_q6k_bf16_weighted, pack_q8_bf16,
    quantize_q8k, quantize_q8k_batch,
};
use rayon::prelude::*;
use safetensors::{Dtype, SafeTensors};
use serde_json::{Value, json};
use std::borrow::Cow;
use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::Path;

const PRAWNQ_MAGIC: &[u8; 8] = b"PRAWNQ01";

#[inline]
pub(crate) fn unpack(b: &[u8]) -> f32 {
    f32::from_bits((u16::from_le_bytes([b[0], b[1]]) as u32) << 16)
}

enum Weight<'a> {
    Bf16 {
        data: Cow<'a, [u8]>,
        cols: usize,
    },
    Quant {
        w: QuantWeights,
    },
}

impl Weight<'_> {
    fn is_quant(&self) -> bool {
        matches!(self, Self::Quant { .. })
    }

    fn as_quant(&self) -> Option<&QuantWeights> {
        match self {
            Self::Quant { w } => Some(w),
            _ => None,
        }
    }

    fn mul_bf16(&self, x: &[f32], out: &mut [f32]) {
        let Self::Bf16 { data, cols } = self else {
            unreachable!();
        };
        let cols = *cols;
        out.par_iter_mut()
            .zip(data.par_chunks_exact(cols * 2))
            .with_min_len(64)
            .for_each(|(dst, r)| {
                let mut lanes = [0.0f32; 8];
                let mut rows = r.chunks_exact(16);
                let mut inputs = x.chunks_exact(8);
                for (weights, values) in rows.by_ref().zip(inputs.by_ref()) {
                    for j in 0..8 {
                        lanes[j] += unpack(&weights[2 * j..]) * values[j];
                    }
                }
                *dst = rows
                    .remainder()
                    .chunks_exact(2)
                    .zip(inputs.remainder())
                    .fold(lanes.iter().sum::<f32>(), |sum, (w, v)| sum + unpack(w) * v);
            });
    }
}

enum Embed<'a> {
    Bf16 { data: Cow<'a, [u8]>, dim: usize },
    Q8 { blocks: Vec<BlockQ8>, dim: usize },
}

impl Embed<'_> {
    fn lookup_into(&self, id: usize, out: &mut [f32]) {
        match self {
            Self::Bf16 { data, dim } => {
                let slice = &data[id * dim * 2..(id + 1) * dim * 2];
                for (dst, chunk) in out.iter_mut().zip(slice.chunks_exact(2)) {
                    *dst = unpack(chunk);
                }
            }
            Self::Q8 { blocks, dim } => {
                let bpr = dim / 32;
                let row = &blocks[id * bpr..(id + 1) * bpr];
                for (bi, blk) in row.iter().enumerate() {
                    let d = blk.d;
                    let dst = &mut out[bi * 32..(bi + 1) * 32];
                    for i in 0..32 {
                        dst[i] = blk.qs[i] as f32 * d;
                    }
                }
            }
        }
    }
}

struct Norm(Vec<f32>);

impl Norm {
    fn from_bf16(data: &[u8]) -> Self {
        Self(data.chunks_exact(2).map(unpack).collect())
    }

    fn apply(&self, x: &[f32], eps: f32, out: &mut [f32]) {
        let mut sum_sq = [0.0f32; 4];
        let mut chunks = x.chunks_exact(4);
        for c in chunks.by_ref() {
            sum_sq[0] += c[0] * c[0];
            sum_sq[1] += c[1] * c[1];
            sum_sq[2] += c[2] * c[2];
            sum_sq[3] += c[3] * c[3];
        }
        let rem: f32 = chunks.remainder().iter().map(|v| v * v).sum();
        let mean = (sum_sq[0] + sum_sq[1] + sum_sq[2] + sum_sq[3] + rem) / x.len() as f32;
        let inv_rms = (mean + eps).sqrt().recip();
        for ((dst, &w), &v) in out.iter_mut().zip(&self.0).zip(x) {
            *dst = w * v * inv_rms;
        }
    }
}

enum KvCache {
    F32 { keys: Vec<f32>, values: Vec<f32> },
    F16 { keys: Vec<u16>, values: Vec<u16> },
}

impl KvCache {
    fn new(use_f16: bool) -> Self {
        if use_f16 {
            Self::F16 {
                keys: Vec::new(),
                values: Vec::new(),
            }
        } else {
            Self::F32 {
                keys: Vec::new(),
                values: Vec::new(),
            }
        }
    }

    fn clear(&mut self) {
        match self {
            Self::F32 { keys, values } => {
                keys.clear();
                values.clear();
            }
            Self::F16 { keys, values } => {
                keys.clear();
                values.clear();
            }
        }
    }

    fn truncate(&mut self, len: usize) {
        match self {
            Self::F32 { keys, values } => {
                keys.truncate(len);
                values.truncate(len);
            }
            Self::F16 { keys, values } => {
                keys.truncate(len);
                values.truncate(len);
            }
        }
    }

    fn push(&mut self, k: &[f32], v: &[f32]) {
        match self {
            Self::F32 { keys, values } => {
                keys.extend_from_slice(k);
                values.extend_from_slice(v);
            }
            Self::F16 { keys, values } => {
                convert_f32_to_f16(k, keys);
                convert_f32_to_f16(v, values);
            }
        }
    }
}

struct Layer<'a> {
    input: Norm,
    post: Norm,
    /// Query projection [H, H].
    q: Weight<'a>,
    /// Fused [k_proj; v_proj] of shape [2*KV, H] (protected at Q6K in Q4KM for high attention fidelity).
    kv_w: Weight<'a>,
    o: Weight<'a>,
    gate: Weight<'a>,
    up: Weight<'a>,
    down: Weight<'a>,
    kv: KvCache,
}

struct Scratch {
    x: Vec<f32>,
    y: Vec<f32>,
    q: Vec<f32>,
    kv_out: Vec<f32>,
    attn_out: Vec<f32>,
    o_out: Vec<f32>,
    z: Vec<f32>,
    gate: Vec<f32>,
    up: Vec<f32>,
    down_out: Vec<f32>,
    q8_h: Vec<Q8K>,
    q8_m: Vec<Q8K>,
    angles: Vec<(f32, f32)>,
    scores: Vec<f32>,
    logits: Vec<f32>,
}

impl Scratch {
    fn new(h: usize, kv: usize, m: usize, dim: usize, vocab: usize) -> Self {
        Self {
            x: vec![0.0; h],
            y: vec![0.0; h],
            q: vec![0.0; h],
            kv_out: vec![0.0; 2 * kv],
            attn_out: vec![0.0; h],
            o_out: vec![0.0; h],
            z: vec![0.0; h],
            gate: vec![0.0; m],
            up: vec![0.0; m],
            down_out: vec![0.0; h],
            q8_h: Vec::with_capacity(h / QK + 1),
            q8_m: Vec::with_capacity(m / QK + 1),
            angles: vec![(0.0, 0.0); dim / 2],
            scores: Vec::with_capacity(4096),
            logits: vec![0.0; vocab],
        }
    }
}

/// Choose per-tensor precision tailored for near-lossless Q4KM shipping weights:
/// - lm_head, k_proj, v_proj (tiny 1% param share, huge attention sensitivity) -> Q6K
/// - Edge layers (first 2 and last 2) q_proj/o_proj -> Q6K
/// - Edge & alternating down_proj (largest activation outliers in SwiGLU) -> Q6K
/// - Bulk q_proj/o_proj/gate_proj/up_proj/remaining down_proj -> Q4K
fn tensor_quant_kind(
    name: &str,
    layer_idx: Option<usize>,
    n_layers: usize,
    profile: QuantProfile,
) -> QuantProfile {
    match profile {
        QuantProfile::Q6K => QuantProfile::Q6K,
        QuantProfile::Q5KM => {
            if name == "lm_head" || name.ends_with("v_proj") || name.ends_with("k_proj") || name.ends_with("kv_proj") {
                return QuantProfile::Q6K;
            }
            if name.ends_with("down_proj")
                && let Some(i) = layer_idx
                && (i < 4 || i + 4 >= n_layers || i % 2 == 0)
            {
                return QuantProfile::Q6K;
            }
            QuantProfile::Q5KM
        }
        QuantProfile::Q4KM => {
            if name == "lm_head" || name.ends_with("v_proj") || name.ends_with("k_proj") || name.ends_with("kv_proj") {
                return QuantProfile::Q6K;
            }
            if let Some(i) = layer_idx {
                let edge = i < 2 || i + 2 >= n_layers;
                if edge && (name.ends_with("q_proj") || name.ends_with("o_proj")) {
                    return QuantProfile::Q6K;
                }
                if name.ends_with("down_proj") && (i < 4 || i + 4 >= n_layers || i % 2 == 0) {
                    return QuantProfile::Q6K;
                }
            }
            QuantProfile::Q4KM
        }
    }
}

fn pack_bf16_matrix(
    bytes: &[u8],
    rows: usize,
    cols: usize,
    kind: QuantProfile,
    imp: Option<&[f32]>,
) -> QuantWeights {
    match kind {
        QuantProfile::Q4KM => QuantWeights::Q4K(pack_q4k_bf16_weighted(bytes, rows, cols, imp)),
        QuantProfile::Q5KM => QuantWeights::Q5K(pack_q5k_bf16(bytes, rows, cols)),
        QuantProfile::Q6K => QuantWeights::Q6K(pack_q6k_bf16_weighted(bytes, rows, cols, imp)),
    }
}

/// Collected diagonal-Hessian activation importance (mean squared activation per channel).
pub struct ImportanceMap {
    pub in_norm: Vec<Vec<f32>>,   // [layer][H] -> inputs to q_proj, kv_proj
    pub attn_out: Vec<Vec<f32>>,  // [layer][H] -> inputs to o_proj
    pub post_norm: Vec<Vec<f32>>, // [layer][H] -> inputs to gate_proj, up_proj
    pub mlp_mid: Vec<Vec<f32>>,   // [layer][M] -> inputs to down_proj
    pub head_in: Vec<f32>,        // [H]        -> inputs to lm_head
}

struct ParsedConfig {
    h: usize,
    d: usize,
    m: usize,
    heads: usize,
    kv: usize,
    vocab: usize,
    n_layers: usize,
    eps: f32,
    rope_theta: f32,
    raw: Value,
}

fn parse_config(config: &str, limit: usize) -> Result<ParsedConfig, String> {
    let c: Value = serde_json::from_str(config).map_err(|e| e.to_string())?;
    if c["model_type"] != "llama"
        || c["hidden_act"] != "silu"
        || !c["rope_scaling"].is_null()
        || !c["sliding_window"].is_null()
        || ["attention_bias", "mlp_bias", "tie_word_embeddings"]
            .iter()
            .any(|k| c[*k] == true)
    {
        return Err("unsupported Llama configuration".into());
    }
    let n = |k: &str| {
        c[k].as_u64()
            .filter(|v| (1..=1_000_000).contains(v))
            .map(|v| v as usize)
            .ok_or_else(|| format!("invalid {k}"))
    };
    let float = |k: &str| {
        c[k].as_f64()
            .map(|v| v as f32)
            .filter(|v| v.is_finite() && *v > 0.)
            .ok_or_else(|| format!("invalid {k}"))
    };
    let (h, d, m, heads, groups, vocab, n_layers) = (
        n("hidden_size")?,
        n("head_dim")?,
        n("intermediate_size")?,
        n("num_attention_heads")?,
        n("num_key_value_heads")?,
        n("vocab_size")?,
        n("num_hidden_layers")?,
    );
    if d % 2 != 0
        || h != heads * d
        || heads % groups != 0
        || limit == 0
        || limit > n("max_position_embeddings")?
    {
        return Err("invalid geometry or context".into());
    }
    Ok(ParsedConfig {
        h,
        d,
        m,
        heads,
        kv: groups * d,
        vocab,
        n_layers,
        eps: float("rms_norm_eps")?,
        rope_theta: float("rope_theta")?,
        raw: c,
    })
}

fn rotate(x: &mut [f32], dim: usize, angles: &[(f32, f32)]) {
    let half = dim / 2;
    for head in x.chunks_exact_mut(dim) {
        let (a, b) = head.split_at_mut(half);
        for (i, &(s, c)) in angles.iter().enumerate() {
            let av = a[i];
            let bv = b[i];
            a[i] = av * c - bv * s;
            b[i] = bv * c + av * s;
        }
    }
}

fn attention_f32_single_head(
    query: &[f32],
    keys: &[f32],
    values: &[f32],
    kv_stride: usize,
    kv_offset: usize,
    dim: usize,
    seq_len: usize,
    scale: f32,
    scores: &mut Vec<f32>,
    out_head: &mut [f32],
) {
    scores.clear();
    scores.reserve(seq_len);
    for t in 0..seq_len {
        let krow = &keys[t * kv_stride + kv_offset..t * kv_stride + kv_offset + dim];
        scores.push(dot_f32_f32(query, krow) * scale);
    }
    let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0f32;
    for s in scores.iter_mut() {
        let e = (*s - max).exp();
        *s = e;
        sum += e;
    }
    let inv_sum = sum.recip();
    out_head.fill(0.0);
    for (t, &s) in scores.iter().enumerate() {
        let vrow = &values[t * kv_stride + kv_offset..t * kv_stride + kv_offset + dim];
        axpy_f32(out_head, vrow, s * inv_sum);
    }
}

/// One conversation. Supports exact BF16 reference mode and quantized Q4_K_M / Q5_K_M / Q6_K modes.
pub struct Decoder<'a> {
    embed: Embed<'a>,
    head: Weight<'a>,
    norm: Norm,
    layers: Vec<Layer<'a>>,
    h: usize,
    m: usize,
    dim: usize,
    heads: usize,
    kv: usize,
    vocab: usize,
    limit: usize,
    pos: usize,
    cached_tokens: Vec<usize>,
    eps: f32,
    frequencies: Vec<f32>,
    quantized: bool,
    pool: ThreadPool,
    scratch: Scratch,
}

fn read_safetensors_meta(
    file: &mut File,
) -> Result<(u64, safetensors::tensor::Metadata), String> {
    let err = |e: std::io::Error| e.to_string();
    let mut length = [0u8; 8];
    file.read_exact(&mut length).map_err(err)?;
    let len = u64::from_le_bytes(length);
    if len > 16 * 1024 * 1024 {
        return Err("oversized header".into());
    }
    let mut header = vec![0; len as usize];
    file.read_exact(&mut header).map_err(err)?;
    let meta: safetensors::tensor::Metadata =
        serde_json::from_slice(&header).map_err(|e| e.to_string())?;
    let start = len + 8;
    if file.metadata().map_err(err)?.len().checked_sub(start) != Some(meta.data_len() as u64) {
        return Err("checkpoint length mismatch".into());
    }
    Ok((start, meta))
}

fn read_bf16_tensor(
    file: &mut File,
    start: u64,
    meta: &safetensors::tensor::Metadata,
    name: &str,
    shape: &[usize],
) -> Result<Vec<u8>, String> {
    let err = |e: std::io::Error| e.to_string();
    let t = meta
        .info(&format!("{name}.weight"))
        .ok_or_else(|| format!("missing {name}"))?;
    let size = shape.iter().product::<usize>() * 2;
    if t.dtype != Dtype::BF16
        || t.shape != shape
        || t.data_offsets.1.checked_sub(t.data_offsets.0) != Some(size)
        || t.data_offsets.1 > meta.data_len()
        || size > 1024 * 1024 * 1024
    {
        return Err(format!("bad tensor {name}"));
    }
    file.seek(SeekFrom::Start(start + t.data_offsets.0 as u64))
        .map_err(err)?;
    let mut data = vec![0u8; size];
    file.read_exact(&mut data).map_err(err)?;
    Ok(data)
}

impl<'a> Decoder<'a> {
    /// Exact BF16 reference decoder (FP32 KV cache, exact NumPy parity).
    pub fn load(config: &str, bytes: &'a [u8], limit: usize) -> Result<Self, String> {
        let cfg = parse_config(config, limit)?;
        let st = SafeTensors::deserialize(bytes).map_err(|e| e.to_string())?;
        let get_raw = |name: &str, shape: &[usize]| -> Result<&'a [u8], String> {
            let t = st
                .tensor(&format!("{name}.weight"))
                .map_err(|e| e.to_string())?;
            if t.dtype() != Dtype::BF16 || t.shape() != shape {
                return Err(format!("expected BF16 {shape:?} for {name}"));
            }
            Ok(t.data())
        };
        let get_w = |name: &str, shape: &[usize]| -> Result<Weight<'a>, String> {
            Ok(Weight::Bf16 {
                data: get_raw(name, shape)?.into(),
                cols: shape[1],
            })
        };
        let mut layers = Vec::with_capacity(cfg.n_layers);
        for i in 0..cfg.n_layers {
            let k = get_raw(
                &format!("model.layers.{i}.self_attn.k_proj"),
                &[cfg.kv, cfg.h],
            )?;
            let v = get_raw(
                &format!("model.layers.{i}.self_attn.v_proj"),
                &[cfg.kv, cfg.h],
            )?;
            let mut kv_raw = Vec::with_capacity(k.len() + v.len());
            kv_raw.extend_from_slice(k);
            kv_raw.extend_from_slice(v);
            layers.push(Layer {
                input: Norm::from_bf16(get_raw(
                    &format!("model.layers.{i}.input_layernorm"),
                    &[cfg.h],
                )?),
                post: Norm::from_bf16(get_raw(
                    &format!("model.layers.{i}.post_attention_layernorm"),
                    &[cfg.h],
                )?),
                q: get_w(
                    &format!("model.layers.{i}.self_attn.q_proj"),
                    &[cfg.h, cfg.h],
                )?,
                kv_w: Weight::Bf16 {
                    data: kv_raw.into(),
                    cols: cfg.h,
                },
                o: get_w(
                    &format!("model.layers.{i}.self_attn.o_proj"),
                    &[cfg.h, cfg.h],
                )?,
                gate: get_w(
                    &format!("model.layers.{i}.mlp.gate_proj"),
                    &[cfg.m, cfg.h],
                )?,
                up: get_w(&format!("model.layers.{i}.mlp.up_proj"), &[cfg.m, cfg.h])?,
                down: get_w(
                    &format!("model.layers.{i}.mlp.down_proj"),
                    &[cfg.h, cfg.m],
                )?,
                kv: KvCache::new(false),
            });
        }
        let embed = Embed::Bf16 {
            data: get_raw("model.embed_tokens", &[cfg.vocab, cfg.h])?.into(),
            dim: cfg.h,
        };
        let head = get_w("lm_head", &[cfg.vocab, cfg.h])?;
        let norm = Norm::from_bf16(get_raw("model.norm", &[cfg.h])?);
        Ok(Self::finish(cfg, limit, embed, head, norm, layers, false))
    }

    /// Stream one BF16 tensor at a time from SafeTensors and pack into Q4_K_M (default).
    pub fn packed(config: &str, path: &Path, limit: usize) -> Result<Self, String> {
        let profile = std::env::var("PRAWN_QUANT")
            .ok()
            .and_then(|s| QuantProfile::parse(&s).ok())
            .unwrap_or(QuantProfile::Q4KM);
        Self::packed_with_profile(config, path, limit, profile)
    }

    /// Stream BF16 SafeTensors into a specific quantization profile (Q4KM, Q5KM, Q6K).
    pub fn packed_with_profile(
        config: &str,
        path: &Path,
        limit: usize,
        profile: QuantProfile,
    ) -> Result<Self, String> {
        let cfg = parse_config(config, limit)?;
        let can_quant = cfg.h.is_multiple_of(QK)
            && cfg.m.is_multiple_of(QK)
            && cfg.h.is_multiple_of(4)
            && cfg.kv.is_multiple_of(4)
            && cfg.m.is_multiple_of(4)
            && cfg.vocab.is_multiple_of(4);
        let mut file = File::open(path).map_err(|e| e.to_string())?;
        let (start, meta) = read_safetensors_meta(&mut file)?;

        let load_w = |file: &mut File,
                      name: &str,
                      shape: &[usize],
                      layer_idx: Option<usize>|
         -> Result<Weight<'static>, String> {
            let raw = read_bf16_tensor(file, start, &meta, name, shape)?;
            if can_quant {
                let kind = tensor_quant_kind(name, layer_idx, cfg.n_layers, profile);
                let w = pack_bf16_matrix(&raw, shape[0], shape[1], kind, None);
                Ok(Weight::Quant { w })
            } else {
                Ok(Weight::Bf16 {
                    data: raw.into(),
                    cols: shape[1],
                })
            }
        };

        let mut layers = Vec::with_capacity(cfg.n_layers);
        for i in 0..cfg.n_layers {
            let input = Norm::from_bf16(&read_bf16_tensor(
                &mut file,
                start,
                &meta,
                &format!("model.layers.{i}.input_layernorm"),
                &[cfg.h],
            )?);
            let post = Norm::from_bf16(&read_bf16_tensor(
                &mut file,
                start,
                &meta,
                &format!("model.layers.{i}.post_attention_layernorm"),
                &[cfg.h],
            )?);
            let q = load_w(
                &mut file,
                &format!("model.layers.{i}.self_attn.q_proj"),
                &[cfg.h, cfg.h],
                Some(i),
            )?;
            let k_raw = read_bf16_tensor(
                &mut file,
                start,
                &meta,
                &format!("model.layers.{i}.self_attn.k_proj"),
                &[cfg.kv, cfg.h],
            )?;
            let v_raw = read_bf16_tensor(
                &mut file,
                start,
                &meta,
                &format!("model.layers.{i}.self_attn.v_proj"),
                &[cfg.kv, cfg.h],
            )?;
            let mut kv_raw = Vec::with_capacity(k_raw.len() + v_raw.len());
            kv_raw.extend_from_slice(&k_raw);
            kv_raw.extend_from_slice(&v_raw);
            drop(k_raw);
            drop(v_raw);
            let kv_w = if can_quant {
                let kind = tensor_quant_kind(
                    &format!("model.layers.{i}.self_attn.kv_proj"),
                    Some(i),
                    cfg.n_layers,
                    profile,
                );
                Weight::Quant {
                    w: pack_bf16_matrix(&kv_raw, 2 * cfg.kv, cfg.h, kind, None),
                }
            } else {
                Weight::Bf16 {
                    data: kv_raw.into(),
                    cols: cfg.h,
                }
            };
            let o = load_w(
                &mut file,
                &format!("model.layers.{i}.self_attn.o_proj"),
                &[cfg.h, cfg.h],
                Some(i),
            )?;
            let gate = load_w(
                &mut file,
                &format!("model.layers.{i}.mlp.gate_proj"),
                &[cfg.m, cfg.h],
                Some(i),
            )?;
            let up = load_w(
                &mut file,
                &format!("model.layers.{i}.mlp.up_proj"),
                &[cfg.m, cfg.h],
                Some(i),
            )?;
            let down = load_w(
                &mut file,
                &format!("model.layers.{i}.mlp.down_proj"),
                &[cfg.h, cfg.m],
                Some(i),
            )?;
            layers.push(Layer {
                input,
                post,
                q,
                kv_w,
                o,
                gate,
                up,
                down,
                kv: KvCache::new(can_quant),
            });
        }
        let emb_raw = read_bf16_tensor(
            &mut file,
            start,
            &meta,
            "model.embed_tokens",
            &[cfg.vocab, cfg.h],
        )?;
        let embed = if can_quant && cfg.h.is_multiple_of(32) {
            Embed::Q8 {
                blocks: pack_q8_bf16(&emb_raw),
                dim: cfg.h,
            }
        } else {
            Embed::Bf16 {
                data: emb_raw.into(),
                dim: cfg.h,
            }
        };
        let head = load_w(&mut file, "lm_head", &[cfg.vocab, cfg.h], None)?;
        let norm = Norm::from_bf16(&read_bf16_tensor(
            &mut file,
            start,
            &meta,
            "model.norm",
            &[cfg.h],
        )?);
        Ok(Self::finish(
            cfg, limit, embed, head, norm, layers, can_quant,
        ))
    }

    /// Run BF16 calibration tokens through the model to collect diagonal-Hessian
    /// activation importance `E[x_c^2]` for every linear projection (imatrix quantization).
    pub fn collect_importance(&mut self, sequences: &[Vec<usize>]) -> Result<ImportanceMap, String> {
        let n_layers = self.layers.len();
        let h = self.h;
        let m = self.m;
        let kv = self.kv;
        let dim = self.dim;
        let heads = self.heads;
        let heads_per_kv = h / kv;
        let inv_sqrt_d = (dim as f32).sqrt().recip();
        let mut imp = ImportanceMap {
            in_norm: vec![vec![0.0; h]; n_layers],
            attn_out: vec![vec![0.0; h]; n_layers],
            post_norm: vec![vec![0.0; h]; n_layers],
            mlp_mid: vec![vec![0.0; m]; n_layers],
            head_in: vec![0.0; h],
        };
        let mut total_tokens = 0usize;
        for seq in sequences {
            self.reset();
            for &id in seq {
                if id >= self.vocab || self.pos >= self.limit {
                    return Err("invalid calibration token".into());
                }
                self.embed.lookup_into(id, &mut self.scratch.x);
                let pos_f = self.pos as f32;
                for (dst, &freq) in self.scratch.angles.iter_mut().zip(&self.frequencies) {
                    *dst = (pos_f / freq).sin_cos();
                }
                let seq_len = self.pos + 1;
                for (li, layer) in self.layers.iter_mut().enumerate() {
                    layer
                        .input
                        .apply(&self.scratch.x, self.eps, &mut self.scratch.y);
                    for (acc, &v) in imp.in_norm[li].iter_mut().zip(&self.scratch.y) {
                        *acc += v * v;
                    }
                    layer.q.mul_bf16(&self.scratch.y, &mut self.scratch.q);
                    layer
                        .kv_w
                        .mul_bf16(&self.scratch.y, &mut self.scratch.kv_out);
                    let q = &mut self.scratch.q;
                    let (k, v) = self.scratch.kv_out.split_at_mut(kv);
                    rotate(q, dim, &self.scratch.angles);
                    rotate(k, dim, &self.scratch.angles);
                    layer.kv.push(k, v);
                    if let KvCache::F32 { keys, values } = &layer.kv {
                        for head_i in 0..heads {
                            let kv_offset = (head_i / heads_per_kv) * dim;
                            attention_f32_single_head(
                                &q[head_i * dim..(head_i + 1) * dim],
                                keys,
                                values,
                                kv,
                                kv_offset,
                                dim,
                                seq_len,
                                inv_sqrt_d,
                                &mut self.scratch.scores,
                                &mut self.scratch.attn_out[head_i * dim..(head_i + 1) * dim],
                            );
                        }
                    }
                    for (acc, &v) in imp.attn_out[li].iter_mut().zip(&self.scratch.attn_out) {
                        *acc += v * v;
                    }
                    layer
                        .o
                        .mul_bf16(&self.scratch.attn_out, &mut self.scratch.o_out);
                    for (a, &b) in self.scratch.x.iter_mut().zip(&self.scratch.o_out) {
                        *a += b;
                    }
                    layer
                        .post
                        .apply(&self.scratch.x, self.eps, &mut self.scratch.z);
                    for (acc, &v) in imp.post_norm[li].iter_mut().zip(&self.scratch.z) {
                        *acc += v * v;
                    }
                    layer.gate.mul_bf16(&self.scratch.z, &mut self.scratch.gate);
                    layer.up.mul_bf16(&self.scratch.z, &mut self.scratch.up);
                    for (a, &b) in self.scratch.gate.iter_mut().zip(&self.scratch.up) {
                        *a = *a / (1.0 + (-*a).exp()) * b;
                    }
                    for (acc, &v) in imp.mlp_mid[li].iter_mut().zip(&self.scratch.gate) {
                        *acc += v * v;
                    }
                    layer
                        .down
                        .mul_bf16(&self.scratch.gate, &mut self.scratch.down_out);
                    for (a, &b) in self.scratch.x.iter_mut().zip(&self.scratch.down_out) {
                        *a += b;
                    }
                }
                self.norm
                    .apply(&self.scratch.x, self.eps, &mut self.scratch.y);
                for (acc, &v) in imp.head_in.iter_mut().zip(&self.scratch.y) {
                    *acc += v * v;
                }
                self.pos += 1;
                self.cached_tokens.push(id);
                total_tokens += 1;
            }
        }
        if total_tokens > 0 {
            let inv = 1.0 / total_tokens as f32;
            for v in imp
                .in_norm
                .iter_mut()
                .chain(&mut imp.attn_out)
                .chain(&mut imp.post_norm)
                .chain(&mut imp.mlp_mid)
                .chain(std::iter::once(&mut imp.head_in))
            {
                for x in v.iter_mut() {
                    *x *= inv;
                }
            }
        }
        Ok(imp)
    }

    /// Offline quantize a BF16 SafeTensors model directory into a compact, fast-loading `.prawnq` file.
    pub fn quantize_to_file(
        model_dir: &Path,
        out_path: &Path,
        profile: QuantProfile,
    ) -> Result<u64, String> {
        Self::quantize_to_file_with_importance(model_dir, out_path, profile, None)
    }

    /// Offline quantize with optional activation importance matrix (`imatrix`) for minimal KL loss.
    pub fn quantize_to_file_with_importance(
        model_dir: &Path,
        out_path: &Path,
        profile: QuantProfile,
        imp: Option<&ImportanceMap>,
    ) -> Result<u64, String> {
        let config_str = std::fs::read_to_string(model_dir.join("config.json"))
            .map_err(|e| e.to_string())?;
        let cfg = parse_config(&config_str, 1)?;
        if !(cfg.h.is_multiple_of(QK)
            && cfg.m.is_multiple_of(QK)
            && cfg.h.is_multiple_of(4)
            && cfg.kv.is_multiple_of(4)
            && cfg.m.is_multiple_of(4)
            && cfg.vocab.is_multiple_of(4))
        {
            return Err("model dimensions must be multiples of 256 (cols) and 4 (rows)".into());
        }
        let mut src =
            File::open(model_dir.join("model.safetensors")).map_err(|e| e.to_string())?;
        let (start, meta) = read_safetensors_meta(&mut src)?;

        struct Entry {
            name: String,
            kind: String,
            rows: usize,
            cols: usize,
            data: Vec<u8>,
        }
        let mut entries: Vec<Entry> = Vec::new();

        let f32_bytes = |v: &[f32]| -> Vec<u8> {
            v.iter().flat_map(|x| x.to_le_bytes()).collect()
        };

        // Embed tokens -> Q8_0
        let emb_raw = read_bf16_tensor(
            &mut src,
            start,
            &meta,
            "model.embed_tokens",
            &[cfg.vocab, cfg.h],
        )?;
        let emb_q8 = pack_q8_bf16(&emb_raw);
        let mut emb_bytes = Vec::with_capacity(emb_q8.len() * std::mem::size_of::<BlockQ8>());
        for b in &emb_q8 {
            emb_bytes.extend_from_slice(&b.d.to_le_bytes());
            for &q in &b.qs {
                emb_bytes.push(q as u8);
            }
        }
        entries.push(Entry {
            name: "model.embed_tokens".into(),
            kind: "q8_0".into(),
            rows: cfg.vocab,
            cols: cfg.h,
            data: emb_bytes,
        });

        // Final norm -> f32
        let norm_raw = read_bf16_tensor(&mut src, start, &meta, "model.norm", &[cfg.h])?;
        let norm_f32: Vec<f32> = norm_raw.chunks_exact(2).map(unpack).collect();
        entries.push(Entry {
            name: "model.norm".into(),
            kind: "f32".into(),
            rows: 1,
            cols: cfg.h,
            data: f32_bytes(&norm_f32),
        });

        // lm_head
        {
            let raw = read_bf16_tensor(&mut src, start, &meta, "lm_head", &[cfg.vocab, cfg.h])?;
            let kind = tensor_quant_kind("lm_head", None, cfg.n_layers, profile);
            let qw = pack_bf16_matrix(
                &raw,
                cfg.vocab,
                cfg.h,
                kind,
                imp.map(|im| im.head_in.as_slice()),
            );
            entries.push(Entry {
                name: "lm_head".into(),
                kind: qw.kind_name().into(),
                rows: cfg.vocab,
                cols: cfg.h,
                data: qw.as_bytes().to_vec(),
            });
        }

        // Layers
        for i in 0..cfg.n_layers {
            for norm_name in ["input_layernorm", "post_attention_layernorm"] {
                let full = format!("model.layers.{i}.{norm_name}");
                let raw = read_bf16_tensor(&mut src, start, &meta, &full, &[cfg.h])?;
                let vals: Vec<f32> = raw.chunks_exact(2).map(unpack).collect();
                entries.push(Entry {
                    name: full,
                    kind: "f32".into(),
                    rows: 1,
                    cols: cfg.h,
                    data: f32_bytes(&vals),
                });
            }
            // q_proj + fused kv_proj ([k_proj; v_proj])
            let q_full = format!("model.layers.{i}.self_attn.q_proj");
            let q_raw = read_bf16_tensor(&mut src, start, &meta, &q_full, &[cfg.h, cfg.h])?;
            let q_kind = tensor_quant_kind(&q_full, Some(i), cfg.n_layers, profile);
            let q_w = pack_bf16_matrix(
                &q_raw,
                cfg.h,
                cfg.h,
                q_kind,
                imp.map(|im| im.in_norm[i].as_slice()),
            );
            entries.push(Entry {
                name: q_full,
                kind: q_w.kind_name().into(),
                rows: cfg.h,
                cols: cfg.h,
                data: q_w.as_bytes().to_vec(),
            });

            let k_raw = read_bf16_tensor(
                &mut src,
                start,
                &meta,
                &format!("model.layers.{i}.self_attn.k_proj"),
                &[cfg.kv, cfg.h],
            )?;
            let v_raw = read_bf16_tensor(
                &mut src,
                start,
                &meta,
                &format!("model.layers.{i}.self_attn.v_proj"),
                &[cfg.kv, cfg.h],
            )?;
            let mut kv_raw = Vec::with_capacity(k_raw.len() + v_raw.len());
            kv_raw.extend_from_slice(&k_raw);
            kv_raw.extend_from_slice(&v_raw);
            let kv_full = format!("model.layers.{i}.self_attn.kv_proj");
            let kv_kind = tensor_quant_kind(&kv_full, Some(i), cfg.n_layers, profile);
            let kv_w = pack_bf16_matrix(
                &kv_raw,
                2 * cfg.kv,
                cfg.h,
                kv_kind,
                imp.map(|im| im.in_norm[i].as_slice()),
            );
            entries.push(Entry {
                name: kv_full,
                kind: kv_w.kind_name().into(),
                rows: 2 * cfg.kv,
                cols: cfg.h,
                data: kv_w.as_bytes().to_vec(),
            });

            for (suffix, rows, cols, im_slice) in [
                (
                    "self_attn.o_proj",
                    cfg.h,
                    cfg.h,
                    imp.map(|im| im.attn_out[i].as_slice()),
                ),
                (
                    "mlp.gate_proj",
                    cfg.m,
                    cfg.h,
                    imp.map(|im| im.post_norm[i].as_slice()),
                ),
                (
                    "mlp.up_proj",
                    cfg.m,
                    cfg.h,
                    imp.map(|im| im.post_norm[i].as_slice()),
                ),
                (
                    "mlp.down_proj",
                    cfg.h,
                    cfg.m,
                    imp.map(|im| im.mlp_mid[i].as_slice()),
                ),
            ] {
                let full = format!("model.layers.{i}.{suffix}");
                let raw = read_bf16_tensor(&mut src, start, &meta, &full, &[rows, cols])?;
                let kind = tensor_quant_kind(&full, Some(i), cfg.n_layers, profile);
                let qw = pack_bf16_matrix(&raw, rows, cols, kind, im_slice);
                entries.push(Entry {
                    name: full,
                    kind: qw.kind_name().into(),
                    rows,
                    cols,
                    data: qw.as_bytes().to_vec(),
                });
            }
        }

        // Build 64-byte aligned tensor directory.
        let mut tensor_meta = serde_json::Map::new();
        let mut offset = 0u64;
        for e in &entries {
            let aligned = (offset + 63) & !63;
            offset = aligned;
            tensor_meta.insert(
                e.name.clone(),
                json!({
                    "kind": e.kind,
                    "rows": e.rows,
                    "cols": e.cols,
                    "offset": offset,
                    "bytes": e.data.len(),
                }),
            );
            offset += e.data.len() as u64;
        }
        let header = json!({
            "format_version": 2,
            "profile": profile.name(),
            "config": cfg.raw,
            "tensors": tensor_meta,
        });
        let mut header_bytes = serde_json::to_vec(&header).map_err(|e| e.to_string())?;
        // Pad header so data payload starts on a 64-byte boundary.
        let preamble = 8 + 8 + header_bytes.len();
        let pad = (64 - (preamble % 64)) % 64;
        header_bytes.resize(header_bytes.len() + pad, b' ');

        let tmp_path = out_path.with_extension("prawnq.part");
        let file = File::create(&tmp_path).map_err(|e| e.to_string())?;
        let mut w = BufWriter::with_capacity(4 * 1024 * 1024, file);
        let err = |e: std::io::Error| e.to_string();
        w.write_all(PRAWNQ_MAGIC).map_err(err)?;
        w.write_all(&(header_bytes.len() as u64).to_le_bytes())
            .map_err(err)?;
        w.write_all(&header_bytes).map_err(err)?;
        let mut written = 0u64;
        let zeros = [0u8; 64];
        for e in &entries {
            let aligned = (written + 63) & !63;
            if aligned > written {
                w.write_all(&zeros[..(aligned - written) as usize])
                    .map_err(err)?;
                written = aligned;
            }
            w.write_all(&e.data).map_err(err)?;
            written += e.data.len() as u64;
        }
        w.flush().map_err(err)?;
        drop(w);
        std::fs::rename(&tmp_path, out_path).map_err(err)?;
        let total = std::fs::metadata(out_path).map_err(err)?.len();
        Ok(total)
    }

    /// Fast direct load of a pre-quantized `.prawnq` file (zero startup quantization!).
    pub fn load_prawnq(path: &Path, limit: usize) -> Result<Self, String> {
        let err = |e: std::io::Error| e.to_string();
        let file = File::open(path).map_err(err)?;
        let file_len = file.metadata().map_err(err)?.len();
        let mut r = BufReader::with_capacity(4 * 1024 * 1024, file);
        let mut magic = [0u8; 8];
        r.read_exact(&mut magic).map_err(err)?;
        if &magic != PRAWNQ_MAGIC {
            return Err("invalid .prawnq magic".into());
        }
        let mut hlen_buf = [0u8; 8];
        r.read_exact(&mut hlen_buf).map_err(err)?;
        let hlen = u64::from_le_bytes(hlen_buf);
        if hlen > 16 * 1024 * 1024 {
            return Err("oversized .prawnq header".into());
        }
        let mut hbytes = vec![0u8; hlen as usize];
        r.read_exact(&mut hbytes).map_err(err)?;
        let header: Value = serde_json::from_slice(&hbytes).map_err(|e| e.to_string())?;
        if header["format_version"] != 2 {
            return Err("unsupported .prawnq format version (re-quantize with current binary)".into());
        }
        let cfg_str = serde_json::to_string(&header["config"]).map_err(|e| e.to_string())?;
        let cfg = parse_config(&cfg_str, limit)?;
        let payload_start = 16 + hlen;
        let tensors = header["tensors"]
            .as_object()
            .ok_or("missing tensors map in .prawnq")?;

        let mut read_entry = |name: &str| -> Result<(String, usize, usize, Vec<u8>), String> {
            let meta = tensors
                .get(name)
                .ok_or_else(|| format!("missing tensor {name}"))?;
            let kind = meta["kind"].as_str().ok_or("bad kind")?.to_string();
            let rows = meta["rows"].as_u64().ok_or("bad rows")? as usize;
            let cols = meta["cols"].as_u64().ok_or("bad cols")? as usize;
            let off = meta["offset"].as_u64().ok_or("bad offset")?;
            let bytes = meta["bytes"].as_u64().ok_or("bad bytes")? as usize;
            if payload_start
                .checked_add(off)
                .and_then(|p| p.checked_add(bytes as u64))
                .is_none_or(|end| end > file_len)
            {
                return Err(format!("out-of-bounds tensor {name}"));
            }
            r.seek(SeekFrom::Start(payload_start + off)).map_err(err)?;
            let mut buf = vec![0u8; bytes];
            r.read_exact(&mut buf).map_err(err)?;
            Ok((kind, rows, cols, buf))
        };

        let read_norm = |read_entry: &mut dyn FnMut(&str) -> Result<(String, usize, usize, Vec<u8>), String>,
                         name: &str,
                         expected: usize|
         -> Result<Norm, String> {
            let (kind, _, cols, buf) = read_entry(name)?;
            if kind != "f32" || cols != expected || buf.len() != expected * 4 {
                return Err(format!("bad norm {name}"));
            }
            let vals = buf
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();
            Ok(Norm(vals))
        };

        let read_qw = |read_entry: &mut dyn FnMut(&str) -> Result<(String, usize, usize, Vec<u8>), String>,
                       name: &str,
                       erows: usize,
                       ecols: usize|
         -> Result<Weight<'static>, String> {
            let (kind, rows, cols, buf) = read_entry(name)?;
            if rows != erows || cols != ecols {
                return Err(format!("shape mismatch for {name}"));
            }
            let w = QuantWeights::from_bytes(&kind, &buf)?;
            Ok(Weight::Quant { w })
        };

        // Embed
        let (ekind, erows, ecols, ebuf) = read_entry("model.embed_tokens")?;
        if ekind != "q8_0" || erows != cfg.vocab || ecols != cfg.h {
            return Err("bad embed_tokens in .prawnq".into());
        }
        let bsz = 36usize; // 4-byte f32 + 32-byte i8
        if ebuf.len() != (cfg.vocab * cfg.h / 32) * bsz {
            return Err("bad embed_tokens length".into());
        }
        let blocks = ebuf
            .chunks_exact(bsz)
            .map(|c| {
                let d = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                let qs = std::array::from_fn(|i| c[4 + i] as i8);
                BlockQ8 { d, qs }
            })
            .collect();
        let embed = Embed::Q8 { blocks, dim: cfg.h };
        let norm = read_norm(&mut read_entry, "model.norm", cfg.h)?;
        let head = read_qw(&mut read_entry, "lm_head", cfg.vocab, cfg.h)?;

        let mut layers = Vec::with_capacity(cfg.n_layers);
        for i in 0..cfg.n_layers {
            let input = read_norm(
                &mut read_entry,
                &format!("model.layers.{i}.input_layernorm"),
                cfg.h,
            )?;
            let post = read_norm(
                &mut read_entry,
                &format!("model.layers.{i}.post_attention_layernorm"),
                cfg.h,
            )?;
            let q = read_qw(
                &mut read_entry,
                &format!("model.layers.{i}.self_attn.q_proj"),
                cfg.h,
                cfg.h,
            )?;
            let kv_w = read_qw(
                &mut read_entry,
                &format!("model.layers.{i}.self_attn.kv_proj"),
                2 * cfg.kv,
                cfg.h,
            )?;
            let o = read_qw(
                &mut read_entry,
                &format!("model.layers.{i}.self_attn.o_proj"),
                cfg.h,
                cfg.h,
            )?;
            let gate = read_qw(
                &mut read_entry,
                &format!("model.layers.{i}.mlp.gate_proj"),
                cfg.m,
                cfg.h,
            )?;
            let up = read_qw(
                &mut read_entry,
                &format!("model.layers.{i}.mlp.up_proj"),
                cfg.m,
                cfg.h,
            )?;
            let down = read_qw(
                &mut read_entry,
                &format!("model.layers.{i}.mlp.down_proj"),
                cfg.h,
                cfg.m,
            )?;
            layers.push(Layer {
                input,
                post,
                q,
                kv_w,
                o,
                gate,
                up,
                down,
                kv: KvCache::new(true),
            });
        }

        Ok(Self::finish(cfg, limit, embed, head, norm, layers, true))
    }

    fn finish(
        cfg: ParsedConfig,
        limit: usize,
        embed: Embed<'a>,
        head: Weight<'a>,
        norm: Norm,
        layers: Vec<Layer<'a>>,
        quantized: bool,
    ) -> Self {
        let frequencies: Vec<f32> = (0..cfg.d / 2)
            .map(|i| cfg.rope_theta.powf(2.0 * i as f32 / cfg.d as f32))
            .collect();
        let scratch = Scratch::new(cfg.h, cfg.kv, cfg.m, cfg.d, cfg.vocab);
        let pool = ThreadPool::new(ThreadPool::default_threads());
        Self {
            embed,
            head,
            norm,
            layers,
            h: cfg.h,
            m: cfg.m,
            dim: cfg.d,
            heads: cfg.heads,
            kv: cfg.kv,
            vocab: cfg.vocab,
            limit,
            pos: 0,
            cached_tokens: Vec::new(),
            eps: cfg.eps,
            frequencies,
            quantized,
            pool,
            scratch,
        }
    }

    pub fn vocab_size(&self) -> usize {
        self.vocab
    }

    pub fn num_threads(&self) -> usize {
        self.pool.num_threads()
    }

    pub fn reset(&mut self) {
        self.pos = 0;
        self.cached_tokens.clear();
        for layer in &mut self.layers {
            layer.kv.clear();
        }
    }

    /// Reuse any matching token prefix already in KV cache; always leaves at least 1 token to run.
    fn retain_prefix(&mut self, ids: &[usize]) -> usize {
        let common = self
            .cached_tokens
            .iter()
            .zip(ids)
            .take_while(|(a, b)| a == b)
            .count();
        let keep = common.min(ids.len().saturating_sub(1));
        if keep < self.pos {
            self.pos = keep;
            self.cached_tokens.truncate(keep);
            for layer in &mut self.layers {
                layer.kv.truncate(keep * self.kv);
            }
        }
        keep
    }

    /// Compute logits for a single newly appended token (decode step).
    pub fn step(&mut self, id: usize) -> Result<Vec<f32>, String> {
        self.forward_one(id)?;
        self.project_head();
        Ok(self.scratch.logits.clone())
    }

    /// Advance the KV cache for a prompt (reusing cached prefix if matching), using
    /// batched GEMM prefill when quantized and projecting logits only for the final token.
    pub fn prefill(&mut self, ids: &[usize]) -> Result<Vec<f32>, String> {
        if ids.is_empty() || ids.len() > self.limit || ids.iter().any(|&id| id >= self.vocab) {
            return Err("invalid prompt".into());
        }
        let keep = self.retain_prefix(ids);
        let remaining = &ids[keep..];
        if self.quantized && remaining.len() > 1 {
            // Process prompt in batched GEMM chunks of up to 64 tokens!
            const CHUNK: usize = 64;
            for chunk in remaining.chunks(CHUNK) {
                self.forward_batch(chunk)?;
            }
        } else {
            for &id in remaining {
                self.forward_one(id)?;
            }
        }
        self.project_head();
        Ok(self.scratch.logits.clone())
    }

    fn project_head(&mut self) {
        self.norm
            .apply(&self.scratch.x, self.eps, &mut self.scratch.y);
        if let Some(w) = self.head.as_quant() {
            quantize_q8k(&self.scratch.y, &mut self.scratch.q8_h);
            gemv_q8k(&self.pool, w, &self.scratch.q8_h, &mut self.scratch.logits);
        } else {
            self.head.mul_bf16(&self.scratch.y, &mut self.scratch.logits);
        }
    }

    fn forward_one(&mut self, id: usize) -> Result<(), String> {
        if id >= self.vocab || self.pos >= self.limit {
            return Err("invalid token or context full".into());
        }
        let h = self.h;
        let kv = self.kv;
        let dim = self.dim;
        let heads = self.heads;
        let heads_per_kv = h / kv;
        let inv_sqrt_d = (dim as f32).sqrt().recip();

        self.embed.lookup_into(id, &mut self.scratch.x);
        let pos_f = self.pos as f32;
        for (dst, &freq) in self.scratch.angles.iter_mut().zip(&self.frequencies) {
            *dst = (pos_f / freq).sin_cos();
        }
        let seq_len = self.pos + 1;

        for layer in &mut self.layers {
            layer
                .input
                .apply(&self.scratch.x, self.eps, &mut self.scratch.y);
            if layer.q.is_quant() {
                quantize_q8k(&self.scratch.y, &mut self.scratch.q8_h);
                gemv_qkv(
                    &self.pool,
                    layer.q.as_quant().unwrap(),
                    h,
                    layer.kv_w.as_quant().unwrap(),
                    2 * kv,
                    &self.scratch.q8_h,
                    &mut self.scratch.q,
                    &mut self.scratch.kv_out,
                );
            } else {
                layer.q.mul_bf16(&self.scratch.y, &mut self.scratch.q);
                layer.kv_w.mul_bf16(&self.scratch.y, &mut self.scratch.kv_out);
            }

            let q = &mut self.scratch.q;
            let (k, v) = self.scratch.kv_out.split_at_mut(kv);
            rotate(q, dim, &self.scratch.angles);
            rotate(k, dim, &self.scratch.angles);
            layer.kv.push(k, v);

            // Attention across query heads (hardware SIMD + parallel for F16 KV cache).
            match &layer.kv {
                KvCache::F16 { keys, values } => {
                    attention_gqa_f16(
                        &self.pool,
                        q,
                        keys,
                        values,
                        heads,
                        kv,
                        dim,
                        seq_len,
                        &mut self.scratch.attn_out,
                    );
                }
                KvCache::F32 { keys, values } => {
                    for head_i in 0..heads {
                        let kv_offset = (head_i / heads_per_kv) * dim;
                        let query = &q[head_i * dim..(head_i + 1) * dim];
                        let out_head =
                            &mut self.scratch.attn_out[head_i * dim..(head_i + 1) * dim];
                        attention_f32_single_head(
                            query,
                            keys,
                            values,
                            kv,
                            kv_offset,
                            dim,
                            seq_len,
                            inv_sqrt_d,
                            &mut self.scratch.scores,
                            out_head,
                        );
                    }
                }
            }

            // O-proj + residual add
            if let Some(wo) = layer.o.as_quant() {
                quantize_q8k(&self.scratch.attn_out, &mut self.scratch.q8_h);
                gemv_q8k_add(&self.pool, wo, &self.scratch.q8_h, &mut self.scratch.x);
            } else {
                layer
                    .o
                    .mul_bf16(&self.scratch.attn_out, &mut self.scratch.o_out);
                for (a, &b) in self.scratch.x.iter_mut().zip(&self.scratch.o_out) {
                    *a += b;
                }
            }

            // Post-norm + Fused Gate/Up + SiLU
            layer
                .post
                .apply(&self.scratch.x, self.eps, &mut self.scratch.z);
            if let (Some(wg), Some(wu)) = (layer.gate.as_quant(), layer.up.as_quant()) {
                quantize_q8k(&self.scratch.z, &mut self.scratch.q8_h);
                gemv_gate_up_silu(&self.pool, wg, wu, &self.scratch.q8_h, &mut self.scratch.gate);
            } else {
                layer.gate.mul_bf16(&self.scratch.z, &mut self.scratch.gate);
                layer.up.mul_bf16(&self.scratch.z, &mut self.scratch.up);
                for (a, &b) in self.scratch.gate.iter_mut().zip(&self.scratch.up) {
                    *a = *a / (1.0 + (-*a).exp()) * b;
                }
            }

            // Down-proj + residual add
            if let Some(wd) = layer.down.as_quant() {
                quantize_q8k(&self.scratch.gate, &mut self.scratch.q8_m);
                gemv_q8k_add(&self.pool, wd, &self.scratch.q8_m, &mut self.scratch.x);
            } else {
                layer
                    .down
                    .mul_bf16(&self.scratch.gate, &mut self.scratch.down_out);
                for (a, &b) in self.scratch.x.iter_mut().zip(&self.scratch.down_out) {
                    *a += b;
                }
            }
        }
        self.pos += 1;
        self.cached_tokens.push(id);
        Ok(())
    }

    /// Batched GEMM prefill for `chunk.len() <= 64` tokens!
    /// Loads each weight tile ONCE and multiplies against all tokens in the chunk.
    fn forward_batch(&mut self, chunk: &[usize]) -> Result<(), String> {
        let batch = chunk.len();
        if self.pos + batch > self.limit {
            return Err("context full".into());
        }
        let h = self.h;
        let m = self.m;
        let kv = self.kv;
        let dim = self.dim;
        let heads = self.heads;
        let heads_per_kv = h / kv;
        let inv_sqrt_d = (dim as f32).sqrt().recip();
        let n_sb_h = h / QK;
        let n_sb_m = m / QK;

        let mut x_buf = vec![0.0f32; batch * h];
        for (t, &id) in chunk.iter().enumerate() {
            self.embed.lookup_into(id, &mut x_buf[t * h..(t + 1) * h]);
        }

        // Precompute RoPE angles for all positions in the chunk.
        let mut all_angles = Vec::with_capacity(batch * (dim / 2));
        for t in 0..batch {
            let p = (self.pos + t) as f32;
            for &freq in &self.frequencies {
                all_angles.push((p / freq).sin_cos());
            }
        }

        let mut y_buf = vec![0.0f32; batch * h];
        let mut q_buf = vec![0.0f32; batch * h];
        let mut kv_buf = vec![0.0f32; batch * (2 * kv)];
        let mut attn_buf = vec![0.0f32; batch * h];
        let mut o_buf = vec![0.0f32; batch * h];
        let mut gate_buf = vec![0.0f32; batch * m];
        let mut up_buf = vec![0.0f32; batch * m];
        let mut q8_h_batch = vec![Q8K::default(); batch * n_sb_h];
        let mut q8_m_batch = vec![Q8K::default(); batch * n_sb_m];
        let mut scores = Vec::with_capacity(self.pos + batch);

        for layer in &mut self.layers {
            // 1. RMSNorm + parallel Q8K quantize batch
            for t in 0..batch {
                layer
                    .input
                    .apply(&x_buf[t * h..(t + 1) * h], self.eps, &mut y_buf[t * h..(t + 1) * h]);
            }
            quantize_q8k_batch(&self.pool, &y_buf, h, batch, &mut q8_h_batch);

            // 2. Batched GEMM Q and KV
            gemm_q8k(
                &self.pool,
                layer.q.as_quant().unwrap(),
                &q8_h_batch,
                n_sb_h,
                batch,
                h,
                &mut q_buf,
            );
            gemm_q8k(
                &self.pool,
                layer.kv_w.as_quant().unwrap(),
                &q8_h_batch,
                n_sb_h,
                batch,
                2 * kv,
                &mut kv_buf,
            );

            // 3. RoPE + push KV cache for all batch tokens
            let half = dim / 2;
            for t in 0..batch {
                let angles = &all_angles[t * half..(t + 1) * half];
                rotate(&mut q_buf[t * h..(t + 1) * h], dim, angles);
                let kv_row = &mut kv_buf[t * (2 * kv)..(t + 1) * (2 * kv)];
                let (k, v) = kv_row.split_at_mut(kv);
                rotate(k, dim, angles);
                layer.kv.push(k, v);
            }

            // 4. Parallel SIMD causal GQA attention for all batch tokens!
            match &layer.kv {
                KvCache::F16 { keys, values } => {
                    attention_gqa_batch_f16(
                        &self.pool,
                        &q_buf,
                        h,
                        keys,
                        values,
                        heads,
                        kv,
                        dim,
                        self.pos,
                        batch,
                        &mut attn_buf,
                    );
                }
                KvCache::F32 { keys, values } => {
                    for t in 0..batch {
                        let seq_len = self.pos + t + 1;
                        let q = &q_buf[t * h..(t + 1) * h];
                        let out_tok = &mut attn_buf[t * h..(t + 1) * h];
                        for head_i in 0..heads {
                            let kv_offset = (head_i / heads_per_kv) * dim;
                            attention_f32_single_head(
                                &q[head_i * dim..(head_i + 1) * dim],
                                keys,
                                values,
                                kv,
                                kv_offset,
                                dim,
                                seq_len,
                                inv_sqrt_d,
                                &mut scores,
                                &mut out_tok[head_i * dim..(head_i + 1) * dim],
                            );
                        }
                    }
                }
            }

            // 5. Parallel Q8K quantize attn_out -> Batched GEMM O-proj -> residual add
            quantize_q8k_batch(&self.pool, &attn_buf, h, batch, &mut q8_h_batch);
            gemm_q8k(
                &self.pool,
                layer.o.as_quant().unwrap(),
                &q8_h_batch,
                n_sb_h,
                batch,
                h,
                &mut o_buf,
            );
            for (a, &b) in x_buf.iter_mut().zip(&o_buf) {
                *a += b;
            }

            // 6. Post-norm + parallel quantize -> Batched GEMM Gate & Up -> SiLU*Up
            for t in 0..batch {
                layer
                    .post
                    .apply(&x_buf[t * h..(t + 1) * h], self.eps, &mut y_buf[t * h..(t + 1) * h]);
            }
            quantize_q8k_batch(&self.pool, &y_buf, h, batch, &mut q8_h_batch);
            gemm_q8k(
                &self.pool,
                layer.gate.as_quant().unwrap(),
                &q8_h_batch,
                n_sb_h,
                batch,
                m,
                &mut gate_buf,
            );
            gemm_q8k(
                &self.pool,
                layer.up.as_quant().unwrap(),
                &q8_h_batch,
                n_sb_h,
                batch,
                m,
                &mut up_buf,
            );
            for (g, &u) in gate_buf.iter_mut().zip(&up_buf) {
                *g = *g / (1.0 + (-*g).exp()) * u;
            }

            // 7. Parallel quantize MLP mid -> Batched GEMM Down-proj -> residual add
            quantize_q8k_batch(&self.pool, &gate_buf, m, batch, &mut q8_m_batch);
            gemm_q8k(
                &self.pool,
                layer.down.as_quant().unwrap(),
                &q8_m_batch,
                n_sb_m,
                batch,
                h,
                &mut o_buf,
            );
            for (a, &b) in x_buf.iter_mut().zip(&o_buf) {
                *a += b;
            }
        }

        // Copy final token's hidden state into `scratch.x` for `project_head`.
        self.scratch
            .x
            .copy_from_slice(&x_buf[(batch - 1) * h..batch * h]);
        self.pos += batch;
        self.cached_tokens.extend_from_slice(chunk);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bf16_projection_includes_partial_vectors() {
        for n in 1..=33 {
            let x: Vec<_> = (0..n).map(|i| i as f32 + 1.).collect();
            let bytes: Vec<_> = (0..2 * n)
                .flat_map(|i| if i < n { 0x3f80u16 } else { 0xc000u16 }.to_le_bytes())
                .collect();
            let sum = x.iter().sum::<f32>();
            let w = Weight::Bf16 {
                data: bytes.as_slice().into(),
                cols: n,
            };
            let mut out = vec![0.0; 2];
            w.mul_bf16(&x, &mut out);
            assert_eq!(out, [sum, -2. * sum]);
        }
    }

    #[test]
    fn batched_prefill_and_prawnq_roundtrip_match_sequential() {
        // Build a synthetic 256-wide quantized model to test .prawnq roundtrip,
        // batched GEMM prefill vs sequential step, and KV prefix cache reuse!
        let tmp = std::env::temp_dir().join(format!("prawn_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();

        let (h, d, m, heads, groups, vocab) = (256, 64, 256, 4, 2, 64);
        let kv = groups * d;
        let cfg = json!({
            "model_type": "llama",
            "hidden_act": "silu",
            "hidden_size": h,
            "head_dim": d,
            "intermediate_size": m,
            "num_attention_heads": heads,
            "num_key_value_heads": groups,
            "vocab_size": vocab,
            "max_position_embeddings": 128,
            "num_hidden_layers": 2,
            "rms_norm_eps": 1e-6,
            "rope_theta": 5000000,
            "tie_word_embeddings": false
        });
        std::fs::write(tmp.join("config.json"), cfg.to_string()).unwrap();

        let mut header = serde_json::Map::new();
        let mut data = Vec::<u8>::new();
        let mut seed = 123456789u64;
        let mut next_f32 = || -> f32 {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let v = ((seed >> 40) as f32) / (1u32 << 24) as f32;
            (v - 0.5) * 0.12
        };
        let mut add = |name: &str, shape: &[usize], is_norm: bool| {
            let count: usize = shape.iter().product();
            let start = data.len();
            for _ in 0..count {
                let val = if is_norm { 1.0 } else { next_f32() };
                let bits = (val.to_bits() >> 16) as u16;
                data.extend_from_slice(&bits.to_le_bytes());
            }
            header.insert(
                format!("{name}.weight"),
                json!({"dtype": "BF16", "shape": shape, "data_offsets": [start, data.len()]}),
            );
        };
        add("model.embed_tokens", &[vocab, h], false);
        add("lm_head", &[vocab, h], false);
        add("model.norm", &[h], true);
        for i in 0..2 {
            add(&format!("model.layers.{i}.input_layernorm"), &[h], true);
            add(&format!("model.layers.{i}.post_attention_layernorm"), &[h], true);
            add(&format!("model.layers.{i}.self_attn.q_proj"), &[h, h], false);
            add(&format!("model.layers.{i}.self_attn.k_proj"), &[kv, h], false);
            add(&format!("model.layers.{i}.self_attn.v_proj"), &[kv, h], false);
            add(&format!("model.layers.{i}.self_attn.o_proj"), &[h, h], false);
            add(&format!("model.layers.{i}.mlp.gate_proj"), &[m, h], false);
            add(&format!("model.layers.{i}.mlp.up_proj"), &[m, h], false);
            add(&format!("model.layers.{i}.mlp.down_proj"), &[h, m], false);
        }
        let mut meta = serde_json::to_vec(&header).unwrap();
        while !meta.len().is_multiple_of(8) {
            meta.push(b' ');
        }
        let mut st_bytes = Vec::with_capacity(8 + meta.len() + data.len());
        st_bytes.extend_from_slice(&(meta.len() as u64).to_le_bytes());
        st_bytes.extend_from_slice(&meta);
        st_bytes.extend_from_slice(&data);
        std::fs::write(tmp.join("model.safetensors"), &st_bytes).unwrap();

        let prawnq = tmp.join("model.prawnq");
        let sz = Decoder::quantize_to_file(&tmp, &prawnq, QuantProfile::Q4KM).unwrap();
        assert!(sz > 0);

        let mut dec_batch = Decoder::load_prawnq(&prawnq, 128).unwrap();
        let mut dec_seq =
            Decoder::packed_with_profile(&cfg.to_string(), &tmp.join("model.safetensors"), 128, QuantProfile::Q4KM)
                .unwrap();

        let prompt = [1usize, 5, 12, 3, 27, 9, 44, 18];
        let logits_batch = dec_batch.prefill(&prompt).unwrap();
        let mut logits_seq = vec![];
        for &id in &prompt {
            logits_seq = dec_seq.step(id).unwrap();
        }
        for (i, (&a, &b)) in logits_batch.iter().zip(&logits_seq).enumerate() {
            assert!(
                (a - b).abs() < 1e-4 + b.abs() * 1e-4,
                "batched prefill vs sequential mismatch at {i}: {a} vs {b}"
            );
        }

        // Prefix reuse test: extending prompt should match fresh prefill!
        let extended = [1usize, 5, 12, 3, 27, 9, 44, 18, 2, 31];
        let logits_reused = dec_batch.prefill(&extended).unwrap();
        dec_seq.reset();
        let logits_fresh = dec_seq.prefill(&extended).unwrap();
        for (i, (&a, &b)) in logits_reused.iter().zip(&logits_fresh).enumerate() {
            assert!(
                (a - b).abs() < 1e-4 + b.abs() * 1e-4,
                "prefix reuse mismatch at {i}: {a} vs {b}"
            );
        }
        let _ = std::fs::remove_dir_all(&tmp);
    }
}
