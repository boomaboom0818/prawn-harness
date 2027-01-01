use safetensors::{Dtype, SafeTensors};
use serde_json::Value;

struct Matrix<'a>(&'a [u8], usize);
fn unpack(b: &[u8]) -> f32 {
    f32::from_bits((u16::from_le_bytes([b[0], b[1]]) as u32) << 16)
}
impl Matrix<'_> {
    fn mul(&self, x: &[f32]) -> Vec<f32> {
        self.0
            .chunks_exact(self.1 * 2)
            .map(|r| {
                // Independent accumulators permit vectorization without fast-math.
                let mut lanes = [0.0f32; 8];
                let mut rows = r.chunks_exact(16);
                let mut inputs = x.chunks_exact(8);
                for (weights, values) in rows.by_ref().zip(inputs.by_ref()) {
                    for j in 0..8 {
                        lanes[j] += unpack(&weights[2 * j..]) * values[j];
                    }
                }
                rows.remainder()
                    .chunks_exact(2)
                    .zip(inputs.remainder())
                    .fold(lanes.iter().sum::<f32>(), |sum, (w, v)| sum + unpack(w) * v)
            })
            .collect()
    }
    fn norm(&self, x: &[f32], eps: f32) -> Vec<f32> {
        let rms = (x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32 + eps).sqrt();
        self.0
            .chunks_exact(2)
            .zip(x)
            .map(|(w, v)| unpack(w) * v / rms)
            .collect()
    }
}
struct Layer<'a> {
    input: Matrix<'a>,
    post: Matrix<'a>,
    q: Matrix<'a>,
    k: Matrix<'a>,
    v: Matrix<'a>,
    o: Matrix<'a>,
    gate: Matrix<'a>,
    up: Matrix<'a>,
    down: Matrix<'a>,
    keys: Vec<f32>,
    values: Vec<f32>,
}
/// One conversation. Weights stay in the caller's BF16 checkpoint buffer.
pub struct Decoder<'a> {
    embed: Matrix<'a>,
    head: Matrix<'a>,
    norm: Matrix<'a>,
    layers: Vec<Layer<'a>>,
    dim: usize,
    kv: usize,
    vocab: usize,
    limit: usize,
    pos: usize,
    eps: f32,
    frequencies: Vec<f32>,
}
fn rotate(x: &mut [f32], dim: usize, angles: &[(f32, f32)]) {
    for head in x.chunks_exact_mut(dim) {
        let (a, b) = head.split_at_mut(dim / 2);
        for (i, &(s, c)) in angles.iter().enumerate() {
            (a[i], b[i]) = (a[i] * c - b[i] * s, b[i] * c + a[i] * s);
        }
    }
}
impl<'a> Decoder<'a> {
    pub fn load(config: &str, bytes: &'a [u8], limit: usize) -> Result<Self, String> {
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
        let (h, d, m, heads, groups, vocab) = (
            n("hidden_size")?,
            n("head_dim")?,
            n("intermediate_size")?,
            n("num_attention_heads")?,
            n("num_key_value_heads")?,
            n("vocab_size")?,
        );
        if d % 2 != 0
            || h != heads * d
            || heads % groups != 0
            || limit == 0
            || limit > n("max_position_embeddings")?
        {
            return Err("invalid geometry or context".into());
        }
        let kv = groups * d;
        let st = SafeTensors::deserialize(bytes).map_err(|e| e.to_string())?;
        let get = |name: &str, shape: &[usize]| -> Result<Matrix<'a>, String> {
            let t = st
                .tensor(&format!("{name}.weight"))
                .map_err(|e| e.to_string())?;
            if t.dtype() != Dtype::BF16 || t.shape() != shape {
                return Err(format!("expected BF16 {shape:?} for {name}"));
            }
            Ok(Matrix(t.data(), *shape.last().unwrap()))
        };
        let mut layers = vec![];
        for i in 0..n("num_hidden_layers")? {
            let w = |s: &str, shape: &[usize]| get(&format!("model.layers.{i}.{s}"), shape);
            layers.push(Layer {
                input: w("input_layernorm", &[h])?,
                post: w("post_attention_layernorm", &[h])?,
                q: w("self_attn.q_proj", &[h, h])?,
                k: w("self_attn.k_proj", &[kv, h])?,
                v: w("self_attn.v_proj", &[kv, h])?,
                o: w("self_attn.o_proj", &[h, h])?,
                gate: w("mlp.gate_proj", &[m, h])?,
                up: w("mlp.up_proj", &[m, h])?,
                down: w("mlp.down_proj", &[h, m])?,
                keys: vec![],
                values: vec![],
            })
        }
        Ok(Self {
            embed: get("model.embed_tokens", &[vocab, h])?,
            head: get("lm_head", &[vocab, h])?,
            norm: get("model.norm", &[h])?,
            layers,
            dim: d,
            kv,
            vocab,
            limit,
            pos: 0,
            eps: float("rms_norm_eps")?,
            frequencies: {
                let theta = float("rope_theta")?;
                (0..d / 2)
                    .map(|i| theta.powf(2.0 * i as f32 / d as f32))
                    .collect()
            },
        })
    }
    pub fn step(&mut self, id: usize) -> Result<Vec<f32>, String> {
        let x = self.forward(id)?;
        Ok(self.head.mul(&self.norm.norm(&x, self.eps)))
    }
    /// Advance the cache without projecting intermediate prompt states to vocabulary logits.
    pub fn prefill(&mut self, ids: &[usize]) -> Result<Vec<f32>, String> {
        let (&last, prefix) = ids.split_last().ok_or("empty prompt")?;
        if ids.len() > self.limit - self.pos || ids.iter().any(|&id| id >= self.vocab) {
            return Err("invalid prompt".into());
        }
        for &id in prefix {
            self.forward(id)?;
        }
        self.step(last)
    }
    fn forward(&mut self, id: usize) -> Result<Vec<f32>, String> {
        if id >= self.vocab || self.pos >= self.limit {
            return Err("invalid token or context full".into());
        }
        let h = self.embed.1;
        let mut x: Vec<_> = self.embed.0[id * h * 2..(id + 1) * h * 2]
            .chunks_exact(2)
            .map(unpack)
            .collect();
        let angles: Vec<_> = self
            .frequencies
            .iter()
            .map(|f| (self.pos as f32 / f).sin_cos())
            .collect();
        let mut scores = Vec::with_capacity(self.pos + 1);
        for layer in &mut self.layers {
            let y = layer.input.norm(&x, self.eps);
            let mut q = layer.q.mul(&y);
            let mut k = layer.k.mul(&y);
            rotate(&mut q, self.dim, &angles);
            rotate(&mut k, self.dim, &angles);
            layer.keys.extend(k);
            layer.values.extend(layer.v.mul(&y));
            let mut out = vec![0.; h];
            for (i, query) in q.chunks_exact(self.dim).enumerate() {
                let offset = i / (h / self.kv) * self.dim;
                scores.clear();
                scores.extend(layer.keys.chunks_exact(self.kv).map(|row| {
                    query
                        .iter()
                        .zip(&row[offset..])
                        .map(|(a, b)| a * b)
                        .sum::<f32>()
                        / (self.dim as f32).sqrt()
                }));
                let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                for s in &mut scores {
                    *s = (*s - max).exp()
                }
                let sum = scores.iter().sum::<f32>();
                for (row, s) in layer.values.chunks_exact(self.kv).zip(&scores) {
                    for j in 0..self.dim {
                        out[i * self.dim + j] += row[offset + j] * (s / sum)
                    }
                }
            }
            for (a, b) in x.iter_mut().zip(layer.o.mul(&out)) {
                *a += b
            }
            let z = layer.post.norm(&x, self.eps);
            let mut gate = layer.gate.mul(&z);
            for (a, b) in gate.iter_mut().zip(layer.up.mul(&z)) {
                *a = *a / (1. + (-*a).exp()) * b
            }
            for (a, b) in x.iter_mut().zip(layer.down.mul(&gate)) {
                *a += b
            }
        }
        self.pos += 1;
        Ok(x)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn projection_includes_partial_vectors() {
        for n in 1..=33 {
            let x: Vec<_> = (0..n).map(|i| i as f32 + 1.).collect();
            let bytes: Vec<_> = (0..2 * n)
                .flat_map(|i| if i < n { 0x3f80u16 } else { 0xc000u16 }.to_le_bytes())
                .collect();
            let sum = x.iter().sum::<f32>();
            assert_eq!(Matrix(&bytes, n).mul(&x), [sum, -2. * sum]);
        }
    }
}
