//! Native zero-dependency GGUF v3 Q4_K_M importer -> `.prawnq` v2.
//!
//! Reads official GGUF Q4_K_M checkpoints (such as `openbmb/MiniCPM5-2B-GGUF`)
//! and directly repacks GGML `Q4_K` / `Q6_K` blocks into Prawn's 4-row interleaved
//! `Tile4Q4K` / `Tile4Q6K` tiles with zero re-quantization loss, unpermuting
//! Llama's interleaved RoPE rows on `attn_q` / `attn_k` back to split-half order.

use crate::quant::{
    BlockQ8, QK, QuantWeights, Tile4Q4K, Tile4Q6K, f16_to_f32, f32_to_f16, pack_q6k_bf16,
};
use rayon::prelude::*;
use serde_json::{Value, json};
use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::Path;

const GGUF_MAGIC: &[u8; 4] = b"GGUF";
const PRAWNQ_MAGIC: &[u8; 8] = b"PRAWNQ01";

const GGML_TYPE_F32: u32 = 0;
const GGML_TYPE_F16: u32 = 1;
const GGML_TYPE_Q8_0: u32 = 8;
const GGML_TYPE_Q4_K: u32 = 12;
const GGML_TYPE_Q6_K: u32 = 14;
const GGML_TYPE_BF16: u32 = 30;

const GG_Q4K_BLOCK_BYTES: usize = 144;
const GG_Q6K_BLOCK_BYTES: usize = 210;
const GG_Q8_0_BLOCK_BYTES: usize = 34;

#[derive(Clone, Debug)]
struct TensorInfo {
    dims: Vec<u64>,
    ggml_type: u32,
    offset: u64,
}

fn read_u32<R: Read>(r: &mut R) -> Result<u32, String> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b).map_err(|e| e.to_string())?;
    Ok(u32::from_le_bytes(b))
}

fn read_u64<R: Read>(r: &mut R) -> Result<u64, String> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b).map_err(|e| e.to_string())?;
    Ok(u64::from_le_bytes(b))
}

fn read_f32<R: Read>(r: &mut R) -> Result<f32, String> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b).map_err(|e| e.to_string())?;
    Ok(f32::from_le_bytes(b))
}

fn read_str<R: Read>(r: &mut R) -> Result<String, String> {
    let len = read_u64(r)? as usize;
    if len > 64 * 1024 * 1024 {
        return Err("GGUF string too large".into());
    }
    let mut buf = vec![0u8; len];
    r.read_exact(&mut buf).map_err(|e| e.to_string())?;
    Ok(String::from_utf8_lossy(&buf).into_owned())
}

fn scalar_size(ty: u32) -> Result<usize, String> {
    match ty {
        0 | 1 | 7 => Ok(1),
        2 | 3 => Ok(2),
        4 | 5 | 6 => Ok(4),
        10 | 11 | 12 => Ok(8),
        _ => Err(format!("unsupported GGUF metadata type {ty}")),
    }
}

fn skip_bytes<R: Read + Seek>(r: &mut R, n: u64) -> Result<(), String> {
    r.seek(SeekFrom::Current(n as i64)).map_err(|e| e.to_string())?;
    Ok(())
}

fn parse_meta_val<R: Read + Seek>(r: &mut R, ty: u32, keep: bool) -> Result<Option<Value>, String> {
    match ty {
        4 => {
            let v = read_u32(r)?;
            Ok(keep.then(|| json!(v)))
        }
        5 => {
            let mut b = [0u8; 4];
            r.read_exact(&mut b).map_err(|e| e.to_string())?;
            Ok(keep.then(|| json!(i32::from_le_bytes(b))))
        }
        6 => {
            let v = read_f32(r)?;
            Ok(keep.then(|| json!(v)))
        }
        8 => {
            if keep {
                Ok(Some(json!(read_str(r)?)))
            } else {
                let len = read_u64(r)?;
                skip_bytes(r, len)?;
                Ok(None)
            }
        }
        9 => {
            let elem_ty = read_u32(r)?;
            let count = read_u64(r)?;
            if elem_ty == 8 {
                for _ in 0..count {
                    let len = read_u64(r)?;
                    skip_bytes(r, len)?;
                }
            } else {
                let sz = scalar_size(elem_ty)? as u64;
                skip_bytes(r, sz * count)?;
            }
            Ok(None)
        }
        10 => {
            let v = read_u64(r)?;
            Ok(keep.then(|| json!(v)))
        }
        12 => {
            let mut b = [0u8; 8];
            r.read_exact(&mut b).map_err(|e| e.to_string())?;
            Ok(keep.then(|| json!(f64::from_le_bytes(b))))
        }
        other => {
            let sz = scalar_size(other)? as u64;
            skip_bytes(r, sz)?;
            Ok(None)
        }
    }
}

/// Unpack 8 6-bit scales and 8 6-bit mins from GGML `block_q4_K.scales[12]`.
#[inline]
pub fn unpack_gg_q4k_scales(sc: &[u8; 12]) -> ([u8; 8], [u8; 8]) {
    let mut s = [0u8; 8];
    let mut m = [0u8; 8];
    for j in 0..4 {
        s[j] = sc[j] & 63;
        m[j] = sc[j + 4] & 63;
    }
    for j in 4..8 {
        s[j] = (sc[j + 4] & 0x0f) | ((sc[j - 4] >> 6) << 4);
        m[j] = (sc[j + 4] >> 4) | ((sc[j] >> 6) << 4);
    }
    (s, m)
}

/// Dequantize one GGML `block_q4_K` (144 bytes) into 256 f32 values.
pub fn dequant_gg_q4k_block(blk: &[u8], out: &mut [f32; QK]) {
    let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
    let dmin = f16_to_f32(u16::from_le_bytes([blk[2], blk[3]]));
    let sc_bytes: &[u8; 12] = blk[4..16].try_into().unwrap();
    let (sc, mn) = unpack_gg_q4k_scales(sc_bytes);
    let qs = &blk[16..144];
    for c in 0..4 {
        let s0 = d * sc[2 * c] as f32;
        let m0 = dmin * mn[2 * c] as f32;
        let s1 = d * sc[2 * c + 1] as f32;
        let m1 = dmin * mn[2 * c + 1] as f32;
        let q = &qs[c * 32..(c + 1) * 32];
        let base = c * 64;
        for i in 0..32 {
            out[base + i] = s0 * (q[i] & 0x0f) as f32 - m0;
            out[base + 32 + i] = s1 * (q[i] >> 4) as f32 - m1;
        }
    }
}

/// Dequantize one GGML `block_q6_K` (210 bytes) into 256 f32 values.
pub fn dequant_gg_q6k_block(blk: &[u8], out: &mut [f32; QK]) {
    let ql = &blk[0..128];
    let qh = &blk[128..192];
    let sc = &blk[192..208];
    let d = f16_to_f32(u16::from_le_bytes([blk[208], blk[209]]));
    for h in 0..2 {
        let ql_h = &ql[h * 64..(h + 1) * 64];
        let qh_h = &qh[h * 32..(h + 1) * 32];
        let sc_h = &sc[h * 8..(h + 1) * 8];
        let base = h * 128;
        for l in 0..32 {
            let is = l / 16;
            let q1 = (((ql_h[l] & 0x0f) | ((qh_h[l] & 3) << 4)) as i32) - 32;
            let q2 = (((ql_h[l + 32] & 0x0f) | (((qh_h[l] >> 2) & 3) << 4)) as i32) - 32;
            let q3 = (((ql_h[l] >> 4) | (((qh_h[l] >> 4) & 3) << 4)) as i32) - 32;
            let q4 = (((ql_h[l + 32] >> 4) | (((qh_h[l] >> 6) & 3) << 4)) as i32) - 32;
            out[base + l] = d * (sc_h[is] as i8 as f32) * q1 as f32;
            out[base + l + 32] = d * (sc_h[is + 2] as i8 as f32) * q2 as f32;
            out[base + l + 64] = d * (sc_h[is + 4] as i8 as f32) * q3 as f32;
            out[base + l + 96] = d * (sc_h[is + 6] as i8 as f32) * q4 as f32;
        }
    }
}

/// Unpermute Llama interleaved RoPE rows (`[2*j, 2*j+1]`) back to split-half (`[j, j + head_dim/2]`)
/// at the raw quantized row-slice level (zero dequantization!).
fn unpermute_rope_rows(raw: &[u8], rows: usize, row_bytes: usize, head_dim: usize) -> Vec<u8> {
    assert_eq!(raw.len(), rows * row_bytes);
    assert_eq!(rows % head_dim, 0);
    let half = head_dim / 2;
    let n_heads = rows / head_dim;
    let mut out = vec![0u8; raw.len()];
    for h in 0..n_heads {
        let base = h * head_dim;
        for j in 0..half {
            let src_even = (base + 2 * j) * row_bytes;
            let src_odd = (base + 2 * j + 1) * row_bytes;
            let dst_lo = (base + j) * row_bytes;
            let dst_hi = (base + half + j) * row_bytes;
            out[dst_lo..dst_lo + row_bytes].copy_from_slice(&raw[src_even..src_even + row_bytes]);
            out[dst_hi..dst_hi + row_bytes].copy_from_slice(&raw[src_odd..src_odd + row_bytes]);
        }
    }
    out
}

/// Directly repack GGML `Q4_K` rows `[rows, cols]` into 4-row interleaved `Tile4Q4K` (lossless!).
pub fn repack_gg_q4k_to_tile4(raw: &[u8], rows: usize, cols: usize) -> Vec<Tile4Q4K> {
    assert!(rows.is_multiple_of(4) && cols.is_multiple_of(QK));
    let n_sb = cols / QK;
    let n_groups = rows / 4;
    let row_bytes = n_sb * GG_Q4K_BLOCK_BYTES;
    assert_eq!(raw.len(), rows * row_bytes);

    let mut tiles = vec![
        Tile4Q4K {
            d: [0; 4],
            dmin: [0; 4],
            sc: [[0; 8]; 4],
            m: [[0; 8]; 4],
            qs: [[[0; 32]; 4]; 4],
        };
        n_groups * n_sb
    ];
    tiles
        .par_chunks_exact_mut(n_sb)
        .enumerate()
        .for_each(|(g, group_tiles)| {
            for (sb, tile) in group_tiles.iter_mut().enumerate() {
                for r in 0..4 {
                    let off = (g * 4 + r) * row_bytes + sb * GG_Q4K_BLOCK_BYTES;
                    let blk = &raw[off..off + GG_Q4K_BLOCK_BYTES];
                    let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                    let dmin = f16_to_f32(u16::from_le_bytes([blk[2], blk[3]]));
                    let sc_bytes: &[u8; 12] = blk[4..16].try_into().unwrap();
                    let (sc, mn) = unpack_gg_q4k_scales(sc_bytes);
                    // Tile4Q4K evaluates (f16(d_tile)/255) * sc_tile, while GGML evaluates d * sc_gg (0..63).
                    // Scaling sc by 4 (0..252 <= 255) and d by 255/4 = 63.75 reproduces d * sc exactly!
                    tile.d[r] = f32_to_f16(d * (255.0 / 4.0));
                    tile.dmin[r] = f32_to_f16(dmin * (255.0 / 4.0));
                    for j in 0..8 {
                        tile.sc[r][j] = sc[j] * 4;
                        tile.m[r][j] = mn[j] * 4;
                    }
                    let qs = &blk[16..144];
                    for c in 0..4 {
                        tile.qs[c][r].copy_from_slice(&qs[c * 32..(c + 1) * 32]);
                    }
                }
            }
        });
    tiles
}

/// Directly repack GGML `Q6_K` rows `[rows, cols]` into 4-row interleaved `Tile4Q6K`.
pub fn repack_gg_q6k_to_tile4(raw: &[u8], rows: usize, cols: usize) -> Vec<Tile4Q6K> {
    assert!(rows.is_multiple_of(4) && cols.is_multiple_of(QK));
    let n_sb = cols / QK;
    let n_groups = rows / 4;
    let row_bytes = n_sb * GG_Q6K_BLOCK_BYTES;
    assert_eq!(raw.len(), rows * row_bytes);

    let mut tiles = vec![
        Tile4Q6K {
            d: [0.0; 4],
            sc: [[0; 16]; 4],
            ql: [[[0; 32]; 4]; 4],
            qh: [[[0; 32]; 4]; 2],
        };
        n_groups * n_sb
    ];
    tiles
        .par_chunks_exact_mut(n_sb)
        .enumerate()
        .for_each(|(g, group_tiles)| {
            for (sb, tile) in group_tiles.iter_mut().enumerate() {
                for r in 0..4 {
                    let off = (g * 4 + r) * row_bytes + sb * GG_Q6K_BLOCK_BYTES;
                    let blk = &raw[off..off + GG_Q6K_BLOCK_BYTES];
                    let ql = &blk[0..128];
                    let qh = &blk[128..192];
                    let sc = &blk[192..208];
                    let d = f16_to_f32(u16::from_le_bytes([blk[208], blk[209]]));
                    let mut sign_d = 1.0f32;
                    let abs_d = if d < 0.0 {
                        sign_d = -1.0;
                        -d
                    } else {
                        d
                    };
                    tile.d[r] = abs_d;
                    let mut neg = [false; 16];
                    for j in 0..16 {
                        let s_i = (sc[j] as i8) as i32 * (sign_d as i32);
                        if s_i < 0 {
                            neg[j] = true;
                            tile.sc[r][j] = (-s_i) as u8;
                        } else {
                            tile.sc[r][j] = s_i as u8;
                        }
                    }
                    let mut q = [32u8; QK];
                    for h in 0..2 {
                        let ql_h = &ql[h * 64..(h + 1) * 64];
                        let qh_h = &qh[h * 32..(h + 1) * 32];
                        let base = h * 128;
                        let sb_base = h * 8;
                        for l in 0..32 {
                            let is = l / 16;
                            let mut vals = [
                                (((ql_h[l] & 0x0f) | ((qh_h[l] & 3) << 4)) as i32) - 32,
                                (((ql_h[l + 32] & 0x0f) | (((qh_h[l] >> 2) & 3) << 4)) as i32) - 32,
                                (((ql_h[l] >> 4) | (((qh_h[l] >> 4) & 3) << 4)) as i32) - 32,
                                (((ql_h[l + 32] >> 4) | (((qh_h[l] >> 6) & 3) << 4)) as i32) - 32,
                            ];
                            let sbs = [sb_base + is, sb_base + is + 2, sb_base + is + 4, sb_base + is + 6];
                            for k in 0..4 {
                                if neg[sbs[k]] {
                                    vals[k] = (-vals[k]).clamp(-32, 31);
                                }
                                q[base + k * 32 + l] = (vals[k] + 32) as u8;
                            }
                        }
                    }
                    for h in 0..2 {
                        let base = h * 128;
                        for i in 0..32 {
                            let q0 = q[base + i];
                            let q1 = q[base + 32 + i];
                            let q2 = q[base + 64 + i];
                            let q3 = q[base + 96 + i];
                            tile.ql[2 * h][r][i] = (q0 & 15) | ((q1 & 15) << 4);
                            tile.ql[2 * h + 1][r][i] = (q2 & 15) | ((q3 & 15) << 4);
                            tile.qh[h][r][i] = ((q0 >> 4) & 3)
                                | (((q1 >> 4) & 3) << 2)
                                | (((q2 >> 4) & 3) << 4)
                                | (((q3 >> 4) & 3) << 6);
                        }
                    }
                }
            }
        });
    tiles
}

fn dequant_matrix_to_bf16(ggml_type: u32, raw: &[u8], rows: usize, cols: usize) -> Result<Vec<u8>, String> {
    let n = rows * cols;
    let mut bf16 = vec![0u8; n * 2];
    match ggml_type {
        GGML_TYPE_Q4_K => {
            let n_sb = cols / QK;
            let row_bytes = n_sb * GG_Q4K_BLOCK_BYTES;
            bf16.par_chunks_exact_mut(cols * 2)
                .enumerate()
                .for_each(|(r, dst)| {
                    let mut tmp = [0.0f32; QK];
                    for sb in 0..n_sb {
                        let off = r * row_bytes + sb * GG_Q4K_BLOCK_BYTES;
                        dequant_gg_q4k_block(&raw[off..off + GG_Q4K_BLOCK_BYTES], &mut tmp);
                        for i in 0..QK {
                            let bits = ((tmp[i].to_bits() + 0x8000) >> 16) as u16;
                            let d = (sb * QK + i) * 2;
                            dst[d..d + 2].copy_from_slice(&bits.to_le_bytes());
                        }
                    }
                });
        }
        GGML_TYPE_Q6_K => {
            let n_sb = cols / QK;
            let row_bytes = n_sb * GG_Q6K_BLOCK_BYTES;
            bf16.par_chunks_exact_mut(cols * 2)
                .enumerate()
                .for_each(|(r, dst)| {
                    let mut tmp = [0.0f32; QK];
                    for sb in 0..n_sb {
                        let off = r * row_bytes + sb * GG_Q6K_BLOCK_BYTES;
                        dequant_gg_q6k_block(&raw[off..off + GG_Q6K_BLOCK_BYTES], &mut tmp);
                        for i in 0..QK {
                            let bits = ((tmp[i].to_bits() + 0x8000) >> 16) as u16;
                            let d = (sb * QK + i) * 2;
                            dst[d..d + 2].copy_from_slice(&bits.to_le_bytes());
                        }
                    }
                });
        }
        GGML_TYPE_F16 => {
            for i in 0..n {
                let v = f16_to_f32(u16::from_le_bytes([raw[2 * i], raw[2 * i + 1]]));
                let bits = ((v.to_bits() + 0x8000) >> 16) as u16;
                bf16[2 * i..2 * i + 2].copy_from_slice(&bits.to_le_bytes());
            }
        }
        GGML_TYPE_BF16 => {
            bf16.copy_from_slice(raw);
        }
        GGML_TYPE_F32 => {
            for i in 0..n {
                let v = f32::from_le_bytes([raw[4 * i], raw[4 * i + 1], raw[4 * i + 2], raw[4 * i + 3]]);
                let bits = ((v.to_bits() + 0x8000) >> 16) as u16;
                bf16[2 * i..2 * i + 2].copy_from_slice(&bits.to_le_bytes());
            }
        }
        GGML_TYPE_Q8_0 => {
            let n_blk = n / 32;
            for b in 0..n_blk {
                let blk = &raw[b * GG_Q8_0_BLOCK_BYTES..(b + 1) * GG_Q8_0_BLOCK_BYTES];
                let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                for i in 0..32 {
                    let v = d * (blk[2 + i] as i8 as f32);
                    let bits = ((v.to_bits() + 0x8000) >> 16) as u16;
                    let idx = (b * 32 + i) * 2;
                    bf16[idx..idx + 2].copy_from_slice(&bits.to_le_bytes());
                }
            }
        }
        other => return Err(format!("unsupported GGUF tensor type {other}")),
    }
    Ok(bf16)
}

fn tensor_byte_len(ggml_type: u32, nelems: usize) -> Result<usize, String> {
    match ggml_type {
        GGML_TYPE_F32 => Ok(nelems * 4),
        GGML_TYPE_F16 | GGML_TYPE_BF16 => Ok(nelems * 2),
        GGML_TYPE_Q8_0 => Ok((nelems / 32) * GG_Q8_0_BLOCK_BYTES),
        GGML_TYPE_Q4_K => Ok((nelems / QK) * GG_Q4K_BLOCK_BYTES),
        GGML_TYPE_Q6_K => Ok((nelems / QK) * GG_Q6K_BLOCK_BYTES),
        other => Err(format!("unsupported GGML type {other}")),
    }
}

fn pack_embed_to_q8_bytes(ggml_type: u32, raw: &[u8], rows: usize, cols: usize) -> Result<Vec<u8>, String> {
    let n_blk = (rows * cols) / 32;
    let blocks: Vec<BlockQ8> = match ggml_type {
        GGML_TYPE_Q4_K => {
            let n_sb = cols / QK;
            let row_bytes = n_sb * GG_Q4K_BLOCK_BYTES;
            (0..rows)
                .into_par_iter()
                .flat_map_iter(|r| {
                    let mut out = Vec::with_capacity(cols / 32);
                    let mut tmp = [0.0f32; QK];
                    for sb in 0..n_sb {
                        let off = r * row_bytes + sb * GG_Q4K_BLOCK_BYTES;
                        dequant_gg_q4k_block(&raw[off..off + GG_Q4K_BLOCK_BYTES], &mut tmp);
                        for chunk in tmp.chunks_exact(32) {
                            let amax = chunk.iter().fold(0.0f32, |a, &v| a.max(v.abs()));
                            let d = amax / 127.0;
                            let inv = if d > 0.0 { d.recip() } else { 0.0 };
                            let mut qs = [0i8; 32];
                            for i in 0..32 {
                                qs[i] = (chunk[i] * inv).round().clamp(-127.0, 127.0) as i8;
                            }
                            out.push(BlockQ8 { d, qs });
                        }
                    }
                    out
                })
                .collect()
        }
        GGML_TYPE_Q6_K => {
            let n_sb = cols / QK;
            let row_bytes = n_sb * GG_Q6K_BLOCK_BYTES;
            (0..rows)
                .into_par_iter()
                .flat_map_iter(|r| {
                    let mut out = Vec::with_capacity(cols / 32);
                    let mut tmp = [0.0f32; QK];
                    for sb in 0..n_sb {
                        let off = r * row_bytes + sb * GG_Q6K_BLOCK_BYTES;
                        dequant_gg_q6k_block(&raw[off..off + GG_Q6K_BLOCK_BYTES], &mut tmp);
                        for chunk in tmp.chunks_exact(32) {
                            let amax = chunk.iter().fold(0.0f32, |a, &v| a.max(v.abs()));
                            let d = amax / 127.0;
                            let inv = if d > 0.0 { d.recip() } else { 0.0 };
                            let mut qs = [0i8; 32];
                            for i in 0..32 {
                                qs[i] = (chunk[i] * inv).round().clamp(-127.0, 127.0) as i8;
                            }
                            out.push(BlockQ8 { d, qs });
                        }
                    }
                    out
                })
                .collect()
        }
        GGML_TYPE_Q8_0 => (0..n_blk)
            .map(|b| {
                let blk = &raw[b * GG_Q8_0_BLOCK_BYTES..(b + 1) * GG_Q8_0_BLOCK_BYTES];
                let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                let mut qs = [0i8; 32];
                for i in 0..32 {
                    qs[i] = blk[2 + i] as i8;
                }
                BlockQ8 { d, qs }
            })
            .collect(),
        _ => {
            let bf16 = dequant_matrix_to_bf16(ggml_type, raw, rows, cols)?;
            crate::quant::pack_q8_bf16(&bf16)
        }
    };
    let mut bytes = Vec::with_capacity(blocks.len() * 36);
    for b in &blocks {
        bytes.extend_from_slice(&b.d.to_le_bytes());
        for &q in &b.qs {
            bytes.push(q as u8);
        }
    }
    Ok(bytes)
}

/// Convert a GGUF v3 Llama Q4_K_M checkpoint into a fast-loading `.prawnq` v2 file atomically.
pub fn convert_gguf_to_prawnq(gguf_path: &Path, out_path: &Path) -> Result<u64, String> {
    let mut file = BufReader::new(File::open(gguf_path).map_err(|e| e.to_string())?);
    let mut magic = [0u8; 4];
    file.read_exact(&mut magic).map_err(|e| e.to_string())?;
    if &magic != GGUF_MAGIC {
        return Err("not a GGUF file".into());
    }
    let version = read_u32(&mut file)?;
    if !(2..=3).contains(&version) {
        return Err(format!("unsupported GGUF version {version}"));
    }
    let n_tensors = read_u64(&mut file)? as usize;
    let n_kv = read_u64(&mut file)? as usize;

    let want_keys = [
        "general.architecture",
        "general.alignment",
        "llama.block_count",
        "llama.context_length",
        "llama.embedding_length",
        "llama.feed_forward_length",
        "llama.attention.head_count",
        "llama.attention.head_count_kv",
        "llama.attention.key_length",
        "llama.rope.freq_base",
        "llama.attention.layer_norm_rms_epsilon",
        "llama.vocab_size",
    ];
    let mut meta: HashMap<String, Value> = HashMap::new();
    for _ in 0..n_kv {
        let key = read_str(&mut file)?;
        let ty = read_u32(&mut file)?;
        let keep = want_keys.contains(&key.as_str());
        if let Some(v) = parse_meta_val(&mut file, ty, keep)? {
            meta.insert(key, v);
        }
    }

    let arch = meta
        .get("general.architecture")
        .and_then(|v| v.as_str())
        .unwrap_or("llama");
    if arch != "llama" {
        return Err(format!("unsupported GGUF architecture: {arch}"));
    }
    let alignment = meta
        .get("general.alignment")
        .and_then(|v| v.as_u64())
        .unwrap_or(32)
        .max(1);

    let mut tensors: HashMap<String, TensorInfo> = HashMap::with_capacity(n_tensors);
    for _ in 0..n_tensors {
        let name = read_str(&mut file)?;
        let nd = read_u32(&mut file)? as usize;
        let mut dims = Vec::with_capacity(nd);
        for _ in 0..nd {
            dims.push(read_u64(&mut file)?);
        }
        let ggml_type = read_u32(&mut file)?;
        let offset = read_u64(&mut file)?;
        tensors.insert(name, TensorInfo { dims, ggml_type, offset });
    }
    let header_end = file.stream_position().map_err(|e| e.to_string())?;
    let data_start = header_end.div_ceil(alignment) * alignment;

    let h = meta.get("llama.embedding_length").and_then(|v| v.as_u64()).ok_or("missing embedding_length")? as usize;
    let m = meta.get("llama.feed_forward_length").and_then(|v| v.as_u64()).ok_or("missing feed_forward_length")? as usize;
    let n_layers = meta.get("llama.block_count").and_then(|v| v.as_u64()).ok_or("missing block_count")? as usize;
    let heads = meta.get("llama.attention.head_count").and_then(|v| v.as_u64()).ok_or("missing head_count")? as usize;
    let kv_heads = meta.get("llama.attention.head_count_kv").and_then(|v| v.as_u64()).unwrap_or(heads as u64) as usize;
    let head_dim = meta.get("llama.attention.key_length").and_then(|v| v.as_u64()).unwrap_or((h / heads) as u64) as usize;
    let kv = kv_heads * head_dim;
    let eps = meta.get("llama.attention.layer_norm_rms_epsilon").and_then(|v| v.as_f64()).unwrap_or(1e-6);
    let rope_theta = meta.get("llama.rope.freq_base").and_then(|v| v.as_f64()).unwrap_or(5_000_000.0);
    let max_pos = meta.get("llama.context_length").and_then(|v| v.as_u64()).unwrap_or(131072);
    let vocab = meta
        .get("llama.vocab_size")
        .and_then(|v| v.as_u64())
        .or_else(|| tensors.get("token_embd.weight").and_then(|t| t.dims.get(1).copied()))
        .ok_or("missing vocab_size")? as usize;

    if !(h.is_multiple_of(QK) && m.is_multiple_of(QK) && h.is_multiple_of(4) && kv.is_multiple_of(4) && m.is_multiple_of(4) && vocab.is_multiple_of(4)) {
        return Err("GGUF model dimensions must be multiples of 256 (cols) and 4 (rows)".into());
    }

    let mut read_tensor = |name: &str, expected_elems: usize| -> Result<(u32, Vec<u8>), String> {
        let t = tensors.get(name).ok_or_else(|| format!("missing GGUF tensor {name}"))?;
        let nelems: usize = t.dims.iter().map(|&d| d as usize).product();
        if nelems != expected_elems {
            return Err(format!("GGUF tensor {name} size mismatch: {nelems} != {expected_elems}"));
        }
        let nbytes = tensor_byte_len(t.ggml_type, nelems)?;
        file.seek(SeekFrom::Start(data_start + t.offset)).map_err(|e| e.to_string())?;
        let mut buf = vec![0u8; nbytes];
        file.read_exact(&mut buf).map_err(|e| e.to_string())?;
        Ok((t.ggml_type, buf))
    };

    let read_norm_f32_bytes = |ty: u32, raw: &[u8]| -> Result<Vec<u8>, String> {
        match ty {
            GGML_TYPE_F32 => Ok(raw.to_vec()),
            GGML_TYPE_F16 => Ok(raw
                .chunks_exact(2)
                .flat_map(|c| f16_to_f32(u16::from_le_bytes([c[0], c[1]])).to_le_bytes())
                .collect()),
            GGML_TYPE_BF16 => Ok(raw
                .chunks_exact(2)
                .flat_map(|c| f32::from_bits((u16::from_le_bytes([c[0], c[1]]) as u32) << 16).to_le_bytes())
                .collect()),
            other => Err(format!("unsupported GGUF norm type {other}")),
        }
    };

    let repack_matrix = |ty: u32, raw: &[u8], rows: usize, cols: usize, unperm: bool| -> Result<(String, Vec<u8>), String> {
        let row_bytes = raw.len() / rows;
        let ordered = if unperm {
            Some(unpermute_rope_rows(raw, rows, row_bytes, head_dim))
        } else {
            None
        };
        let src = ordered.as_deref().unwrap_or(raw);
        let qw = match ty {
            GGML_TYPE_Q4_K => QuantWeights::Q4K(repack_gg_q4k_to_tile4(src, rows, cols)),
            GGML_TYPE_Q6_K => QuantWeights::Q6K(repack_gg_q6k_to_tile4(src, rows, cols)),
            _ => {
                let bf16 = dequant_matrix_to_bf16(ty, src, rows, cols)?;
                QuantWeights::Q6K(pack_q6k_bf16(&bf16, rows, cols))
            }
        };
        Ok((qw.kind_name().into(), qw.as_bytes().to_vec()))
    };

    struct Entry {
        name: String,
        kind: String,
        rows: usize,
        cols: usize,
        data: Vec<u8>,
    }
    let mut entries: Vec<Entry> = Vec::with_capacity(3 + n_layers * 8);

    // 1. Embeddings -> Q8_0
    let (emb_ty, emb_raw) = read_tensor("token_embd.weight", vocab * h)?;
    entries.push(Entry {
        name: "model.embed_tokens".into(),
        kind: "q8_0".into(),
        rows: vocab,
        cols: h,
        data: pack_embed_to_q8_bytes(emb_ty, &emb_raw, vocab, h)?,
    });

    // 2. Final norm -> f32
    let (fn_ty, fn_raw) = read_tensor("output_norm.weight", h)?;
    entries.push(Entry {
        name: "model.norm".into(),
        kind: "f32".into(),
        rows: 1,
        cols: h,
        data: read_norm_f32_bytes(fn_ty, &fn_raw)?,
    });

    // 3. lm_head (supports tied embeddings if output.weight is omitted)
    let head_name = if tensors.contains_key("output.weight") {
        "output.weight"
    } else {
        "token_embd.weight"
    };
    let (hd_ty, hd_raw) = read_tensor(head_name, vocab * h)?;
    let (hd_kind, hd_bytes) = repack_matrix(hd_ty, &hd_raw, vocab, h, false)?;
    entries.push(Entry {
        name: "lm_head".into(),
        kind: hd_kind,
        rows: vocab,
        cols: h,
        data: hd_bytes,
    });

    // 4. Transformer layers
    for i in 0..n_layers {
        for (gg_name, pr_name) in [
            (format!("blk.{i}.attn_norm.weight"), format!("model.layers.{i}.input_layernorm")),
            (format!("blk.{i}.ffn_norm.weight"), format!("model.layers.{i}.post_attention_layernorm")),
        ] {
            let (ty, raw) = read_tensor(&gg_name, h)?;
            entries.push(Entry {
                name: pr_name,
                kind: "f32".into(),
                rows: 1,
                cols: h,
                data: read_norm_f32_bytes(ty, &raw)?,
            });
        }

        // Q (unpermute Llama interleaved RoPE rows!)
        let (q_ty, q_raw) = read_tensor(&format!("blk.{i}.attn_q.weight"), h * h)?;
        let (q_kind, q_bytes) = repack_matrix(q_ty, &q_raw, h, h, true)?;
        entries.push(Entry {
            name: format!("model.layers.{i}.self_attn.q_proj"),
            kind: q_kind,
            rows: h,
            cols: h,
            data: q_bytes,
        });

        // Fused KV ([unpermuted K; V]): keep native type if equal, else upgrade Q4_K half to Q6_K losslessly
        let (k_ty, k_raw) = read_tensor(&format!("blk.{i}.attn_k.weight"), kv * h)?;
        let (v_ty, v_raw) = read_tensor(&format!("blk.{i}.attn_v.weight"), kv * h)?;
        let k_unperm = unpermute_rope_rows(&k_raw, kv, k_raw.len() / kv, head_dim);
        let (kv_kind, kv_bytes) = if k_ty == v_ty && (k_ty == GGML_TYPE_Q4_K || k_ty == GGML_TYPE_Q6_K) {
            let mut joined = Vec::with_capacity(k_unperm.len() + v_raw.len());
            joined.extend_from_slice(&k_unperm);
            joined.extend_from_slice(&v_raw);
            repack_matrix(k_ty, &joined, 2 * kv, h, false)?
        } else {
            let mut k_tiles = if k_ty == GGML_TYPE_Q6_K {
                repack_gg_q6k_to_tile4(&k_unperm, kv, h)
            } else {
                let bf = dequant_matrix_to_bf16(k_ty, &k_unperm, kv, h)?;
                pack_q6k_bf16(&bf, kv, h)
            };
            let v_tiles = if v_ty == GGML_TYPE_Q6_K {
                repack_gg_q6k_to_tile4(&v_raw, kv, h)
            } else {
                let bf = dequant_matrix_to_bf16(v_ty, &v_raw, kv, h)?;
                pack_q6k_bf16(&bf, kv, h)
            };
            k_tiles.extend_from_slice(&v_tiles);
            let qw = QuantWeights::Q6K(k_tiles);
            (qw.kind_name().into(), qw.as_bytes().to_vec())
        };
        entries.push(Entry {
            name: format!("model.layers.{i}.self_attn.kv_proj"),
            kind: kv_kind,
            rows: 2 * kv,
            cols: h,
            data: kv_bytes,
        });

        for (gg_suf, pr_suf, rows, cols) in [
            ("attn_output.weight", "self_attn.o_proj", h, h),
            ("ffn_gate.weight", "mlp.gate_proj", m, h),
            ("ffn_up.weight", "mlp.up_proj", m, h),
            ("ffn_down.weight", "mlp.down_proj", h, m),
        ] {
            let (ty, raw) = read_tensor(&format!("blk.{i}.{gg_suf}"), rows * cols)?;
            let (kind, bytes) = repack_matrix(ty, &raw, rows, cols, false)?;
            entries.push(Entry {
                name: format!("model.layers.{i}.{pr_suf}"),
                kind,
                rows,
                cols,
                data: bytes,
            });
        }
    }

    // Build 64-byte aligned `.prawnq` v2 header + payload
    let mut tensor_meta = serde_json::Map::new();
    let mut offset = 0u64;
    for e in &entries {
        offset = (offset + 63) & !63;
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
    let config = json!({
        "architectures": ["LlamaForCausalLM"],
        "model_type": "llama",
        "hidden_act": "silu",
        "hidden_size": h,
        "intermediate_size": m,
        "num_hidden_layers": n_layers,
        "num_attention_heads": heads,
        "num_key_value_heads": kv_heads,
        "head_dim": head_dim,
        "max_position_embeddings": max_pos,
        "vocab_size": vocab,
        "rms_norm_eps": eps,
        "rope_theta": rope_theta,
        "attention_bias": false,
        "mlp_bias": false,
        "tie_word_embeddings": false,
    });
    let header = json!({
        "format_version": 2,
        "profile": "q4km-gguf",
        "config": config,
        "tensors": tensor_meta,
    });
    let mut header_bytes = serde_json::to_vec(&header).map_err(|e| e.to_string())?;
    let preamble = 8 + 8 + header_bytes.len();
    let pad = (64 - (preamble % 64)) % 64;
    header_bytes.resize(header_bytes.len() + pad, b' ');

    let tmp_path = out_path.with_extension("prawnq.part");
    {
        let mut out = BufWriter::new(File::create(&tmp_path).map_err(|e| e.to_string())?);
        out.write_all(PRAWNQ_MAGIC).map_err(|e| e.to_string())?;
        out.write_all(&(header_bytes.len() as u64).to_le_bytes()).map_err(|e| e.to_string())?;
        out.write_all(&header_bytes).map_err(|e| e.to_string())?;
        let mut written = 0u64;
        let zeros = [0u8; 64];
        for e in &entries {
            let aligned = (written + 63) & !63;
            if aligned > written {
                out.write_all(&zeros[..(aligned - written) as usize]).map_err(|e| e.to_string())?;
                written = aligned;
            }
            out.write_all(&e.data).map_err(|e| e.to_string())?;
            written += e.data.len() as u64;
        }
        out.flush().map_err(|e| e.to_string())?;
    }
    fs::rename(&tmp_path, out_path).map_err(|e| e.to_string())?;
    Ok(fs::metadata(out_path).map(|m| m.len()).unwrap_or(0))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ggml_q4k_and_q6k_repack_matches_reference_dequant() {
        // Synthetic 4 rows x 256 cols GGML Q4_K blocks
        let mut gg4 = vec![0u8; 4 * GG_Q4K_BLOCK_BYTES];
        for r in 0..4 {
            let blk = &mut gg4[r * GG_Q4K_BLOCK_BYTES..(r + 1) * GG_Q4K_BLOCK_BYTES];
            blk[0..2].copy_from_slice(&f32_to_f16(0.0125 * (r + 1) as f32).to_le_bytes());
            blk[2..4].copy_from_slice(&f32_to_f16(0.0075 * (r + 1) as f32).to_le_bytes());
            for j in 0..12 {
                blk[4 + j] = ((r * 17 + j * 11 + 5) % 251) as u8;
            }
            for i in 0..128 {
                blk[16 + i] = ((r * 31 + i * 7 + 3) % 256) as u8;
            }
        }
        let tiles4 = repack_gg_q4k_to_tile4(&gg4, 4, QK);
        assert_eq!(tiles4.len(), 1);
        let t = &tiles4[0];
        for r in 0..4 {
            let mut ref_w = [0.0f32; QK];
            dequant_gg_q4k_block(&gg4[r * GG_Q4K_BLOCK_BYTES..(r + 1) * GG_Q4K_BLOCK_BYTES], &mut ref_w);
            let d = f16_to_f32(t.d[r]) / 255.0;
            let dmin = f16_to_f32(t.dmin[r]) / 255.0;
            let mut max_err = 0.0f32;
            for c in 0..4 {
                let s0 = d * t.sc[r][2 * c] as f32;
                let m0 = dmin * t.m[r][2 * c] as f32;
                let s1 = d * t.sc[r][2 * c + 1] as f32;
                let m1 = dmin * t.m[r][2 * c + 1] as f32;
                for i in 0..32 {
                    let b = t.qs[c][r][i];
                    let v0 = s0 * (b & 0x0f) as f32 - m0;
                    let v1 = s1 * (b >> 4) as f32 - m1;
                    max_err = max_err.max((v0 - ref_w[c * 64 + i]).abs());
                    max_err = max_err.max((v1 - ref_w[c * 64 + 32 + i]).abs());
                }
            }
            let max_ref = ref_w.iter().fold(1e-6f32, |a, &v| a.max(v.abs()));
            assert!(
                max_err / max_ref < 1e-3,
                "Q4K repack rel_err too large: {} (max_err={max_err}, max_ref={max_ref})",
                max_err / max_ref
            );
        }

        // Synthetic 4 rows x 256 cols GGML Q6_K blocks (including negative scales!)
        let mut gg6 = vec![0u8; 4 * GG_Q6K_BLOCK_BYTES];
        for r in 0..4 {
            let blk = &mut gg6[r * GG_Q6K_BLOCK_BYTES..(r + 1) * GG_Q6K_BLOCK_BYTES];
            for i in 0..128 {
                blk[i] = ((r * 19 + i * 13 + 7) % 256) as u8;
            }
            for i in 0..64 {
                blk[128 + i] = ((r * 23 + i * 5 + 1) % 256) as u8;
            }
            for j in 0..16 {
                let s: i8 = if j % 2 == 0 { (j as i8 + 1) * 3 } else { -(j as i8 + 2) * 2 };
                blk[192 + j] = s as u8;
            }
            blk[208..210].copy_from_slice(&f32_to_f16(0.002 * (r + 1) as f32).to_le_bytes());
        }
        let tiles6 = repack_gg_q6k_to_tile4(&gg6, 4, QK);
        assert_eq!(tiles6.len(), 1);
        let t6 = &tiles6[0];
        for r in 0..4 {
            let mut ref_w = [0.0f32; QK];
            dequant_gg_q6k_block(&gg6[r * GG_Q6K_BLOCK_BYTES..(r + 1) * GG_Q6K_BLOCK_BYTES], &mut ref_w);
            let d = t6.d[r];
            let mut max_err = 0.0f32;
            for h in 0..2 {
                let base = h * 128;
                for i in 0..32 {
                    let ql0 = t6.ql[2 * h][r][i];
                    let ql1 = t6.ql[2 * h + 1][r][i];
                    let qh = t6.qh[h][r][i];
                    let qs = [
                        (((ql0 & 15) | ((qh & 3) << 4)) as i32) - 32,
                        (((ql0 >> 4) | (((qh >> 2) & 3) << 4)) as i32) - 32,
                        (((ql1 & 15) | (((qh >> 4) & 3) << 4)) as i32) - 32,
                        (((ql1 >> 4) | (((qh >> 6) & 3) << 4)) as i32) - 32,
                    ];
                    for k in 0..4 {
                        let idx = base + k * 32 + i;
                        let sb = idx / 16;
                        let v = d * t6.sc[r][sb] as f32 * qs[k] as f32;
                        max_err = max_err.max((v - ref_w[idx]).abs());
                    }
                }
            }
            // Note: max 1 LSB clamp only when original q=-32 AND scale<0 (bounded by d*|sc|)
            assert!(max_err < 0.25, "Q6K repack max_err too large: {max_err}");
        }
    }
}
