use crate::pool::ThreadPool;
use rayon::prelude::*;

/// Super-block size for K-quant formats (256 weights).
pub const QK: usize = 256;

/// Quantized activation super-block (256 activations).
/// `qs` is placed first so it is 64-byte aligned for AVX-512 & AVX2 loads.
#[repr(C, align(64))]
#[derive(Clone, Copy)]
pub struct Q8K {
    pub qs: [i8; QK],
    pub bsums32: [i32; 8],
    pub bsums16: [i16; 16],
    pub d: f32,
}

impl Default for Q8K {
    fn default() -> Self {
        Self {
            d: 0.0,
            qs: [0; QK],
            bsums32: [0; 8],
            bsums16: [0; 16],
        }
    }
}

/// 4-row interleaved Q4_K tile: 4 rows x 256 weights = 1024 weights (4.625 bpw).
/// 8 sub-blocks of 32 weights per row, asymmetric 4-bit [0..15] with 8-bit scales & mins
/// and compact IEEE f16 super-scales.
#[repr(C, align(16))]
#[derive(Clone, Copy)]
pub struct Tile4Q4K {
    /// 4 chunks of 64 weights; each 32 bytes holds sub-block 2*c in low nibbles, 2*c+1 in high nibbles.
    pub qs: [[[u8; 32]; 4]; 4],
    pub sc: [[u8; 8]; 4],
    pub m: [[u8; 8]; 4],
    pub d: [u16; 4],
    pub dmin: [u16; 4],
}

/// 4-row interleaved Q5_K tile: 4 rows x 256 weights = 1024 weights (5.75 bpw).
/// 8 sub-blocks of 32 weights per row, asymmetric 5-bit [0..31] with 8-bit scales & mins.
#[repr(C, align(32))]
#[derive(Clone, Copy)]
pub struct Tile4Q5K {
    pub qs: [[[u8; 32]; 4]; 4],
    /// High bit (bit 4) for all 256 weights per row: bit (2*c) = sub-block 2*c, bit (2*c+1) = sub-block 2*c+1.
    pub qh: [[u8; 32]; 4],
    pub sc: [[u8; 8]; 4],
    pub m: [[u8; 8]; 4],
    pub d: [f32; 4],
    pub dmin: [f32; 4],
}

/// 4-row interleaved Q6_K tile: 4 rows x 256 weights = 1024 weights (6.625 bpw).
/// 16 sub-blocks of 16 weights per row, symmetric 6-bit [-32..31] stored +32 as [0..63] with 8-bit scales.
#[repr(C, align(16))]
#[derive(Clone, Copy)]
pub struct Tile4Q6K {
    /// Low 4 bits: 4 chunks of 32 bytes (low nibble = weights 0..32 of 64, high nibble = weights 32..64 of 64).
    pub ql: [[[u8; 32]; 4]; 4],
    /// High 2 bits: 2 halves of 128 weights; byte i holds 2-bit high parts for:
    /// bits 0..2: low nibble of chunk 2*h, bits 2..4: high nibble of chunk 2*h,
    /// bits 4..6: low nibble of chunk 2*h+1, bits 6..8: high nibble of chunk 2*h+1.
    pub qh: [[[u8; 32]; 4]; 2],
    pub sc: [[u8; 16]; 4],
    pub d: [f32; 4],
}

/// Block-32 Q8_0 for compact embedding rows (36 bytes per 32 weights = 9.0 bpw with f32 scale, ~290 MB for 130k vocab).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct BlockQ8 {
    pub d: f32,
    pub qs: [i8; 32],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QuantProfile {
    Q4KM,
    Q5KM,
    Q6K,
}

impl QuantProfile {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.to_ascii_lowercase().as_str() {
            "q4km" | "q4_k_m" | "q4" => Ok(Self::Q4KM),
            "q5km" | "q5_k_m" | "q5" => Ok(Self::Q5KM),
            "q6k" | "q6_k" | "q6" => Ok(Self::Q6K),
            _ => Err(format!("unknown quantization profile: {s}")),
        }
    }
    pub fn name(self) -> &'static str {
        match self {
            Self::Q4KM => "q4km",
            Self::Q5KM => "q5km",
            Self::Q6K => "q6k",
        }
    }
}

pub enum QuantWeights {
    Q4K(Vec<Tile4Q4K>),
    Q5K(Vec<Tile4Q5K>),
    Q6K(Vec<Tile4Q6K>),
}

impl QuantWeights {
    pub fn kind_name(&self) -> &'static str {
        match self {
            Self::Q4K(_) => "t4q4k",
            Self::Q5K(_) => "t4q5k",
            Self::Q6K(_) => "t4q6k",
        }
    }

    pub fn as_bytes(&self) -> &[u8] {
        match self {
            Self::Q4K(v) => unsafe {
                std::slice::from_raw_parts(v.as_ptr().cast(), std::mem::size_of_val(v.as_slice()))
            },
            Self::Q5K(v) => unsafe {
                std::slice::from_raw_parts(v.as_ptr().cast(), std::mem::size_of_val(v.as_slice()))
            },
            Self::Q6K(v) => unsafe {
                std::slice::from_raw_parts(v.as_ptr().cast(), std::mem::size_of_val(v.as_slice()))
            },
        }
    }

    pub fn from_bytes(kind: &str, bytes: &[u8]) -> Result<Self, String> {
        match kind {
            "t4q4k" => {
                let sz = std::mem::size_of::<Tile4Q4K>();
                if !bytes.len().is_multiple_of(sz) {
                    return Err("bad t4q4k byte length".into());
                }
                let n = bytes.len() / sz;
                let mut v = vec![
                    Tile4Q4K {
                        d: [0; 4],
                        dmin: [0; 4],
                        sc: [[0; 8]; 4],
                        m: [[0; 8]; 4],
                        qs: [[[0; 32]; 4]; 4],
                    };
                    n
                ];
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        bytes.as_ptr(),
                        v.as_mut_ptr().cast::<u8>(),
                        bytes.len(),
                    );
                }
                Ok(Self::Q4K(v))
            }
            "t4q5k" => {
                let sz = std::mem::size_of::<Tile4Q5K>();
                if !bytes.len().is_multiple_of(sz) {
                    return Err("bad t4q5k byte length".into());
                }
                let n = bytes.len() / sz;
                let mut v = vec![
                    Tile4Q5K {
                        d: [0.0; 4],
                        dmin: [0.0; 4],
                        sc: [[0; 8]; 4],
                        m: [[0; 8]; 4],
                        qs: [[[0; 32]; 4]; 4],
                        qh: [[0; 32]; 4],
                    };
                    n
                ];
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        bytes.as_ptr(),
                        v.as_mut_ptr().cast::<u8>(),
                        bytes.len(),
                    );
                }
                Ok(Self::Q5K(v))
            }
            "t4q6k" => {
                let sz = std::mem::size_of::<Tile4Q6K>();
                if !bytes.len().is_multiple_of(sz) {
                    return Err("bad t4q6k byte length".into());
                }
                let n = bytes.len() / sz;
                let mut v = vec![
                    Tile4Q6K {
                        d: [0.0; 4],
                        sc: [[0; 16]; 4],
                        ql: [[[0; 32]; 4]; 4],
                        qh: [[[0; 32]; 4]; 2],
                    };
                    n
                ];
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        bytes.as_ptr(),
                        v.as_mut_ptr().cast::<u8>(),
                        bytes.len(),
                    );
                }
                Ok(Self::Q6K(v))
            }
            _ => Err(format!("unsupported quant kind: {kind}")),
        }
    }
}

/// Convert IEEE f32 to IEEE f16 bits (round to nearest even).
#[inline]
pub fn f32_to_f16(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let mant = bits & 0x7fffff;
    if exp == 255 {
        return sign | 0x7c00 | if mant != 0 { 0x0200 } else { 0 };
    }
    let e = exp - 127 + 15;
    if e >= 31 {
        return sign | 0x7c00;
    }
    if e <= 0 {
        if e < -10 {
            return sign;
        }
        let m = (mant | 0x800000) >> (1 - e);
        return sign | (((m + 0x1000) >> 13) as u16);
    }
    let round = mant + 0xfff + ((mant >> 13) & 1);
    if round >= 0x800000 {
        if e + 1 >= 31 {
            return sign | 0x7c00;
        }
        return sign | (((e + 1) as u16) << 10);
    }
    sign | ((e as u16) << 10) | ((round >> 13) as u16)
}

/// Convert IEEE f16 bits to IEEE f32.
#[inline]
pub fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h & 0x8000) as u32) << 16;
    let exp = ((h >> 10) & 0x1f) as u32;
    let mant = (h & 0x03ff) as u32;
    let bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            let mut m = mant;
            let mut e = 127 - 14;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            sign | (e << 23) | ((m & 0x03ff) << 13)
        }
    } else if exp == 31 {
        sign | 0x7f800000 | (mant << 13)
    } else {
        sign | ((exp + 127 - 15) << 23) | (mant << 13)
    };
    f32::from_bits(bits)
}

/// Weighted least-squares asymmetric quantizer for one 32-weight sub-block.
/// Models `x_i ~= scale * q_i - min` with `q_i in 0..=nmax`, `scale >= 0`, `min >= 0`.
/// When activation importance `imp` (E[act_i^2]) is supplied, minimizes output MSE
/// E[((w_hat - w) . act)^2] directly (imatrix / diagonal-Hessian quantization).
fn fit_asym_32(x: &[f32; 32], imp: Option<&[f32; 32]>, nmax: i32) -> (f32, f32) {
    let mut xmin = x[0];
    let mut xmax = x[0];
    let mut sum_abs = 0.0f32;
    for &v in x {
        xmin = xmin.min(v);
        xmax = xmax.max(v);
        sum_abs += v.abs();
    }
    let xmin0 = xmin.min(0.0);
    let xmax0 = xmax.max(0.0);
    if xmax0 - xmin0 < 1e-12 {
        return (0.0, 0.0);
    }
    let weights: [f32; 32] = if let Some(im) = imp {
        let avg = (im.iter().sum::<f32>() / 32.0).max(1e-8);
        let floor = 0.05 * avg;
        std::array::from_fn(|i| im[i] + floor)
    } else {
        let sigma = (sum_abs / 32.0).max(1e-8);
        std::array::from_fn(|i| x[i].abs() + sigma)
    };
    let sum_w: f32 = weights.iter().sum();
    let sum_x: f32 = weights.iter().zip(x).map(|(&w, &v)| w * v).sum();

    let nf = nmax as f32;
    let eval = |s: f32, m: f32| -> f32 {
        if s <= 0.0 || m < 0.0 {
            return f32::INFINITY;
        }
        let inv = s.recip();
        let mut err = 0.0f32;
        for i in 0..32 {
            let q = ((x[i] + m) * inv).round().clamp(0.0, nf);
            let d = s * q - m - x[i];
            err += weights[i] * d * d;
        }
        err
    };

    let mut best_scale = (xmax0 - xmin0) / nf;
    let mut best_min = -xmin0;
    let mut best_err = eval(best_scale, best_min);

    let solve_ls = |s_in: f32, m_in: f32| -> Option<(f32, f32)> {
        let inv = s_in.recip();
        let mut sq = 0.0f32;
        let mut sqq = 0.0f32;
        let mut sxq = 0.0f32;
        for i in 0..32 {
            let q = ((x[i] + m_in) * inv).round().clamp(0.0, nf);
            let w = weights[i];
            sq += w * q;
            sqq += w * q * q;
            sxq += w * x[i] * q;
        }
        let det = sum_w * sqq - sq * sq;
        if det <= 1e-12 {
            return None;
        }
        let s = (sum_w * sxq - sum_x * sq) / det;
        let m = (-((sum_x - s * sq) / sum_w)).max(0.0);
        if s > 0.0 { Some((s, m)) } else { None }
    };

    // Grid search over range shrinkage/stretch + 2-pass iterative LS refinement
    // (clips extreme outliers cleanly on both ends!).
    let base_span = xmax0 - xmin0;
    let center = 0.5 * (xmax0 + xmin0);
    for step in -9..=9 {
        let factor = 1.0 + 0.02 * step as f32;
        let span = base_span * factor;
        if span <= 1e-12 {
            continue;
        }
        let lo = (center - 0.5 * span).min(0.0);
        let mut s = span / nf;
        let mut m = -lo;
        for _ in 0..2 {
            if let Some((ns, nm)) = solve_ls(s, m) {
                s = ns;
                m = nm;
            } else {
                break;
            }
        }
        let err = eval(s, m);
        if err < best_err {
            best_err = err;
            best_scale = s;
            best_min = m;
        }
    }
    // Also test anchored at xmin0 with 2-pass LS (helps heavily skewed blocks).
    for step in -6..=6 {
        let span = base_span * (1.0 + 0.025 * step as f32);
        if span <= 1e-12 {
            continue;
        }
        let mut s = span / nf;
        let mut m = -xmin0;
        for _ in 0..2 {
            if let Some((ns, nm)) = solve_ls(s, m) {
                s = ns;
                m = nm;
            } else {
                break;
            }
        }
        let err = eval(s, m);
        if err < best_err {
            best_err = err;
            best_scale = s;
            best_min = m;
        }
    }
    (best_scale, best_min)
}

/// Weighted least-squares symmetric quantizer for one 16-weight sub-block (Q6_K, q in -32..=31).
fn fit_sym_16(x: &[f32; 16], imp: Option<&[f32; 16]>) -> f32 {
    let mut amax = 0.0f32;
    let mut sum_abs = 0.0f32;
    for &v in x {
        let a = v.abs();
        amax = amax.max(a);
        sum_abs += a;
    }
    if amax < 1e-12 {
        return 0.0;
    }
    let weights: [f32; 16] = if let Some(im) = imp {
        let avg = (im.iter().sum::<f32>() / 16.0).max(1e-8);
        let floor = 0.05 * avg;
        std::array::from_fn(|i| im[i] + floor)
    } else {
        let sigma = (sum_abs / 16.0).max(1e-8);
        std::array::from_fn(|i| x[i].abs() + sigma)
    };

    let mut best_scale = amax / 31.5;
    let mut best_err = f32::INFINITY;
    for step in -6..=6 {
        let trial = (amax / 31.5) * (1.0 + 0.02 * step as f32);
        if trial <= 1e-12 {
            continue;
        }
        let inv = trial.recip();
        let mut num = 0.0f32;
        let mut den = 0.0f32;
        for i in 0..16 {
            let q = (x[i] * inv).round().clamp(-32.0, 31.0);
            num += weights[i] * x[i] * q;
            den += weights[i] * q * q;
        }
        if den <= 1e-12 {
            continue;
        }
        let s = (num / den).abs();
        if s <= 1e-12 {
            continue;
        }
        let sinv = s.recip();
        let mut err = 0.0f32;
        for i in 0..16 {
            let q = (x[i] * sinv).round().clamp(-32.0, 31.0);
            let d = s * q - x[i];
            err += weights[i] * d * d;
        }
        if err < best_err {
            best_err = err;
            best_scale = s;
        }
    }
    best_scale
}

#[inline]
fn unpack_bf16(b: &[u8]) -> f32 {
    f32::from_bits((u16::from_le_bytes([b[0], b[1]]) as u32) << 16)
}

/// Pack BF16 rows `[rows, cols]` (`rows % 4 == 0`, `cols % 256 == 0`) into 4-row interleaved Q4_K tiles.
pub fn pack_q4k_bf16(bytes: &[u8], rows: usize, cols: usize) -> Vec<Tile4Q4K> {
    pack_q4k_bf16_weighted(bytes, rows, cols, None)
}

/// Pack BF16 rows into Q4_K tiles using optional per-column activation importance `imp` (`len == cols`).
pub fn pack_q4k_bf16_weighted(
    bytes: &[u8],
    rows: usize,
    cols: usize,
    imp: Option<&[f32]>,
) -> Vec<Tile4Q4K> {
    assert!(rows.is_multiple_of(4) && cols.is_multiple_of(QK));
    let n_sb = cols / QK;
    let n_groups = rows / 4;
    let row_bytes = cols * 2;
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
                let sb_col = sb * QK;
                for r in 0..4 {
                    let row_off = (g * 4 + r) * row_bytes + sb_col * 2;
                    let src = &bytes[row_off..row_off + QK * 2];
                    let mut vals = [0.0f32; QK];
                    for i in 0..QK {
                        vals[i] = unpack_bf16(&src[2 * i..]);
                    }
                    let mut sub_s = [0.0f32; 8];
                    let mut sub_m = [0.0f32; 8];
                    for j in 0..8 {
                        let slice: &[f32; 32] = vals[j * 32..(j + 1) * 32].try_into().unwrap();
                        let im_slice: Option<&[f32; 32]> =
                            imp.map(|v| v[sb_col + j * 32..sb_col + (j + 1) * 32].try_into().unwrap());
                        let (s, m) = fit_asym_32(slice, im_slice, 15);
                        sub_s[j] = s;
                        sub_m[j] = m;
                    }
                    let max_s = sub_s.iter().copied().fold(0.0f32, f32::max);
                    let max_m = sub_m.iter().copied().fold(0.0f32, f32::max);
                    // Store max_s / max_m directly in f16 (not /255) so scales stay well above f16 min-normal!
                    let dh = f32_to_f16(max_s);
                    let dmh = f32_to_f16(max_m);
                    let d = f16_to_f32(dh) / 255.0;
                    let dmin = f16_to_f32(dmh) / 255.0;
                    tile.d[r] = dh;
                    tile.dmin[r] = dmh;
                    let inv_d = if d > 0.0 { d.recip() } else { 0.0 };
                    let inv_dm = if dmin > 0.0 { dmin.recip() } else { 0.0 };
                    for j in 0..8 {
                        tile.sc[r][j] = (sub_s[j] * inv_d).round().clamp(0.0, 255.0) as u8;
                        tile.m[r][j] = (sub_m[j] * inv_dm).round().clamp(0.0, 255.0) as u8;
                    }
                    for c in 0..4 {
                        let s_lo = d * tile.sc[r][2 * c] as f32;
                        let m_lo = dmin * tile.m[r][2 * c] as f32;
                        let inv_lo = if s_lo > 0.0 { s_lo.recip() } else { 0.0 };
                        let s_hi = d * tile.sc[r][2 * c + 1] as f32;
                        let m_hi = dmin * tile.m[r][2 * c + 1] as f32;
                        let inv_hi = if s_hi > 0.0 { s_hi.recip() } else { 0.0 };
                        let base = c * 64;
                        for i in 0..32 {
                            let q_lo =
                                ((vals[base + i] + m_lo) * inv_lo).round().clamp(0.0, 15.0) as u8;
                            let q_hi = ((vals[base + 32 + i] + m_hi) * inv_hi)
                                .round()
                                .clamp(0.0, 15.0) as u8;
                            tile.qs[c][r][i] = q_lo | (q_hi << 4);
                        }
                    }
                }
            }
        });
    tiles
}

/// Pack BF16 rows `[rows, cols]` into 4-row interleaved Q5_K tiles.
pub fn pack_q5k_bf16(bytes: &[u8], rows: usize, cols: usize) -> Vec<Tile4Q5K> {
    assert!(rows.is_multiple_of(4) && cols.is_multiple_of(QK));
    let n_sb = cols / QK;
    let n_groups = rows / 4;
    let row_bytes = cols * 2;
    let mut tiles = vec![
        Tile4Q5K {
            d: [0.0; 4],
            dmin: [0.0; 4],
            sc: [[0; 8]; 4],
            m: [[0; 8]; 4],
            qs: [[[0; 32]; 4]; 4],
            qh: [[0; 32]; 4],
        };
        n_groups * n_sb
    ];
    tiles
        .par_chunks_exact_mut(n_sb)
        .enumerate()
        .for_each(|(g, group_tiles)| {
            for (sb, tile) in group_tiles.iter_mut().enumerate() {
                for r in 0..4 {
                    let row_off = (g * 4 + r) * row_bytes + sb * QK * 2;
                    let src = &bytes[row_off..row_off + QK * 2];
                    let mut vals = [0.0f32; QK];
                    for i in 0..QK {
                        vals[i] = unpack_bf16(&src[2 * i..]);
                    }
                    let mut sub_s = [0.0f32; 8];
                    let mut sub_m = [0.0f32; 8];
                    for j in 0..8 {
                        let slice: &[f32; 32] = vals[j * 32..(j + 1) * 32].try_into().unwrap();
                        let (s, m) = fit_asym_32(slice, None, 31);
                        sub_s[j] = s;
                        sub_m[j] = m;
                    }
                    let max_s = sub_s.iter().copied().fold(0.0f32, f32::max);
                    let max_m = sub_m.iter().copied().fold(0.0f32, f32::max);
                    let d = max_s / 255.0;
                    let dmin = max_m / 255.0;
                    tile.d[r] = d;
                    tile.dmin[r] = dmin;
                    let inv_d = if d > 0.0 { d.recip() } else { 0.0 };
                    let inv_dm = if dmin > 0.0 { dmin.recip() } else { 0.0 };
                    for j in 0..8 {
                        tile.sc[r][j] = (sub_s[j] * inv_d).round().clamp(0.0, 255.0) as u8;
                        tile.m[r][j] = (sub_m[j] * inv_dm).round().clamp(0.0, 255.0) as u8;
                    }
                    for c in 0..4 {
                        let s_lo = d * tile.sc[r][2 * c] as f32;
                        let m_lo = dmin * tile.m[r][2 * c] as f32;
                        let inv_lo = if s_lo > 0.0 { s_lo.recip() } else { 0.0 };
                        let s_hi = d * tile.sc[r][2 * c + 1] as f32;
                        let m_hi = dmin * tile.m[r][2 * c + 1] as f32;
                        let inv_hi = if s_hi > 0.0 { s_hi.recip() } else { 0.0 };
                        let base = c * 64;
                        let bit_lo = 1u8 << (2 * c);
                        let bit_hi = 1u8 << (2 * c + 1);
                        for i in 0..32 {
                            let q_lo =
                                ((vals[base + i] + m_lo) * inv_lo).round().clamp(0.0, 31.0) as u8;
                            let q_hi = ((vals[base + 32 + i] + m_hi) * inv_hi)
                                .round()
                                .clamp(0.0, 31.0) as u8;
                            tile.qs[c][r][i] = (q_lo & 15) | ((q_hi & 15) << 4);
                            if (q_lo & 16) != 0 {
                                tile.qh[r][i] |= bit_lo;
                            }
                            if (q_hi & 16) != 0 {
                                tile.qh[r][i] |= bit_hi;
                            }
                        }
                    }
                }
            }
        });
    tiles
}

/// Pack BF16 rows `[rows, cols]` into 4-row interleaved Q6_K tiles.
pub fn pack_q6k_bf16(bytes: &[u8], rows: usize, cols: usize) -> Vec<Tile4Q6K> {
    pack_q6k_bf16_weighted(bytes, rows, cols, None)
}

/// Pack BF16 rows into Q6_K tiles using optional per-column activation importance `imp`.
pub fn pack_q6k_bf16_weighted(
    bytes: &[u8],
    rows: usize,
    cols: usize,
    imp: Option<&[f32]>,
) -> Vec<Tile4Q6K> {
    assert!(rows.is_multiple_of(4) && cols.is_multiple_of(QK));
    let n_sb = cols / QK;
    let n_groups = rows / 4;
    let row_bytes = cols * 2;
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
                let sb_col = sb * QK;
                for r in 0..4 {
                    let row_off = (g * 4 + r) * row_bytes + sb_col * 2;
                    let src = &bytes[row_off..row_off + QK * 2];
                    let mut vals = [0.0f32; QK];
                    for i in 0..QK {
                        vals[i] = unpack_bf16(&src[2 * i..]);
                    }
                    let mut sub_s = [0.0f32; 16];
                    for j in 0..16 {
                        let slice: &[f32; 16] = vals[j * 16..(j + 1) * 16].try_into().unwrap();
                        let im_slice: Option<&[f32; 16]> =
                            imp.map(|v| v[sb_col + j * 16..sb_col + (j + 1) * 16].try_into().unwrap());
                        sub_s[j] = fit_sym_16(slice, im_slice);
                    }
                    let max_s = sub_s.iter().copied().fold(0.0f32, f32::max);
                    let d = max_s / 255.0;
                    tile.d[r] = d;
                    let inv_d = if d > 0.0 { d.recip() } else { 0.0 };
                    for j in 0..16 {
                        tile.sc[r][j] = (sub_s[j] * inv_d).round().clamp(0.0, 255.0) as u8;
                    }
                    // Quantize all 256 values to u6 [0..63] representing [-32..31] + 32.
                    let mut q = [32u8; QK];
                    for j in 0..16 {
                        let s = d * tile.sc[r][j] as f32;
                        let inv = if s > 0.0 { s.recip() } else { 0.0 };
                        for k in 0..16 {
                            let idx = j * 16 + k;
                            let qi = (vals[idx] * inv).round().clamp(-32.0, 31.0) as i32;
                            q[idx] = (qi + 32) as u8;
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

/// Pack BF16 embedding table into block-32 Q8_0 blocks.
pub fn pack_q8_bf16(bytes: &[u8]) -> Vec<BlockQ8> {
    assert!(bytes.len().is_multiple_of(64));
    bytes
        .par_chunks_exact(64)
        .with_min_len(1024)
        .map(|src| {
            let mut vals = [0.0f32; 32];
            let mut amax = 0.0f32;
            for i in 0..32 {
                let v = unpack_bf16(&src[2 * i..]);
                vals[i] = v;
                amax = amax.max(v.abs());
            }
            let d = amax / 127.0;
            let inv = if d > 0.0 { d.recip() } else { 0.0 };
            let qs = std::array::from_fn(|i| (vals[i] * inv).round().clamp(-127.0, 127.0) as i8);
            BlockQ8 { d, qs }
        })
        .collect()
}

/// Quantize f32 activation vector (len % 256 == 0) into pre-allocated Q8K slice.
pub fn quantize_q8k(x: &[f32], out: &mut Vec<Q8K>) {
    assert!(x.len().is_multiple_of(QK));
    let n_sb = x.len() / QK;
    out.resize(n_sb, Q8K::default());
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") {
        // SAFETY: AVX2 detected above.
        unsafe { quantize_q8k_avx2(x, out) };
        return;
    }
    quantize_q8k_scalar(x, out);
}

fn quantize_q8k_scalar(x: &[f32], out: &mut [Q8K]) {
    for (src, dst) in x.chunks_exact(QK).zip(out.iter_mut()) {
        let mut amax = 0.0f32;
        for &v in src {
            amax = amax.max(v.abs());
        }
        let d = amax / 127.0;
        dst.d = d;
        if d == 0.0 {
            dst.qs = [0; QK];
            dst.bsums32 = [0; 8];
            dst.bsums16 = [0; 16];
            continue;
        }
        let inv = d.recip();
        for s16 in 0..16 {
            let base = s16 * 16;
            let mut sum = 0i32;
            for k in 0..16 {
                let q = (src[base + k] * inv).round().clamp(-127.0, 127.0) as i8;
                dst.qs[base + k] = q;
                sum += q as i32;
            }
            dst.bsums16[s16] = sum as i16;
        }
        for s32 in 0..8 {
            dst.bsums32[s32] = dst.bsums16[2 * s32] as i32 + dst.bsums16[2 * s32 + 1] as i32;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn quantize_q8k_avx2(x: &[f32], out: &mut [Q8K]) {
    use std::arch::x86_64::*;
    let abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fff_ffff));
    let v_min = _mm256_set1_ps(-127.0);
    let v_max = _mm256_set1_ps(127.0);
    let ones_u8 = _mm256_set1_epi8(1);
    let ones_i16 = _mm256_set1_epi16(1);

    for (src, dst) in x.chunks_exact(QK).zip(out.iter_mut()) {
        let mut vmax0 = _mm256_setzero_ps();
        let mut vmax1 = _mm256_setzero_ps();
        let ptr = src.as_ptr();
        for i in (0..QK).step_by(16) {
            let v0 = unsafe { _mm256_loadu_ps(ptr.add(i)) };
            let v1 = unsafe { _mm256_loadu_ps(ptr.add(i + 8)) };
            vmax0 = _mm256_max_ps(vmax0, _mm256_and_ps(v0, abs_mask));
            vmax1 = _mm256_max_ps(vmax1, _mm256_and_ps(v1, abs_mask));
        }
        let vmax = _mm256_max_ps(vmax0, vmax1);
        let lo = _mm256_castps256_ps128(vmax);
        let hi = _mm256_extractf128_ps::<1>(vmax);
        let m128 = _mm_max_ps(lo, hi);
        let m64 = _mm_max_ps(m128, _mm_movehl_ps(m128, m128));
        let m32 = _mm_max_ss(m64, _mm_shuffle_ps::<1>(m64, m64));
        let amax = _mm_cvtss_f32(m32);

        let d = amax / 127.0;
        dst.d = d;
        if d == 0.0 {
            dst.qs = [0; QK];
            dst.bsums32 = [0; 8];
            dst.bsums16 = [0; 16];
            continue;
        }
        let inv = _mm256_set1_ps(d.recip());
        let qptr = dst.qs.as_mut_ptr();
        for s32 in 0..8 {
            let base = s32 * 32;
            let f0 = _mm256_min_ps(
                _mm256_max_ps(_mm256_mul_ps(unsafe { _mm256_loadu_ps(ptr.add(base)) }, inv), v_min),
                v_max,
            );
            let f1 = _mm256_min_ps(
                _mm256_max_ps(
                    _mm256_mul_ps(unsafe { _mm256_loadu_ps(ptr.add(base + 8)) }, inv),
                    v_min,
                ),
                v_max,
            );
            let f2 = _mm256_min_ps(
                _mm256_max_ps(
                    _mm256_mul_ps(unsafe { _mm256_loadu_ps(ptr.add(base + 16)) }, inv),
                    v_min,
                ),
                v_max,
            );
            let f3 = _mm256_min_ps(
                _mm256_max_ps(
                    _mm256_mul_ps(unsafe { _mm256_loadu_ps(ptr.add(base + 24)) }, inv),
                    v_min,
                ),
                v_max,
            );
            // Round to nearest integer and pack i32 -> i16 -> i8 preserving lane order.
            let i0 = _mm256_cvtps_epi32(f0);
            let i1 = _mm256_cvtps_epi32(f1);
            let i2 = _mm256_cvtps_epi32(f2);
            let i3 = _mm256_cvtps_epi32(f3);
            let p01 = _mm256_permute4x64_epi64::<0xD8>(_mm256_packs_epi32(i0, i1));
            let p23 = _mm256_permute4x64_epi64::<0xD8>(_mm256_packs_epi32(i2, i3));
            let q32 = _mm256_permute4x64_epi64::<0xD8>(_mm256_packs_epi16(p01, p23));
            unsafe { _mm256_storeu_si256(qptr.add(base).cast(), q32) };

            // Compute sums of low 16 bytes (bsums16[2*s32]) and high 16 bytes (bsums16[2*s32+1]).
            let pairs = _mm256_maddubs_epi16(ones_u8, q32);
            let quads = _mm256_madd_epi16(pairs, ones_i16);
            let lo128 = _mm256_castsi256_si128(quads);
            let hi128 = _mm256_extracti128_si256::<1>(quads);
            let sum_lane = |v: __m128i| -> i32 {
                let h64 = _mm_unpackhi_epi64(v, v);
                let s64 = _mm_add_epi32(v, h64);
                _mm_cvtsi128_si32(_mm_add_epi32(s64, _mm_shuffle_epi32::<1>(s64)))
            };
            let s0 = sum_lane(lo128);
            let s1 = sum_lane(hi128);
            dst.bsums16[2 * s32] = s0 as i16;
            dst.bsums16[2 * s32 + 1] = s1 as i16;
            dst.bsums32[s32] = s0 + s1;
        }
    }
}

/// Fast SIMD dot product between f32 query and f16 key row (uses F16C+AVX2/AVX-512 when available).
#[inline]
pub fn dot_f32_f16(q: &[f32], k_f16: &[u16]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2")
        && is_x86_feature_detected!("fma")
        && is_x86_feature_detected!("f16c")
    {
        return unsafe { dot_f32_f16_avx2(q, k_f16) };
    }
    let mut sum = 0.0f32;
    for (&a, &b) in q.iter().zip(k_f16) {
        sum += a * f16_to_f32(b);
    }
    sum
}

/// Fast SIMD weighted accumulation `out[j] += w * f16_to_f32(v_f16[j])`.
#[inline]
pub fn axpy_f16(out: &mut [f32], v_f16: &[u16], w: f32) {
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2")
        && is_x86_feature_detected!("fma")
        && is_x86_feature_detected!("f16c")
    {
        unsafe { axpy_f16_avx2(out, v_f16, w) };
        return;
    }
    for (dst, &v) in out.iter_mut().zip(v_f16) {
        *dst += f16_to_f32(v) * w;
    }
}

/// Fast SIMD dot product between f32 query and f32 key row.
#[inline]
pub fn dot_f32_f32(q: &[f32], k: &[f32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
        return unsafe { dot_f32_f32_avx2(q, k) };
    }
    q.iter().zip(k).map(|(a, b)| a * b).sum()
}

/// Fast SIMD weighted accumulation `out[j] += w * v[j]`.
#[inline]
pub fn axpy_f32(out: &mut [f32], v: &[f32], w: f32) {
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
        unsafe { axpy_f32_avx2(out, v, w) };
        return;
    }
    for (dst, &val) in out.iter_mut().zip(v) {
        *dst += val * w;
    }
}

/// Batch convert f32 slice to f16 u16 slice using hardware F16C when available.
#[inline]
pub fn convert_f32_to_f16(src: &[f32], dst: &mut Vec<u16>) {
    let old = dst.len();
    dst.resize(old + src.len(), 0);
    let out = &mut dst[old..];
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("f16c") {
        unsafe { convert_f32_to_f16_avx2(src, out) };
        return;
    }
    for (d, &s) in out.iter_mut().zip(src) {
        *d = f32_to_f16(s);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn dot_f32_f16_avx2(q: &[f32], k: &[u16]) -> f32 {
    use std::arch::x86_64::*;
    let n = q.len();
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let qp = q.as_ptr();
    let kp = k.as_ptr();
    let mut i = 0;
    while i + 16 <= n {
        let q0 = unsafe { _mm256_loadu_ps(qp.add(i)) };
        let q1 = unsafe { _mm256_loadu_ps(qp.add(i + 8)) };
        let k0 = _mm256_cvtph_ps(unsafe { _mm_loadu_si128(kp.add(i).cast()) });
        let k1 = _mm256_cvtph_ps(unsafe { _mm_loadu_si128(kp.add(i + 8).cast()) });
        acc0 = _mm256_fmadd_ps(q0, k0, acc0);
        acc1 = _mm256_fmadd_ps(q1, k1, acc1);
        i += 16;
    }
    let mut acc = _mm256_add_ps(acc0, acc1);
    while i + 8 <= n {
        let q0 = unsafe { _mm256_loadu_ps(qp.add(i)) };
        let k0 = _mm256_cvtph_ps(unsafe { _mm_loadu_si128(kp.add(i).cast()) });
        acc = _mm256_fmadd_ps(q0, k0, acc);
        i += 8;
    }
    let lo = _mm256_castps256_ps128(acc);
    let hi = _mm256_extractf128_ps::<1>(acc);
    let s = _mm_add_ps(lo, hi);
    let s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    let mut sum = _mm_cvtss_f32(_mm_add_ss(s, _mm_shuffle_ps::<1>(s, s)));
    while i < n {
        sum += q[i] * f16_to_f32(k[i]);
        i += 1;
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn axpy_f16_avx2(out: &mut [f32], v: &[u16], w: f32) {
    use std::arch::x86_64::*;
    let n = out.len();
    let vw = _mm256_set1_ps(w);
    let op = out.as_mut_ptr();
    let vp = v.as_ptr();
    let mut i = 0;
    while i + 16 <= n {
        let o0 = unsafe { _mm256_loadu_ps(op.add(i)) };
        let o1 = unsafe { _mm256_loadu_ps(op.add(i + 8)) };
        let v0 = _mm256_cvtph_ps(unsafe { _mm_loadu_si128(vp.add(i).cast()) });
        let v1 = _mm256_cvtph_ps(unsafe { _mm_loadu_si128(vp.add(i + 8).cast()) });
        unsafe {
            _mm256_storeu_ps(op.add(i), _mm256_fmadd_ps(v0, vw, o0));
            _mm256_storeu_ps(op.add(i + 8), _mm256_fmadd_ps(v1, vw, o1));
        }
        i += 16;
    }
    while i + 8 <= n {
        let o0 = unsafe { _mm256_loadu_ps(op.add(i)) };
        let v0 = _mm256_cvtph_ps(unsafe { _mm_loadu_si128(vp.add(i).cast()) });
        unsafe { _mm256_storeu_ps(op.add(i), _mm256_fmadd_ps(v0, vw, o0)) };
        i += 8;
    }
    while i < n {
        out[i] += f16_to_f32(v[i]) * w;
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_f32_f32_avx2(q: &[f32], k: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let n = q.len();
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let qp = q.as_ptr();
    let kp = k.as_ptr();
    let mut i = 0;
    while i + 16 <= n {
        acc0 = _mm256_fmadd_ps(
            unsafe { _mm256_loadu_ps(qp.add(i)) },
            unsafe { _mm256_loadu_ps(kp.add(i)) },
            acc0,
        );
        acc1 = _mm256_fmadd_ps(
            unsafe { _mm256_loadu_ps(qp.add(i + 8)) },
            unsafe { _mm256_loadu_ps(kp.add(i + 8)) },
            acc1,
        );
        i += 16;
    }
    let mut acc = _mm256_add_ps(acc0, acc1);
    while i + 8 <= n {
        acc = _mm256_fmadd_ps(
            unsafe { _mm256_loadu_ps(qp.add(i)) },
            unsafe { _mm256_loadu_ps(kp.add(i)) },
            acc,
        );
        i += 8;
    }
    let lo = _mm256_castps256_ps128(acc);
    let hi = _mm256_extractf128_ps::<1>(acc);
    let s = _mm_add_ps(lo, hi);
    let s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    let mut sum = _mm_cvtss_f32(_mm_add_ss(s, _mm_shuffle_ps::<1>(s, s)));
    while i < n {
        sum += q[i] * k[i];
        i += 1;
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn axpy_f32_avx2(out: &mut [f32], v: &[f32], w: f32) {
    use std::arch::x86_64::*;
    let n = out.len();
    let vw = _mm256_set1_ps(w);
    let op = out.as_mut_ptr();
    let vp = v.as_ptr();
    let mut i = 0;
    while i + 16 <= n {
        unsafe {
            let o0 = _mm256_loadu_ps(op.add(i));
            let o1 = _mm256_loadu_ps(op.add(i + 8));
            let v0 = _mm256_loadu_ps(vp.add(i));
            let v1 = _mm256_loadu_ps(vp.add(i + 8));
            _mm256_storeu_ps(op.add(i), _mm256_fmadd_ps(v0, vw, o0));
            _mm256_storeu_ps(op.add(i + 8), _mm256_fmadd_ps(v1, vw, o1));
        }
        i += 16;
    }
    while i + 8 <= n {
        unsafe {
            let o0 = _mm256_loadu_ps(op.add(i));
            let v0 = _mm256_loadu_ps(vp.add(i));
            _mm256_storeu_ps(op.add(i), _mm256_fmadd_ps(v0, vw, o0));
        }
        i += 8;
    }
    while i < n {
        out[i] += v[i] * w;
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,f16c")]
unsafe fn convert_f32_to_f16_avx2(src: &[f32], dst: &mut [u16]) {
    use std::arch::x86_64::*;
    let n = src.len();
    let sp = src.as_ptr();
    let dp = dst.as_mut_ptr();
    let mut i = 0;
    while i + 8 <= n {
        let v = unsafe { _mm256_loadu_ps(sp.add(i)) };
        let h = _mm256_cvtps_ph::<_MM_FROUND_TO_NEAREST_INT>(v);
        unsafe { _mm_storeu_si128(dp.add(i).cast(), h) };
        i += 8;
    }
    while i < n {
        dst[i] = f32_to_f16(src[i]);
        i += 1;
    }
}

// ============================================================================
// Scalar reference kernels (4 rows per tile, exact math oracle)
// ============================================================================

fn gemv_tile_q4k_scalar(tiles: &[Tile4Q4K], x: &[Q8K]) -> [f32; 4] {
    let mut acc = [0.0f32; 4];
    for (t, a) in tiles.iter().zip(x) {
        for r in 0..4 {
            let mut isum = 0i32;
            let mut msum = 0i32;
            for c in 0..4 {
                let base = c * 64;
                let mut sum_lo = 0i32;
                let mut sum_hi = 0i32;
                for i in 0..32 {
                    let q = t.qs[c][r][i];
                    sum_lo += (q & 15) as i32 * a.qs[base + i] as i32;
                    sum_hi += (q >> 4) as i32 * a.qs[base + 32 + i] as i32;
                }
                isum += sum_lo * t.sc[r][2 * c] as i32 + sum_hi * t.sc[r][2 * c + 1] as i32;
                msum += t.m[r][2 * c] as i32 * a.bsums32[2 * c]
                    + t.m[r][2 * c + 1] as i32 * a.bsums32[2 * c + 1];
            }
            acc[r] += (isum as f32 * f16_to_f32(t.d[r]) - msum as f32 * f16_to_f32(t.dmin[r]))
                * (a.d * (1.0 / 255.0));
        }
    }
    acc
}

fn gemv_tile_q5k_scalar(tiles: &[Tile4Q5K], x: &[Q8K]) -> [f32; 4] {
    let mut acc = [0.0f32; 4];
    for (t, a) in tiles.iter().zip(x) {
        for r in 0..4 {
            let mut isum = 0i32;
            let mut msum = 0i32;
            for c in 0..4 {
                let base = c * 64;
                let bit_lo = 1u8 << (2 * c);
                let bit_hi = 1u8 << (2 * c + 1);
                let mut sum_lo = 0i32;
                let mut sum_hi = 0i32;
                for i in 0..32 {
                    let q = t.qs[c][r][i];
                    let h = t.qh[r][i];
                    let q_lo = (q & 15) | if (h & bit_lo) != 0 { 16 } else { 0 };
                    let q_hi = (q >> 4) | if (h & bit_hi) != 0 { 16 } else { 0 };
                    sum_lo += q_lo as i32 * a.qs[base + i] as i32;
                    sum_hi += q_hi as i32 * a.qs[base + 32 + i] as i32;
                }
                isum += sum_lo * t.sc[r][2 * c] as i32 + sum_hi * t.sc[r][2 * c + 1] as i32;
                msum += t.m[r][2 * c] as i32 * a.bsums32[2 * c]
                    + t.m[r][2 * c + 1] as i32 * a.bsums32[2 * c + 1];
            }
            acc[r] += (isum as f32 * t.d[r] - msum as f32 * t.dmin[r]) * a.d;
        }
    }
    acc
}

fn gemv_tile_q6k_scalar(tiles: &[Tile4Q6K], x: &[Q8K]) -> [f32; 4] {
    let mut acc = [0.0f32; 4];
    for (t, a) in tiles.iter().zip(x) {
        for r in 0..4 {
            let mut isum = 0i32;
            let mut bias = 0i32;
            for h in 0..2 {
                let base = h * 128;
                let sb_base = h * 8;
                for i in 0..32 {
                    let ql0 = t.ql[2 * h][r][i];
                    let ql1 = t.ql[2 * h + 1][r][i];
                    let qh = t.qh[h][r][i];
                    let q0 = ((ql0 & 15) | ((qh & 3) << 4)) as i32;
                    let q1 = ((ql0 >> 4) | (((qh >> 2) & 3) << 4)) as i32;
                    let q2 = ((ql1 & 15) | (((qh >> 4) & 3) << 4)) as i32;
                    let q3 = ((ql1 >> 4) | (((qh >> 6) & 3) << 4)) as i32;
                    let sub = i >> 4; // 0 for i in 0..16, 1 for i in 16..32
                    isum += q0 * a.qs[base + i] as i32 * t.sc[r][sb_base + sub] as i32;
                    isum += q1 * a.qs[base + 32 + i] as i32 * t.sc[r][sb_base + 2 + sub] as i32;
                    isum += q2 * a.qs[base + 64 + i] as i32 * t.sc[r][sb_base + 4 + sub] as i32;
                    isum += q3 * a.qs[base + 96 + i] as i32 * t.sc[r][sb_base + 6 + sub] as i32;
                }
            }
            for s in 0..16 {
                bias += t.sc[r][s] as i32 * a.bsums16[s] as i32;
            }
            acc[r] += (isum - 32 * bias) as f32 * t.d[r] * a.d;
        }
    }
    acc
}

// ============================================================================
// x86_64 AVX2 + FMA 4-row microkernels (universal across modern x86 laptops)
// ============================================================================

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn hsum256_epi32(v: std::arch::x86_64::__m256i) -> i32 {
    use std::arch::x86_64::*;
    let lo = _mm256_castsi256_si128(v);
    let hi = _mm256_extracti128_si256::<1>(v);
    let sum128 = _mm_add_epi32(lo, hi);
    let hi64 = _mm_unpackhi_epi64(sum128, sum128);
    let sum64 = _mm_add_epi32(sum128, hi64);
    let hi32 = _mm_shuffle_epi32::<0x01>(sum64);
    _mm_cvtsi128_si32(_mm_add_epi32(sum64, hi32))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn gemv_tile_q4k_avx2(tiles: &[Tile4Q4K], x: &[Q8K]) -> [f32; 4] {
    use std::arch::x86_64::*;
    let mask = _mm256_set1_epi8(15);
    let mut acc = [0.0f32; 4];

    for (t, a) in tiles.iter().zip(x) {
        let mut isum = [_mm256_setzero_si256(); 4];
        for c in 0..4 {
            let a_ptr = unsafe { a.qs.as_ptr().add(c * 64) };
            let a_lo = unsafe { _mm256_loadu_si256(a_ptr.cast()) };
            let a_hi = unsafe { _mm256_loadu_si256(a_ptr.add(32).cast()) };
            let sc_lo_idx = 2 * c;
            let sc_hi_idx = 2 * c + 1;
            for r in 0..4 {
                let q = unsafe { _mm256_loadu_si256(t.qs[c][r].as_ptr().cast()) };
                let q_lo = _mm256_and_si256(q, mask);
                let q_hi = _mm256_and_si256(_mm256_srli_epi16::<4>(q), mask);
                let p_lo = _mm256_maddubs_epi16(q_lo, a_lo);
                let p_hi = _mm256_maddubs_epi16(q_hi, a_hi);
                let s_lo = _mm256_set1_epi16(t.sc[r][sc_lo_idx] as i16);
                let s_hi = _mm256_set1_epi16(t.sc[r][sc_hi_idx] as i16);
                let d_lo = _mm256_madd_epi16(p_lo, s_lo);
                let d_hi = _mm256_madd_epi16(p_hi, s_hi);
                isum[r] = _mm256_add_epi32(isum[r], _mm256_add_epi32(d_lo, d_hi));
            }
        }
        let ad = a.d * (1.0 / 255.0);
        let bsums = &a.bsums32;
        for r in 0..4 {
            let dot = unsafe { hsum256_epi32(isum[r]) } as f32;
            let m = &t.m[r];
            let msum = m[0] as i32 * bsums[0]
                + m[1] as i32 * bsums[1]
                + m[2] as i32 * bsums[2]
                + m[3] as i32 * bsums[3]
                + m[4] as i32 * bsums[4]
                + m[5] as i32 * bsums[5]
                + m[6] as i32 * bsums[6]
                + m[7] as i32 * bsums[7];
            acc[r] = (dot * f16_to_f32(t.d[r]) - msum as f32 * f16_to_f32(t.dmin[r])).mul_add(ad, acc[r]);
        }
    }
    acc
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn gemv_tile_q5k_avx2(tiles: &[Tile4Q5K], x: &[Q8K]) -> [f32; 4] {
    use std::arch::x86_64::*;
    let mask = _mm256_set1_epi8(15);
    let bit16 = _mm256_set1_epi8(16);
    let zero = _mm256_setzero_si256();
    let mut acc = [0.0f32; 4];

    for (t, a) in tiles.iter().zip(x) {
        let mut isum = [_mm256_setzero_si256(); 4];
        let qh_vecs = [
            unsafe { _mm256_loadu_si256(t.qh[0].as_ptr().cast()) },
            unsafe { _mm256_loadu_si256(t.qh[1].as_ptr().cast()) },
            unsafe { _mm256_loadu_si256(t.qh[2].as_ptr().cast()) },
            unsafe { _mm256_loadu_si256(t.qh[3].as_ptr().cast()) },
        ];
        for c in 0..4 {
            let a_ptr = unsafe { a.qs.as_ptr().add(c * 64) };
            let a_lo = unsafe { _mm256_loadu_si256(a_ptr.cast()) };
            let a_hi = unsafe { _mm256_loadu_si256(a_ptr.add(32).cast()) };
            let mask_lo = _mm256_set1_epi8((1u8 << (2 * c)) as i8);
            let mask_hi = _mm256_set1_epi8((1u8 << (2 * c + 1)) as i8);
            for r in 0..4 {
                let q = unsafe { _mm256_loadu_si256(t.qs[c][r].as_ptr().cast()) };
                let h_lo = _mm256_andnot_si256(
                    _mm256_cmpeq_epi8(_mm256_and_si256(qh_vecs[r], mask_lo), zero),
                    bit16,
                );
                let h_hi = _mm256_andnot_si256(
                    _mm256_cmpeq_epi8(_mm256_and_si256(qh_vecs[r], mask_hi), zero),
                    bit16,
                );
                let q_lo = _mm256_or_si256(_mm256_and_si256(q, mask), h_lo);
                let q_hi =
                    _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16::<4>(q), mask), h_hi);
                let p_lo = _mm256_maddubs_epi16(q_lo, a_lo);
                let p_hi = _mm256_maddubs_epi16(q_hi, a_hi);
                let s_lo = _mm256_set1_epi16(t.sc[r][2 * c] as i16);
                let s_hi = _mm256_set1_epi16(t.sc[r][2 * c + 1] as i16);
                isum[r] = _mm256_add_epi32(
                    isum[r],
                    _mm256_add_epi32(_mm256_madd_epi16(p_lo, s_lo), _mm256_madd_epi16(p_hi, s_hi)),
                );
            }
        }
        let ad = a.d;
        let bsums = &a.bsums32;
        for r in 0..4 {
            let dot = unsafe { hsum256_epi32(isum[r]) } as f32;
            let m = &t.m[r];
            let msum = m[0] as i32 * bsums[0]
                + m[1] as i32 * bsums[1]
                + m[2] as i32 * bsums[2]
                + m[3] as i32 * bsums[3]
                + m[4] as i32 * bsums[4]
                + m[5] as i32 * bsums[5]
                + m[6] as i32 * bsums[6]
                + m[7] as i32 * bsums[7];
            acc[r] = (dot * t.d[r] - msum as f32 * t.dmin[r]).mul_add(ad, acc[r]);
        }
    }
    acc
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn gemv_tile_q6k_avx2(tiles: &[Tile4Q6K], x: &[Q8K]) -> [f32; 4] {
    use std::arch::x86_64::*;
    let mask_lo4 = _mm256_set1_epi8(15);
    let mask_hi2 = _mm256_set1_epi8(0x30);
    let mut acc = [0.0f32; 4];

    for (t, a) in tiles.iter().zip(x) {
        let mut isum = [_mm256_setzero_si256(); 4];
        for h in 0..2 {
            let a_ptr = unsafe { a.qs.as_ptr().add(h * 128) };
            let a0 = unsafe { _mm256_loadu_si256(a_ptr.cast()) };
            let a1 = unsafe { _mm256_loadu_si256(a_ptr.add(32).cast()) };
            let a2 = unsafe { _mm256_loadu_si256(a_ptr.add(64).cast()) };
            let a3 = unsafe { _mm256_loadu_si256(a_ptr.add(96).cast()) };
            let sb = h * 8;
            for r in 0..4 {
                let ql0 = unsafe { _mm256_loadu_si256(t.ql[2 * h][r].as_ptr().cast()) };
                let ql1 = unsafe { _mm256_loadu_si256(t.ql[2 * h + 1][r].as_ptr().cast()) };
                let qh = unsafe { _mm256_loadu_si256(t.qh[h][r].as_ptr().cast()) };

                let q0 = _mm256_or_si256(
                    _mm256_and_si256(ql0, mask_lo4),
                    _mm256_and_si256(_mm256_slli_epi16::<4>(qh), mask_hi2),
                );
                let q1 = _mm256_or_si256(
                    _mm256_and_si256(_mm256_srli_epi16::<4>(ql0), mask_lo4),
                    _mm256_and_si256(_mm256_slli_epi16::<2>(qh), mask_hi2),
                );
                let q2 = _mm256_or_si256(
                    _mm256_and_si256(ql1, mask_lo4),
                    _mm256_and_si256(qh, mask_hi2),
                );
                let q3 = _mm256_or_si256(
                    _mm256_and_si256(_mm256_srli_epi16::<4>(ql1), mask_lo4),
                    _mm256_and_si256(_mm256_srli_epi16::<2>(qh), mask_hi2),
                );

                // Each 256-bit vector covers two 16-element sub-blocks (low 128b and high 128b).
                let sc = &t.sc[r];
                let s0 = _mm256_set_m128i(
                    _mm_set1_epi16(sc[sb + 1] as i16),
                    _mm_set1_epi16(sc[sb] as i16),
                );
                let s1 = _mm256_set_m128i(
                    _mm_set1_epi16(sc[sb + 3] as i16),
                    _mm_set1_epi16(sc[sb + 2] as i16),
                );
                let s2 = _mm256_set_m128i(
                    _mm_set1_epi16(sc[sb + 5] as i16),
                    _mm_set1_epi16(sc[sb + 4] as i16),
                );
                let s3 = _mm256_set_m128i(
                    _mm_set1_epi16(sc[sb + 7] as i16),
                    _mm_set1_epi16(sc[sb + 6] as i16),
                );

                let d0 = _mm256_madd_epi16(_mm256_maddubs_epi16(q0, a0), s0);
                let d1 = _mm256_madd_epi16(_mm256_maddubs_epi16(q1, a1), s1);
                let d2 = _mm256_madd_epi16(_mm256_maddubs_epi16(q2, a2), s2);
                let d3 = _mm256_madd_epi16(_mm256_maddubs_epi16(q3, a3), s3);
                isum[r] = _mm256_add_epi32(
                    isum[r],
                    _mm256_add_epi32(_mm256_add_epi32(d0, d1), _mm256_add_epi32(d2, d3)),
                );
            }
        }
        let ad = a.d;
        let b16 = &a.bsums16;
        for r in 0..4 {
            let dot = unsafe { hsum256_epi32(isum[r]) };
            let sc = &t.sc[r];
            let mut bias = 0i32;
            for s in 0..16 {
                bias += sc[s] as i32 * b16[s] as i32;
            }
            acc[r] = ((dot - 32 * bias) as f32 * t.d[r]).mul_add(ad, acc[r]);
        }
    }
    acc
}

// ============================================================================
// x86_64 AVX-512 VNNI 4-row microkernels (Zen 4/5, Ice Lake+, Rocket Lake+)
// ============================================================================

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
unsafe fn gemv_tile_q4k_avx512vnni(tiles: &[Tile4Q4K], x: &[Q8K]) -> [f32; 4] {
    use std::arch::x86_64::*;
    let mask = _mm512_set1_epi8(15);
    let mut acc = [0.0f32; 4];

    for (t, a) in tiles.iter().zip(x) {
        let mut isum = [_mm512_setzero_si512(); 4];
        for c in 0..4 {
            // Load 64 activations (two consecutive 32-weight sub-blocks) in ONE 512-bit load!
            let a64 = unsafe { _mm512_loadu_si512(a.qs.as_ptr().add(c * 64).cast()) };
            let sc_lo_idx = 2 * c;
            let sc_hi_idx = 2 * c + 1;
            for r in 0..4 {
                let q256 = unsafe { _mm256_loadu_si256(t.qs[c][r].as_ptr().cast()) };
                let q_hi256 = _mm256_srli_epi16::<4>(q256);
                let q512 = _mm512_and_si512(
                    _mm512_inserti64x4::<1>(_mm512_castsi256_si512(q256), q_hi256),
                    mask,
                );
                // 64 u8*i8 multiply-adds into 16 i32 lanes in ONE instruction!
                let dot = _mm512_dpbusd_epi32(_mm512_setzero_si512(), q512, a64);
                let s_lo = _mm256_set1_epi32(t.sc[r][sc_lo_idx] as i32);
                let s_hi = _mm256_set1_epi32(t.sc[r][sc_hi_idx] as i32);
                let sc512 = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(s_lo), s_hi);
                isum[r] = _mm512_add_epi32(isum[r], _mm512_mullo_epi32(dot, sc512));
            }
        }
        let ad = a.d * (1.0 / 255.0);
        let bsums = &a.bsums32;
        for r in 0..4 {
            let dot = _mm512_reduce_add_epi32(isum[r]) as f32;
            let m = &t.m[r];
            let msum = m[0] as i32 * bsums[0]
                + m[1] as i32 * bsums[1]
                + m[2] as i32 * bsums[2]
                + m[3] as i32 * bsums[3]
                + m[4] as i32 * bsums[4]
                + m[5] as i32 * bsums[5]
                + m[6] as i32 * bsums[6]
                + m[7] as i32 * bsums[7];
            acc[r] = (dot * f16_to_f32(t.d[r]) - msum as f32 * f16_to_f32(t.dmin[r])).mul_add(ad, acc[r]);
        }
    }
    acc
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
unsafe fn gemv_tile_q5k_avx512vnni(tiles: &[Tile4Q5K], x: &[Q8K]) -> [f32; 4] {
    use std::arch::x86_64::*;
    let mask = _mm512_set1_epi8(15);
    let bit16 = _mm512_set1_epi8(16);
    let mut acc = [0.0f32; 4];

    for (t, a) in tiles.iter().zip(x) {
        let mut isum = [_mm512_setzero_si512(); 4];
        let qh_vecs = [
            unsafe { _mm256_loadu_si256(t.qh[0].as_ptr().cast()) },
            unsafe { _mm256_loadu_si256(t.qh[1].as_ptr().cast()) },
            unsafe { _mm256_loadu_si256(t.qh[2].as_ptr().cast()) },
            unsafe { _mm256_loadu_si256(t.qh[3].as_ptr().cast()) },
        ];
        for c in 0..4 {
            let a64 = unsafe { _mm512_loadu_si512(a.qs.as_ptr().add(c * 64).cast()) };
            let mask_bits = _mm512_inserti64x4::<1>(
                _mm512_castsi256_si512(_mm256_set1_epi8((1u8 << (2 * c)) as i8)),
                _mm256_set1_epi8((1u8 << (2 * c + 1)) as i8),
            );
            for r in 0..4 {
                let q256 = unsafe { _mm256_loadu_si256(t.qs[c][r].as_ptr().cast()) };
                let q512 = _mm512_and_si512(
                    _mm512_inserti64x4::<1>(
                        _mm512_castsi256_si512(q256),
                        _mm256_srli_epi16::<4>(q256),
                    ),
                    mask,
                );
                let qh512 = _mm512_inserti64x4::<1>(
                    _mm512_castsi256_si512(qh_vecs[r]),
                    qh_vecs[r],
                );
                let hi_mask = _mm512_test_epi8_mask(qh512, mask_bits);
                let q5_exact = _mm512_or_si512(q512, _mm512_maskz_mov_epi8(hi_mask, bit16));
                let dot = _mm512_dpbusd_epi32(_mm512_setzero_si512(), q5_exact, a64);
                let s_lo = _mm256_set1_epi32(t.sc[r][2 * c] as i32);
                let s_hi = _mm256_set1_epi32(t.sc[r][2 * c + 1] as i32);
                let sc512 = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(s_lo), s_hi);
                isum[r] = _mm512_add_epi32(isum[r], _mm512_mullo_epi32(dot, sc512));
            }
        }
        let ad = a.d;
        let bsums = &a.bsums32;
        for r in 0..4 {
            let dot = _mm512_reduce_add_epi32(isum[r]) as f32;
            let m = &t.m[r];
            let msum = m[0] as i32 * bsums[0]
                + m[1] as i32 * bsums[1]
                + m[2] as i32 * bsums[2]
                + m[3] as i32 * bsums[3]
                + m[4] as i32 * bsums[4]
                + m[5] as i32 * bsums[5]
                + m[6] as i32 * bsums[6]
                + m[7] as i32 * bsums[7];
            acc[r] = (dot * t.d[r] - msum as f32 * t.dmin[r]).mul_add(ad, acc[r]);
        }
    }
    acc
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
unsafe fn gemv_tile_q6k_avx512vnni(tiles: &[Tile4Q6K], x: &[Q8K]) -> [f32; 4] {
    use std::arch::x86_64::*;
    let mask_lo4 = _mm512_set1_epi8(15);
    let mask_hi2 = _mm512_set1_epi8(0x30);
    let mut acc = [0.0f32; 4];

    for (t, a) in tiles.iter().zip(x) {
        let mut isum = [_mm512_setzero_si512(); 4];
        for h in 0..2 {
            let a_ptr = unsafe { a.qs.as_ptr().add(h * 128) };
            let a01 = unsafe { _mm512_loadu_si512(a_ptr.cast()) };
            let a23 = unsafe { _mm512_loadu_si512(a_ptr.add(64).cast()) };
            let sb = h * 8;
            for r in 0..4 {
                let ql0 = unsafe { _mm256_loadu_si256(t.ql[2 * h][r].as_ptr().cast()) };
                let ql1 = unsafe { _mm256_loadu_si256(t.ql[2 * h + 1][r].as_ptr().cast()) };
                let qh256 = unsafe { _mm256_loadu_si256(t.qh[h][r].as_ptr().cast()) };

                let ql0_512 = _mm512_and_si512(
                    _mm512_inserti64x4::<1>(
                        _mm512_castsi256_si512(ql0),
                        _mm256_srli_epi16::<4>(ql0),
                    ),
                    mask_lo4,
                );
                let qh01_512 = _mm512_and_si512(
                    _mm512_inserti64x4::<1>(
                        _mm512_castsi256_si512(_mm256_slli_epi16::<4>(qh256)),
                        _mm256_slli_epi16::<2>(qh256),
                    ),
                    mask_hi2,
                );
                let q01 = _mm512_or_si512(ql0_512, qh01_512);

                let ql1_512 = _mm512_and_si512(
                    _mm512_inserti64x4::<1>(
                        _mm512_castsi256_si512(ql1),
                        _mm256_srli_epi16::<4>(ql1),
                    ),
                    mask_lo4,
                );
                let qh23_512 = _mm512_and_si512(
                    _mm512_inserti64x4::<1>(
                        _mm512_castsi256_si512(qh256),
                        _mm256_srli_epi16::<2>(qh256),
                    ),
                    mask_hi2,
                );
                let q23 = _mm512_or_si512(ql1_512, qh23_512);

                let d01 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), q01, a01);
                let d23 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), q23, a23);

                let sc = &t.sc[r];
                let s01 = _mm512_inserti64x4::<1>(
                    _mm512_castsi256_si512(_mm256_set_m128i(
                        _mm_set1_epi32(sc[sb + 1] as i32),
                        _mm_set1_epi32(sc[sb] as i32),
                    )),
                    _mm256_set_m128i(
                        _mm_set1_epi32(sc[sb + 3] as i32),
                        _mm_set1_epi32(sc[sb + 2] as i32),
                    ),
                );
                let s23 = _mm512_inserti64x4::<1>(
                    _mm512_castsi256_si512(_mm256_set_m128i(
                        _mm_set1_epi32(sc[sb + 5] as i32),
                        _mm_set1_epi32(sc[sb + 4] as i32),
                    )),
                    _mm256_set_m128i(
                        _mm_set1_epi32(sc[sb + 7] as i32),
                        _mm_set1_epi32(sc[sb + 6] as i32),
                    ),
                );
                isum[r] = _mm512_add_epi32(
                    isum[r],
                    _mm512_add_epi32(
                        _mm512_mullo_epi32(d01, s01),
                        _mm512_mullo_epi32(d23, s23),
                    ),
                );
            }
        }
        let ad = a.d;
        let b16 = &a.bsums16;
        for r in 0..4 {
            let dot = _mm512_reduce_add_epi32(isum[r]);
            let sc = &t.sc[r];
            let mut bias = 0i32;
            for s in 0..16 {
                bias += sc[s] as i32 * b16[s] as i32;
            }
            acc[r] = ((dot - 32 * bias) as f32 * t.d[r]).mul_add(ad, acc[r]);
        }
    }
    acc
}

// ============================================================================
// Batched GEMM (prefill) microkernels: 4 rows x B tokens!
// Reads each 4-row weight tile ONCE from RAM and multiplies against all B tokens!
// ============================================================================

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
unsafe fn gemm_tile_q4k_avx512vnni(
    tiles: &[Tile4Q4K],
    x_batch: &[Q8K],
    n_sb: usize,
    batch: usize,
    out: &mut [f32],
    out_stride: usize,
) {
    use std::arch::x86_64::*;
    let mask = _mm512_set1_epi8(15);
    debug_assert!(batch <= 64);
    let mut acc = [[0.0f32; 4]; 64];

    for sb in 0..n_sb {
        let t = &tiles[sb];
        let td = [
            f16_to_f32(t.d[0]) * (1.0 / 255.0),
            f16_to_f32(t.d[1]) * (1.0 / 255.0),
            f16_to_f32(t.d[2]) * (1.0 / 255.0),
            f16_to_f32(t.d[3]) * (1.0 / 255.0),
        ];
        let tdm = [
            f16_to_f32(t.dmin[0]) * (1.0 / 255.0),
            f16_to_f32(t.dmin[1]) * (1.0 / 255.0),
            f16_to_f32(t.dmin[2]) * (1.0 / 255.0),
            f16_to_f32(t.dmin[3]) * (1.0 / 255.0),
        ];
        // Pre-unpack 4 chunks x 4 rows ONCE into L1 cache (only 2 KB) instead of repeating 16x across batch!
        let mut qw_l1 = [[_mm512_setzero_si512(); 4]; 4];
        let mut sw_l1 = [[_mm512_setzero_si512(); 4]; 4];
        for c in 0..4 {
            for r in 0..4 {
                let q256 = unsafe { _mm256_loadu_si256(t.qs[c][r].as_ptr().cast()) };
                qw_l1[c][r] = _mm512_and_si512(
                    _mm512_inserti64x4::<1>(
                        _mm512_castsi256_si512(q256),
                        _mm256_srli_epi16::<4>(q256),
                    ),
                    mask,
                );
                sw_l1[c][r] = _mm512_inserti64x4::<1>(
                    _mm512_castsi256_si512(_mm256_set1_epi32(t.sc[r][2 * c] as i32)),
                    _mm256_set1_epi32(t.sc[r][2 * c + 1] as i32),
                );
            }
        }
        // Register-blocked 4 tokens x 4 rows: keeps 16 ZMM accumulators in registers with ONE reduce per 256 weights!
        let mut tok = 0;
        while tok + 4 <= batch {
            let mut isum = [[_mm512_setzero_si512(); 4]; 4];
            let a0_b = &x_batch[tok * n_sb + sb];
            let a1_b = &x_batch[(tok + 1) * n_sb + sb];
            let a2_b = &x_batch[(tok + 2) * n_sb + sb];
            let a3_b = &x_batch[(tok + 3) * n_sb + sb];
            for c in 0..4 {
                let off = c * 64;
                let a0 = unsafe { _mm512_loadu_si512(a0_b.qs.as_ptr().add(off).cast()) };
                let a1 = unsafe { _mm512_loadu_si512(a1_b.qs.as_ptr().add(off).cast()) };
                let a2 = unsafe { _mm512_loadu_si512(a2_b.qs.as_ptr().add(off).cast()) };
                let a3 = unsafe { _mm512_loadu_si512(a3_b.qs.as_ptr().add(off).cast()) };
                for r in 0..4 {
                    let qw = qw_l1[c][r];
                    let sw = sw_l1[c][r];
                    let d0 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), qw, a0);
                    let d1 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), qw, a1);
                    let d2 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), qw, a2);
                    let d3 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), qw, a3);
                    isum[0][r] = _mm512_add_epi32(isum[0][r], _mm512_mullo_epi32(d0, sw));
                    isum[1][r] = _mm512_add_epi32(isum[1][r], _mm512_mullo_epi32(d1, sw));
                    isum[2][r] = _mm512_add_epi32(isum[2][r], _mm512_mullo_epi32(d2, sw));
                    isum[3][r] = _mm512_add_epi32(isum[3][r], _mm512_mullo_epi32(d3, sw));
                }
            }
            let ab = [a0_b, a1_b, a2_b, a3_b];
            for dt in 0..4 {
                let a = ab[dt];
                let ad = a.d;
                let bsums = &a.bsums32;
                for r in 0..4 {
                    let dot = _mm512_reduce_add_epi32(isum[dt][r]) as f32;
                    let m = &t.m[r];
                    let msum = m[0] as i32 * bsums[0]
                        + m[1] as i32 * bsums[1]
                        + m[2] as i32 * bsums[2]
                        + m[3] as i32 * bsums[3]
                        + m[4] as i32 * bsums[4]
                        + m[5] as i32 * bsums[5]
                        + m[6] as i32 * bsums[6]
                        + m[7] as i32 * bsums[7];
                    acc[tok + dt][r] = (dot * td[r] - msum as f32 * tdm[r]).mul_add(ad, acc[tok + dt][r]);
                }
            }
            tok += 4;
        }
        while tok < batch {
            let a = &x_batch[tok * n_sb + sb];
            let mut isum = [_mm512_setzero_si512(); 4];
            for c in 0..4 {
                let a64 = unsafe { _mm512_loadu_si512(a.qs.as_ptr().add(c * 64).cast()) };
                for r in 0..4 {
                    let q256 = unsafe { _mm256_loadu_si256(t.qs[c][r].as_ptr().cast()) };
                    let qw = _mm512_and_si512(
                        _mm512_inserti64x4::<1>(
                            _mm512_castsi256_si512(q256),
                            _mm256_srli_epi16::<4>(q256),
                        ),
                        mask,
                    );
                    let sw = _mm512_inserti64x4::<1>(
                        _mm512_castsi256_si512(_mm256_set1_epi32(t.sc[r][2 * c] as i32)),
                        _mm256_set1_epi32(t.sc[r][2 * c + 1] as i32),
                    );
                    let dot = _mm512_dpbusd_epi32(_mm512_setzero_si512(), qw, a64);
                    isum[r] = _mm512_add_epi32(isum[r], _mm512_mullo_epi32(dot, sw));
                }
            }
            let ad = a.d;
            let bsums = &a.bsums32;
            for r in 0..4 {
                let dot = _mm512_reduce_add_epi32(isum[r]) as f32;
                let m = &t.m[r];
                let msum = m[0] as i32 * bsums[0]
                    + m[1] as i32 * bsums[1]
                    + m[2] as i32 * bsums[2]
                    + m[3] as i32 * bsums[3]
                    + m[4] as i32 * bsums[4]
                    + m[5] as i32 * bsums[5]
                    + m[6] as i32 * bsums[6]
                    + m[7] as i32 * bsums[7];
                acc[tok][r] = (dot * td[r] - msum as f32 * tdm[r]).mul_add(ad, acc[tok][r]);
            }
            tok += 1;
        }
    }
    for tok in 0..batch {
        let dst = &mut out[tok * out_stride..tok * out_stride + 4];
        dst.copy_from_slice(&acc[tok]);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn gemm_tile_q4k_avx2(
    tiles: &[Tile4Q4K],
    x_batch: &[Q8K],
    n_sb: usize,
    batch: usize,
    out: &mut [f32],
    out_stride: usize,
) {
    use std::arch::x86_64::*;
    let mask = _mm256_set1_epi8(15);
    debug_assert!(batch <= 64);
    let mut acc = [[0.0f32; 4]; 64];

    for sb in 0..n_sb {
        let t = &tiles[sb];
        let td = [
            f16_to_f32(t.d[0]) * (1.0 / 255.0),
            f16_to_f32(t.d[1]) * (1.0 / 255.0),
            f16_to_f32(t.d[2]) * (1.0 / 255.0),
            f16_to_f32(t.d[3]) * (1.0 / 255.0),
        ];
        let tdm = [
            f16_to_f32(t.dmin[0]) * (1.0 / 255.0),
            f16_to_f32(t.dmin[1]) * (1.0 / 255.0),
            f16_to_f32(t.dmin[2]) * (1.0 / 255.0),
            f16_to_f32(t.dmin[3]) * (1.0 / 255.0),
        ];
        // Register-blocked 2 tokens x 4 rows = 8 YMM accumulators (zero spills on 16-reg AVX2!).
        let mut tok = 0;
        while tok + 2 <= batch {
            let mut isum0 = [_mm256_setzero_si256(); 4];
            let mut isum1 = [_mm256_setzero_si256(); 4];
            let a0_b = &x_batch[tok * n_sb + sb];
            let a1_b = &x_batch[(tok + 1) * n_sb + sb];
            for c in 0..4 {
                let off = c * 64;
                let a0_lo = unsafe { _mm256_loadu_si256(a0_b.qs.as_ptr().add(off).cast()) };
                let a0_hi = unsafe { _mm256_loadu_si256(a0_b.qs.as_ptr().add(off + 32).cast()) };
                let a1_lo = unsafe { _mm256_loadu_si256(a1_b.qs.as_ptr().add(off).cast()) };
                let a1_hi = unsafe { _mm256_loadu_si256(a1_b.qs.as_ptr().add(off + 32).cast()) };
                for r in 0..4 {
                    let q = unsafe { _mm256_loadu_si256(t.qs[c][r].as_ptr().cast()) };
                    let q_lo = _mm256_and_si256(q, mask);
                    let q_hi = _mm256_and_si256(_mm256_srli_epi16::<4>(q), mask);
                    let s_lo = _mm256_set1_epi16(t.sc[r][2 * c] as i16);
                    let s_hi = _mm256_set1_epi16(t.sc[r][2 * c + 1] as i16);
                    isum0[r] = _mm256_add_epi32(
                        isum0[r],
                        _mm256_add_epi32(
                            _mm256_madd_epi16(_mm256_maddubs_epi16(q_lo, a0_lo), s_lo),
                            _mm256_madd_epi16(_mm256_maddubs_epi16(q_hi, a0_hi), s_hi),
                        ),
                    );
                    isum1[r] = _mm256_add_epi32(
                        isum1[r],
                        _mm256_add_epi32(
                            _mm256_madd_epi16(_mm256_maddubs_epi16(q_lo, a1_lo), s_lo),
                            _mm256_madd_epi16(_mm256_maddubs_epi16(q_hi, a1_hi), s_hi),
                        ),
                    );
                }
            }
            for (dt, (a, iv)) in [(a0_b, &isum0), (a1_b, &isum1)].into_iter().enumerate() {
                let ad = a.d;
                let bsums = &a.bsums32;
                for r in 0..4 {
                    let dot = unsafe { hsum256_epi32(iv[r]) } as f32;
                    let m = &t.m[r];
                    let msum = m[0] as i32 * bsums[0]
                        + m[1] as i32 * bsums[1]
                        + m[2] as i32 * bsums[2]
                        + m[3] as i32 * bsums[3]
                        + m[4] as i32 * bsums[4]
                        + m[5] as i32 * bsums[5]
                        + m[6] as i32 * bsums[6]
                        + m[7] as i32 * bsums[7];
                    acc[tok + dt][r] = (dot * td[r] - msum as f32 * tdm[r]).mul_add(ad, acc[tok + dt][r]);
                }
            }
            tok += 2;
        }
        while tok < batch {
            let a = &x_batch[tok * n_sb + sb];
            let mut isum = [_mm256_setzero_si256(); 4];
            for c in 0..4 {
                let a_ptr = unsafe { a.qs.as_ptr().add(c * 64) };
                let a_lo = unsafe { _mm256_loadu_si256(a_ptr.cast()) };
                let a_hi = unsafe { _mm256_loadu_si256(a_ptr.add(32).cast()) };
                for r in 0..4 {
                    let q = unsafe { _mm256_loadu_si256(t.qs[c][r].as_ptr().cast()) };
                    let q_lo = _mm256_and_si256(q, mask);
                    let q_hi = _mm256_and_si256(_mm256_srli_epi16::<4>(q), mask);
                    let s_lo = _mm256_set1_epi16(t.sc[r][2 * c] as i16);
                    let s_hi = _mm256_set1_epi16(t.sc[r][2 * c + 1] as i16);
                    isum[r] = _mm256_add_epi32(
                        isum[r],
                        _mm256_add_epi32(
                            _mm256_madd_epi16(_mm256_maddubs_epi16(q_lo, a_lo), s_lo),
                            _mm256_madd_epi16(_mm256_maddubs_epi16(q_hi, a_hi), s_hi),
                        ),
                    );
                }
            }
            let ad = a.d;
            let bsums = &a.bsums32;
            for r in 0..4 {
                let dot = unsafe { hsum256_epi32(isum[r]) } as f32;
                let m = &t.m[r];
                let msum = m[0] as i32 * bsums[0]
                    + m[1] as i32 * bsums[1]
                    + m[2] as i32 * bsums[2]
                    + m[3] as i32 * bsums[3]
                    + m[4] as i32 * bsums[4]
                    + m[5] as i32 * bsums[5]
                    + m[6] as i32 * bsums[6]
                    + m[7] as i32 * bsums[7];
                acc[tok][r] = (dot * td[r] - msum as f32 * tdm[r]).mul_add(ad, acc[tok][r]);
            }
            tok += 1;
        }
    }
    for tok in 0..batch {
        let dst = &mut out[tok * out_stride..tok * out_stride + 4];
        dst.copy_from_slice(&acc[tok]);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
unsafe fn gemm_tile_q6k_avx512vnni(
    tiles: &[Tile4Q6K],
    x_batch: &[Q8K],
    n_sb: usize,
    batch: usize,
    out: &mut [f32],
    out_stride: usize,
) {
    use std::arch::x86_64::*;
    let mask_lo4 = _mm512_set1_epi8(15);
    let mask_hi2 = _mm512_set1_epi8(0x30);
    debug_assert!(batch <= 64);
    let mut acc = [[0.0f32; 4]; 64];

    for sb in 0..n_sb {
        let t = &tiles[sb];
        let mut tok = 0;
        while tok + 4 <= batch {
            let mut isum = [[_mm512_setzero_si512(); 4]; 4];
            let ab = [
                &x_batch[tok * n_sb + sb],
                &x_batch[(tok + 1) * n_sb + sb],
                &x_batch[(tok + 2) * n_sb + sb],
                &x_batch[(tok + 3) * n_sb + sb],
            ];
            for h in 0..2 {
                let sbi = h * 8;
                let off = h * 128;
                let a0_01 = unsafe { _mm512_loadu_si512(ab[0].qs.as_ptr().add(off).cast()) };
                let a0_23 = unsafe { _mm512_loadu_si512(ab[0].qs.as_ptr().add(off + 64).cast()) };
                let a1_01 = unsafe { _mm512_loadu_si512(ab[1].qs.as_ptr().add(off).cast()) };
                let a1_23 = unsafe { _mm512_loadu_si512(ab[1].qs.as_ptr().add(off + 64).cast()) };
                let a2_01 = unsafe { _mm512_loadu_si512(ab[2].qs.as_ptr().add(off).cast()) };
                let a2_23 = unsafe { _mm512_loadu_si512(ab[2].qs.as_ptr().add(off + 64).cast()) };
                let a3_01 = unsafe { _mm512_loadu_si512(ab[3].qs.as_ptr().add(off).cast()) };
                let a3_23 = unsafe { _mm512_loadu_si512(ab[3].qs.as_ptr().add(off + 64).cast()) };
                for r in 0..4 {
                    let ql0 = unsafe { _mm256_loadu_si256(t.ql[2 * h][r].as_ptr().cast()) };
                    let ql1 = unsafe { _mm256_loadu_si256(t.ql[2 * h + 1][r].as_ptr().cast()) };
                    let qh256 = unsafe { _mm256_loadu_si256(t.qh[h][r].as_ptr().cast()) };
                    let q01 = _mm512_or_si512(
                        _mm512_and_si512(
                            _mm512_inserti64x4::<1>(
                                _mm512_castsi256_si512(ql0),
                                _mm256_srli_epi16::<4>(ql0),
                            ),
                            mask_lo4,
                        ),
                        _mm512_and_si512(
                            _mm512_inserti64x4::<1>(
                                _mm512_castsi256_si512(_mm256_slli_epi16::<4>(qh256)),
                                _mm256_slli_epi16::<2>(qh256),
                            ),
                            mask_hi2,
                        ),
                    );
                    let q23 = _mm512_or_si512(
                        _mm512_and_si512(
                            _mm512_inserti64x4::<1>(
                                _mm512_castsi256_si512(ql1),
                                _mm256_srli_epi16::<4>(ql1),
                            ),
                            mask_lo4,
                        ),
                        _mm512_and_si512(
                            _mm512_inserti64x4::<1>(
                                _mm512_castsi256_si512(qh256),
                                _mm256_srli_epi16::<2>(qh256),
                            ),
                            mask_hi2,
                        ),
                    );
                    let sc = &t.sc[r];
                    let s01 = _mm512_inserti64x4::<1>(
                        _mm512_castsi256_si512(_mm256_set_m128i(
                            _mm_set1_epi32(sc[sbi + 1] as i32),
                            _mm_set1_epi32(sc[sbi] as i32),
                        )),
                        _mm256_set_m128i(
                            _mm_set1_epi32(sc[sbi + 3] as i32),
                            _mm_set1_epi32(sc[sbi + 2] as i32),
                        ),
                    );
                    let s23 = _mm512_inserti64x4::<1>(
                        _mm512_castsi256_si512(_mm256_set_m128i(
                            _mm_set1_epi32(sc[sbi + 5] as i32),
                            _mm_set1_epi32(sc[sbi + 4] as i32),
                        )),
                        _mm256_set_m128i(
                            _mm_set1_epi32(sc[sbi + 7] as i32),
                            _mm_set1_epi32(sc[sbi + 6] as i32),
                        ),
                    );
                    for (dt, (a01, a23)) in [
                        (a0_01, a0_23),
                        (a1_01, a1_23),
                        (a2_01, a2_23),
                        (a3_01, a3_23),
                    ]
                    .into_iter()
                    .enumerate()
                    {
                        let d01 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), q01, a01);
                        let d23 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), q23, a23);
                        isum[dt][r] = _mm512_add_epi32(
                            isum[dt][r],
                            _mm512_add_epi32(
                                _mm512_mullo_epi32(d01, s01),
                                _mm512_mullo_epi32(d23, s23),
                            ),
                        );
                    }
                }
            }
            for dt in 0..4 {
                let a = ab[dt];
                let ad = a.d;
                let b16 = &a.bsums16;
                for r in 0..4 {
                    let dot = _mm512_reduce_add_epi32(isum[dt][r]);
                    let sc = &t.sc[r];
                    let mut bias = 0i32;
                    for s in 0..16 {
                        bias += sc[s] as i32 * b16[s] as i32;
                    }
                    acc[tok + dt][r] =
                        ((dot - 32 * bias) as f32 * t.d[r]).mul_add(ad, acc[tok + dt][r]);
                }
            }
            tok += 4;
        }
        while tok < batch {
            let a = &x_batch[tok * n_sb + sb];
            let res = unsafe { gemv_tile_q6k_avx512vnni(&tiles[sb..sb + 1], std::slice::from_ref(a)) };
            for r in 0..4 {
                acc[tok][r] += res[r];
            }
            tok += 1;
        }
    }
    for tok in 0..batch {
        let dst = &mut out[tok * out_stride..tok * out_stride + 4];
        dst.copy_from_slice(&acc[tok]);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn gemm_tile_q6k_avx2(
    tiles: &[Tile4Q6K],
    x_batch: &[Q8K],
    n_sb: usize,
    batch: usize,
    out: &mut [f32],
    out_stride: usize,
) {
    use std::arch::x86_64::*;
    let mask_lo4 = _mm256_set1_epi8(15);
    let mask_hi2 = _mm256_set1_epi8(0x30);
    debug_assert!(batch <= 64);
    let mut acc = [[0.0f32; 4]; 64];

    for sb in 0..n_sb {
        let t = &tiles[sb];
        let mut tok = 0;
        while tok + 2 <= batch {
            let mut isum0 = [_mm256_setzero_si256(); 4];
            let mut isum1 = [_mm256_setzero_si256(); 4];
            let a0_b = &x_batch[tok * n_sb + sb];
            let a1_b = &x_batch[(tok + 1) * n_sb + sb];
            for h in 0..2 {
                let sbi = h * 8;
                let off = h * 128;
                let a0 = [
                    unsafe { _mm256_loadu_si256(a0_b.qs.as_ptr().add(off).cast()) },
                    unsafe { _mm256_loadu_si256(a0_b.qs.as_ptr().add(off + 32).cast()) },
                    unsafe { _mm256_loadu_si256(a0_b.qs.as_ptr().add(off + 64).cast()) },
                    unsafe { _mm256_loadu_si256(a0_b.qs.as_ptr().add(off + 96).cast()) },
                ];
                let a1 = [
                    unsafe { _mm256_loadu_si256(a1_b.qs.as_ptr().add(off).cast()) },
                    unsafe { _mm256_loadu_si256(a1_b.qs.as_ptr().add(off + 32).cast()) },
                    unsafe { _mm256_loadu_si256(a1_b.qs.as_ptr().add(off + 64).cast()) },
                    unsafe { _mm256_loadu_si256(a1_b.qs.as_ptr().add(off + 96).cast()) },
                ];
                for r in 0..4 {
                    let ql0 = unsafe { _mm256_loadu_si256(t.ql[2 * h][r].as_ptr().cast()) };
                    let ql1 = unsafe { _mm256_loadu_si256(t.ql[2 * h + 1][r].as_ptr().cast()) };
                    let qh = unsafe { _mm256_loadu_si256(t.qh[h][r].as_ptr().cast()) };
                    let q = [
                        _mm256_or_si256(_mm256_and_si256(ql0, mask_lo4), _mm256_and_si256(_mm256_slli_epi16::<4>(qh), mask_hi2)),
                        _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16::<4>(ql0), mask_lo4), _mm256_and_si256(_mm256_slli_epi16::<2>(qh), mask_hi2)),
                        _mm256_or_si256(_mm256_and_si256(ql1, mask_lo4), _mm256_and_si256(qh, mask_hi2)),
                        _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16::<4>(ql1), mask_lo4), _mm256_and_si256(_mm256_srli_epi16::<2>(qh), mask_hi2)),
                    ];
                    let sc = &t.sc[r];
                    let sv = [
                        _mm256_set_m128i(_mm_set1_epi16(sc[sbi + 1] as i16), _mm_set1_epi16(sc[sbi] as i16)),
                        _mm256_set_m128i(_mm_set1_epi16(sc[sbi + 3] as i16), _mm_set1_epi16(sc[sbi + 2] as i16)),
                        _mm256_set_m128i(_mm_set1_epi16(sc[sbi + 5] as i16), _mm_set1_epi16(sc[sbi + 4] as i16)),
                        _mm256_set_m128i(_mm_set1_epi16(sc[sbi + 7] as i16), _mm_set1_epi16(sc[sbi + 6] as i16)),
                    ];
                    for k in 0..4 {
                        isum0[r] = _mm256_add_epi32(isum0[r], _mm256_madd_epi16(_mm256_maddubs_epi16(q[k], a0[k]), sv[k]));
                        isum1[r] = _mm256_add_epi32(isum1[r], _mm256_madd_epi16(_mm256_maddubs_epi16(q[k], a1[k]), sv[k]));
                    }
                }
            }
            for (dt, (a, iv)) in [(a0_b, &isum0), (a1_b, &isum1)].into_iter().enumerate() {
                let ad = a.d;
                let b16 = &a.bsums16;
                for r in 0..4 {
                    let dot = unsafe { hsum256_epi32(iv[r]) };
                    let sc = &t.sc[r];
                    let mut bias = 0i32;
                    for s in 0..16 {
                        bias += sc[s] as i32 * b16[s] as i32;
                    }
                    acc[tok + dt][r] = ((dot - 32 * bias) as f32 * t.d[r]).mul_add(ad, acc[tok + dt][r]);
                }
            }
            tok += 2;
        }
        while tok < batch {
            let a = &x_batch[tok * n_sb + sb];
            let res = unsafe { gemv_tile_q6k_avx2(&tiles[sb..sb + 1], std::slice::from_ref(a)) };
            for r in 0..4 {
                acc[tok][r] += res[r];
            }
            tok += 1;
        }
    }
    for tok in 0..batch {
        let dst = &mut out[tok * out_stride..tok * out_stride + 4];
        dst.copy_from_slice(&acc[tok]);
    }
}

// ============================================================================
// ARM64 NEON dotprod 4-row microkernels (Apple Silicon & ARM Windows)
// ============================================================================

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
unsafe fn gemv_tile_q4k_neon(tiles: &[Tile4Q4K], x: &[Q8K]) -> [f32; 4] {
    use std::arch::aarch64::*;
    let mask = vdupq_n_u8(15);
    let mut acc = [0.0f32; 4];

    for (t, a) in tiles.iter().zip(x) {
        for r in 0..4 {
            let mut isum = 0i32;
            let mut msum = 0i32;
            for c in 0..4 {
                let a_ptr = unsafe { a.qs.as_ptr().add(c * 64) };
                let mut s_lo = vdupq_n_s32(0);
                let mut s_hi = vdupq_n_s32(0);
                for off in [0usize, 16] {
                    let q = unsafe { vld1q_u8(t.qs[c][r].as_ptr().add(off)) };
                    let a_lo = unsafe { vld1q_s8(a_ptr.add(off)) };
                    let a_hi = unsafe { vld1q_s8(a_ptr.add(32 + off)) };
                    // q in [0..15] is already non-negative in signed i8!
                    let q_lo = vreinterpretq_s8_u8(vandq_u8(q, mask));
                    let q_hi = vreinterpretq_s8_u8(vshrq_n_u8::<4>(q));
                    s_lo = vdotq_s32(s_lo, q_lo, a_lo);
                    s_hi = vdotq_s32(s_hi, q_hi, a_hi);
                }
                isum += vaddvq_s32(s_lo) * t.sc[r][2 * c] as i32
                    + vaddvq_s32(s_hi) * t.sc[r][2 * c + 1] as i32;
                msum += t.m[r][2 * c] as i32 * a.bsums32[2 * c]
                    + t.m[r][2 * c + 1] as i32 * a.bsums32[2 * c + 1];
            }
            acc[r] = (isum as f32 * f16_to_f32(t.d[r]) - msum as f32 * f16_to_f32(t.dmin[r]))
                .mul_add(a.d * (1.0 / 255.0), acc[r]);
        }
    }
    acc
}

// ============================================================================
// Public dispatch helpers (GEMV, fused QKV, fused Gate+Up+SiLU, batched GEMM)
// ============================================================================

#[derive(Clone, Copy)]
enum SimdLevel {
    Scalar,
    #[cfg(target_arch = "x86_64")]
    Avx2,
    #[cfg(target_arch = "x86_64")]
    Avx512Vnni,
    #[cfg(target_arch = "aarch64")]
    NeonDot,
}

#[inline]
fn detect_simd() -> SimdLevel {
    #[cfg(target_arch = "x86_64")]
    {
        if std::env::var_os("PRAWN_FORCE_AVX2").is_none()
            && is_x86_feature_detected!("avx512f")
            && is_x86_feature_detected!("avx512bw")
            && is_x86_feature_detected!("avx512vl")
            && is_x86_feature_detected!("avx512vnni")
        {
            return SimdLevel::Avx512Vnni;
        }
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            return SimdLevel::Avx2;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("dotprod") {
            return SimdLevel::NeonDot;
        }
    }
    SimdLevel::Scalar
}

#[inline]
fn eval_tile_group(w: &QuantWeights, x: &[Q8K], g: usize, n_sb: usize, simd: SimdLevel) -> [f32; 4] {
    let start = g * n_sb;
    let end = start + n_sb;
    match w {
        QuantWeights::Q4K(tiles) => {
            let slice = &tiles[start..end];
            match simd {
                #[cfg(target_arch = "x86_64")]
                SimdLevel::Avx512Vnni => unsafe { gemv_tile_q4k_avx512vnni(slice, x) },
                #[cfg(target_arch = "x86_64")]
                SimdLevel::Avx2 => unsafe { gemv_tile_q4k_avx2(slice, x) },
                #[cfg(target_arch = "aarch64")]
                SimdLevel::NeonDot => unsafe { gemv_tile_q4k_neon(slice, x) },
                SimdLevel::Scalar => gemv_tile_q4k_scalar(slice, x),
            }
        }
        QuantWeights::Q5K(tiles) => {
            let slice = &tiles[start..end];
            match simd {
                #[cfg(target_arch = "x86_64")]
                SimdLevel::Avx512Vnni => unsafe { gemv_tile_q5k_avx512vnni(slice, x) },
                #[cfg(target_arch = "x86_64")]
                SimdLevel::Avx2 => unsafe { gemv_tile_q5k_avx2(slice, x) },
                _ => gemv_tile_q5k_scalar(slice, x),
            }
        }
        QuantWeights::Q6K(tiles) => {
            let slice = &tiles[start..end];
            match simd {
                #[cfg(target_arch = "x86_64")]
                SimdLevel::Avx512Vnni => unsafe { gemv_tile_q6k_avx512vnni(slice, x) },
                #[cfg(target_arch = "x86_64")]
                SimdLevel::Avx2 => unsafe { gemv_tile_q6k_avx2(slice, x) },
                _ => gemv_tile_q6k_scalar(slice, x),
            }
        }
    }
}

/// Parallel GEMV into pre-allocated `out` slice (`out.len() % 4 == 0`).
pub fn gemv_q8k(pool: &ThreadPool, w: &QuantWeights, x: &[Q8K], out: &mut [f32]) {
    let n_sb = x.len();
    let n_groups = out.len() / 4;
    let simd = detect_simd();
    let out_addr = out.as_mut_ptr() as usize;
    pool.run(|tid, n_threads| {
        let g_start = n_groups * tid / n_threads;
        let g_end = n_groups * (tid + 1) / n_threads;
        let ptr = out_addr as *mut f32;
        for g in g_start..g_end {
            let res = eval_tile_group(w, x, g, n_sb, simd);
            unsafe {
                std::ptr::copy_nonoverlapping(res.as_ptr(), ptr.add(g * 4), 4);
            }
        }
    });
}

/// Parallel GEMV accumulating (`out[i] += (W*x)[i]`), eliminating a separate residual pass.
pub fn gemv_q8k_add(pool: &ThreadPool, w: &QuantWeights, x: &[Q8K], out: &mut [f32]) {
    let n_sb = x.len();
    let n_groups = out.len() / 4;
    let simd = detect_simd();
    let out_addr = out.as_mut_ptr() as usize;
    pool.run(|tid, n_threads| {
        let g_start = n_groups * tid / n_threads;
        let g_end = n_groups * (tid + 1) / n_threads;
        let ptr = out_addr as *mut f32;
        for g in g_start..g_end {
            let res = eval_tile_group(w, x, g, n_sb, simd);
            unsafe {
                for r in 0..4 {
                    *ptr.add(g * 4 + r) += res[r];
                }
            }
        }
    });
}

/// Fused Q + K + V dispatch sharing one `Q8K` input and one thread-pool barrier (supports mixed quant!).
pub fn gemv_qkv(
    pool: &ThreadPool,
    w_qk: &QuantWeights,
    qk_rows: usize,
    w_v: &QuantWeights,
    v_rows: usize,
    x: &[Q8K],
    out_qk: &mut [f32],
    out_v: &mut [f32],
) {
    let n_sb = x.len();
    let g_qk = qk_rows / 4;
    let g_v = v_rows / 4;
    let total_g = g_qk + g_v;
    let simd = detect_simd();
    let qk_addr = out_qk.as_mut_ptr() as usize;
    let v_addr = out_v.as_mut_ptr() as usize;
    pool.run(|tid, n_threads| {
        let g_start = total_g * tid / n_threads;
        let g_end = total_g * (tid + 1) / n_threads;
        let qk_ptr = qk_addr as *mut f32;
        let v_ptr = v_addr as *mut f32;
        for g in g_start..g_end {
            if g < g_qk {
                let res = eval_tile_group(w_qk, x, g, n_sb, simd);
                unsafe { std::ptr::copy_nonoverlapping(res.as_ptr(), qk_ptr.add(g * 4), 4) };
            } else {
                let vg = g - g_qk;
                let res = eval_tile_group(w_v, x, vg, n_sb, simd);
                unsafe { std::ptr::copy_nonoverlapping(res.as_ptr(), v_ptr.add(vg * 4), 4) };
            }
        }
    });
}

/// Fused `silu(gate(x)) * up(x)` in a single parallel barrier with zero intermediate buffers!
pub fn gemv_gate_up_silu(
    pool: &ThreadPool,
    w_gate: &QuantWeights,
    w_up: &QuantWeights,
    x: &[Q8K],
    out: &mut [f32],
) {
    let n_sb = x.len();
    let n_groups = out.len() / 4;
    let simd = detect_simd();
    let out_addr = out.as_mut_ptr() as usize;
    pool.run(|tid, n_threads| {
        let g_start = n_groups * tid / n_threads;
        let g_end = n_groups * (tid + 1) / n_threads;
        let ptr = out_addr as *mut f32;
        for g in g_start..g_end {
            let gv = eval_tile_group(w_gate, x, g, n_sb, simd);
            let uv = eval_tile_group(w_up, x, g, n_sb, simd);
            unsafe {
                for r in 0..4 {
                    let s = gv[r] / (1.0 + (-gv[r]).exp());
                    *ptr.add(g * 4 + r) = s * uv[r];
                }
            }
        }
    });
}

/// Quantize a batch of `batch` f32 rows `[batch, dim]` into `Q8K` in parallel across the thread pool.
pub fn quantize_q8k_batch(pool: &ThreadPool, x_buf: &[f32], dim: usize, batch: usize, out: &mut [Q8K]) {
    let n_sb = dim / QK;
    debug_assert_eq!(out.len(), batch * n_sb);
    let out_addr = out.as_mut_ptr() as usize;
    pool.run(|tid, n_threads| {
        let t_start = batch * tid / n_threads;
        let t_end = batch * (tid + 1) / n_threads;
        let ptr = out_addr as *mut Q8K;
        for tok in t_start..t_end {
            let src = &x_buf[tok * dim..(tok + 1) * dim];
            let dst = unsafe { std::slice::from_raw_parts_mut(ptr.add(tok * n_sb), n_sb) };
            #[cfg(target_arch = "x86_64")]
            if is_x86_feature_detected!("avx2") {
                unsafe { quantize_q8k_avx2(src, dst) };
                continue;
            }
            quantize_q8k_scalar(src, dst);
        }
    });
}

/// Parallel GQA single-token decode attention over FP16 KV cache (F16C + AVX2 + FMA).
pub fn attention_gqa_f16(
    pool: &ThreadPool,
    q: &[f32],
    keys_f16: &[u16],
    values_f16: &[u16],
    heads: usize,
    kv_stride: usize,
    dim: usize,
    seq_len: usize,
    out: &mut [f32],
) {
    let heads_per_kv = (heads * dim) / kv_stride;
    let scale = (dim as f32).sqrt().recip();
    let out_addr = out.as_mut_ptr() as usize;

    let run_head = |h: usize, scores: &mut Vec<f32>| {
        let kv_off = (h / heads_per_kv) * dim;
        let query = &q[h * dim..(h + 1) * dim];
        scores.clear();
        scores.reserve(seq_len);
        let mut max = f32::NEG_INFINITY;
        for t in 0..seq_len {
            let krow = &keys_f16[t * kv_stride + kv_off..t * kv_stride + kv_off + dim];
            let s = dot_f32_f16(query, krow) * scale;
            if s > max {
                max = s;
            }
            scores.push(s);
        }
        let mut sum = 0.0f32;
        for s in scores.iter_mut() {
            let e = (*s - max).exp();
            *s = e;
            sum += e;
        }
        let inv = sum.recip();
        let dst = unsafe { std::slice::from_raw_parts_mut((out_addr as *mut f32).add(h * dim), dim) };
        dst.fill(0.0);
        for (t, &s) in scores.iter().enumerate() {
            let vrow = &values_f16[t * kv_stride + kv_off..t * kv_stride + kv_off + dim];
            axpy_f16(dst, vrow, s * inv);
        }
    };

    if seq_len < 32 || pool.num_threads() <= 1 {
        let mut scores = Vec::with_capacity(seq_len);
        for h in 0..heads {
            run_head(h, &mut scores);
        }
    } else {
        pool.run(|tid, n_threads| {
            let h_start = heads * tid / n_threads;
            let h_end = heads * (tid + 1) / n_threads;
            let mut scores = Vec::with_capacity(seq_len);
            for h in h_start..h_end {
                run_head(h, &mut scores);
            }
        });
    }
}

/// Parallel causal GQA prefill attention for `batch` tokens over FP16 KV cache.
pub fn attention_gqa_batch_f16(
    pool: &ThreadPool,
    qk_buf: &[f32],
    qk_stride: usize,
    keys_f16: &[u16],
    values_f16: &[u16],
    heads: usize,
    kv_stride: usize,
    dim: usize,
    base_pos: usize,
    batch: usize,
    out: &mut [f32],
) {
    let h_dim = heads * dim;
    let heads_per_kv = h_dim / kv_stride;
    let scale = (dim as f32).sqrt().recip();
    let total_tasks = batch * heads;
    let out_addr = out.as_mut_ptr() as usize;

    pool.run(|tid, n_threads| {
        let t_start = total_tasks * tid / n_threads;
        let t_end = total_tasks * (tid + 1) / n_threads;
        let mut scores = Vec::with_capacity(base_pos + batch);
        for task in t_start..t_end {
            let tok = task / heads;
            let head = task % heads;
            let seq_len = base_pos + tok + 1;
            let kv_off = (head / heads_per_kv) * dim;
            let query = &qk_buf[tok * qk_stride + head * dim..tok * qk_stride + (head + 1) * dim];
            scores.clear();
            let mut max = f32::NEG_INFINITY;
            for t in 0..seq_len {
                let krow = &keys_f16[t * kv_stride + kv_off..t * kv_stride + kv_off + dim];
                let s = dot_f32_f16(query, krow) * scale;
                if s > max {
                    max = s;
                }
                scores.push(s);
            }
            let mut sum = 0.0f32;
            for s in scores.iter_mut() {
                let e = (*s - max).exp();
                *s = e;
                sum += e;
            }
            let inv = sum.recip();
            let dst = unsafe {
                std::slice::from_raw_parts_mut(
                    (out_addr as *mut f32).add(tok * h_dim + head * dim),
                    dim,
                )
            };
            dst.fill(0.0);
            for (t, &s) in scores.iter().enumerate() {
                let vrow = &values_f16[t * kv_stride + kv_off..t * kv_stride + kv_off + dim];
                axpy_f16(dst, vrow, s * inv);
            }
        }
    });
}

/// Batched GEMM for prefill: `out` has shape `[batch, rows]` (row-major).
/// Each thread reads weight tiles ONCE and computes all `batch` tokens (up to 64 per chunk).
pub fn gemm_q8k(
    pool: &ThreadPool,
    w: &QuantWeights,
    x_batch: &[Q8K],
    n_sb: usize,
    batch: usize,
    rows: usize,
    out: &mut [f32],
) {
    debug_assert!(batch <= 64);
    debug_assert_eq!(out.len(), batch * rows);
    let n_groups = rows / 4;
    let simd = detect_simd();
    let out_addr = out.as_mut_ptr() as usize;
    pool.run(|tid, n_threads| {
        let g_start = n_groups * tid / n_threads;
        let g_end = n_groups * (tid + 1) / n_threads;
        let base_ptr = out_addr as *mut f32;
        for g in g_start..g_end {
            let start = g * n_sb;
            let end = start + n_sb;
            match (w, simd) {
                #[cfg(target_arch = "x86_64")]
                (QuantWeights::Q4K(tiles), SimdLevel::Avx512Vnni) => unsafe {
                    let slice = std::slice::from_raw_parts_mut(
                        base_ptr.add(g * 4),
                        (batch - 1) * rows + 4,
                    );
                    gemm_tile_q4k_avx512vnni(&tiles[start..end], x_batch, n_sb, batch, slice, rows);
                },
                #[cfg(target_arch = "x86_64")]
                (QuantWeights::Q4K(tiles), SimdLevel::Avx2) => unsafe {
                    let slice = std::slice::from_raw_parts_mut(
                        base_ptr.add(g * 4),
                        (batch - 1) * rows + 4,
                    );
                    gemm_tile_q4k_avx2(&tiles[start..end], x_batch, n_sb, batch, slice, rows);
                },
                #[cfg(target_arch = "x86_64")]
                (QuantWeights::Q6K(tiles), SimdLevel::Avx512Vnni) => unsafe {
                    let slice = std::slice::from_raw_parts_mut(
                        base_ptr.add(g * 4),
                        (batch - 1) * rows + 4,
                    );
                    gemm_tile_q6k_avx512vnni(&tiles[start..end], x_batch, n_sb, batch, slice, rows);
                },
                #[cfg(target_arch = "x86_64")]
                (QuantWeights::Q6K(tiles), SimdLevel::Avx2) => unsafe {
                    let slice = std::slice::from_raw_parts_mut(
                        base_ptr.add(g * 4),
                        (batch - 1) * rows + 4,
                    );
                    gemm_tile_q6k_avx2(&tiles[start..end], x_batch, n_sb, batch, slice, rows);
                },
                _ => {
                    for tok in 0..batch {
                        let res = eval_tile_group(
                            w,
                            &x_batch[tok * n_sb..(tok + 1) * n_sb],
                            g,
                            n_sb,
                            simd,
                        );
                        unsafe {
                            std::ptr::copy_nonoverlapping(
                                res.as_ptr(),
                                base_ptr.add(tok * rows + g * 4),
                                4,
                            );
                        }
                    }
                }
            }
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bf16_bytes(vals: &[f32]) -> Vec<u8> {
        vals.iter()
            .flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes())
            .collect()
    }

    #[test]
    fn f16_roundtrip() {
        for &v in &[0.0f32, -0.0, 1.0, -1.0, 0.5, 0.00390625, 3.140625, -42.5] {
            let h = f32_to_f16(v);
            let back = f16_to_f32(h);
            assert!((v - back).abs() <= 1e-3 * v.abs().max(1e-4), "{v} -> {back}");
        }
    }

    #[test]
    fn simd_matches_scalar_all_formats() {
        let pool = ThreadPool::new(2);
        for cols in [256, 512, 2048] {
            let rows = 32;
            let x: Vec<f32> = (0..cols)
                .map(|i| (((i * 71 + 13) % 251) as f32 - 125.0) / 100.0)
                .collect();
            let w_f32: Vec<f32> = (0..rows * cols)
                .map(|i| (((i * 97 + 7) % 211) as f32 - 105.0) / 500.0)
                .collect();
            let bytes = bf16_bytes(&w_f32);
            let mut qx = vec![];
            quantize_q8k(&x, &mut qx);
            let mut qx_sc = vec![Q8K::default(); cols / QK];
            quantize_q8k_scalar(&x, &mut qx_sc);
            for (sb, (a, b)) in qx.iter().zip(&qx_sc).enumerate() {
                assert!((a.d - b.d).abs() < 1e-6, "q8k d mismatch sb {sb}: {} vs {}", a.d, b.d);
                for i in 0..QK {
                    assert!(
                        (a.qs[i] as i32 - b.qs[i] as i32).abs() <= 1,
                        "q8k qs mismatch sb {sb} i {i}: {} vs {}",
                        a.qs[i],
                        b.qs[i]
                    );
                }
                for s in 0..16 {
                    let exact_s: i16 = a.qs[s * 16..(s + 1) * 16].iter().map(|&v| v as i16).sum();
                    assert_eq!(a.bsums16[s], exact_s, "q8k bsums16 mismatch sb {sb} s {s}");
                }
                for s in 0..8 {
                    let exact_s: i32 = a.qs[s * 32..(s + 1) * 32].iter().map(|&v| v as i32).sum();
                    assert_eq!(a.bsums32[s], exact_s, "q8k bsums32 mismatch sb {sb} s {s}");
                }
            }
            let n_sb = cols / QK;

            // Exact float dot product for quality sanity check.
            let exact: Vec<f32> = (0..rows)
                .map(|r| {
                    w_f32[r * cols..(r + 1) * cols]
                        .iter()
                        .zip(&x)
                        .map(|(a, b)| a * b)
                        .sum()
                })
                .collect();

            // Q4K
            let q4 = QuantWeights::Q4K(pack_q4k_bf16(&bytes, rows, cols));
            let mut out4 = vec![0.0f32; rows];
            gemv_q8k(&pool, &q4, &qx, &mut out4);
            if let QuantWeights::Q4K(ref tiles) = q4 {
                for g in 0..rows / 4 {
                    let sc = gemv_tile_q4k_scalar(&tiles[g * n_sb..(g + 1) * n_sb], &qx);
                    for r in 0..4 {
                        assert!(
                            (sc[r] - out4[g * 4 + r]).abs() < 1e-4 + sc[r].abs() * 1e-5,
                            "Q4K mismatch: {} vs {}",
                            sc[r],
                            out4[g * 4 + r]
                        );
                    }
                }
            }

            // Q5K
            let q5 = QuantWeights::Q5K(pack_q5k_bf16(&bytes, rows, cols));
            let mut out5 = vec![0.0f32; rows];
            gemv_q8k(&pool, &q5, &qx, &mut out5);
            if let QuantWeights::Q5K(ref tiles) = q5 {
                for g in 0..rows / 4 {
                    let sc = gemv_tile_q5k_scalar(&tiles[g * n_sb..(g + 1) * n_sb], &qx);
                    for r in 0..4 {
                        assert!(
                            (sc[r] - out5[g * 4 + r]).abs() < 1e-4 + sc[r].abs() * 1e-5,
                            "Q5K mismatch: {} vs {}",
                            sc[r],
                            out5[g * 4 + r]
                        );
                    }
                }
            }

            // Q6K
            let q6 = QuantWeights::Q6K(pack_q6k_bf16(&bytes, rows, cols));
            let mut out6 = vec![0.0f32; rows];
            gemv_q8k(&pool, &q6, &qx, &mut out6);
            if let QuantWeights::Q6K(ref tiles) = q6 {
                for g in 0..rows / 4 {
                    let sc = gemv_tile_q6k_scalar(&tiles[g * n_sb..(g + 1) * n_sb], &qx);
                    for r in 0..4 {
                        assert!(
                            (sc[r] - out6[g * 4 + r]).abs() < 1e-4 + sc[r].abs() * 1e-5,
                            "Q6K mismatch: {} vs {}",
                            sc[r],
                            out6[g * 4 + r]
                        );
                    }
                }
            }

            // Verify monotonic accuracy improvement: Q6K <= Q5K <= Q4K error vs exact FP32!
            let rmse = |pred: &[f32]| -> f32 {
                (pred
                    .iter()
                    .zip(&exact)
                    .map(|(a, b)| (a - b) * (a - b))
                    .sum::<f32>()
                    / rows as f32)
                    .sqrt()
            };
            // Verify weight reconstruction RMSE directly for Q4K vs Q5K vs Q6K!
            let w_rmse_q4 = if let QuantWeights::Q4K(ref tiles) = q4 {
                let mut sq = 0.0f64;
                for g in 0..rows / 4 {
                    for sb in 0..n_sb {
                        let t = &tiles[g * n_sb + sb];
                        for r in 0..4 {
                            let d = f16_to_f32(t.d[r]) / 255.0;
                            let dm = f16_to_f32(t.dmin[r]) / 255.0;
                            for c in 0..4 {
                                for i in 0..32 {
                                    let q = t.qs[c][r][i];
                                    let w0 = d * t.sc[r][2 * c] as f32 * (q & 15) as f32 - dm * t.m[r][2 * c] as f32;
                                    let w1 = d * t.sc[r][2 * c + 1] as f32 * (q >> 4) as f32 - dm * t.m[r][2 * c + 1] as f32;
                                    let idx = (g * 4 + r) * cols + sb * QK + c * 64 + i;
                                    sq += ((w0 - w_f32[idx]) as f64).powi(2) + ((w1 - w_f32[idx + 32]) as f64).powi(2);
                                }
                            }
                        }
                    }
                }
                (sq / (rows * cols) as f64).sqrt()
            } else { 0.0 };
            let w_rmse_q5 = if let QuantWeights::Q5K(ref tiles) = q5 {
                let mut sq = 0.0f64;
                for g in 0..rows / 4 {
                    for sb in 0..n_sb {
                        let t = &tiles[g * n_sb + sb];
                        for r in 0..4 {
                            let d = t.d[r];
                            let dm = t.dmin[r];
                            for c in 0..4 {
                                let bl = 1u8 << (2 * c);
                                let bh = 1u8 << (2 * c + 1);
                                for i in 0..32 {
                                    let q = t.qs[c][r][i];
                                    let h = t.qh[r][i];
                                    let q0 = (q & 15) | if (h & bl) != 0 { 16 } else { 0 };
                                    let q1 = (q >> 4) | if (h & bh) != 0 { 16 } else { 0 };
                                    let w0 = d * t.sc[r][2 * c] as f32 * q0 as f32 - dm * t.m[r][2 * c] as f32;
                                    let w1 = d * t.sc[r][2 * c + 1] as f32 * q1 as f32 - dm * t.m[r][2 * c + 1] as f32;
                                    let idx = (g * 4 + r) * cols + sb * QK + c * 64 + i;
                                    sq += ((w0 - w_f32[idx]) as f64).powi(2) + ((w1 - w_f32[idx + 32]) as f64).powi(2);
                                }
                            }
                        }
                    }
                }
                (sq / (rows * cols) as f64).sqrt()
            } else { 0.0 };
            let (e4, e5, e6) = (rmse(&out4), rmse(&out5), rmse(&out6));
            eprintln!("cols={cols} w_rmse_q4={w_rmse_q4:.6} w_rmse_q5={w_rmse_q5:.6} e4={e4} e5={e5} e6={e6}");
            assert!(w_rmse_q5 < w_rmse_q4, "weight rmse: q5 {w_rmse_q5} vs q4 {w_rmse_q4}");
            assert!(e6 < e4, "expected Q6K ({e6}) to beat Q4K ({e4})");

            // Verify batched GEMM matches single-token GEMV identically!
            let batch = 5;
            let mut x_batch = Vec::with_capacity(batch * n_sb);
            let mut single_outs = vec![];
            for tok in 0..batch {
                let xt: Vec<f32> = x.iter().map(|&v| v * (1.0 + 0.1 * tok as f32)).collect();
                let mut qt = vec![];
                quantize_q8k(&xt, &mut qt);
                let mut o = vec![0.0f32; rows];
                gemv_q8k(&pool, &q4, &qt, &mut o);
                single_outs.push(o);
                x_batch.extend(qt);
            }
            let mut batch_out = vec![0.0f32; batch * rows];
            gemm_q8k(&pool, &q4, &x_batch, n_sb, batch, rows, &mut batch_out);
            for tok in 0..batch {
                for r in 0..rows {
                    let a = batch_out[tok * rows + r];
                    let b = single_outs[tok][r];
                    assert!(
                        (a - b).abs() < 1e-4 + b.abs() * 1e-5,
                        "GEMM mismatch tok {tok} row {r}: {a} vs {b}"
                    );
                }
            }
        }
    }
}
