// Prawn Q4KM Compute Shaders (WGSL -> Vulkan / Metal / DX12 via wgpu).
// Designed for coalesced 32-lane memory transactions across AMD RDNA (Wave32),
// NVIDIA (Warp32), Intel Arc, and Apple Silicon (SIMD-group 32).

struct Params {
    p0: u32,
    p1: u32,
    p2: u32,
    p3: u32,
    f0: f32,
    f1: f32,
    p4: u32,
    p5: u32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> buf_a: array<u32>;
@group(0) @binding(2) var<storage, read> buf_b: array<f32>;
@group(0) @binding(3) var<storage, read_write> buf_out: array<f32>;
@group(0) @binding(4) var<storage, read_write> buf_aux: array<u32>;

// ============================================================================
// 1. Q8_0 Embedding Lookup (batch tokens: buf_aux[0..batch] = token IDs)
//    params: p0 = dim, p1 = batch
//    buf_a: BlockQ8 packed as 9 u32s per 32 weights (u32[0] = f32 scale, u32[1..9] = 32 i8)
// ============================================================================
@compute @workgroup_size(32, 1, 1)
fn embed_q8(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let dim = params.p0;
    let tok = wg.y;
    let blk_idx = wg.x;
    let lane = lid.x; // 0..31 within 32-weight Q8_0 block
    let bpr = dim >> 5u;
    let token_id = buf_aux[tok];
    let base = (token_id * bpr + blk_idx) * 9u;
    let d = bitcast<f32>(buf_a[base]);
    let word = buf_a[base + 1u + (lane >> 2u)];
    let shift = (lane & 3u) * 8u;
    let q_i32 = extractBits(bitcast<i32>(word), shift, 8u);
    buf_out[tok * dim + blk_idx * 32u + lane] = f32(q_i32) * d;
}

// ============================================================================
// 2. RMSNorm (supports batch >= 1: wg.x = token index)
//    params: p0 = dim, f0 = eps
//    buf_a: norm weights as f32 (bitcast), buf_b: input x, buf_out: normed y
// ============================================================================
var<workgroup> norm_sh: array<f32, 256>;

@compute @workgroup_size(256, 1, 1)
fn rmsnorm(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let dim = params.p0;
    let tok_off = params.p1;
    let eps = params.f0;
    let tok = wg.x;
    let tid = lid.x;
    let in_base = (tok + tok_off) * dim;
    let out_base = tok * dim;

    var sum_sq: f32 = 0.0;
    var i = tid;
    while (i < dim) {
        let v = buf_b[in_base + i];
        sum_sq += v * v;
        i += 256u;
    }
    norm_sh[tid] = sum_sq;
    workgroupBarrier();

    for (var s = 128u; s > 0u; s >>= 1u) {
        if (tid < s) {
            norm_sh[tid] += norm_sh[tid + s];
        }
        workgroupBarrier();
    }
    let inv_rms = inverseSqrt(norm_sh[0] / f32(dim) + eps);
    i = tid;
    while (i < dim) {
        let w = bitcast<f32>(buf_a[i]);
        buf_out[out_base + i] = w * buf_b[in_base + i] * inv_rms;
        i += 256u;
    }
}

// ============================================================================
// 3. Q4K GEMV / Residual-Add GEMV (1 workgroup = 32 lanes computing 4 rows!)
//    GpuBlockQ4K = 37 u32s (148 bytes per 256 weights):
//      [0..32]: qs (4 chunks x 8 u32s; word (c*8+w) holds 4 bytes = 4 lo + 4 hi nibbles)
//      [32..34]: sc (8 x u8 scales)
//      [34..36]: m  (8 x u8 mins)
//      [36]: pack2x16float(vec2(d_max, dmin_max))
//    params: p0 = rows, p1 = cols, p2 = add_residual (0 or 1), p3 = row_offset
// ============================================================================
var<workgroup> red4: array<vec4<f32>, 32>;

fn u8_at(w0: u32, w1: u32, idx: u32) -> f32 {
    let w = select(w0, w1, idx >= 4u);
    let shift = (idx & 3u) * 8u;
    return f32((w >> shift) & 0xffu);
}

fn dot_q4k_row_sb(blk_base: u32, lane: u32, x0: vec4<f32>, x1: vec4<f32>, sum_x0: f32, sum_x1: f32) -> f32 {
    let c = lane >> 3u; // 0..3
    let qword = buf_a[blk_base + lane];
    let sc0 = buf_a[blk_base + 32u];
    let sc1 = buf_a[blk_base + 33u];
    let m0  = buf_a[blk_base + 34u];
    let m1  = buf_a[blk_base + 35u];
    let ddm = unpack2x16float(buf_a[blk_base + 36u]) * (1.0 / 255.0);

    let sub_lo = c * 2u;
    let sub_hi = sub_lo + 1u;
    let s_lo = u8_at(sc0, sc1, sub_lo) * ddm.x;
    let s_hi = u8_at(sc0, sc1, sub_hi) * ddm.x;
    let mn_lo = u8_at(m0, m1, sub_lo) * ddm.y;
    let mn_hi = u8_at(m0, m1, sub_hi) * ddm.y;

    let b0 = qword & 0xffu;
    let b1 = (qword >> 8u) & 0xffu;
    let b2 = (qword >> 16u) & 0xffu;
    let b3 = (qword >> 24u) & 0xffu;

    let qlo = vec4<f32>(f32(b0 & 15u), f32(b1 & 15u), f32(b2 & 15u), f32(b3 & 15u));
    let qhi = vec4<f32>(f32(b0 >> 4u), f32(b1 >> 4u), f32(b2 >> 4u), f32(b3 >> 4u));

    return (dot(qlo, x0) * s_lo - sum_x0 * mn_lo) + (dot(qhi, x1) * s_hi - sum_x1 * mn_hi);
}

@compute @workgroup_size(32, 1, 1)
fn gemv_q4k(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let rows = params.p0;
    let cols = params.p1;
    let add_res = params.p2;
    let n_sb = cols >> 8u;
    let lane = lid.x;
    let c = lane >> 3u;
    let w = lane & 7u;
    let row0 = wg.x * 4u;
    if (row0 >= rows) { return; }

    var acc = vec4<f32>(0.0);
    let stride = n_sb * 37u;
    let r0_base = row0 * stride;
    let r1_base = (row0 + 1u) * stride;
    let r2_base = (row0 + 2u) * stride;
    let r3_base = (row0 + 3u) * stride;

    for (var sb = 0u; sb < n_sb; sb++) {
        let x_base = sb * 256u + c * 64u + w * 4u;
        let x0 = vec4<f32>(buf_b[x_base], buf_b[x_base + 1u], buf_b[x_base + 2u], buf_b[x_base + 3u]);
        let x1 = vec4<f32>(buf_b[x_base + 32u], buf_b[x_base + 33u], buf_b[x_base + 34u], buf_b[x_base + 35u]);
        let sx0 = x0.x + x0.y + x0.z + x0.w;
        let sx1 = x1.x + x1.y + x1.z + x1.w;
        let off = sb * 37u;
        acc.x += dot_q4k_row_sb(r0_base + off, lane, x0, x1, sx0, sx1);
        acc.y += dot_q4k_row_sb(r1_base + off, lane, x0, x1, sx0, sx1);
        acc.z += dot_q4k_row_sb(r2_base + off, lane, x0, x1, sx0, sx1);
        acc.w += dot_q4k_row_sb(r3_base + off, lane, x0, x1, sx0, sx1);
    }

    red4[lane] = acc;
    workgroupBarrier();
    for (var s = 16u; s > 0u; s >>= 1u) {
        if (lane < s) {
            red4[lane] += red4[lane + s];
        }
        workgroupBarrier();
    }
    if (lane == 0u) {
        let res = red4[0];
        if (add_res != 0u) {
            buf_out[row0]      += res.x;
            buf_out[row0 + 1u] += res.y;
            buf_out[row0 + 2u] += res.z;
            buf_out[row0 + 3u] += res.w;
        } else {
            buf_out[row0]      = res.x;
            buf_out[row0 + 1u] = res.y;
            buf_out[row0 + 2u] = res.z;
            buf_out[row0 + 3u] = res.w;
        }
    }
}

// ============================================================================
// 4. Q6K GEMV / Residual-Add GEMV (1 workgroup = 32 lanes computing 4 rows!)
//    GpuBlockQ6K = 53 u32s (212 bytes per 256 weights):
//      [0..32]:  ql (4 chunks x 8 u32s)
//      [32..48]: qh (2 halves x 8 u32s)
//      [48..52]: sc (16 x u8 scales in 4 u32s)
//      [52]:     d (f32 super-scale)
// ============================================================================
fn u8_at4(s0: u32, s1: u32, s2: u32, s3: u32, idx: u32) -> f32 {
    let w = select(select(s0, s1, idx >= 4u), select(s2, s3, idx >= 12u), idx >= 8u);
    return f32((w >> ((idx & 3u) * 8u)) & 0xffu);
}

fn dot_q6k_row_sb(blk_base: u32, lane: u32, x0: vec4<f32>, x1: vec4<f32>) -> f32 {
    let c = lane >> 3u;       // 0..3
    let h = c >> 1u;          // 0..1
    let c_in_h = c & 1u;      // 0..1
    let w = lane & 7u;        // 0..7 (w < 4 -> first 16 bytes, w >= 4 -> second 16 bytes)
    let sub_half = w >> 2u;   // 0 or 1

    let ql = buf_a[blk_base + lane];
    let qh = buf_a[blk_base + 32u + h * 8u + w];
    let s0 = buf_a[blk_base + 48u];
    let s1 = buf_a[blk_base + 49u];
    let s2 = buf_a[blk_base + 50u];
    let s3 = buf_a[blk_base + 51u];
    let d  = bitcast<f32>(buf_a[blk_base + 52u]);

    let sb_lo = h * 8u + c_in_h * 4u + sub_half;
    let sb_hi = sb_lo + 2u;
    let sc_lo = u8_at4(s0, s1, s2, s3, sb_lo) * d;
    let sc_hi = u8_at4(s0, s1, s2, s3, sb_hi) * d;

    let sh_lo = c_in_h * 4u;
    let sh_hi = sh_lo + 2u;

    let l0 = ql & 0xffu;        let h0 = qh & 0xffu;
    let l1 = (ql >> 8u) & 0xffu; let h1 = (qh >> 8u) & 0xffu;
    let l2 = (ql >> 16u) & 0xffu; let h2 = (qh >> 16u) & 0xffu;
    let l3 = (ql >> 24u) & 0xffu; let h3 = (qh >> 24u) & 0xffu;

    let qlo = vec4<f32>(
        f32((l0 & 15u) | (((h0 >> sh_lo) & 3u) << 4u)) - 32.0,
        f32((l1 & 15u) | (((h1 >> sh_lo) & 3u) << 4u)) - 32.0,
        f32((l2 & 15u) | (((h2 >> sh_lo) & 3u) << 4u)) - 32.0,
        f32((l3 & 15u) | (((h3 >> sh_lo) & 3u) << 4u)) - 32.0,
    );
    let qhi = vec4<f32>(
        f32((l0 >> 4u) | (((h0 >> sh_hi) & 3u) << 4u)) - 32.0,
        f32((l1 >> 4u) | (((h1 >> sh_hi) & 3u) << 4u)) - 32.0,
        f32((l2 >> 4u) | (((h2 >> sh_hi) & 3u) << 4u)) - 32.0,
        f32((l3 >> 4u) | (((h3 >> sh_hi) & 3u) << 4u)) - 32.0,
    );
    return dot(qlo, x0) * sc_lo + dot(qhi, x1) * sc_hi;
}

@compute @workgroup_size(32, 1, 1)
fn gemv_q6k(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let rows = params.p0;
    let cols = params.p1;
    let add_res = params.p2;
    let n_sb = cols >> 8u;
    let lane = lid.x;
    let c = lane >> 3u;
    let w = lane & 7u;
    let row0 = wg.x * 4u;
    if (row0 >= rows) { return; }

    var acc = vec4<f32>(0.0);
    let stride = n_sb * 53u;
    let r0_base = row0 * stride;
    let r1_base = (row0 + 1u) * stride;
    let r2_base = (row0 + 2u) * stride;
    let r3_base = (row0 + 3u) * stride;

    for (var sb = 0u; sb < n_sb; sb++) {
        let x_base = sb * 256u + c * 64u + w * 4u;
        let x0 = vec4<f32>(buf_b[x_base], buf_b[x_base + 1u], buf_b[x_base + 2u], buf_b[x_base + 3u]);
        let x1 = vec4<f32>(buf_b[x_base + 32u], buf_b[x_base + 33u], buf_b[x_base + 34u], buf_b[x_base + 35u]);
        let off = sb * 53u;
        acc.x += dot_q6k_row_sb(r0_base + off, lane, x0, x1);
        acc.y += dot_q6k_row_sb(r1_base + off, lane, x0, x1);
        acc.z += dot_q6k_row_sb(r2_base + off, lane, x0, x1);
        acc.w += dot_q6k_row_sb(r3_base + off, lane, x0, x1);
    }

    red4[lane] = acc;
    workgroupBarrier();
    for (var s = 16u; s > 0u; s >>= 1u) {
        if (lane < s) {
            red4[lane] += red4[lane + s];
        }
        workgroupBarrier();
    }
    if (lane == 0u) {
        let res = red4[0];
        if (add_res != 0u) {
            buf_out[row0]      += res.x;
            buf_out[row0 + 1u] += res.y;
            buf_out[row0 + 2u] += res.z;
            buf_out[row0 + 3u] += res.w;
        } else {
            buf_out[row0]      = res.x;
            buf_out[row0 + 1u] = res.y;
            buf_out[row0 + 2u] = res.z;
            buf_out[row0 + 3u] = res.w;
        }
    }
}

// ============================================================================
// 5. Batched 4-Token x 4-Row Tiled GEMM Q4K & Q6K (4x weight reuse per VRAM load!)
//    wg.x = row_group (4 rows), wg.y = tok_group (4 tokens)
//    params: p0 = rows, p1 = cols, p2 = add_residual, p3 = batch
// ============================================================================
var<workgroup> red16: array<vec4<f32>, 128>; // 4 tokens x 32 lanes (each vec4 = 4 rows!)

fn gemm4_q4k_row(
    blk: u32, lane: u32, sub_lo: u32, sub_hi: u32,
    x0_lo: vec4<f32>, x0_hi: vec4<f32>, sx0_lo: f32, sx0_hi: f32,
    x1_lo: vec4<f32>, x1_hi: vec4<f32>, sx1_lo: f32, sx1_hi: f32,
    x2_lo: vec4<f32>, x2_hi: vec4<f32>, sx2_lo: f32, sx2_hi: f32,
    x3_lo: vec4<f32>, x3_hi: vec4<f32>, sx3_lo: f32, sx3_hi: f32,
) -> vec4<f32> {
    let qword = buf_a[blk + lane];
    let sc0 = buf_a[blk + 32u];
    let sc1 = buf_a[blk + 33u];
    let m0  = buf_a[blk + 34u];
    let m1  = buf_a[blk + 35u];
    let ddm = unpack2x16float(buf_a[blk + 36u]) * (1.0 / 255.0);

    let s_lo = u8_at(sc0, sc1, sub_lo) * ddm.x;
    let s_hi = u8_at(sc0, sc1, sub_hi) * ddm.x;
    let mn_lo = u8_at(m0, m1, sub_lo) * ddm.y;
    let mn_hi = u8_at(m0, m1, sub_hi) * ddm.y;

    let by0 = qword & 0xffu;
    let by1 = (qword >> 8u) & 0xffu;
    let by2 = (qword >> 16u) & 0xffu;
    let by3 = (qword >> 24u) & 0xffu;

    let qlo = vec4<f32>(f32(by0 & 15u), f32(by1 & 15u), f32(by2 & 15u), f32(by3 & 15u));
    let qhi = vec4<f32>(f32(by0 >> 4u), f32(by1 >> 4u), f32(by2 >> 4u), f32(by3 >> 4u));

    return vec4<f32>(
        (dot(qlo, x0_lo) * s_lo - sx0_lo * mn_lo) + (dot(qhi, x0_hi) * s_hi - sx0_hi * mn_hi),
        (dot(qlo, x1_lo) * s_lo - sx1_lo * mn_lo) + (dot(qhi, x1_hi) * s_hi - sx1_hi * mn_hi),
        (dot(qlo, x2_lo) * s_lo - sx2_lo * mn_lo) + (dot(qhi, x2_hi) * s_hi - sx2_hi * mn_hi),
        (dot(qlo, x3_lo) * s_lo - sx3_lo * mn_lo) + (dot(qhi, x3_hi) * s_hi - sx3_hi * mn_hi),
    );
}

@compute @workgroup_size(32, 1, 1)
fn gemm_q4k(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let rows = params.p0;
    let cols = params.p1;
    let add_res = params.p2;
    let batch = params.p3;
    let n_sb = cols >> 8u;
    let lane = lid.x;
    let c = lane >> 3u;
    let w = lane & 7u;
    let row0 = wg.x * 4u;
    let tok0 = wg.y * 4u;
    if (row0 >= rows || tok0 >= batch) { return; }

    let t1 = min(tok0 + 1u, batch - 1u);
    let t2 = min(tok0 + 2u, batch - 1u);
    let t3 = min(tok0 + 3u, batch - 1u);

    var acc0 = vec4<f32>(0.0);
    var acc1 = vec4<f32>(0.0);
    var acc2 = vec4<f32>(0.0);
    var acc3 = vec4<f32>(0.0);

    let stride = n_sb * 37u;
    let r0 = row0 * stride;
    let r1 = (row0 + 1u) * stride;
    let r2 = (row0 + 2u) * stride;
    let r3 = (row0 + 3u) * stride;
    let sub_lo = c * 2u;
    let sub_hi = sub_lo + 1u;

    for (var sb = 0u; sb < n_sb; sb++) {
        let off_x = sb * 256u + c * 64u + w * 4u;
        let b0 = tok0 * cols + off_x;
        let b1 = t1 * cols + off_x;
        let b2 = t2 * cols + off_x;
        let b3 = t3 * cols + off_x;

        let x0_lo = vec4<f32>(buf_b[b0], buf_b[b0 + 1u], buf_b[b0 + 2u], buf_b[b0 + 3u]);
        let x0_hi = vec4<f32>(buf_b[b0 + 32u], buf_b[b0 + 33u], buf_b[b0 + 34u], buf_b[b0 + 35u]);
        let sx0_lo = x0_lo.x + x0_lo.y + x0_lo.z + x0_lo.w;
        let sx0_hi = x0_hi.x + x0_hi.y + x0_hi.z + x0_hi.w;

        let x1_lo = vec4<f32>(buf_b[b1], buf_b[b1 + 1u], buf_b[b1 + 2u], buf_b[b1 + 3u]);
        let x1_hi = vec4<f32>(buf_b[b1 + 32u], buf_b[b1 + 33u], buf_b[b1 + 34u], buf_b[b1 + 35u]);
        let sx1_lo = x1_lo.x + x1_lo.y + x1_lo.z + x1_lo.w;
        let sx1_hi = x1_hi.x + x1_hi.y + x1_hi.z + x1_hi.w;

        let x2_lo = vec4<f32>(buf_b[b2], buf_b[b2 + 1u], buf_b[b2 + 2u], buf_b[b2 + 3u]);
        let x2_hi = vec4<f32>(buf_b[b2 + 32u], buf_b[b2 + 33u], buf_b[b2 + 34u], buf_b[b2 + 35u]);
        let sx2_lo = x2_lo.x + x2_lo.y + x2_lo.z + x2_lo.w;
        let sx2_hi = x2_hi.x + x2_hi.y + x2_hi.z + x2_hi.w;

        let x3_lo = vec4<f32>(buf_b[b3], buf_b[b3 + 1u], buf_b[b3 + 2u], buf_b[b3 + 3u]);
        let x3_hi = vec4<f32>(buf_b[b3 + 32u], buf_b[b3 + 33u], buf_b[b3 + 34u], buf_b[b3 + 35u]);
        let sx3_lo = x3_lo.x + x3_lo.y + x3_lo.z + x3_lo.w;
        let sx3_hi = x3_hi.x + x3_hi.y + x3_hi.z + x3_hi.w;

        let off = sb * 37u;
        let d0 = gemm4_q4k_row(r0 + off, lane, sub_lo, sub_hi, x0_lo, x0_hi, sx0_lo, sx0_hi, x1_lo, x1_hi, sx1_lo, sx1_hi, x2_lo, x2_hi, sx2_lo, sx2_hi, x3_lo, x3_hi, sx3_lo, sx3_hi);
        let d1 = gemm4_q4k_row(r1 + off, lane, sub_lo, sub_hi, x0_lo, x0_hi, sx0_lo, sx0_hi, x1_lo, x1_hi, sx1_lo, sx1_hi, x2_lo, x2_hi, sx2_lo, sx2_hi, x3_lo, x3_hi, sx3_lo, sx3_hi);
        let d2 = gemm4_q4k_row(r2 + off, lane, sub_lo, sub_hi, x0_lo, x0_hi, sx0_lo, sx0_hi, x1_lo, x1_hi, sx1_lo, sx1_hi, x2_lo, x2_hi, sx2_lo, sx2_hi, x3_lo, x3_hi, sx3_lo, sx3_hi);
        let d3 = gemm4_q4k_row(r3 + off, lane, sub_lo, sub_hi, x0_lo, x0_hi, sx0_lo, sx0_hi, x1_lo, x1_hi, sx1_lo, sx1_hi, x2_lo, x2_hi, sx2_lo, sx2_hi, x3_lo, x3_hi, sx3_lo, sx3_hi);
        acc0 += vec4<f32>(d0.x, d1.x, d2.x, d3.x);
        acc1 += vec4<f32>(d0.y, d1.y, d2.y, d3.y);
        acc2 += vec4<f32>(d0.z, d1.z, d2.z, d3.z);
        acc3 += vec4<f32>(d0.w, d1.w, d2.w, d3.w);
    }

    red16[lane]       = acc0;
    red16[32u + lane] = acc1;
    red16[64u + lane] = acc2;
    red16[96u + lane] = acc3;
    workgroupBarrier();
    for (var s = 16u; s > 0u; s >>= 1u) {
        if (lane < s) {
            red16[lane]       += red16[lane + s];
            red16[32u + lane] += red16[32u + lane + s];
            red16[64u + lane] += red16[64u + lane + s];
            red16[96u + lane] += red16[96u + lane + s];
        }
        workgroupBarrier();
    }
    if (lane == 0u) {
        let r0v = red16[0];
        let r1v = red16[32];
        let r2v = red16[64];
        let r3v = red16[96];
        let o0 = tok0 * rows + row0;
        if (add_res != 0u) {
            buf_out[o0] += r0v.x; buf_out[o0 + 1u] += r0v.y; buf_out[o0 + 2u] += r0v.z; buf_out[o0 + 3u] += r0v.w;
            if (tok0 + 1u < batch) { let o = (tok0 + 1u) * rows + row0; buf_out[o] += r1v.x; buf_out[o + 1u] += r1v.y; buf_out[o + 2u] += r1v.z; buf_out[o + 3u] += r1v.w; }
            if (tok0 + 2u < batch) { let o = (tok0 + 2u) * rows + row0; buf_out[o] += r2v.x; buf_out[o + 1u] += r2v.y; buf_out[o + 2u] += r2v.z; buf_out[o + 3u] += r2v.w; }
            if (tok0 + 3u < batch) { let o = (tok0 + 3u) * rows + row0; buf_out[o] += r3v.x; buf_out[o + 1u] += r3v.y; buf_out[o + 2u] += r3v.z; buf_out[o + 3u] += r3v.w; }
        } else {
            buf_out[o0] = r0v.x; buf_out[o0 + 1u] = r0v.y; buf_out[o0 + 2u] = r0v.z; buf_out[o0 + 3u] = r0v.w;
            if (tok0 + 1u < batch) { let o = (tok0 + 1u) * rows + row0; buf_out[o] = r1v.x; buf_out[o + 1u] = r1v.y; buf_out[o + 2u] = r1v.z; buf_out[o + 3u] = r1v.w; }
            if (tok0 + 2u < batch) { let o = (tok0 + 2u) * rows + row0; buf_out[o] = r2v.x; buf_out[o + 1u] = r2v.y; buf_out[o + 2u] = r2v.z; buf_out[o + 3u] = r2v.w; }
            if (tok0 + 3u < batch) { let o = (tok0 + 3u) * rows + row0; buf_out[o] = r3v.x; buf_out[o + 1u] = r3v.y; buf_out[o + 2u] = r3v.z; buf_out[o + 3u] = r3v.w; }
        }
    }
}

fn gemm4_q6k_row(
    blk: u32, lane: u32, h: u32, w: u32, sb_lo: u32, sb_hi: u32, sh_lo: u32, sh_hi: u32,
    x0_lo: vec4<f32>, x0_hi: vec4<f32>,
    x1_lo: vec4<f32>, x1_hi: vec4<f32>,
    x2_lo: vec4<f32>, x2_hi: vec4<f32>,
    x3_lo: vec4<f32>, x3_hi: vec4<f32>,
) -> vec4<f32> {
    let ql = buf_a[blk + lane];
    let qh = buf_a[blk + 32u + h * 8u + w];
    let s0 = buf_a[blk + 48u];
    let s1 = buf_a[blk + 49u];
    let s2 = buf_a[blk + 50u];
    let s3 = buf_a[blk + 51u];
    let d  = bitcast<f32>(buf_a[blk + 52u]);
    let sc_lo = u8_at4(s0, s1, s2, s3, sb_lo) * d;
    let sc_hi = u8_at4(s0, s1, s2, s3, sb_hi) * d;

    let l0 = ql & 0xffu;         let h0 = qh & 0xffu;
    let l1 = (ql >> 8u) & 0xffu; let h1 = (qh >> 8u) & 0xffu;
    let l2 = (ql >> 16u) & 0xffu; let h2 = (qh >> 16u) & 0xffu;
    let l3 = (ql >> 24u) & 0xffu; let h3 = (qh >> 24u) & 0xffu;

    let qlo = vec4<f32>(
        f32((l0 & 15u) | (((h0 >> sh_lo) & 3u) << 4u)) - 32.0,
        f32((l1 & 15u) | (((h1 >> sh_lo) & 3u) << 4u)) - 32.0,
        f32((l2 & 15u) | (((h2 >> sh_lo) & 3u) << 4u)) - 32.0,
        f32((l3 & 15u) | (((h3 >> sh_lo) & 3u) << 4u)) - 32.0,
    );
    let qhi = vec4<f32>(
        f32((l0 >> 4u) | (((h0 >> sh_hi) & 3u) << 4u)) - 32.0,
        f32((l1 >> 4u) | (((h1 >> sh_hi) & 3u) << 4u)) - 32.0,
        f32((l2 >> 4u) | (((h2 >> sh_hi) & 3u) << 4u)) - 32.0,
        f32((l3 >> 4u) | (((h3 >> sh_hi) & 3u) << 4u)) - 32.0,
    );
    return vec4<f32>(
        dot(qlo, x0_lo) * sc_lo + dot(qhi, x0_hi) * sc_hi,
        dot(qlo, x1_lo) * sc_lo + dot(qhi, x1_hi) * sc_hi,
        dot(qlo, x2_lo) * sc_lo + dot(qhi, x2_hi) * sc_hi,
        dot(qlo, x3_lo) * sc_lo + dot(qhi, x3_hi) * sc_hi,
    );
}

@compute @workgroup_size(32, 1, 1)
fn gemm_q6k(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let rows = params.p0;
    let cols = params.p1;
    let add_res = params.p2;
    let batch = params.p3;
    let n_sb = cols >> 8u;
    let lane = lid.x;
    let c = lane >> 3u;
    let h = c >> 1u;
    let c_in_h = c & 1u;
    let w = lane & 7u;
    let sub_half = w >> 2u;
    let row0 = wg.x * 4u;
    let tok0 = wg.y * 4u;
    if (row0 >= rows || tok0 >= batch) { return; }

    let t1 = min(tok0 + 1u, batch - 1u);
    let t2 = min(tok0 + 2u, batch - 1u);
    let t3 = min(tok0 + 3u, batch - 1u);

    var acc0 = vec4<f32>(0.0);
    var acc1 = vec4<f32>(0.0);
    var acc2 = vec4<f32>(0.0);
    var acc3 = vec4<f32>(0.0);

    let stride = n_sb * 53u;
    let r0 = row0 * stride;
    let r1 = (row0 + 1u) * stride;
    let r2 = (row0 + 2u) * stride;
    let r3 = (row0 + 3u) * stride;
    let sb_lo = h * 8u + c_in_h * 4u + sub_half;
    let sb_hi = sb_lo + 2u;
    let sh_lo = c_in_h * 4u;
    let sh_hi = sh_lo + 2u;

    for (var sb = 0u; sb < n_sb; sb++) {
        let off_x = sb * 256u + c * 64u + w * 4u;
        let b0 = tok0 * cols + off_x;
        let b1 = t1 * cols + off_x;
        let b2 = t2 * cols + off_x;
        let b3 = t3 * cols + off_x;

        let x0_lo = vec4<f32>(buf_b[b0], buf_b[b0 + 1u], buf_b[b0 + 2u], buf_b[b0 + 3u]);
        let x0_hi = vec4<f32>(buf_b[b0 + 32u], buf_b[b0 + 33u], buf_b[b0 + 34u], buf_b[b0 + 35u]);
        let x1_lo = vec4<f32>(buf_b[b1], buf_b[b1 + 1u], buf_b[b1 + 2u], buf_b[b1 + 3u]);
        let x1_hi = vec4<f32>(buf_b[b1 + 32u], buf_b[b1 + 33u], buf_b[b1 + 34u], buf_b[b1 + 35u]);
        let x2_lo = vec4<f32>(buf_b[b2], buf_b[b2 + 1u], buf_b[b2 + 2u], buf_b[b2 + 3u]);
        let x2_hi = vec4<f32>(buf_b[b2 + 32u], buf_b[b2 + 33u], buf_b[b2 + 34u], buf_b[b2 + 35u]);
        let x3_lo = vec4<f32>(buf_b[b3], buf_b[b3 + 1u], buf_b[b3 + 2u], buf_b[b3 + 3u]);
        let x3_hi = vec4<f32>(buf_b[b3 + 32u], buf_b[b3 + 33u], buf_b[b3 + 34u], buf_b[b3 + 35u]);

        let off = sb * 53u;
        let d0 = gemm4_q6k_row(r0 + off, lane, h, w, sb_lo, sb_hi, sh_lo, sh_hi, x0_lo, x0_hi, x1_lo, x1_hi, x2_lo, x2_hi, x3_lo, x3_hi);
        let d1 = gemm4_q6k_row(r1 + off, lane, h, w, sb_lo, sb_hi, sh_lo, sh_hi, x0_lo, x0_hi, x1_lo, x1_hi, x2_lo, x2_hi, x3_lo, x3_hi);
        let d2 = gemm4_q6k_row(r2 + off, lane, h, w, sb_lo, sb_hi, sh_lo, sh_hi, x0_lo, x0_hi, x1_lo, x1_hi, x2_lo, x2_hi, x3_lo, x3_hi);
        let d3 = gemm4_q6k_row(r3 + off, lane, h, w, sb_lo, sb_hi, sh_lo, sh_hi, x0_lo, x0_hi, x1_lo, x1_hi, x2_lo, x2_hi, x3_lo, x3_hi);
        acc0 += vec4<f32>(d0.x, d1.x, d2.x, d3.x);
        acc1 += vec4<f32>(d0.y, d1.y, d2.y, d3.y);
        acc2 += vec4<f32>(d0.z, d1.z, d2.z, d3.z);
        acc3 += vec4<f32>(d0.w, d1.w, d2.w, d3.w);
    }

    red16[lane]       = acc0;
    red16[32u + lane] = acc1;
    red16[64u + lane] = acc2;
    red16[96u + lane] = acc3;
    workgroupBarrier();
    for (var s = 16u; s > 0u; s >>= 1u) {
        if (lane < s) {
            red16[lane]       += red16[lane + s];
            red16[32u + lane] += red16[32u + lane + s];
            red16[64u + lane] += red16[64u + lane + s];
            red16[96u + lane] += red16[96u + lane + s];
        }
        workgroupBarrier();
    }
    if (lane == 0u) {
        let r0v = red16[0];
        let r1v = red16[32];
        let r2v = red16[64];
        let r3v = red16[96];
        let o0 = tok0 * rows + row0;
        if (add_res != 0u) {
            buf_out[o0] += r0v.x; buf_out[o0 + 1u] += r0v.y; buf_out[o0 + 2u] += r0v.z; buf_out[o0 + 3u] += r0v.w;
            if (tok0 + 1u < batch) { let o = (tok0 + 1u) * rows + row0; buf_out[o] += r1v.x; buf_out[o + 1u] += r1v.y; buf_out[o + 2u] += r1v.z; buf_out[o + 3u] += r1v.w; }
            if (tok0 + 2u < batch) { let o = (tok0 + 2u) * rows + row0; buf_out[o] += r2v.x; buf_out[o + 1u] += r2v.y; buf_out[o + 2u] += r2v.z; buf_out[o + 3u] += r2v.w; }
            if (tok0 + 3u < batch) { let o = (tok0 + 3u) * rows + row0; buf_out[o] += r3v.x; buf_out[o + 1u] += r3v.y; buf_out[o + 2u] += r3v.z; buf_out[o + 3u] += r3v.w; }
        } else {
            buf_out[o0] = r0v.x; buf_out[o0 + 1u] = r0v.y; buf_out[o0 + 2u] = r0v.z; buf_out[o0 + 3u] = r0v.w;
            if (tok0 + 1u < batch) { let o = (tok0 + 1u) * rows + row0; buf_out[o] = r1v.x; buf_out[o + 1u] = r1v.y; buf_out[o + 2u] = r1v.z; buf_out[o + 3u] = r1v.w; }
            if (tok0 + 2u < batch) { let o = (tok0 + 2u) * rows + row0; buf_out[o] = r2v.x; buf_out[o + 1u] = r2v.y; buf_out[o + 2u] = r2v.z; buf_out[o + 3u] = r2v.w; }
            if (tok0 + 3u < batch) { let o = (tok0 + 3u) * rows + row0; buf_out[o] = r3v.x; buf_out[o + 1u] = r3v.y; buf_out[o + 2u] = r3v.z; buf_out[o + 3u] = r3v.w; }
        }
    }
}

// ============================================================================
// 6. RoPE in-place on Q and K + pack K and V into FP16 KV cache!
//    buf_a: rope frequencies f32[dim/2] (bitcast)
//    buf_b: kv_buf [batch, 2*kv] (K then V)
//    buf_out: q_buf [batch, h] (in-place RoPE!)
//    buf_aux: layer_kv_cache packed f16: [0..limit*kv/2] = K, [limit*kv/2..] = V
//    params: p0 = h, p1 = kv, p2 = dim, p3 = base_pos, p4 = limit, p5 = batch
// ============================================================================
var<workgroup> kv_tmp_k: array<f32, 128>;
var<workgroup> kv_tmp_v: array<f32, 128>;

@compute @workgroup_size(64, 1, 1)
fn rope_and_cache(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let h = params.p0;
    let kv = params.p1;
    let dim = params.p2;
    let base_pos = params.p3;
    let limit = params.p4;
    let tok = wg.y;
    let half = dim >> 1u;
    let pair = lid.x;

    let heads = h / dim;
    let kv_heads = kv / dim;
    let head = wg.x;

    var s: f32 = 0.0;
    var c: f32 = 1.0;
    if (pair < half) {
        let pos_f = f32(base_pos + tok);
        let freq = bitcast<f32>(buf_a[pair]);
        let angle = pos_f / freq;
        s = sin(angle);
        c = cos(angle);
    }

    if (head < heads) {
        if (pair < half) {
            let base = tok * h + head * dim;
            let a = buf_out[base + pair];
            let b = buf_out[base + half + pair];
            buf_out[base + pair] = a * c - b * s;
            buf_out[base + half + pair] = b * c + a * s;
        }
    } else if (head < heads + kv_heads) {
        let kh = head - heads;
        if (pair < half) {
            let k_base = tok * (2u * kv) + kh * dim;
            let v_base = tok * (2u * kv) + kv + kh * dim;
            let ka = buf_b[k_base + pair];
            let kb = buf_b[k_base + half + pair];
            kv_tmp_k[pair] = ka * c - kb * s;
            kv_tmp_k[half + pair] = kb * c + ka * s;
            kv_tmp_v[pair] = buf_b[v_base + pair];
            kv_tmp_v[half + pair] = buf_b[v_base + half + pair];
        }
        workgroupBarrier();

        // Each thread packs 2 adjacent f32s into 1 u32 f16 pair (race-free & uniform barrier!).
        if (pair < half) {
            let p = base_pos + tok;
            let kv_u32 = kv >> 1u;
            let dst_off = p * kv_u32 + ((kh * dim) >> 1u) + pair;
            let v_offset = limit * kv_u32;
            buf_aux[dst_off] = pack2x16float(vec2<f32>(kv_tmp_k[2u * pair], kv_tmp_k[2u * pair + 1u]));
            buf_aux[v_offset + dst_off] = pack2x16float(vec2<f32>(kv_tmp_v[2u * pair], kv_tmp_v[2u * pair + 1u]));
        }
    }
}

// ============================================================================
// 7. Tiled 256-Position Parallel FlashAttention over FP16 KV Cache
//    wg.x = query head (0..heads-1), wg.y = token in batch (0..batch-1)
//    Processes 256 KV positions per tile in parallel (~200x fewer barriers!).
//    buf_a: layer_kv_cache (packed f16 K then V)
//    buf_b: q_buf [batch, h]
//    buf_out: attn_out [batch, h]
//    params: p0 = h, p1 = kv, p2 = dim, p3 = base_pos, p4 = limit, f0 = inv_sqrt_d
// ============================================================================
var<workgroup> attn_q: array<f32, 128>;
var<workgroup> attn_scores: array<f32, 256>;
var<workgroup> attn_red: array<f32, 256>;
var<workgroup> attn_v_sh: array<vec2<f32>, 256>;

@compute @workgroup_size(256, 1, 1)
fn gqa_attention(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let h = params.p0;
    let kv = params.p1;
    let dim = params.p2;
    let base_pos = params.p3;
    let limit = params.p4;
    let scale = params.f0;

    let head = wg.x;
    let tok = wg.y;
    let tid = lid.x; // 0..255
    let half = dim >> 1u;
    let seq_len = base_pos + tok + 1u;

    let heads_per_kv = h / kv;
    let kv_head = head / heads_per_kv;
    let kv_u32 = kv >> 1u;
    let kv_head_u32 = (kv_head * dim) >> 1u;
    let v_base_u32 = limit * kv_u32;

    // Load query vector into shared memory once!
    let q_base = tok * h + head * dim;
    if (tid < dim) {
        attn_q[tid] = buf_b[q_base + tid];
    }
    workgroupBarrier();

    var m_cur: f32 = -1e30;
    var l_cur: f32 = 0.0;
    var o_pair = vec2<f32>(0.0);

    // Tile across KV positions in chunks of 256 (all 256 dot products run in parallel!).
    var tile_start = 0u;
    while (tile_start < seq_len) {
        let tile_len = min(256u, seq_len - tile_start);
        var sc: f32 = -1e30;
        if (tid < tile_len) {
            let pos = tile_start + tid;
            let k_row = pos * kv_u32 + kv_head_u32;
            var acc: f32 = 0.0;
            for (var p = 0u; p < half; p++) {
                let kp = unpack2x16float(buf_a[k_row + p]);
                acc += attn_q[2u * p] * kp.x + attn_q[2u * p + 1u] * kp.y;
            }
            sc = acc * scale;
        }
        attn_scores[tid] = sc;
        attn_red[tid] = sc;
        workgroupBarrier();

        // Tile max reduction
        for (var s = 128u; s > 0u; s >>= 1u) {
            if (tid < s) {
                attn_red[tid] = max(attn_red[tid], attn_red[tid + s]);
            }
            workgroupBarrier();
        }
        let tile_max = attn_red[0];
        workgroupBarrier();
        let m_new = max(m_cur, tile_max);
        let alpha = exp(m_cur - m_new);

        // Compute exp(score - m_new) for all valid positions in tile
        var w_val: f32 = 0.0;
        if (tid < tile_len) {
            w_val = exp(attn_scores[tid] - m_new);
        }
        attn_scores[tid] = w_val;
        attn_red[tid] = w_val;
        workgroupBarrier();

        // Tile sum reduction
        for (var s = 128u; s > 0u; s >>= 1u) {
            if (tid < s) {
                attn_red[tid] += attn_red[tid + s];
            }
            workgroupBarrier();
        }
        l_cur = l_cur * alpha + attn_red[0];
        m_cur = m_new;

        // Accumulate V in parallel across ALL 256 threads (4 groups x 64 dim-pairs -> 4x parallelism!)
        let v_grp = tid >> 6u;     // 0..3
        let v_pair = tid & 63u;    // 0..63
        if (v_pair < half) {
            var v_acc = o_pair * alpha;
            var k = v_grp;
            while (k < tile_len) {
                let wt = attn_scores[k];
                let v_idx = v_base_u32 + (tile_start + k) * kv_u32 + kv_head_u32 + v_pair;
                v_acc += unpack2x16float(buf_a[v_idx]) * wt;
                k += 4u;
            }
            o_pair = v_acc;
        }
        workgroupBarrier();
        tile_start += 256u;
    }

    // Merge the 4 V-accumulation groups ONCE after all tiles finish!
    attn_v_sh[tid] = o_pair;
    workgroupBarrier();
    if (tid < half) {
        let tot = attn_v_sh[tid] + attn_v_sh[tid + 64u] + attn_v_sh[tid + 128u] + attn_v_sh[tid + 192u];
        let inv_l = 1.0 / l_cur;
        let out_base = tok * h + head * dim;
        buf_out[out_base + 2u * tid] = tot.x * inv_l;
        buf_out[out_base + 2u * tid + 1u] = tot.y * inv_l;
    }
}

// ============================================================================
// 8. Elementwise SiLU(gate) * up (in-place on buf_out = gate, buf_b = up)
//    params: p0 = total_len
// ============================================================================
@compute @workgroup_size(256, 1, 1)
fn silu_mul(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= params.p0) { return; }
    let g = buf_out[i];
    buf_out[i] = (g / (1.0 + exp(-g))) * buf_b[i];
}

// ============================================================================
// 9. GPU Argmax (2-pass reduction: 130,560 logits -> 1 u32 token ID!)
//    Pass 1: 256 workgroups of 256 threads reduce buf_b[0..vocab] ->
//            buf_out[0..256] (max vals) + buf_aux[0..256] (argmax indices)
//    Pass 2: 1 workgroup of 256 threads reduces -> buf_aux[0] = winner token ID!
// ============================================================================
var<workgroup> am_val: array<f32, 256>;
var<workgroup> am_idx: array<u32, 256>;

@compute @workgroup_size(256, 1, 1)
fn argmax_pass1(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let vocab = params.p0;
    let tok = wg.y;
    let tid = lid.x;
    let stride = 256u * 256u;
    let base_b = tok * vocab;
    var best_v: f32 = -3.4028234e38;
    var best_i: u32 = 0u;
    var i = wg.x * 256u + tid;
    while (i < vocab) {
        let v = buf_b[base_b + i];
        if (v > best_v) {
            best_v = v;
            best_i = i;
        }
        i += stride;
    }
    am_val[tid] = best_v;
    am_idx[tid] = best_i;
    workgroupBarrier();
    for (var s = 128u; s > 0u; s >>= 1u) {
        if (tid < s) {
            if (am_val[tid + s] > am_val[tid]) {
                am_val[tid] = am_val[tid + s];
                am_idx[tid] = am_idx[tid + s];
            }
        }
        workgroupBarrier();
    }
    if (tid == 0u) {
        let out_slot = tok * 256u + wg.x;
        buf_out[out_slot] = am_val[0];
        buf_aux[out_slot] = am_idx[0];
    }
}

@compute @workgroup_size(256, 1, 1)
fn argmax_pass2(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let tok = wg.y;
    let tid = lid.x;
    let in_slot = tok * 256u + tid;
    am_val[tid] = buf_b[in_slot];
    am_idx[tid] = buf_a[in_slot];
    workgroupBarrier();
    for (var s = 128u; s > 0u; s >>= 1u) {
        if (tid < s) {
            if (am_val[tid + s] > am_val[tid]) {
                am_val[tid] = am_val[tid + s];
                am_idx[tid] = am_idx[tid + s];
            }
        }
        workgroupBarrier();
    }
    if (tid == 0u) {
        buf_aux[tok] = am_idx[0];
    }
}
