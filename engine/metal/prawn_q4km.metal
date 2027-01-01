#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

// Prawn Q4KM v3 Native Apple Silicon Metal Kernels (Splash-inspired):
// - Hardware `simdgroup_half8x8` / `simdgroup_float8x8` MMA for 32x16 Q4K & Q6K GEMM
//   (16x weight reuse for ultra-fast prefill AND K=8..16 speculative verification!)
// - Fused `gemv_q4k_swiglu` (Gate + Up + SiLU in 1 kernel: -84 dispatches/token)
// - 4-SIMD-group (128-thread) decode GEMV for higher Apple GPU latency hiding
// - 8-warp coalesced half4 FlashDecoding GQA attention (1 barrier total)
// - 1-barrier simd_sum RMSNorm

struct Params {
    uint p0;
    uint p1;
    uint p2;
    uint p3;
    float f0;
    float f1;
    uint p4;
    uint p5;
};

// ============================================================================
// 1. Q4K & Q6K Decode GEMV (128 threads = 4 SIMD-groups x 2 rows = 8 rows/TG)
// ============================================================================
inline float dot_q4k_row(device const uint *w, uint blk, uint lane, uint c_hi, uint sc_shift,
                         float4 x0, float4 x1, float sx0, float sx1) {
    uint qword = w[blk + lane];
    uint sc_w  = w[blk + 32u + c_hi] >> sc_shift;
    uint m_w   = w[blk + 34u + c_hi] >> sc_shift;
    float2 ddm = float2(as_type<half2>(w[blk + 36u])) * (1.0f / 255.0f);

    float s_lo  = float(sc_w & 0xffu) * ddm.x;
    float s_hi  = float((sc_w >> 8u) & 0xffu) * ddm.x;
    float mn_lo = float(m_w & 0xffu) * ddm.y;
    float mn_hi = float((m_w >> 8u) & 0xffu) * ddm.y;

    uint b0 = qword & 0xffu;
    uint b1 = (qword >> 8u) & 0xffu;
    uint b2 = (qword >> 16u) & 0xffu;
    uint b3 = (qword >> 24u) & 0xffu;

    float4 qlo = float4(float(b0 & 15u), float(b1 & 15u), float(b2 & 15u), float(b3 & 15u));
    float4 qhi = float4(float(b0 >> 4u), float(b1 >> 4u), float(b2 >> 4u), float(b3 >> 4u));
    return fma(dot(qlo, x0), s_lo, -sx0 * mn_lo) + fma(dot(qhi, x1), s_hi, -sx1 * mn_hi);
}

kernel void gemv_q4k(
    device const uint *weights [[buffer(0)]],
    device const float *x [[buffer(1)]],
    device float *out [[buffer(2)]],
    constant Params &p [[buffer(3)]],
    uint3 wg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint rows = p.p0;
    uint cols = p.p1;
    uint add_res = p.p2;
    uint n_sb = cols >> 8u;
    uint c = lane >> 3u;
    uint w = lane & 7u;
    uint c_hi = c >> 1u;
    uint sc_shift = (c & 1u) * 16u;
    uint row0 = (wg.x * 4u + sg) * 2u;
    if (row0 >= rows) return;

    float2 acc = float2(0.0f);
    uint stride = n_sb * 37u;
    uint r0 = row0 * stride;
    uint r1 = (row0 + 1u) * stride;

    for (uint sb = 0u; sb < n_sb; ++sb) {
        uint xb = sb * 256u + c * 64u + w * 4u;
        float4 x0 = *(device const float4 *)(x + xb);
        float4 x1 = *(device const float4 *)(x + xb + 32u);
        float sx0 = x0.x + x0.y + x0.z + x0.w;
        float sx1 = x1.x + x1.y + x1.z + x1.w;
        uint off = sb * 37u;
        acc.x += dot_q4k_row(weights, r0 + off, lane, c_hi, sc_shift, x0, x1, sx0, sx1);
        acc.y += dot_q4k_row(weights, r1 + off, lane, c_hi, sc_shift, x0, x1, sx0, sx1);
    }

    float r0s = simd_sum(acc.x);
    float r1s = simd_sum(acc.y);
    if (lane == 0u) {
        if (add_res != 0u) {
            out[row0]      += r0s;
            out[row0 + 1u] += r1s;
        } else {
            out[row0]      = r0s;
            out[row0 + 1u] = r1s;
        }
    }
}

// Fused Gate + Up + SiLU Decode GEMV (reads x ONCE, writes silu(gate)*up directly!)
kernel void gemv_q4k_swiglu(
    device const uint *w_gate [[buffer(0)]],
    device const uint *w_up [[buffer(1)]],
    device const float *x [[buffer(2)]],
    device float *out [[buffer(3)]],
    constant Params &p [[buffer(4)]],
    uint3 wg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint rows = p.p0;
    uint cols = p.p1;
    uint n_sb = cols >> 8u;
    uint c = lane >> 3u;
    uint w = lane & 7u;
    uint c_hi = c >> 1u;
    uint sc_shift = (c & 1u) * 16u;
    uint row0 = (wg.x * 4u + sg) * 2u;
    if (row0 >= rows) return;

    float2 acc_g = float2(0.0f);
    float2 acc_u = float2(0.0f);
    uint stride = n_sb * 37u;
    uint r0 = row0 * stride;
    uint r1 = (row0 + 1u) * stride;

    for (uint sb = 0u; sb < n_sb; ++sb) {
        uint xb = sb * 256u + c * 64u + w * 4u;
        float4 x0 = *(device const float4 *)(x + xb);
        float4 x1 = *(device const float4 *)(x + xb + 32u);
        float sx0 = x0.x + x0.y + x0.z + x0.w;
        float sx1 = x1.x + x1.y + x1.z + x1.w;
        uint off = sb * 37u;
        acc_g.x += dot_q4k_row(w_gate, r0 + off, lane, c_hi, sc_shift, x0, x1, sx0, sx1);
        acc_u.x += dot_q4k_row(w_up,   r0 + off, lane, c_hi, sc_shift, x0, x1, sx0, sx1);
        acc_g.y += dot_q4k_row(w_gate, r1 + off, lane, c_hi, sc_shift, x0, x1, sx0, sx1);
        acc_u.y += dot_q4k_row(w_up,   r1 + off, lane, c_hi, sc_shift, x0, x1, sx0, sx1);
    }

    float g0 = simd_sum(acc_g.x), u0 = simd_sum(acc_u.x);
    float g1 = simd_sum(acc_g.y), u1 = simd_sum(acc_u.y);
    if (lane == 0u) {
        out[row0]      = (g0 / (1.0f + exp(-g0))) * u0;
        out[row0 + 1u] = (g1 / (1.0f + exp(-g1))) * u1;
    }
}

inline float dot_q6k_row(device const uint *w, uint blk, uint lane, uint c, uint h, uint wid,
                         uint sub_shift, uint sh_lo, uint sh_hi,
                         float4 x0, float4 x1) {
    uint ql = w[blk + lane];
    uint qh = w[blk + 32u + h * 8u + wid];
    uint sw = w[blk + 48u + c] >> sub_shift;
    float d = as_type<float>(w[blk + 52u]);
    float sc_lo = float(sw & 0xffu) * d;
    float sc_hi = float((sw >> 16u) & 0xffu) * d;

    uint l0 = ql & 0xffu;         uint h0 = qh & 0xffu;
    uint l1 = (ql >> 8u) & 0xffu; uint h1 = (qh >> 8u) & 0xffu;
    uint l2 = (ql >> 16u) & 0xffu; uint h2 = (qh >> 16u) & 0xffu;
    uint l3 = (ql >> 24u) & 0xffu; uint h3 = (qh >> 24u) & 0xffu;

    float4 qlo = float4(
        float((l0 & 15u) | (((h0 >> sh_lo) & 3u) << 4u)) - 32.0f,
        float((l1 & 15u) | (((h1 >> sh_lo) & 3u) << 4u)) - 32.0f,
        float((l2 & 15u) | (((h2 >> sh_lo) & 3u) << 4u)) - 32.0f,
        float((l3 & 15u) | (((h3 >> sh_lo) & 3u) << 4u)) - 32.0f
    );
    float4 qhi = float4(
        float((l0 >> 4u) | (((h0 >> sh_hi) & 3u) << 4u)) - 32.0f,
        float((l1 >> 4u) | (((h1 >> sh_hi) & 3u) << 4u)) - 32.0f,
        float((l2 >> 4u) | (((h2 >> sh_hi) & 3u) << 4u)) - 32.0f,
        float((l3 >> 4u) | (((h3 >> sh_hi) & 3u) << 4u)) - 32.0f
    );
    return fma(dot(qlo, x0), sc_lo, dot(qhi, x1) * sc_hi);
}

kernel void gemv_q6k(
    device const uint *weights [[buffer(0)]],
    device const float *x [[buffer(1)]],
    device float *out [[buffer(2)]],
    constant Params &p [[buffer(3)]],
    uint3 wg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint rows = p.p0;
    uint cols = p.p1;
    uint add_res = p.p2;
    uint n_sb = cols >> 8u;
    uint c = lane >> 3u;
    uint h = c >> 1u;
    uint c_in_h = c & 1u;
    uint wid = lane & 7u;
    uint sub_shift = (wid >> 2u) * 8u;
    uint sh_lo = c_in_h * 4u;
    uint sh_hi = sh_lo + 2u;
    uint row0 = (wg.x * 4u + sg) * 2u;
    if (row0 >= rows) return;

    float2 acc = float2(0.0f);
    uint stride = n_sb * 53u;
    uint r0 = row0 * stride;
    uint r1 = (row0 + 1u) * stride;

    for (uint sb = 0u; sb < n_sb; ++sb) {
        uint xb = sb * 256u + c * 64u + wid * 4u;
        float4 x0 = *(device const float4 *)(x + xb);
        float4 x1 = *(device const float4 *)(x + xb + 32u);
        uint off = sb * 53u;
        acc.x += dot_q6k_row(weights, r0 + off, lane, c, h, wid, sub_shift, sh_lo, sh_hi, x0, x1);
        acc.y += dot_q6k_row(weights, r1 + off, lane, c, h, wid, sub_shift, sh_lo, sh_hi, x0, x1);
    }

    float r0s = simd_sum(acc.x);
    float r1s = simd_sum(acc.y);
    if (lane == 0u) {
        if (add_res != 0u) {
            out[row0]      += r0s;
            out[row0 + 1u] += r1s;
        } else {
            out[row0]      = r0s;
            out[row0 + 1u] = r1s;
        }
    }
}

// ============================================================================
// 2. Hardware Matrix MMA Q4K & Q6K GEMM (`simdgroup_half8x8 -> simdgroup_float8x8`)
//    Tile: 32 rows x 16 tokens per threadgroup (128 threads = 4 SIMD-groups).
//    Each SIMD-group computes 8 rows x 16 tokens using Apple Silicon Matrix Units!
//    16x weight reuse + 6 KB threadgroup SRAM -> massive prefill & speculative verify speed!
//    Grid: width = (rows + 31) / 32, height = (batch + 15) / 16, threads = (128, 1, 1)
// ============================================================================
kernel void gemm_q4k_mma(
    device const uint *weights [[buffer(0)]],
    device const float *x [[buffer(1)]],
    device float *out [[buffer(2)]],
    constant Params &p [[buffer(3)]],
    uint3 wg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    // +8 half padding eliminates 32-way threadgroup memory bank conflicts on simdgroup_load!
    threadgroup half A_sh[32 * 72];
    threadgroup half B_sh[64 * 24];
    threadgroup float C_sh[32 * 16];

    uint rows = p.p0;
    uint cols = p.p1;
    uint add_res = p.p2;
    uint batch = p.p3;
    uint n_sb = cols >> 8u;

    uint row_base = wg.x * 32u;
    uint tok_base = wg.y * 16u;
    if (row_base >= rows || tok_base >= batch) return;
    bool has_c1 = (tok_base + 8u) < batch;

    uint stride = n_sb * 37u;
    uint r_loc = tid >> 2u;
    uint q_loc = tid & 3u;
    uint r_abs = min(row_base + r_loc, rows - 1u);

    simdgroup_float8x8 C0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 C1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint sb = 0u; sb < n_sb; ++sb) {
        uint blk = r_abs * stride + sb * 37u;
        uint sc0 = weights[blk + 32u];
        uint sc1 = weights[blk + 33u];
        uint m0  = weights[blk + 34u];
        uint m1  = weights[blk + 35u];
        float2 ddm = float2(as_type<half2>(weights[blk + 36u])) * (1.0f / 255.0f);

        for (uint c = 0u; c < 4u; ++c) {
            uint sc_w = ((c >= 2u) ? sc1 : sc0) >> ((c & 1u) * 16u);
            uint m_w  = ((c >= 2u) ? m1  : m0)  >> ((c & 1u) * 16u);
            half s_lo  = half(float(sc_w & 0xffu) * ddm.x);
            half s_hi  = half(float((sc_w >> 8u) & 0xffu) * ddm.x);
            half mn_lo = half(float(m_w & 0xffu) * ddm.y);
            half mn_hi = half(float((m_w >> 8u) & 0xffu) * ddm.y);

            uint w0 = weights[blk + c * 8u + q_loc * 2u];
            uint w1 = weights[blk + c * 8u + q_loc * 2u + 1u];

            uint a_lo = r_loc * 72u + q_loc * 8u;
            uint a_hi = a_lo + 32u;
            half4 q0l = half4(half(w0 & 15u), half((w0 >> 8u) & 15u), half((w0 >> 16u) & 15u), half((w0 >> 24u) & 15u));
            half4 q0h = half4(half((w0 >> 4u) & 15u), half((w0 >> 12u) & 15u), half((w0 >> 20u) & 15u), half(w0 >> 28u));
            half4 q1l = half4(half(w1 & 15u), half((w1 >> 8u) & 15u), half((w1 >> 16u) & 15u), half((w1 >> 24u) & 15u));
            half4 q1h = half4(half((w1 >> 4u) & 15u), half((w1 >> 12u) & 15u), half((w1 >> 20u) & 15u), half(w1 >> 28u));
            *(threadgroup half4 *)(A_sh + a_lo)      = fma(q0l, s_lo, -mn_lo);
            *(threadgroup half4 *)(A_sh + a_hi)      = fma(q0h, s_hi, -mn_hi);
            *(threadgroup half4 *)(A_sh + a_lo + 4u) = fma(q1l, s_lo, -mn_lo);
            *(threadgroup half4 *)(A_sh + a_hi + 4u) = fma(q1h, s_hi, -mn_hi);

            // Coalesced float4 load of X -> B_sh[64][24]
            uint x_col_base = sb * 256u + c * 64u;
            uint t_lim = has_c1 ? 16u : 8u;
            uint n_vec = t_lim * 16u; // 64 / 4 = 16 float4s per token
            for (uint idx = tid; idx < n_vec; idx += 128u) {
                uint tt = idx >> 4u;
                uint kv = (idx & 15u) * 4u;
                uint t_abs = tok_base + tt;
                half4 xv = (t_abs < batch) ? half4(*(device const float4 *)(x + t_abs * cols + x_col_base + kv)) : half4(0.0h);
                B_sh[(kv + 0u) * 24u + tt] = xv.x;
                B_sh[(kv + 1u) * 24u + tt] = xv.y;
                B_sh[(kv + 2u) * 24u + tt] = xv.z;
                B_sh[(kv + 3u) * 24u + tt] = xv.w;
            }

            threadgroup_barrier(mem_flags::mem_threadgroup);

            uint a_sg = sg * 8u * 72u;
            for (uint kk = 0u; kk < 64u; kk += 8u) {
                simdgroup_half8x8 mA;
                simdgroup_half8x8 mB0;
                simdgroup_load(mA,  A_sh + a_sg + kk, 72);
                simdgroup_load(mB0, B_sh + kk * 24u + 0u, 24);
                simdgroup_multiply_accumulate(C0, mA, mB0, C0);
                if (has_c1) {
                    simdgroup_half8x8 mB1;
                    simdgroup_load(mB1, B_sh + kk * 24u + 8u, 24);
                    simdgroup_multiply_accumulate(C1, mA, mB1, C1);
                }
            }

            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    simdgroup_store(C0, C_sh + sg * 8u * 16u + 0u, 16);
    if (has_c1) simdgroup_store(C1, C_sh + sg * 8u * 16u + 8u, 16);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = tid; idx < 32u * 16u; idx += 128u) {
        uint rr = idx >> 4u;
        uint tt = idx & 15u;
        uint r_out = row_base + rr;
        uint t_out = tok_base + tt;
        if (r_out < rows && t_out < batch) {
            uint o = t_out * rows + r_out;
            if (add_res != 0u) out[o] += C_sh[idx];
            else out[o] = C_sh[idx];
        }
    }
}

kernel void gemm_q6k_mma(
    device const uint *weights [[buffer(0)]],
    device const float *x [[buffer(1)]],
    device float *out [[buffer(2)]],
    constant Params &p [[buffer(3)]],
    uint3 wg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup half A_sh[32 * 72];
    threadgroup half B_sh[64 * 24];
    threadgroup float C_sh[32 * 16];

    uint rows = p.p0, cols = p.p1, add_res = p.p2, batch = p.p3;
    uint n_sb = cols >> 8u;
    uint row_base = wg.x * 32u;
    uint tok_base = wg.y * 16u;
    if (row_base >= rows || tok_base >= batch) return;
    bool has_c1 = (tok_base + 8u) < batch;

    uint stride = n_sb * 53u;
    uint r_loc = tid >> 2u;
    uint q_loc = tid & 3u;
    uint sub_shift = (q_loc >> 1u) * 8u;
    uint r_abs = min(row_base + r_loc, rows - 1u);

    simdgroup_float8x8 C0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 C1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint sb = 0u; sb < n_sb; ++sb) {
        uint blk = r_abs * stride + sb * 53u;
        float d = as_type<float>(weights[blk + 52u]);

        for (uint c = 0u; c < 4u; ++c) {
            uint h = c >> 1u;
            uint c_in_h = c & 1u;
            uint sh_lo = c_in_h * 4u;
            uint sh_hi = sh_lo + 2u;
            uint sw = weights[blk + 48u + c] >> sub_shift;
            half sc_lo = half(float(sw & 0xffu) * d);
            half sc_hi = half(float((sw >> 16u) & 0xffu) * d);

            uint ql0 = weights[blk + c * 8u + q_loc * 2u];
            uint ql1 = weights[blk + c * 8u + q_loc * 2u + 1u];
            uint qh0 = weights[blk + 32u + h * 8u + q_loc * 2u];
            uint qh1 = weights[blk + 32u + h * 8u + q_loc * 2u + 1u];

            uint a_lo = r_loc * 72u + q_loc * 8u;
            uint a_hi = a_lo + 32u;
            half4 v0l = half4(
                half(int((ql0 & 15u) | (((qh0 >> sh_lo) & 3u) << 4u)) - 32),
                half(int(((ql0 >> 8u) & 15u) | ((((qh0 >> 8u) >> sh_lo) & 3u) << 4u)) - 32),
                half(int(((ql0 >> 16u) & 15u) | ((((qh0 >> 16u) >> sh_lo) & 3u) << 4u)) - 32),
                half(int(((ql0 >> 24u) & 15u) | ((((qh0 >> 24u) >> sh_lo) & 3u) << 4u)) - 32)
            );
            half4 v0h = half4(
                half(int(((ql0 >> 4u) & 15u) | (((qh0 >> sh_hi) & 3u) << 4u)) - 32),
                half(int(((ql0 >> 12u) & 15u) | ((((qh0 >> 8u) >> sh_hi) & 3u) << 4u)) - 32),
                half(int(((ql0 >> 20u) & 15u) | ((((qh0 >> 16u) >> sh_hi) & 3u) << 4u)) - 32),
                half(int((ql0 >> 28u) | ((((qh0 >> 24u) >> sh_hi) & 3u) << 4u)) - 32)
            );
            half4 v1l = half4(
                half(int((ql1 & 15u) | (((qh1 >> sh_lo) & 3u) << 4u)) - 32),
                half(int(((ql1 >> 8u) & 15u) | ((((qh1 >> 8u) >> sh_lo) & 3u) << 4u)) - 32),
                half(int(((ql1 >> 16u) & 15u) | ((((qh1 >> 16u) >> sh_lo) & 3u) << 4u)) - 32),
                half(int(((ql1 >> 24u) & 15u) | ((((qh1 >> 24u) >> sh_lo) & 3u) << 4u)) - 32)
            );
            half4 v1h = half4(
                half(int(((ql1 >> 4u) & 15u) | (((qh1 >> sh_hi) & 3u) << 4u)) - 32),
                half(int(((ql1 >> 12u) & 15u) | ((((qh1 >> 8u) >> sh_hi) & 3u) << 4u)) - 32),
                half(int(((ql1 >> 20u) & 15u) | ((((qh1 >> 16u) >> sh_hi) & 3u) << 4u)) - 32),
                half(int((ql1 >> 28u) | ((((qh1 >> 24u) >> sh_hi) & 3u) << 4u)) - 32)
            );
            *(threadgroup half4 *)(A_sh + a_lo)      = v0l * sc_lo;
            *(threadgroup half4 *)(A_sh + a_hi)      = v0h * sc_hi;
            *(threadgroup half4 *)(A_sh + a_lo + 4u) = v1l * sc_lo;
            *(threadgroup half4 *)(A_sh + a_hi + 4u) = v1h * sc_hi;

            uint x_col_base = sb * 256u + c * 64u;
            uint t_lim = has_c1 ? 16u : 8u;
            uint n_vec = t_lim * 16u;
            for (uint idx = tid; idx < n_vec; idx += 128u) {
                uint tt = idx >> 4u;
                uint kv = (idx & 15u) * 4u;
                uint t_abs = tok_base + tt;
                half4 xv = (t_abs < batch) ? half4(*(device const float4 *)(x + t_abs * cols + x_col_base + kv)) : half4(0.0h);
                B_sh[(kv + 0u) * 24u + tt] = xv.x;
                B_sh[(kv + 1u) * 24u + tt] = xv.y;
                B_sh[(kv + 2u) * 24u + tt] = xv.z;
                B_sh[(kv + 3u) * 24u + tt] = xv.w;
            }

            threadgroup_barrier(mem_flags::mem_threadgroup);

            uint a_sg = sg * 8u * 72u;
            for (uint kk = 0u; kk < 64u; kk += 8u) {
                simdgroup_half8x8 mA;
                simdgroup_half8x8 mB0;
                simdgroup_load(mA,  A_sh + a_sg + kk, 72);
                simdgroup_load(mB0, B_sh + kk * 24u + 0u, 24);
                simdgroup_multiply_accumulate(C0, mA, mB0, C0);
                if (has_c1) {
                    simdgroup_half8x8 mB1;
                    simdgroup_load(mB1, B_sh + kk * 24u + 8u, 24);
                    simdgroup_multiply_accumulate(C1, mA, mB1, C1);
                }
            }

            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    simdgroup_store(C0, C_sh + sg * 8u * 16u + 0u, 16);
    if (has_c1) simdgroup_store(C1, C_sh + sg * 8u * 16u + 8u, 16);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = tid; idx < 32u * 16u; idx += 128u) {
        uint rr = idx >> 4u;
        uint tt = idx & 15u;
        uint r_out = row_base + rr;
        uint t_out = tok_base + tt;
        if (r_out < rows && t_out < batch) {
            uint o = t_out * rows + r_out;
            if (add_res != 0u) out[o] += C_sh[idx];
            else out[o] = C_sh[idx];
        }
    }
}

// ============================================================================
// 3. 1-Barrier RMSNorm, SiLU*Up, RoPE+FP16 KV, and 8-Warp FlashDecoding GQA
// ============================================================================
kernel void rmsnorm(
    device const float *w [[buffer(0)]],
    device const float *x [[buffer(1)]],
    device float *out [[buffer(2)]],
    constant Params &p [[buffer(3)]],
    uint3 wg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint warp [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float warp_sum[8];
    uint dim = p.p0, tok_off = p.p1;
    float eps = p.f0;
    uint in_base = (wg.x + tok_off) * dim;
    uint out_base = wg.x * dim;
    float sq = 0.0f;
    for (uint i = tid; i < dim; i += 256u) {
        float v = x[in_base + i];
        sq = fma(v, v, sq);
    }
    float ws = simd_sum(sq);
    if (lane == 0u) warp_sum[warp] = ws;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total_sq = warp_sum[0] + warp_sum[1] + warp_sum[2] + warp_sum[3]
                   + warp_sum[4] + warp_sum[5] + warp_sum[6] + warp_sum[7];
    float inv_rms = rsqrt(total_sq / float(dim) + eps);
    for (uint i = tid; i < dim; i += 256u) {
        out[out_base + i] = w[i] * x[in_base + i] * inv_rms;
    }
}

kernel void silu_mul(
    device float *gate [[buffer(0)]],
    device const float *up [[buffer(1)]],
    constant Params &p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= p.p0) return;
    float g = gate[gid];
    gate[gid] = (g / (1.0f + exp(-g))) * up[gid];
}

kernel void rope_and_cache(
    device const float *freqs [[buffer(0)]],
    device const float *kv_in [[buffer(1)]],
    device float *q_io [[buffer(2)]],
    device half *kv_cache [[buffer(3)]],
    constant Params &p [[buffer(4)]],
    uint3 wg [[threadgroup_position_in_grid]],
    uint pair [[thread_index_in_threadgroup]]
) {
    uint h = p.p0, kv = p.p1, dim = p.p2, base_pos = p.p3, limit = p.p4;
    uint tok = wg.y, half_d = dim >> 1u;
    if (pair >= half_d) return;
    float angle = float(base_pos + tok) / freqs[pair];
    float s = sin(angle), c = cos(angle);
    uint heads = h / dim, kv_heads = kv / dim, head = wg.x;
    if (head < heads) {
        uint base = tok * h + head * dim;
        float a = q_io[base + pair], b = q_io[base + half_d + pair];
        q_io[base + pair] = a * c - b * s;
        q_io[base + half_d + pair] = b * c + a * s;
    } else if (head < heads + kv_heads) {
        uint kh = head - heads;
        uint kb = tok * (2u * kv) + kh * dim;
        uint vb = tok * (2u * kv) + kv + kh * dim;
        float ka = kv_in[kb + pair], kbv = kv_in[kb + half_d + pair];
        uint pos = base_pos + tok;
        uint dst = pos * kv + kh * dim;
        uint v_off = limit * kv;
        kv_cache[dst + pair] = half(ka * c - kbv * s);
        kv_cache[dst + half_d + pair] = half(kbv * c + ka * s);
        kv_cache[v_off + dst + pair] = half(kv_in[vb + pair]);
        kv_cache[v_off + dst + half_d + pair] = half(kv_in[vb + half_d + pair]);
    }
}

kernel void gqa_attention(
    device const half *kv_cache [[buffer(0)]],
    device const float *q_buf [[buffer(1)]],
    device float *attn_out [[buffer(2)]],
    constant Params &p [[buffer(3)]],
    uint3 wg [[threadgroup_position_in_grid]],
    uint warp [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float m_sh[8];
    threadgroup float l_sh[8];
    threadgroup float4 o_sh[8 * 32];

    uint h = p.p0, kv = p.p1, dim = p.p2, base_pos = p.p3, limit = p.p4;
    float scale = p.f0;
    uint head = wg.x, tok = wg.y;
    uint seq_len = base_pos + tok + 1u;
    uint kv_head = head / (h / kv);
    uint kv_off = kv_head * dim;
    uint v_base = limit * kv;
    uint q_base = tok * h + head * dim;

    uint d0 = lane * 4u;
    bool valid_d = (d0 < dim);
    float4 qv = valid_d ? *(device const float4 *)(q_buf + q_base + d0) : float4(0.0f);

    float m_w = -1e30f;
    float l_w = 0.0f;
    float4 ov = float4(0.0f);

    for (uint pos = warp; pos < seq_len; pos += 8u) {
        float part = 0.0f;
        if (valid_d) {
            uint k_idx = pos * kv + kv_off + d0;
            half4 kh = *(device const half4 *)(kv_cache + k_idx);
            part = dot(qv, float4(kh));
        }
        float sc = simd_sum(part) * scale;
        float m_new = max(m_w, sc);
        float alpha = exp(m_w - m_new);
        float w = exp(sc - m_new);
        l_w = l_w * alpha + w;
        m_w = m_new;
        if (valid_d) {
            uint v_idx = v_base + pos * kv + kv_off + d0;
            half4 vh = *(device const half4 *)(kv_cache + v_idx);
            ov = fma(float4(vh), w, ov * alpha);
        }
    }

    if (lane == 0u) {
        m_sh[warp] = m_w;
        l_sh[warp] = l_w;
    }
    o_sh[warp * 32u + lane] = ov;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (warp == 0u && valid_d) {
        float m_tot = -1e30f;
        for (uint w = 0u; w < 8u; ++w) {
            if (l_sh[w] > 0.0f) m_tot = max(m_tot, m_sh[w]);
        }
        float l_tot = 0.0f;
        float4 o_tot = float4(0.0f);
        for (uint w = 0u; w < 8u; ++w) {
            if (l_sh[w] > 0.0f) {
                float f = exp(m_sh[w] - m_tot);
                l_tot += l_sh[w] * f;
                o_tot = fma(o_sh[w * 32u + lane], f, o_tot);
            }
        }
        *(device float4 *)(attn_out + q_base + d0) = o_tot / l_tot;
    }
}
