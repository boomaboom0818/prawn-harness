#include <metal_stdlib>
using namespace metal;

// One SIMD group per output row. Keep BF16 weights packed in shared memory.
// Each lane keeps an independent sum for each prompt token.
template <uint Tokens>
inline void project(device const ushort *weights, device const float *input,
                    device float *output, uint2 size, uint row, uint lane, uint width) {
    float sums[Tokens] = {};
    for (uint col = lane; col < size.x; col += width) {
        float w = as_type<float>(uint(weights[row * size.x + col]) << 16);
        for (uint t = 0; t < Tokens; ++t)
            sums[t] = fma(w, input[t * size.x + col], sums[t]);
    }
    for (uint t = 0; t < Tokens; ++t) {
        float result = simd_sum(sums[t]);
        if (lane == 0) output[t * size.y + row] = result;
    }
}

#define PROJECTION(NAME, COUNT) \
kernel void NAME(device const ushort *weights [[buffer(0)]], \
                 device const float *input [[buffer(1)]], \
                 device float *output [[buffer(2)]], \
                 constant uint2 &size [[buffer(3)]], \
                 uint3 group [[threadgroup_position_in_grid]], \
                 uint lane [[thread_index_in_simdgroup]], \
                 uint width [[threads_per_simdgroup]]) { \
    project<COUNT>(weights, input, output, size, group.x, lane, width); \
}
PROJECTION(decode_one, 1)
PROJECTION(prefill_four, 4)
