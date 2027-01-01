# Prawn Engine Q4KM CPU Optimization & Quality Report

Evaluated on provisional **openbmb/MiniCPM5-2B** (42 layers, `H=2048`, `M=6144`, 16 Q heads / 2 KV heads, `vocab=130560`, 2.52B total params / 2.25B active linear params) on **AMD Ryzen 9 9950X** (16C/32T, 32 GiB RAM, Windows 11).

> **Hardware caveat:** Ryzen 9 9950X is a desktop CPU with AVX-512 VNNI. Forced-AVX2 4-thread measurements approximate typical x86-64 laptop SIMD/core constraints, but real 8–16 GB laptop memory bandwidth and Apple Silicon Metal throughput still require native device testing.

## Architecture Changes

- **Shipping quantization (`Q4KM`, `.prawnq` v2, 1,684.9 MiB):**
  - 4-row interleaved `Tile4Q4K` (256-weight super-blocks, 8×32 asymmetric sub-blocks, 8-bit sub-scales/mins, normal-range f16 super-scales, 4.625 bpw) for bulk weights (`q_proj`, `o_proj`, `gate_proj`, `up_proj`, half of `down_proj`).
  - 4-row interleaved `Tile4Q6K` (16-weight sub-blocks, 6-bit symmetric, 6.625 bpw) for sensitive tensors: `lm_head`, fused `k_proj + v_proj`, edge layers (`0, 1, 40, 41`) `q_proj`/`o_proj`, and edge/alternating `down_proj`.
  - Block-32 `Q8_0` embeddings (`embed_tokens`), FP16 KV cache (168 MiB at 4096 context, hardware F16C decode).
  - Offline **activation importance matrix (`imatrix`)** calibration (`--quantize`) using a disjoint general-domain STEM/coding set to minimize diagonal-Hessian output MSE at zero runtime cost.
- **CPU Runtime Optimizations:**
  - Lock-free persistent spin-then-park thread pool (`SeqCst` wakeup fast path; 0% idle CPU).
  - Fused `Q + KV` and fused `gate + up + SiLU` dispatches + residual-accumulating `O` and `down` projections with zero per-step heap allocations.
  - Register-blocked batched GEMM prefill (4×4 AVX-512 VNNI and 2×4 AVX2+FMA with L1 pre-unpacked tiles), parallel batch `Q8K` quantization, parallel F16C/AVX2 GQA attention, and KV prefix cache reuse.

## Speed & Memory Results (MiniCPM5-2B)

| Runtime / Configuration | Load (ms) | Prefill 32 (ms / tok/s) | Prefill 128 (ms / tok/s) | Decode @p32 (tok/s) | Decode @p128 (tok/s) | RSS (MiB) |
|---|---:|---:|---:|---:|---:|---:|
| Prior BF16 baseline | ~4,000 | 2,205 / 11 | — | 9.58 | — | 4,837 |
| Prior Q4_0-64 baseline (4T) | ~4,000 | 1,557 / 21 | 4,641 / 28 | 23.25 | 19.38 | 1,778 |
| `llama.cpp` `b13876` Q4_K_M (4T / 16T) | — | — | 366–155 / 357–827 | 33.64 (4T) / 31.18 (16T) | — | — |
| **`prawn-engine` Q4KM AVX-512 (8T)** | **720** | **111 / 288** | **417 / 307** | **35.12** | **34.88** | **1,730** |
| **`prawn-engine` Q4KM AVX-512 (16T)** | **630** | **100 / 321** | **365 / 351** | **35.37** | **35.13** | **1,730** |
| **`prawn-engine` Q4KM AVX2 (4T laptop sim)** | **654** | **247 / 130** | **964 / 133** | **31.83** | **33.32** | **1,730** |
| **`prawn-engine` Q4KM AVX2 (8T laptop sim)** | **671** | **128 / 250** | **515 / 248** | **35.06** | **33.97** | **1,729** |

## Quality Verification vs BF16 Ground Truth

Full 130,560-vocabulary logit comparison over 211 held-out engineering, physics, circuit analysis, and Python tokens (`engine/quality_bench.py`):

| Variant | Perplexity | KL Mean | KL p95 | KL Max | Logit Cosine | Top-1 Agree | Top-5 Overlap |
|---|---:|---:|---:|---:|---:|---:|---:|
| BF16 reference | 5.2603 | 0.0000 | 0.0000 | 0.0000 | 1.0000 | 100.0% | 100.0% |
| Q4KM (no imatrix, v1) | 5.3218 | 0.0621 | 0.2670 | 0.8044 | 0.9816 | 91.00% | 85.02% |
| **Q4KM + imatrix (v2, shipping)** | **5.5138** | **0.0330** | **0.1370** | **0.2419** | **0.9885** | **91.94%** | **88.63%** |

Adding built-in imatrix calibration reduced mean KL divergence by **47%**, p95 KL by **49%**, and worst-case KL by **3.7×** at identical `.prawnq` size and inference speed.

## Correctness Checks

- `cargo test --offline` (AVX-512 VNNI & `PRAWN_FORCE_AVX2=1`): **8/8 passed** (scalar parity, batched GEMM == single-token GEMV, `.prawnq` roundtrip, KV prefix reuse, H5 cache).
- `python engine/reference.py`: exact BF16 NumPy oracle passed, max absolute error **`5.09e-7`**.
