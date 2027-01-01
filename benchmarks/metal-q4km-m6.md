# Apple Silicon Metal Q4KM Benchmark Report (Apple M6)

Exported from isolated, zero-install tests on **Chaeyun's Mac Mini** (`Mac18,5`, Apple M6, 12 logical CPUs, 32 GiB unified memory, macOS). All runs executed inside single-use `/tmp/prawn-metal.*` directories at low priority (`nice -n 15`), without installing packages, cloning repositories, downloading weights, or touching the host's running Splash instance. Every temporary directory was removed and verified empty after each run.

## 1. Hardware & Auto-Setup Verification (`prawn/hardware.py`)

Verified live on Apple M6 (`vm_stat` + `sysctl -n machdep.cpu.brand_string` after fixing `os_proc_available_memory()` returning `0` for non-jetsam macOS processes):

| Budget Mode | Detected GPU | Total RAM | Available RAM | Recommended Backend | CPU Threads | GPU Chunk | Headroom |
|---|---|---:|---:|---|---:|---:|---:|
| `balanced` | `Apple M6 GPU` | 32,768 MiB | 22,979 MiB | **`metal`** | 6 | 32 | 2,048 MiB |
| `quiet` | `Apple M6 GPU` | 32,768 MiB | 22,979 MiB | **`metal`** | 3 | 16 | 2,048 MiB |
| `max` | `Apple M6 GPU` | 32,768 MiB | 22,979 MiB | **`metal`** | 6 | 32 | 1,024 MiB |

## 2. Numerical Parity vs Double-Precision CPU Oracle

All 8 kernel tests passed across Q4K GEMV, Q6K GEMV, `simdgroup_half8x8` MMA GEMM (`batch=7, 19`), and 8-warp coalesced `half4` FlashDecoding GQA attention (`seq_len=1, 37, 513`):

| Kernel | Shape | Max Abs Error | Relative Error | Status |
|---|---|---:|---:|---|
| `gemv_q4k` (128-thread, 4 SIMD-groups) | `64 × 2048, b=1` | `2.997e-7` | `1.566e-7` | PASS |
| `gemm_q4k_mma` (`simdgroup_half8x8`) | `64 × 2048, b=7` | `8.507e-4` | `4.446e-4` | PASS |
| `gemm_q4k_mma` (`simdgroup_half8x8`) | `64 × 2048, b=19` | `9.232e-4` | `3.592e-4` | PASS |
| `gemv_q6k` (128-thread, 4 SIMD-groups) | `64 × 2048, b=1` | `2.084e-6` | `6.429e-8` | PASS |
| `gemm_q6k_mma` (`simdgroup_half8x8`) | `64 × 2048, b=7` | `1.233e-2` | `3.456e-4` | PASS |
| `gemm_q6k_mma` (`simdgroup_half8x8`) | `64 × 2048, b=19` | `1.531e-2` | `4.289e-4` | PASS |
| `gqa_attention` (8-warp coalesced `half4`) | `seq_len=1` | `0.0` | `0.0` | PASS |
| `gqa_attention` (8-warp coalesced `half4`) | `seq_len=37` | `4.366e-8` | — | PASS |
| `gqa_attention` (8-warp coalesced `half4`) | `seq_len=513` | `1.528e-8` | — | PASS |

## 3. Full 42-Layer MiniCPM5-2B Q4KM Throughput Progression (Apple M6)

Exact MiniCPM5-2B dimensions (`L=42, H=2048, M=6144, KV=256, 16 Q / 2 KV heads, head_dim=128, V=130560`, all pages resident in `.storageModeShared` unified memory, physical footprint **`1,513 MiB`**):

| Kernel Version | Key Changes | Prefill 128 (ms / tok/s) | Prefill 512 (ms / tok/s) | Decode @p32 | Decode @p128 | Decode @p512 |
|---|---|---:|---:|---:|---:|---:|
| **v1** | 4-row SIMD-group GEMV + 4×4 scalar GEMM + barrier fix | 386.0 / 331.6 | 1,642.5 / 311.7 | 84.94 tok/s | 80.79 tok/s | 63.40 tok/s |
| **v2** | 8-warp coalesced `half4` FlashDecoding GQA + 1-barrier RMSNorm | 442.8 / 289.1 | 1,799.4 / 284.5 | 87.57 tok/s | 85.91 tok/s | 80.26 tok/s |
| **v3** | `simdgroup_half8x8` MMA 32×16 GEMM + fused `gemv_q4k_swiglu` + 128T GEMV | **181.3 / 706.0** | **752.7 / 680.2** | **89.38 tok/s** | 87.81 tok/s | 81.94 tok/s |
| **v4** | Bank-conflict-free padded MMA + `half4` stores + `K<=8` fast path | 195.1 / 656.2 | 807.9 / 633.7 | **89.35 tok/s** | **87.94 tok/s** | **82.42 tok/s** |

- **Memory bandwidth roofline (single-token decode):** Reading ~1.38 GB of Q4KM weights in `11.19 ms` = **~123 GB/s sustained** (~90–95% of base Apple M6 unified memory bandwidth). Single-token dense decode is physically bandwidth-bound on this chip.
- **Bug caught by M6 hardware:** v1 caught a missing `threadgroup_barrier` / `workgroupBarrier` in tiled `gqa_attention` between reading `red_sh[0]` and overwriting `red_sh[tid]`, which was fixed in both `engine/metal/prawn_q4km.metal` and `engine/src/shaders.wgsl`.

## 4. Multi-Token Speculative Verification Benchmark (Apple M6 v4)

Full 42-layer + full 130,560-vocab `lm_head` parallel verification in a single Metal command buffer (`prefix=128`, 16 averaged iterations):

| Draft Block Size (`K`) | v3 Step Time | v4 Step Time | Effective @ 50% Accept | Effective @ 75% Accept | 100% Accept Ceiling |
|---|---:|---:|---:|---:|---:|
| `K = 4` | 28.78 ms | **20.32 ms** (-29%) | 98.4 tok/s | 147.6 tok/s | 196.8 tok/s |
| `K = 8` | 29.19 ms | **20.88 ms** (-28%) | **191.6 tok/s** | **287.4 tok/s** | **383.1 tok/s** |
| `K = 16` | 30.25 ms | 30.95 ms | **258.5 tok/s** | **387.7 tok/s** | **516.9 tok/s** |

### Why Splash Runs Multiples Faster (and How Prawn Matches It Without Quality Loss)

Inco AI's Splash achieves 200–328+ tok/s on Apple Silicon by pairing Metal matrix kernels with **DFlash 2 block-diffusion speculative decoding** (drafting 8–16 tokens in one pass and verifying them in a single weight read, breaking the `batch=1` memory-bandwidth ceiling with **zero loss** in token distribution).

With Prawn's v4 Metal `simdgroup_half8x8` verifier (`20.9 ms` for `K=8`, `30.9 ms` for `K=16`):
- **Today (zero extra model / zero RAM):** Lossless Suffix-N-Gram (`n=3..5`) speculative decoding is already live in Prawn's GPU engine, delivering **1.94×–2.91×** exact-match speedup on code refactoring and structured edits (verified on AMD RX 7600: `198.5–321.2 tok/s`).
- **Next step for 400–500+ tok/s across all prompts on base M6 (and 800+ on M-Pro/Max):** Pair Prawn's existing multi-token verifier with a lightweight **DFlash / MTP block-diffusion draft head** (~100–150 MB in Q4, ~1 ms draft latency) trained alongside Prawn2B.

## 5. Cleanup Verification Record

All four isolated test runs (`v1`: `/tmp/prawn-metal.uxaDXt`, `v2`: `/tmp/prawn-metal.CxjNqw`, `v3`: `/tmp/prawn-metal.nmDdRM`, `v4`: `/tmp/prawn-metal.jRYuId`) verified:
- `CLEANUP_OK: /tmp/prawn-metal.* removed`
- `NO_PRAWN_METAL_TMP_REMAINING`
- Zero packages installed, zero repos cloned, Splash and `/Users/chaeyunkim/.t3/scratch` completely untouched.
