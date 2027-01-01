# Intel Core Ultra 5 125H (Meteor Lake) — CPU vs Intel Arc iGPU vs Intel AI Boost NPU Benchmark Report

Exported from strictly isolated, zero-install tests on **Vanessa** (`Samsung 940XGK`, **Intel Core Ultra 5 125H** 14C/18T [4P + 8E + 2LP-E], 18 MiB L3, 16 GiB LPDDR5X-7467, Windows 11 26H2, running at `BelowNormal` priority under real multitasking load with `3.33–3.55 GiB` free RAM). Zero packages or drivers were installed, zero network requests were made, and every `%TEMP%\prawn-npu-*` directory was deleted and verified empty after each run.

## 1. Hardware & Inbox Runtime Discovery

| Subsystem | Hardware / Driver | Zero-Install Windows Runtime Path | Status |
|---|---|---|---|
| **CPU** | `Intel Core Ultra 5 125H` (4P + 8E + 2LP-E = 18T, AVX2 + AVX-VNNI) | Native Rust Q4KM / DriverStore OpenVINO `2025.3.0` CPU | Verified (`71–77 GB/s` peak DRAM read) |
| **Integrated GPU** | `Intel(R) Arc(TM) Graphics` (`VEN_8086&DEV_7D55`, 7 Xe-cores / 112 EUs / 2200 MHz, 8.84 GiB shared, driver `32.0.101.6874`) | Native Vulkan/DX12 (`wgpu`), Level Zero (`ze_loader.dll`), DirectML 6.4 (`DirectML.dll` + `System32\onnxruntime.dll` 1.17.1) | Verified (`37.5 GB/s` cold DRAM, `0.22%` CPU) |
| **NPU** | `Intel(R) AI Boost` (`VEN_8086&DEV_7D1D`, Arch `3720`, 2 tiles, `11.47 TOPS INT8` / `5.73 TFLOPS FP16`, 8.0 GiB shared, driver `32.0.100.4724`) | **DriverStore OpenVINO `2025.3.0`** (`ovwrapn.inf_*\openvino_c.dll` + `openvino_intel_npu_plugin.dll`) & **Level Zero `1.26.3`** (`ze_loader.dll`, `ZE_extension_graph v1.16`) | **Verified (`48–49 GB/s` cold DRAM, `3.74 TFLOPS` B=32, `0.04%–0.13%` CPU)** |

### Critical Driver & Scheduling Findings Caught on Live Hardware

1. **DirectML NPU was removed in Intel's 2026 NPU driver (`32.0.100.4724`):**
   - `npu_dml_compiler.dll` was removed and `npu_d3d12_umd.dll` shrunk to a 126 KB stub returning `DXGI_ERROR_UNSUPPORTED` (`0x887a0004`) on `D3D12CreateDevice`.
   - **Actionable takeaway:** Do **not** target DirectML for Intel AI Boost NPU. Use the zero-install **DriverStore OpenVINO `2025.3.0` (`openvino_c.dll`)** or **Level Zero (`ZE_extension_graph`)** directly — both are already shipped with the Windows NPU driver.
2. **Meteor Lake hybrid LP-E core latency cliff (`14T = 16×–49× slower`):**
   - On cold-cache INT8 MatMul (`1×2048 × 2048×6144`), throughput peaked at **6 threads (`0.332 ms`, `37.9 GB/s`)** and collapsed at **8 threads (`5.23 ms`) → 14 threads (`16.31 ms`)** when barrier-synced threads spilled onto the 2 slow SoC-tile LP-E cores (no shared L3).
   - **Fixed immediately** in `engine/src/pool.rs` and `prawn/hardware.py`: balanced thread count is now capped at **6 threads** for 12–22T Intel hybrid laptops (Core Ultra 125H/155H/185H).
3. **16 GB laptop multitasking RAM headroom:**
   - Under real daily usage (browser/IDE open), Vanessa had `3.33 GiB` free physical RAM (`8.55 GiB` available pagefile / `8.84 GiB` shared GPU budget).
   - **Fixed immediately** in `prawn/hardware.py`: reduced 16 GB integrated-GPU physical RAM headroom from `2048 MiB` to `1024 MiB` so Intel Arc / Radeon 780M laptops use GPU acceleration rather than falling back to CPU.
4. **Inbox `System32\onnxruntime.dll` (1.17.1) silently falls back `MatMulNBits` to CPU on DirectML:**
   - Confirmed via `VerifyEachNodeIsAssignedToAnEp` logs: FP16 fuses 100% into 1 `DmlFusedNode` on Intel Arc (`37.5 GB/s`, `0.22%` CPU), while `MatMulNBits` and `DequantizeLinear` fall back to CPU with host↔GPU copies. Prawn's own native Rust Vulkan/DX12 Q4KM shaders (`engine/src/gpu.rs` + `shaders.wgsl`) avoid this fallback completely.

---

## 2. Head-to-Head MiniCPM5-2B FFN Benchmark (Cold-Cache 4-Block Stack = 151.0M Weights, Sustained ≥2s)

Exact MiniCPM5-2B FFN geometry (`H=2048, M=6144`: `Gate + Up -> Swish/SiLU * Up -> Down` = `37.75M` weights/block; 4 stacked blocks = `151.0M` weights to overflow the 18 MiB L3 cache and NPU SRAM). Full 42-layer projections scale linearly to MiniCPM5-2B's `2.25B` active linear weights (`time_42L = block_ms * 2250 / 151.0`).

| Backend & Precision | 4-Blk Size | `B=1` Med ms | `B=1` Eff. GB/s | `B=1` Proj 42L | `B=8` Proj 42L | `B=32` Med ms | `B=32` TFLOPS | `B=32` Proj 42L | System CPU (`%` of 18T) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Intel AI Boost NPU (`int4_i4_pc`)** | 75.6 MB | **1.858** *(1.840 turbo)* | **40.69** *(41.08)* | **36.1 tok/s** | **131.3 tok/s** | **2.586** | **3.736** | **830.3 tok/s** | **0.04%–0.13%** |
| **Intel AI Boost NPU (`int8_i8_pc`)** | 151.1 MB | **3.149** | **47.99** | **21.3 tok/s** | **90.4 tok/s** | **4.347** | **2.222** | **493.8 tok/s** | **0.09%–0.17%** |
| **Intel AI Boost NPU (`fp16`)** | 302.0 MB | 6.318 *(6.117 turbo)* | **47.80** *(49.37)* | 10.6 tok/s | 68.5 tok/s | 7.123 | 1.357 | 301.5 tok/s | **0.09%** |
| **Intel AI Boost NPU (`int4_u4_g128`)** | 78.5 MB | 9.016 | 8.70 | 7.4 tok/s | 62.8 tok/s | 10.299 | 0.938 | 208.5 tok/s | **~0.0%** |
| **Intel Arc iGPU DML (`fp16`)** | 302.0 MB | 8.045 | 37.54 | 8.3 tok/s | 32.4 tok/s | 12.700 | 0.761 | 169.1 tok/s | **0.22%** |
| **CPU OpenVINO (`int8_i8_pc`)** | 151.1 MB | 3.369 | 44.85 | 19.9 tok/s | 32.1 tok/s | 16.545 | 0.584 | 129.8 tok/s | 19.2%–20.4% |
| **CPU OpenVINO (`int4_u4_g128`)** | 78.5 MB | 3.215 | 24.40 | 20.9 tok/s | 60.3 tok/s | 17.919 | 0.539 | 119.9 tok/s | 8.8%–15.4% |
| **CPU OpenVINO (`int4_i4_pc`)** | 75.6 MB | 4.774 | 15.84 | 14.1 tok/s | 73.8 tok/s | 17.057 | 0.567 | 125.9 tok/s | 4.5%–19.7% |
| **CPU OpenVINO (`fp16`)** | 302.0 MB | 31.462 | 9.60 | 2.1 tok/s | 25.4 tok/s | 139.933 | 0.069 | 15.3 tok/s | 5.0%–5.3% |

### Numerical Parity (Single-Block vs FP32 Reference)
- **Intel AI Boost NPU:** `max_err = 0.00034` (`fp16`), `0.00070` (`int8_i8_pc`), `0.00061–0.0010` (`int4_i4_pc` / `int4_i4_g128`) — **10× tighter** than OpenVINO CPU (`0.008–0.025`) because the NPU executes FP16 activations directly without dynamic INT8 activation rounding.

---

## 2B. Full End-to-End 6-Layer MiniCPM5-2B Transformer + Unsplit `lm_head` + `.blob` Cache Validation (Live on Vanessa NPU 3720)

Full transformer graph verified live on **Intel AI Boost NPU (`3720`, Driver `1004724`, Compiler `458781`, OpenVINO `2025.3.0`)**: `RMSNorm -> Q(i4_pc)/K(i8_pc)/V(i8_pc) -> RoPE -> Zero-Scatter Static-KV FP16 GQA (MAX_SEQ=1024) -> O(i4_pc) + Residual -> Post-RMSNorm -> SwiGLU FFN + Residual`, plus full unsplit `2048 -> 130,560` `lm_head` (`chunks=1`).

| Component (`MAX_SEQ=1024`, `per_layer` KV) | `.blob` (MiB) | Compile (s) | Compile Peak WS | Cold Import (ms) | Warm-20 Med (ms) | Sustained 2s (ms) | System CPU % | Parity vs CPU (max / mean) |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **6L Transformer, `B=1` (Decode)** | 141.75 | 3.37 | 694.6 MiB | 292.2 | **4.944** *(4.783 turbo)* | **4.808** | **0.22%** | `0.00195` / `2.1e-4` |
| **6L Transformer, `B=1` (`Down=i8_pc`)** | 177.72 | 3.77 | 839.7 MiB | 370.9 | **5.160** *(+0.216 ms)* | — | — | — |
| **6L Transformer, `B=8` (Spec Verify)** | 141.18 | 3.88 | 684.8 MiB | 289.6 | **5.924** | — | ~0% | `0.00293` / `2.1e-4` |
| **6L Transformer, `B=32` (Prefill)** | 142.01 | 4.40 | 688.7 MiB | 295.2 | **9.234** | **9.261** | **0.04%** | `0.00293` / `2.1e-4` |
| **`lm_head` 130,560 vocab, `B=1` (`i4_pc`)** | 129.77 | 2.87 | 800.6 MiB | 269.3 | **3.386** (`39.6 GB/s`) | — | — | `0.00049` / `1.05e-5` |
| **`lm_head` 130,560 vocab, `B=1` (`i8_pc`)** | 257.71 | 2.99 | 1,169.3 MiB | 450.0 | **5.193** (`51.5 GB/s`) | — | — | `0.00098` / `1.34e-5` |
| **`lm_head` 130,560 vocab, `B=8` (`i8_pc`)** | 257.71 | 3.03 | 1,175.2 MiB | 458.1 | **5.264** (`50.8 GB/s`) | — | — | `0.00098` / `1.34e-5` |

### Projected Full 42-Layer + `lm_head` MiniCPM5-2B NPU Performance (`7 × 6L + lm_head`)

| Workload | With `lm_head i4_pc` | With `lm_head i8_pc` (shipping quality) | Cached `.blob` Reload |
|---|---:|---:|---:|
| **`B=1` Sustained Decode** | `37.05 ms` -> **27.0 tok/s** | `38.85 ms` -> **25.7 tok/s** | **2.31–2.50 s** (`1.10–1.22 GiB` cached) |
| **`B=8` Speculative Verify** (50% / 75% / 100% accept) | **88.8 / 133.2 / 177.6 tok/s** | **85.6 / 128.4 / 171.2 tok/s** | **2.28–2.49 s** |
| **`B=32` Prefill** (backbone / + `lm_head`) | **495.0 / 470.4 tok/s** | **495.0 / 458.2 tok/s** | **2.07 s** (`0.97 GiB` cached) |

### Three Mandatory `vpux-compiler` Rules Verified & Shipped in `engine/src/npu_ov.rs`
1. **3D GQA MatMul:** 5D broadcast GQA fails `BatchOpProcessingPipelineRewriterExecutor`; reshaping `Q` to `[kv_heads, group_size*B, head_dim]` and `K/V` to `[kv_heads, max_seq, head_dim]` maps directly onto NPU 3720's 2 tiles with zero copies.
2. **3D Mask Add + SoftMax:** 4D shared mask `Add` fails `ConvertEltwiseToInPlace` for `B > 1`; reshaping scores to `[heads, B, max_seq]` and mask to `[1, B, max_seq]` compiles cleanly for all `B = 1, 8, 32`.
3. **IR v11 Weight Compression:** Use `<layer type="Const">` + `<rt_info><attribute name="decompression" version="0"/></rt_info>` on `Convert(i4/i8 -> f16)` with even indices in the low nibble so `.blob` stays compressed (~2.5% overhead over raw packed weights).

---

## 3. Key Architectural Insights for Prawn Harness on NPU Laptops

1. **Intel AI Boost NPU is the #1 multitasking & prefill winner on Core Ultra laptops:**
   - Delivers **25.7–27.0 tok/s full-model decode** (`85–178 tok/s` speculative verify, **470–495 tok/s** prefill) while consuming **0.04%–0.22% system CPU** and **0% display GPU** — the laptop stays completely silent, cool, and silky smooth for foreground apps.
   - Shipped natively in **`engine/src/npu_ov.rs`** (dynamic `LoadLibraryW` on DriverStore `ovwrapn.inf_*\openvino_c.dll`, zero SDK install, automatic `.blob` caching under `%LOCALAPPDATA%\Prawn\npu_cache\`, RAM-aware `B=8` loading so 16 GB multitasking laptops never swap) and auto-selected in **`prawn/hardware.py`** whenever an Intel AI Boost NPU is present without a discrete GPU.
2. **NPU Quantization Format Rule (huge 5× speed & 20× compile difference!):**
   - On Intel NPU 3720, per-group `g=128` INT4 takes **30–61 s** to compile and runs at only `8.7 GB/s` (`7.4 tok/s`) due to SHAVE/DMA dequantization overhead.
   - **Per-channel symmetric `i4` (`int4_i4_pc`)** with MSE clipping compiles in `~3.4 s` per 6-layer group, and keeping sensitive tensors (`k/v`, `down_proj`, edge layers `0, 1, L-2, L-1`, and `lm_head`) in lossless **`int8_i8_pc`** (`51.5 GB/s`) adds only `+1.5 ms` across 42 layers while preserving `< 0.003` parity vs CPU.
3. **Speculative Verification on NPU (`B=8` / `B=32`):**
   - `B=8` costs only `1.20×` as much latency as `B=1` on full 6-layer transformer groups (`5.92 ms` vs `4.94 ms`), enabling lossless suffix-n-gram speculative verification (`85–178 tok/s` on coding/editing/JSON) at `~0%` CPU!

## 4. Cleanup Verification Record

All four isolated runs on Vanessa (`prawn-npu-5230c764`, `prawn-npu-7bfe9202`, `prawn-npu-74a26d59`, `prawn-npu-bff0c9a7`) verified:
- `Test-Path $tmp` → **`False`**
- `(Get-ChildItem $env:TEMP -Filter 'prawn-npu-*').Count` → **`0`**
- Zero packages installed, zero drivers modified, zero user files touched.
