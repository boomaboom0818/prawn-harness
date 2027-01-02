# Prawn Harness

One repository owns the Prawn student desktop application, custom single-model agent harness, native Rust multi-backend inference engine, hardware auto-setup, and installers. Everything is developed, tested, and versioned together in [boomaboom0818/prawn-harness](https://github.com/boomaboom0818/prawn-harness).

Prawn is built for students who have never opened a terminal: download one installer, open the app, and ask questions locally and offline—with no API keys, cloud accounts, or manual backend configuration, while keeping foreground apps smooth and responsive.

## Repository Layout

| Directory | Responsibility |
| --- | --- |
| [engine/](engine/) | Native Rust Q4KM inference engine (CPU SIMD, Vulkan/DX12/Metal GPU, Intel AI Boost NPU), lossless GGUF importer, Metal MMA kernels, and H5 KV cache |
| [opencode/](opencode/) | Prawn's customized, single-model derivative of OpenCode v1.4.4 (MIT) |
| [prawn/](prawn/) | Desktop backend bridge, 2025–2026 consumer hardware analyzer, verified 4-bit model setup, and H5 reference |
| [web/](web/) | Student chat desktop interface (`desktop.py` + static frontend) |
| [packaging/](packaging/) | Windows (`PrawnSetup.exe`) and Apple Silicon (`Prawn-arm64.dmg`) packaging and verification scripts |
| [benchmarks/](benchmarks/) | Live hardware benchmark reports and prefix-reuse harness |
| [tests/](tests/) | Offline automated Python test suite |
| [eval/](eval/) | Matched student evaluation task set (`tasks.psv`) |
| [fork/](fork/) | Vendored OpenCode notes and smoke test (`fork/smoke.py`) |

## Core Architecture

### 1. Native Rust Inference Engine (`engine/`)

Built around 4-bit **`Q4_K_M`** weights (`Tile4Q4K` / `Tile4Q6K` 4-row interleaved `.prawnq` v2 layout) with lossless GGUF v3 import (`--import-gguf`, triggered automatically on first run) and offline diagonal-Hessian `imatrix` calibration (`--quantize`).

- **CPU (`engine/src/cpu.rs`, `pool.rs`, `quant.rs`):** AVX-512 VNNI and AVX2+FMA batched GEMM prefill, persistent lock-free spin-then-park thread pool, FP16 KV cache with prefix reuse, and hybrid-CPU core capping (capped at 6 threads on 12–22T Intel Core Ultra laptops to avoid the LP-E core latency cliff).
- **Discrete & Integrated GPUs (`engine/src/gpu.rs`, `shaders.wgsl`):** Single-submit Vulkan / DX12 / Metal compute engine via `wgpu`, 4-way parallel V-accumulation FlashAttention, 4×4 tiled GEMM prefill, VRAM-tiered prefill chunking (`16` / `32` / `64` tokens per submit so desktop rendering stays smooth), and **lossless `K=8` suffix-n-gram speculative decoding** (`verify_argmax` + exact KV rewind, zero extra RAM).
- **Apple Silicon Metal (`engine/metal/prawn_q4km.metal`):** Native `simdgroup_half8x8` MMA GEMM, fused SwiGLU projections, and 8-warp coalesced `half4` FlashDecoding kernels (verified standalone on Apple M6; integration into the Rust binary is in progress).
- **Intel AI Boost NPU (`engine/src/npu_ov.rs`):** Zero-install dynamic loader for Windows DriverStore OpenVINO `2025.3.0` (`ovwrapn.inf_*\openvino_c.dll`), compiling 6-layer IR v11 transformer groups + full unsplit `lm_head` with per-channel `i4_pc` / `i8_pc` weights, persistent `.blob` caching (`%LOCALAPPDATA%\Prawn\npu_cache\`), and RAM-aware `B=8` speculative verification at `<0.3%` system CPU.
- **H5 Cache (`engine/src/lib.rs`, `prawn/h5_reference.py`):** Preserved single-sequence BF16 sliding-window + global KV cache for future H5 weights.

### 2. Automatic Hardware Setup & Multitasking Budgeting (`prawn/hardware.py`)

On first launch, Prawn probes the device and selects the fastest safe backend with automatic fallback (`PRAWN_ALLOW_FALLBACK=1`) while reserving resources so students can keep browsing, taking notes, or coding:

- Runs inference at `BelowNormal` priority (`nice` on macOS/Linux), reserves ≥50% of logical CPU cores in `balanced` mode (`quiet` / `balanced` / `max` profiles), enforces VRAM/RAM headroom, and never double-counts unified memory on Apple Silicon.

| Hardware Segment (2025–2026 Market) | Detection Path | Selected Backend | Status |
| --- | --- | --- | --- |
| **Apple Silicon Macs** (M1–M6, Pro/Max/Ultra) | `sysctl` + `vm_stat` | Metal (`metal`) | Live-verified on Apple M6 |
| **Desktop GPUs** (NVIDIA RTX 30/40/50, AMD RX 7000/9000, Intel Arc) | DXGI + `vulkan-1.dll` | Vulkan (DX12 fallback) | Live-verified on AMD RX 7600 |
| **Mobile Discrete GPUs** (RTX 3050 4 GB / 4050 / 4060 / 5060, RX 7600S) | DXGI + VRAM tiering | Vulkan (16–32 tok chunks) | Auto-selection unit-tested; device run pending |
| **Intel Core Ultra Series 1/2/3** (Meteor/Lunar/Arrow/Panther Lake) | PCI `7D1D/643E/AD1D/B03E` + DriverStore `ovwrapn` + `ze_loader` | **Intel AI Boost NPU** → Arc Vulkan → CPU | Live-verified on Core Ultra 5 125H |
| **AMD Ryzen AI 300/400** (Strix/Krackan/Gorgon Point) | PCI `1502/17F0/17F1` + `amdxdna`/`xrt_core` + RDNA 3.5 iGPU | XDNA2 NPU (when ready) → RDNA 3.5 Vulkan → CPU | Auto-selection unit-tested; XDNA2 hardware pending |
| **Qualcomm Snapdragon X / X2** (Windows on ARM) | ACPI `QCOM0D0A/0FF0/104F` + `QnnHtp.dll` + Adreno | Hexagon NPU (when ready) → Adreno DX12 → ARM64 CPU | Auto-selection unit-tested; hardware pending |
| **CPU-only & 6–8 GB Laptops** | Hybrid core-count + SIMD probe | Q4KM CPU (AVX-512 / AVX2 / NEON) | Live-verified (desktop & 4T AVX2 sim) |

### 3. Custom Single-Model OpenCode Harness (`opencode/`)

Maintained directly in [opencode/](opencode/) from OpenCode v1.4.4 (MIT license preserved; see [fork/README.md](fork/README.md)):

- **Removed:** Multi-provider routing, cloud provider SDKs, API key management, provider auth, model marketplace/discovery, cloud billing, marketing assets, and upstream self-updater (~1,927 unused files removed).
- **Isolated student runtime:** Accepts only local loopback `prawn/prawn2b` with a disposable profile—never installs into, reads from, or modifies a student's existing OpenCode installation. Includes the built-in `calculate` tool, optional local read-only `course_lookup` MCP client (`PRAWN_MCP_PORT`), and usage reporting that separates completed tool calls from failed or denied attempts.
- **Preserved in source:** Terminal UI, GitHub integration, LSP, Git worktrees, multi-agent support, remote server mode, IDE extensions, sync, and plugin infrastructure remain intact for future desktop integration.

### 4. Student App & Provisional 4-Bit Model Preview (`desktop.py`, `prawn/preview.py`)

- Launches with a zero-download offline study demo by default.
- Offers an opt-in, resumable, SHA-256-verified download of the provisional 4-bit checkpoint (**`openbmb/MiniCPM5-2B-GGUF`**, `MiniCPM5-2B-Q4_K_M.gguf`, 1.45 GiB + 9.4 MiB `tokenizer.json`, ~1.57 GB total), which auto-imports into `.prawnq` locally. Weights stay outside the installer and are never redistributed.
- Once our fine-tuned Prawn weights are ready, setup will switch cleanly from the provisional MiniCPM5-2B preview to the fine-tuned 4-bit Prawn checkpoint.

## Measured Performance (Provisional MiniCPM5-2B `Q4_K_M`)

All measurements below were captured on live hardware against provisional `openbmb/MiniCPM5-2B` (42 layers, `H=2048`, `M=6144`, 16 Q / 2 KV heads, 130,560 vocab) with quality verified against the BF16 ground-truth reference:

| Platform & Backend | Decode (`B=1`) | Prefill | Lossless Speculative (`K=8` / `K=16`) | Memory / CPU Footprint | Full Report |
| --- | --- | --- | --- | --- | --- |
| **AMD RX 7600 8 GB** (Vulkan GPU) | **120.0 tok/s** (`p=128`)<br>**104.1 tok/s** (`p=512`) | **642 tok/s** (`p=128`) | **198.5–321.2 tok/s** (100% exact coding/JSON) | ~1.9 GiB VRAM, `636 MiB` RAM, KL `0.0316` | [q4km-report.md](benchmarks/q4km-report.md) |
| **Apple M6 32 GB** (Native Metal MMA) | **89.4 tok/s** (`p=32`)<br>**82.4 tok/s** (`p=512`) | **656–706 tok/s** (`p=128`) | **192–383 tok/s** (`K=8`)<br>**259–517 tok/s** (`K=16`) | `1,513 MiB` unified RAM (~95% BW ceiling) | [metal-q4km-m6.md](benchmarks/metal-q4km-m6.md) |
| **Intel Core Ultra 5 125H** (AI Boost NPU 3720) | **25.7–27.0 tok/s** (sustained 42L + head) | **458–495 tok/s** (`B=32`) | **85.6–177.6 tok/s** (`B=8` verify) | `1.10–1.22 GiB` cached `.blob`, **0.04%–0.22% CPU** | [intel-core-ultra-125h.md](benchmarks/intel-core-ultra-125h.md) |
| **Ryzen 9 9950X** (CPU AVX-512 / 4T AVX2 sim) | **35.4 tok/s** (16T)<br>**31.8–33.3 tok/s** (4T AVX2) | **351 tok/s** (16T)<br>**133 tok/s** (4T AVX2) | — | `1,730 MiB` RSS, KL `0.0330` vs BF16 | [q4km-report.md](benchmarks/q4km-report.md) |

## Quick Start & Verification

### Run the local desktop prototype

```powershell
# Launch the student desktop interface (offline demo works with no weights)
python desktop.py
```

### Run offline tests

```powershell
# Python tests (hardware analyzer, preview downloader, backend isolation, protocol/fixtures)
python -m unittest discover -s tests -v

# Rust inference engine tests (CPU/GPU/NPU quantizers, GGUF importer, KV prefix reuse, H5 cache)
cargo test --offline --manifest-path engine/Cargo.toml
```

### Inspect hardware detection & engine CLI

```powershell
# Inspect auto-detected hardware and recommended backend
python -c "import json; from prawn.hardware import analyze_hardware; print(json.dumps(analyze_hardware(), indent=2))"

# Build the Rust inference binary
cargo build --release --offline --manifest-path engine/Cargo.toml --bin prawn-engine

# Query native adapters / import a Q4_K_M GGUF into .prawnq
.\engine\target\release\prawn-engine.exe --hardware-info
.\engine\target\release\prawn-engine.exe --import-gguf path\to\model-Q4_K_M.gguf path\to\model-q4km.prawnq
```

### Build local installers

See [packaging/README.md](packaging/README.md) for Windows (`PrawnSetup.exe`) and Apple Silicon (`Prawn-arm64.dmg`) build steps, and [benchmarks/README.md](benchmarks/README.md) for prefix-reuse benchmarking.

## Current Status & Remaining Milestones

- **Working today:** Pruned OpenCode harness, Windows preview installer (`PrawnSetup.exe`), 4-bit GGUF preview setup & lossless importer, native Rust CPU/Vulkan/DX12/Intel-NPU engine, multi-platform hardware auto-setup, and standalone Apple Silicon Metal MMA kernels.
- **Next milestones:**
  1. Integrate native Metal MMA kernels (`engine/metal/prawn_q4km.metal`) directly into the Rust engine binary and run native macOS installer/notarization verification.
  2. Swap the provisional MiniCPM5-2B preview for our fine-tuned 4-bit Prawn weights (plus optional EAGLE-3 / MTP speculative draft head feeding our existing `K=8` GPU/Metal/NPU verifier).
  3. Complete live device validation on mobile discrete GPUs, AMD Ryzen AI XDNA2, and Qualcomm Snapdragon X hardware.
  4. Run the matched 30-task student evaluation in [eval/tasks.psv](eval/tasks.psv) (reference protocol and offline fixtures live in [prawn/protocol.py](prawn/protocol.py) and [prawn/fixtures.py](prawn/fixtures.py)).
