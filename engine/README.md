# CPU reference decoder

From this directory run `cargo test`, then `cargo build` and
`python reference.py target/debug/prawn-engine.exe` (omit .exe on macOS).
The oracle needs NumPy. It creates temporary BF16 weights, recomputes causal
attention over each complete prefix, and checks logits and greedy IDs.

Run `prawn-engine MODEL_DIRECTORY COUNT PROMPT_ID ...` for fixed-length
greedy generation. The directory must contain config.json and a single
model.safetensors with standard bias-free Llama BF16 weights, explicit
head_dim, separate output head, SiLU and unscaled split-half RoPE.
Use trusted inputs. This diagnostic CLI reads the whole file into RAM.
It does not tokenize, stop at EOS, serve HTTP or replace the desktop runtime.

For 42 layers, two KV heads and dimension 128, each cached token uses
86,016 bytes of FP32 data (336 MiB at 4096 positions), excluding allocator
overhead. The CLI caps prompt plus output at 4096. This full-attention
cache is separate from the H5 sliding-window implementation.

## Pre-quantized Q4KM workflow (`.prawnq`)

Convert a BF16 SafeTensors checkpoint into a compact, imatrix-calibrated `Q4KM`
binary (~1.68 GB for MiniCPM5-2B, ~630 ms cold load):

```text
prawn-engine --quantize <model_dir> <out.prawnq> --profile q4km
```

Run the interactive JSON worker (auto-loads `model.prawnq` or `model-q4km.prawnq`
if present in `<model_dir>`, otherwise streams BF16 SafeTensors into Q4KM):

```text
prawn-engine --worker <model_dir_or_prawnq>
```

Evaluate full-vocabulary KL divergence, perplexity, and student Q&A against BF16:

```text
python quality_bench.py target/release/prawn-engine.exe ../runtime/minicpm q4km
```

See [benchmarks/q4km-report.md](../benchmarks/q4km-report.md) for measured
AVX-512, AVX2, `llama.cpp` comparison, and BF16-vs-Q4KM quality numbers.

## Local validation

Run `cargo build --release` and `python bench.py target/release/prawn-engine.exe`
(omit .exe on macOS). Requires NumPy and psutil. The script accepts several
binaries and checks generated IDs across all runs. It measures medians of
three fresh processes using a temporary synthetic 2048-wide, one-layer
model with 4096 vocabulary entries. Eight prompt tokens yield nine IDs
(first from prefill, eight from decode). CPU time and resident memory are
sampled every 5 ms. These measurements cannot predict full-model throughput.

## Apple Silicon projection experiment

From engine/ on a Mac with Xcode command line tools run
`xcrun swiftc -O metal/check.swift -o /tmp/prawn-metal-check && /tmp/prawn-metal-check`.
The test compiles the shader at runtime and checks every row against a
double-precision CPU calculation. It covers one-token decode and four-token
prefill, including a non-aligned input width. Swift is only the test runner.
The Rust decoder does not yet dispatch Metal. No weights or downloads needed.

The separate paths were inspired by [Splash decode](https://github.com/incoai/splash/blob/0f6074d4fb75d46f692ba410fe993916ae7b6cec/runtime/metal/kernels/decode/linear_gguf_column.metal)
and [chunked prefill](https://github.com/incoai/splash/blob/0f6074d4fb75d46f692ba410fe993916ae7b6cec/runtime/metal/kernels/prefill/chunk_attention.metal).
Prawn tests BF16 dense projections with one SIMD group per row.
