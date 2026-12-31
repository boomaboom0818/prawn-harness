# Prefix reuse benchmark

Run from the repository root with Python 3.10+ and a dedicated, preloaded, single-slot inference server on 127.0.0.1. Use a local model with no upstream forwarding. The server must support streaming POST /v1/completions, include_usage, and a final [DONE]. Avoid the desktop app's production port. No model or runtime is installed by this script.

    python -m unittest benchmarks.test_prefix
    python -m benchmarks.prefix --port 8123 --model local-test --pairs 5 --max-tokens 96 > results.json

Each pair starts with a fresh random prefix followed by a fixed lab passage. The second prompt changes only a short suffix. Cold refers to prefix reuse, excluding model startup if the server has been warmed first. Reuse depends on server settings. Check prompt_n, cache_n and prompt_ms where available before attributing a difference to caching.

TTFT measures request start through first nonempty streamed text. Client decode speed estimates (generated tokens minus one) divided by time between first and last text events. Chunk batching, hidden tokens and stop tokens can skew it. Missing counts or a single text event yield null. Compare server predicted_per_second when available. JSON reports individual pairs and medians.

## Future engine comparison

1. Capture a baseline per device with the current local engine, then try a separate optimized backend through the same loopback contract. On Apple Silicon test Metal and an MLX candidate. On Windows compare CPU and supported GPU acceleration such as Vulkan on Radeon. Keep CPU fallback available.
2. Record exact engine builds, hardware, OS, model digest, quantization, context, cache policy and power settings. Match weights, tokenization and generation limits. Flag conversions or quantization differences as separate experiments.
3. Warm each engine independently. Alternate engine order across runs. Repeat with prefix caching enabled and disabled when supported. Capture peak process memory, GPU allocation and host spill separately. Test clean startup and offline operation outside this benchmark.
4. Require equivalent student-task accuracy and stable operation within the device memory budget before selecting a faster engine. Keep model provisioning and the OpenCode integration independent of backend choice.
