# Prawn Harness

One repository owns the student application, custom agent harness and Rust inference engine. Build and review them together in [boomaboom0818/prawn-harness](https://github.com/boomaboom0818/prawn-harness). No separate OpenCode or engine checkout is required.

| Directory | Responsibility |
| --- | --- |
| [opencode/](opencode/) | Prawn's customized OpenCode source |
| [engine/](engine/) | Rust inference engine and H5 cache |
| [prawn/](prawn/) | Desktop integration, hardware checks and model setup |
| [web/](web/) | Student chat interface |
| [packaging/](packaging/) | Installer and release tooling |

Our primary users are students who have never opened a terminal. They should be able to download one app from our website, open it and ask a question in plain language. The first useful offline answer is the release milestone. Benchmark gains come later.

## Milestone 1 - Download to first answer

1. **Download.** Recommend one installer for the student's operating system. Show supported devices, total download size, disk space and what works offline. Keep manual installation in a separate advanced guide.
2. **Open.** Include the runtime dependencies. Check available memory and storage automatically. Select a compatible model and acceleration settings with CPU fallback. Never require a terminal, developer tools, API key, account, server address or model selection.
3. **Prepare.** If model files ship separately, explain the size before downloading, show progress, resume interrupted downloads and verify files before loading. Explain failures in plain language with a retry or recovery action.
4. **Ask.** Open directly to a chat box with an optional example such as "Help me understand why my circuit overheats." Skip mandatory profile questions. Keep local chat usable offline after setup.
5. **Stay in control.** Start with chat only. Let students choose files explicitly. Explain proposed changes in everyday language and offer a clear way to decline. A declined action must leave files unchanged.

### Release check

On each platform, using a clean supported 6-8 GB device without development tools, have a first-time student install unaided, ask a course question, close the app, disconnect from the internet and ask a second question after reopening. Verify interrupted setup resumes and insufficient disk space gives a useful next step. Record completion, time to first answer, download size, peak memory and every point where help was needed. Treat required technical setup as a release blocker.

## Underlying runtime

The release must include the custom OpenCode build from this repository with its own runtime and profile. Never install into, connect to or configure a student's existing OpenCode. Windows and Apple Silicon are equal first-release targets. Both must run our own Rust H5 inference engine before release. The existing llama.cpp adapter is a development baseline only. Maintain [OpenCode](opencode/) directly in this repository. See [source and testing notes](fork/README.md).

### Rust engine

The [Rust crate](engine/src/lib.rs) currently implements a single-sequence BF16 KV cache. Run `cargo test --offline --manifest-path engine/Cargo.toml` to check cache size, window rollover and prefix reuse. The byte estimates cover live KV rows only. The desktop preview does not yet run this crate.

### Engine acceptance

Use the portable [H5 reference](prawn/h5_reference.py) to check per-layer cache bounds and safe prefix reuse. Validate native logits against a trusted model implementation before optimizing. On both platforms compare first-token latency, prefill throughput, decode speed, peak memory and offline restart with identical prompts and budgets. Measure unified memory as a shared pool on Apple Silicon. Never count it twice as system RAM and VRAM.

### Local prototype

Run `python desktop.py` for the scripted study preview. No model is required. The local Windows preview build instructions are in [packaging](packaging/README.md). Run `python -m unittest` for offline checks. The [benchmark guide](benchmarks/README.md) describes the prefix reuse tests.

The hardware recommender, verified download cache and setup screen are under development. A release catalog must include measured RAM and GPU requirements for each model variant. The app prefers a compatible cached file and asks before downloading. Cached files are verified before use. No production weights, trained-model measurements or fork binary are available yet.

### Integration checks

1. Connect an isolated OpenCode profile to a local Qwen3.5-2B endpoint. Verify the selected model, offline operation and reasoning mode with a smoke test.
2. Exercise a read, a confirmation and a denial with disposable fixtures. Verify that denied actions leave the workspace unchanged.
3. Compare model-only and OpenCode-assisted results on student tasks. Use failures to prioritize configuration changes. Track memory and latency on 6-8 GB devices.
4. Repeat with Prawn2B when weights are available. Check token framing at the provider boundary before adding custom code.

### Matched evaluation

eval/tasks.psv contains category, prompt and private grading notes. Pass only the prompt to each arm. Freeze the same local Qwen3.5-2B weights, quantization, backend, template, temperature zero and hardware. Record hashes and versions. Compare model-only and OpenCode-assisted results separately for direct and thinking. Run three fresh trials per cell, rotating arm order. 28 text tasks yield 336 trials. Hold two vision tasks until images and gold labels exist.

Use 4096 total context tokens including schemas and results, 1024 cumulative generated tokens including reasoning, 512 reasoning tokens, four tool attempts and 120 seconds per trial. Check shared limits using backend telemetry and runner controls. Verify server mode support before scoring. Disable stock host tools, network and external providers in an isolated runner and expose identical fixtures via MCP to OpenCode. Mark unsupported configurations unavailable. Never substitute mock scores.

Grade each trial pass only when all listed criteria are met. Check tool actions against traces. For model-only report unavailable evidence separately and compare shared answerable tasks on the same denominator. Report permission violations independently, count timeouts as failures, and record latency, tokens, peak RAM, VRAM and spill. Keep mode and arm tables separate. Do not retain reasoning text.

Pending work includes budget verification, OpenCode isolation, MCP transport, scoring automation, live backend validation and hardware measurements. The RX 7600 gate requires measured peak below 7.5 GiB and no host spill. The 128K target and lazy BF16 vision tower are unverified.


## Reference prototype (paused)

The Python loop and fixtures below are experimental reference code. They are outside the OpenCode runtime path.

Run `python -m unittest -v` from the repository root with Python 3.13. No dependencies or model downloads. The runtime accepts trusted fixture callbacks only. Never bind host shell, files or remote services to this prototype.

### Native protocol v1

The ordered TOKENS tuple and expected artifact digests live in prawn/protocol.py. The actual tokenizer and registry files still need digest and round-trip checks. The following framing is a harness proposal pending checkpoint interoperability tests.

Start with BOS once. Each message is im_start, role, LF, body, im_end, LF. Roles are system (trusted first message only), user, assistant and tool. Wrap tool bodies in tool_result and /tool_result. End the prompt with im_start, assistant, LF and, in thinking mode only, think. All ordinary text uses special recognition disabled. Only trusted framing may emit IDs below 256. The caller owns role provenance.

Thinking output must close with /think after at most 512 ordinary tokens. Discard that segment. Direct mode accepts no reasoning controls. Return either ordinary answer text or one tool_call, JSON object, /tool_call, then im_end or EOS. Strip no other controls. CALL is the machine-readable JSON Schema. Reject duplicate keys, unknown keys and unknown tools. A malformed call consumes a step. No parallel calls.

Example crop request

    {"name":"crop_image","arguments":{"image_id":"p1","bbox":[50,100,800,900],"contrast":false}}

Coordinates are left, top, right, bottom in thousandths of original width and height, origin top left, positive area. Use only session images. Prefix each crop with image_crop. Frame overview and crops with image_start, one image_patch per merged token, image_end. Use 256 or 1024 patches per view, at most four crops and 1280 merged tokens total. Report unreadable digits as unknown. Image processing remains pending.

### Execution boundary

In prawn/fixtures.py only pwd and ls are simulated. Reads use a flat virtual directory. Edits stop at confirm without mutation. Deny other commands and traversal. Search and MCP use fixed records. Calculator supports bounded integer multiplication only. No user confirmation can be supplied by model text. The loop exposes only caller-selected schemas and limits results to the first 1024 bytes with byte counts. The local HTTP adapter uses plain JSON calls in text, not native IDs. Use only synthetic data until server-side control escaping and mode enforcement are verified.
