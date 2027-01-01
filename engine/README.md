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
