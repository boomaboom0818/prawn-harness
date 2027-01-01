"""Independent full-prefix NumPy oracle for the cached Rust CLI."""
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

import numpy as np

config = dict(model_type="llama", hidden_act="silu", hidden_size=16, head_dim=4,
              intermediate_size=24, num_attention_heads=4, num_key_value_heads=2,
              vocab_size=23, max_position_embeddings=64, num_hidden_layers=2,
              rms_norm_eps=1e-6, rope_theta=5000000, tie_word_embeddings=False)


def fixture(directory):
    rng = np.random.default_rng(42)
    weights, header, data = {}, {}, bytearray()

    def add(name, *shape):
        values = rng.normal(int(len(shape) == 1), 0.18, shape)
        bits = (values.astype("<f4").view("<u4") >> 16).astype("<u2")
        weights[name] = (bits.astype("<u4") << 16).view("<f4").astype(float)
        header[name + ".weight"] = dict(dtype="BF16", shape=shape,
                                        data_offsets=[len(data), len(data) + bits.nbytes])
        data.extend(bits.tobytes())

    add("model.embed_tokens", 23, 16)
    add("lm_head", 23, 16)
    add("model.norm", 16)
    for i in range(2):
        prefix = f"model.layers.{i}."
        add(prefix + "input_layernorm", 16)
        add(prefix + "post_attention_layernorm", 16)
        for key in "qkvo":
            add(prefix + f"self_attn.{key}_proj", 8 if key in "kv" else 16, 16)
        for key in ("gate", "up", "down"):
            add(prefix + f"mlp.{key}_proj", *((16, 24) if key == "down" else (24, 16)))
    meta = json.dumps(header).encode()
    meta += b" " * (-len(meta) % 8)
    (directory / "model.safetensors").write_bytes(struct.pack("<Q", len(meta)) + meta + data)
    (directory / "config.json").write_text(json.dumps(config))
    return weights


def reference(w, ids):
    def norm(x, scale):
        return scale * x / np.sqrt(np.mean(x**2, axis=-1, keepdims=True) + 1e-6)

    n = len(ids)
    angles = np.arange(n)[:, None, None] / 5000000 ** np.array([0., .5])

    def rotate(x):
        a, b = np.split(x, 2, axis=-1)
        z = (a + 1j*b) * np.exp(1j*angles)
        return np.concatenate([z.real, z.imag], axis=-1)

    x = w["model.embed_tokens"][ids]
    for i in range(2):
        prefix = f"model.layers.{i}."
        y = norm(x, w[prefix + "input_layernorm"])
        q, k, v = [(y @ w[prefix + f"self_attn.{key}_proj"].T).reshape(n, -1, 4)
                   for key in "qkv"]
        scores = np.einsum("ihd,jhd->hij", rotate(q), rotate(k).repeat(2, axis=1)) / 2
        scores[:, np.triu_indices(n, 1)[0], np.triu_indices(n, 1)[1]] = -np.inf
        p = np.exp(scores - scores.max(-1, keepdims=True))
        a = np.einsum("hij,jhd->ihd", p / p.sum(-1, keepdims=True), v.repeat(2, axis=1))
        x = x + a.reshape(n, 16) @ w[prefix + "self_attn.o_proj"].T
        y = norm(x, w[prefix + "post_attention_layernorm"])
        g = y @ w[prefix + "mlp.gate_proj"].T
        x += (g / (1 + np.exp(-g)) * (y @ w[prefix + "mlp.up_proj"].T)) @ w[prefix + "mlp.down_proj"].T
    return norm(x[-1], w["model.norm"]) @ w["lm_head"].T


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        w = fixture(Path(tmp))
        ids = [3, 7, 1, 9]
        cmd = [str(Path(sys.argv[1]).resolve()), tmp, "8", *map(str, ids)]
        rows = subprocess.check_output(cmd, env=dict(os.environ, PRAWN_TEST_LOGITS="1"), text=True)
        errors = []
        for line in rows.splitlines():
            expected = reference(w, ids)
            actual = np.array(json.loads(line))
            np.testing.assert_allclose(actual, expected, atol=1e-5, rtol=1e-5)
            errors.append(abs(actual - expected).max())
            ids.append(int(expected.argmax()))
        assert len(errors) == 8
        assert list(map(int, subprocess.check_output(cmd).split())) == ids[4:]
        for bad in (cmd + ["23"], [cmd[0], tmp, "65", "0"]):
            assert subprocess.run(bad, capture_output=True).returncode != 0
        print("Greedy IDs", ids[4:], "max absolute error", max(errors))

