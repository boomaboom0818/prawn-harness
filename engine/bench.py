"""Bounded synthetic projection benchmark. No network or model downloads."""
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile
import time

import numpy as np
import psutil
from reference import config


def make_model(root):
    cfg = dict(config, hidden_size=2048, intermediate_size=6144, head_dim=128,
               num_attention_heads=16, vocab_size=4096, num_hidden_layers=1)
    (root / "config.json").write_text(json.dumps(cfg))
    shapes = {"model.embed_tokens": (4096, 2048), "lm_head": (4096, 2048),
              "model.norm": (2048,)}
    prefix = "model.layers.0."
    for norm in ("input_layernorm", "post_attention_layernorm"):
        shapes[prefix + norm] = (2048,)
    for key in "qkvo":
        shapes[prefix + f"self_attn.{key}_proj"] = (256 if key in "kv" else 2048, 2048)
    for key in ("up", "gate", "down"):
        shapes[prefix + f"mlp.{key}_proj"] = (2048, 6144) if key == "down" else (6144, 2048)
    header = {}
    offset = 0
    for name, shape in shapes.items():
        end = offset + 2 * int(np.prod(shape))
        header[name + ".weight"] = dict(dtype="BF16", shape=shape, data_offsets=[offset, end])
        offset = end
    meta = json.dumps(header).encode()
    meta += b" " * (-len(meta) % 8)
    rng = np.random.default_rng(42)
    with (root / "model.safetensors").open("wb") as f:
        f.write(len(meta).to_bytes(8, "little") + meta)
        for shape in shapes.values():
            for _ in range(shape[0] // 256 if len(shape) == 2 else 1):
                x = (rng.standard_normal((256, shape[1]), dtype=np.float32) * .02
                     if len(shape) == 2 else np.ones(shape, dtype=np.float32))
                f.write((x.view("<u4") >> 16).astype("<u2").tobytes())


def run(binary, root):
    start = time.perf_counter()
    with psutil.Popen([str(Path(binary).resolve()), str(root), "9", *map(str, range(8))],
                      stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                      env=dict(os.environ, PRAWN_TIMING="1"), text=True) as proc:
        peak = cpu = 0
        while proc.poll() is None:
            try:
                peak = max(peak, proc.memory_info().rss)
                times = proc.cpu_times()
                cpu = max(cpu, times.user + times.system)
            except psutil.NoSuchProcess:
                break
            time.sleep(.005)
        out, err = proc.communicate()
        if proc.returncode or len(out.split()) != 9:
            raise RuntimeError(err)
        return out, dict(wall_s=time.perf_counter()-start, sampled_cpu_s=cpu,
                         sampled_peak_mib=peak/2**20, **json.loads(err or "{}"))


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        make_model(Path(tmp))
        expected = None
        for binary in sys.argv[1:]:
            samples = []
            for _ in range(3):
                output, stats = run(binary, tmp)
                if expected is not None and output != expected:
                    raise ValueError("greedy output changed")
                expected = output
                samples.append(stats)
            print(binary, {k: round(statistics.median(s[k] for s in samples), 3)
                           for k in samples[0]})
