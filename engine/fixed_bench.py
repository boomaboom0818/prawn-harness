"""Fixed-token CPU benchmark. Same token IDs and cache lengths across precisions."""
import json
from pathlib import Path
import os
import subprocess
import sys
import psutil

binary, folder = sys.argv[1:]
for mode, threads in [("q4", 4), ("bf16", 8), ("q4", 2), ("q4", 8)]:
    env = dict(os.environ, RAYON_NUM_THREADS=str(threads))
    env.pop("PRAWN_BF16", None)
    if mode == "bf16":
        env["PRAWN_BF16"] = "1"
    with subprocess.Popen([str(Path(binary).resolve()), "--bench", folder], env=env,
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE) as p:
        proc = psutil.Process(p.pid)
        for prefix in (32, 128, 32):
            p.stdin.write(f"{prefix}\n".encode())
            p.stdin.flush()
            result = json.loads(p.stdout.readline())
            memory = proc.memory_info()
            print(json.dumps(dict(mode=mode, threads=threads, prefix=prefix,
                                  peak_mib=round(getattr(memory, "peak_wset", memory.rss)/2**20),
                                  **result)), flush=True)
        p.stdin.close()
    if p.returncode:
        raise RuntimeError(p.returncode)
