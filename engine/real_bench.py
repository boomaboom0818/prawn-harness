"""Run a bounded real-checkpoint timing test without fetching weights."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import psutil

binary, weights = sys.argv[1:]
with subprocess.Popen([str(Path(binary).resolve()), "--worker", weights],
                      env=dict(os.environ, RAYON_NUM_THREADS=os.environ.get("RAYON_NUM_THREADS", "4")),
                      stdin=subprocess.PIPE, stdout=subprocess.PIPE) as child:
    proc = psutil.Process(child.pid)
    for question in ("What is 7 times 8? Reply only with the number.",
                     "In three sentences, explain why a bridge needs expansion joints.",
                     "Write a short Python function to find the largest number in a nonempty list."):
        start = time.monotonic()
        prompt = f"<|im_start|>user\n{question}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        child.stdin.write((json.dumps(dict(prompt=prompt, max_tokens=96)) + "\n").encode())
        child.stdin.flush()
        result = json.loads(child.stdout.readline())
        result["wall_s"] = round(time.monotonic()-start, 3)
        result["rss_mib"] = round(proc.memory_info().rss/2**20)
        result["decode_tps"] = round(1000*(result["completion_tokens"]-1)/max(1,result["decode_ms"]), 2)
        print(json.dumps(result), flush=True)
    child.stdin.close()
