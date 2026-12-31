"""Measure a dedicated local OpenAI-compatible completions server."""
import argparse
import http.client
import json
import secrets
import statistics
import time


def sample(port, model, prompt, limit, clock=time.perf_counter):
    payload = json.dumps(dict(model=model, prompt=prompt, temperature=0, stream=True,
                              stream_options={"include_usage": True}, max_tokens=limit))
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=120)
    first = last = None
    count = None
    timings = {}
    start = clock()
    try:
        conn.request("POST", "/v1/completions", payload, {"Content-Type": "application/json"})
        response = conn.getresponse()
        if response.status != 200:
            raise RuntimeError(f"Completions server returned HTTP {response.status}")
        while True:
            line = response.readline(1048576)
            if not line:
                raise ValueError("Stream ended before [DONE]")
            if not line.startswith(b"data:"):
                continue
            raw = line[5:].strip()
            if raw == b"[DONE]":
                break
            event = json.loads(raw)
            if "error" in event:
                raise ValueError("Error in completions stream")
            if any(choice.get("text") for choice in event.get("choices", [])):
                last = clock()
                if first is None:
                    first = last
            usage = event.get("usage") or {}
            count = usage.get("completion_tokens", count)
            for field in ("prompt_n", "prompt_ms", "predicted_n", "predicted_ms",
                          "predicted_per_second", "cache_n"):
                value = (event.get("timings") or {}).get(field)
                if isinstance(value, (int, float)):
                    timings[field] = value
        if first is None:
            raise ValueError("No generated text in stream")
        count = count if count is not None else timings.get("predicted_n")
        rate = None
        if last > first and count and count > 1:
            rate = (count - 1) / (last - first)
        return dict(ttft_ms=(first-start)*1000, completion_tokens=count,
                    estimated_decode_tokens_s=rate, llama_timings=timings)
    finally:
        conn.close()


def benchmark(port, model, pairs, limit):
    if not (1 <= port <= 65535 and 1 <= pairs <= 100 and 2 <= limit <= 1024):
        raise ValueError("Invalid port, pair count or generation limit")
    runs = []
    for _ in range(pairs):
        prefix = secrets.token_hex(12) + "\n" + (
            "A lab team measured current at three voltages and checked for linearity.\n" * 64)
        pair = {}
        for kind, variant in (("cold_prefix", "A"), ("repeated_prefix", "B")):
            prompt = prefix + f"Version {variant}. Write detailed instructions for repeating this lab.\n"
            pair[kind] = sample(port, model, prompt, limit)
        runs.append(pair)
    medians = {}
    for kind in runs[0]:
        medians[kind] = {}
        for metric in ("ttft_ms", "estimated_decode_tokens_s"):
            values = [run[kind][metric] for run in runs if run[kind][metric] is not None]
            medians[kind][metric] = statistics.median(values) if values else None
    return dict(model=model, pairs=pairs, max_tokens=limit, medians=medians, runs=runs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--pairs", type=int, default=5)
    parser.add_argument("--max-tokens", type=int, default=96)
    args = parser.parse_args()
    print(json.dumps(benchmark(args.port, args.model, args.pairs, args.max_tokens),
                     indent=2, allow_nan=False))
