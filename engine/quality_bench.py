"""Quantitative BF16 vs Quantized (Q4_K_M / Q5_K_M / Q6_K) quality & accuracy evaluator.

Measures full-vocabulary KL divergence, perplexity delta, top-1 greedy agreement,
cosine similarity of logits, and end-to-end student task correctness on MiniCPM5-2B.
"""
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import numpy as np

PASSAGE = (
    "In structural engineering, thermal expansion occurs whenever a material experiences a change in temperature. "
    "For a steel bridge girder of length L and linear coefficient of thermal expansion alpha = 12e-6 per degree Celsius, "
    "a temperature swing of delta_T = 40 C produces a length change delta_L = alpha * L * delta_T. "
    "If L = 120 meters, then delta_L = 0.0576 meters, or 57.6 millimeters. "
    "Without expansion joints, constrained thermal strain induces axial stress sigma = E * alpha * delta_T. "
    "In Python, we can compute this cleanly:\n"
    "```python\n"
    "def thermal_expansion(length_m: float, delta_t_c: float, alpha: float = 12e-6) -> float:\n"
    "    return alpha * length_m * delta_t_c\n"
    "```\n"
    "Similarly, in circuit analysis, Ohm's law relates voltage V, current I, and resistance R as V = I * R, "
    "and electrical power dissipated in a resistor is P = I**2 * R = V**2 / R."
)

QUESTIONS = [
    ("arith", "What is 7 times 8? Reply only with the number.", lambda t: "56" in t.strip()),
    ("algebra", "Solve 3x + 7 = 22 for x. Reply with the final value of x.", lambda t: "5" in t),
    ("physics", "A 12V battery drives a 4-ohm resistor. What is the current in amperes? Reply concisely.", lambda t: "3" in t),
    ("calculus", "What is the derivative of x^3 + 2x with respect to x? Reply concisely.", lambda t: "3x^2 + 2" in t or "3x² + 2" in t or "3*x^2 + 2" in t),
    ("code", "Write a short Python function to find the largest number in a nonempty list.", lambda t: "def " in t and "return" in t),
    ("bridge", "In three sentences, explain why a bridge needs expansion joints.", lambda t: "expan" in t.lower() and ("temp" in t.lower() or "heat" in t.lower())),
]


def run_eval_logits(binary, model_path, extra_env, dump_path):
    env = dict(os.environ, **extra_env)
    with subprocess.Popen(
        [str(binary), "--eval-logits", str(model_path)],
        env=env,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    ) as proc:
        req = json.dumps({"text": PASSAGE, "dump_logits": str(dump_path)}) + "\n"
        out, err = proc.communicate(req.encode(), timeout=600)
        if proc.returncode != 0:
            raise RuntimeError(f"eval-logits failed ({proc.returncode}): {err.decode(errors='replace')}")
        return json.loads(out.decode().splitlines()[0])


def run_questions(binary, model_path, extra_env):
    env = dict(os.environ, **extra_env)
    answers = {}
    with subprocess.Popen(
        [str(binary), "--worker", str(model_path)],
        env=env,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    ) as proc:
        for name, q, check in QUESTIONS:
            prompt = f"<|im_start|>user\n{q}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
            proc.stdin.write((json.dumps({"prompt": prompt, "max_tokens": 160, "reset": True}) + "\n").encode())
            proc.stdin.flush()
            res = json.loads(proc.stdout.readline().decode())
            text = res["text"]
            answers[name] = {
                "passed": bool(check(text)),
                "text": text,
                "decode_tps": round(1000.0 * max(1, res["completion_tokens"] - 1) / max(1, res["decode_ms"]), 2),
                "prefill_ms": res["prefill_ms"],
            }
        proc.stdin.close()
        proc.wait(timeout=30)
    return answers


def compare_logits(ref_path, cand_path, n_tokens, vocab):
    ref = np.memmap(ref_path, dtype="<f4", mode="r", shape=(n_tokens, vocab))
    cand = np.memmap(cand_path, dtype="<f4", mode="r", shape=(n_tokens, vocab))
    kls = []
    cosines = []
    top1_match = 0
    top5_overlap = 0
    for i in range(n_tokens):
        r = ref[i].astype(np.float64)
        c = cand[i].astype(np.float64)
        r_max = r.max()
        c_max = c.max()
        log_p = (r - r_max) - math.log(np.exp(r - r_max).sum())
        log_q = (c - c_max) - math.log(np.exp(c - c_max).sum())
        p = np.exp(log_p)
        kl = float(np.sum(p * (log_p - log_q)))
        kls.append(max(0.0, kl))
        cos = float(np.dot(r, c) / (np.linalg.norm(r) * np.linalg.norm(c) + 1e-12))
        cosines.append(cos)
        if int(r.argmax()) == int(c.argmax()):
            top1_match += 1
        r_top5 = set(np.argpartition(r, -5)[-5:].tolist())
        c_top5 = set(np.argpartition(c, -5)[-5:].tolist())
        top5_overlap += len(r_top5 & c_top5) / 5.0
    return {
        "kl_mean": round(float(np.mean(kls)), 6),
        "kl_p95": round(float(np.percentile(kls, 95)), 6),
        "kl_max": round(float(np.max(kls)), 6),
        "logit_cos_mean": round(float(np.mean(cosines)), 6),
        "top1_agree_pct": round(100.0 * top1_match / n_tokens, 2),
        "top5_overlap_pct": round(100.0 * top5_overlap / n_tokens, 2),
    }


def main():
    binary = Path(sys.argv[1]).resolve()
    model_dir = Path(sys.argv[2]).resolve()
    profiles = sys.argv[3:] or ["q4km", "q5km", "q6k"]

    with tempfile.TemporaryDirectory(prefix="prawn-qual-") as tmp:
        tmp = Path(tmp)
        ref_bin = tmp / "bf16.f32"
        print("Running BF16 reference...", flush=True)
        bf16_meta = run_eval_logits(binary, model_dir, {"PRAWN_BF16": "1"}, ref_bin)
        bf16_qa = run_questions(binary, model_dir, {"PRAWN_BF16": "1"})
        n_tokens = bf16_meta["tokens"]
        vocab = bf16_meta["vocab"]
        report = {
            "tokens": n_tokens,
            "bf16": {
                "ppl": round(bf16_meta["ppl"], 5),
                "mean_nll": round(bf16_meta["mean_nll"], 6),
                "qa_passed": f"{sum(v['passed'] for v in bf16_qa.values())}/{len(QUESTIONS)}",
            },
            "profiles": {},
        }
        print("BF16:", json.dumps(report["bf16"]), flush=True)

        for prof in profiles:
            prawnq = model_dir / f"model-{prof}.prawnq"
            env = {"PRAWN_QUANT_FILE": str(prawnq)} if prawnq.is_file() else {"PRAWN_QUANT": prof}
            cand_bin = tmp / f"{prof}.f32"
            print(f"Running {prof}...", flush=True)
            meta = run_eval_logits(binary, model_dir, env, cand_bin)
            qa = run_questions(binary, model_dir, env)
            metrics = compare_logits(ref_bin, cand_bin, n_tokens, vocab)
            entry = {
                "ppl": round(meta["ppl"], 5),
                "delta_ppl": round(meta["ppl"] - bf16_meta["ppl"], 5),
                "delta_ppl_pct": round(100.0 * (meta["ppl"] - bf16_meta["ppl"]) / bf16_meta["ppl"], 3),
                "load_ms": meta["load_ms"],
                "qa_passed": f"{sum(v['passed'] for v in qa.values())}/{len(QUESTIONS)}",
                "qa_details": {k: {"passed": v["passed"], "decode_tps": v["decode_tps"]} for k, v in qa.items()},
                **metrics,
            }
            report["profiles"][prof] = entry
            print(prof, json.dumps(entry), flush=True)

        print("\n=== SUMMARY ===")
        print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
