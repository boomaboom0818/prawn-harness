"""Private loopback adapter for the provisional MiniCPM text worker."""
import json
import os
from http.server import BaseHTTPRequestHandler, HTTPServer
import secrets
import subprocess
from threading import Thread


def prompt(messages):
    parts = []
    for item in messages:
        role, text = item["role"], item["content"]
        if role not in ("system", "user", "assistant") or not isinstance(text, str):
            raise ValueError("Unsupported message")
        text = text.replace("<|", "< |")
        parts.append(f"<|im_start|>{role}\n{text}<|im_end|>\n")
    return "".join(parts) + "<|im_start|>assistant\n<think>\n\n</think>\n\n"


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        if (self.path != "/v1/chat/completions" or self.headers.get("Origin")
                or self.headers.get("Authorization") != "Bearer " + self.server.key):
            return self.send_error(403)
        try:
            size = int(self.headers["Content-Length"])
            if not 0 < size <= 262144:
                raise ValueError()
            req = json.loads(self.rfile.read(size))
            if req["model"] != "prawn2b" or req.get("stream") is not True:
                raise ValueError()
            job = dict(prompt=prompt(req["messages"]), max_tokens=min(512, int(req.get("max_tokens", 512))))
            child = self.server.child
            child.stdin.write((json.dumps(job) + "\n").encode())
            child.stdin.flush()
            result = json.loads(child.stdout.readline(1048576))
            text = result["text"]
            n, m = result["prompt_tokens"], result["completion_tokens"]
        except (OSError, KeyError, ValueError, TypeError):
            return self.send_error(400)
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        for delta, reason in [({"role":"assistant", "content":text}, None), ({}, result["finish_reason"])]:
            packet = dict(id="prawn", model="prawn2b", created=1, object="chat.completion.chunk",
                          choices=[dict(index=0, delta=delta, finish_reason=reason)])
            if reason:
                packet["usage"] = dict(prompt_tokens=n, completion_tokens=m, total_tokens=n+m)
            self.wfile.write(("data: " + json.dumps(packet) + "\n\n").encode())
        self.wfile.write(b"data: [DONE]\n\n")


class Native(HTTPServer):
    def __init__(self, binary, directory):
        from .hardware import analyze_hardware
        super().__init__(("127.0.0.1", 0), Handler)
        self.key = secrets.token_hex(32)
        self.hardware = analyze_hardware()
        rec = self.hardware["recommended"]
        backend = os.environ.get("PRAWN_BACKEND", rec["backend"])
        if backend == "npu":
            backend = "auto"
        env = dict(os.environ)
        env.setdefault("PRAWN_THREADS", str(rec["threads"]))
        env.setdefault("PRAWN_GPU_CHUNK", str(rec["gpu_chunk_tokens"]))
        env.setdefault("PRAWN_BUDGET", self.hardware["cpu"]["budget_mode"])
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        if os.name == "nt" and rec.get("process_priority") == "below_normal":
            flags |= getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0x00004000)
        extra = {}
        if os.name != "nt" and rec.get("process_priority") == "below_normal":
            extra["preexec_fn"] = lambda: os.nice(4)
        try:
            self.child = subprocess.Popen(
                [str(binary), "--worker", str(directory), "--backend", backend],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL, creationflags=flags, env=env, **extra)
        except OSError:
            self.server_close()
            raise
        self.thread = Thread(target=self.serve_forever, daemon=True)
        self.thread.start()

    def get_request(self):
        sock, addr = super().get_request()
        sock.settimeout(5)
        return sock, addr

    def close(self):
        self.child.terminate()
        self.child.wait(timeout=10)
        self.shutdown()
        self.server_close()
        self.child.stdin.close()
        self.child.stdout.close()
