"""Prawn desktop entry point. Serve only bundled assets on a random loopback port."""
import argparse
import json
import os
from pathlib import Path
import secrets
import subprocess
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

WEB = Path(__file__).resolve().parent / "web"
ASSETS = {"/": ("index.html", "text/html"), "/style.css": ("style.css", "text/css"),
          "/app.js": ("app.js", "text/javascript")}


class Desktop(ThreadingHTTPServer):
    def __init__(self, backend):
        super().__init__(("127.0.0.1", 0), Handler)
        self.origin = f"http://127.0.0.1:{self.server_port}"
        self.token = secrets.token_hex(32)
        self.backend = backend
        self.busy = threading.Lock()
        self.active = time.monotonic()


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def setup(self):
        super().setup()
        self.connection.settimeout(10)

    def send(self, data, status=200, mime="application/json"):
        if isinstance(data, dict):
            data = json.dumps(data).encode()
        self.send_response(status)
        self.send_header("Content-Type", mime + "; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Content-Security-Policy",
                         "default-src 'self'; style-src 'self' 'unsafe-inline'; "
                         "frame-ancestors 'none'; base-uri 'none'; object-src 'none'; form-action 'none'")
        self.end_headers()
        self.wfile.write(data)

    def error(self, code, message):
        self.send({"error": message}, code)

    def allowed(self, api=True):
        origin = self.server.origin
        return (self.headers.get("Host") == origin[7:]
                and self.headers.get("Origin", origin) == origin
                and (not api or self.headers.get("X-Prawn") == self.server.token))

    def do_GET(self):
        if not self.allowed(self.path not in ASSETS):
            return self.error(403, "Reopen Prawn to reconnect.")
        if self.path in ASSETS:
            name, mime = ASSETS[self.path]
            data = (WEB / name).read_bytes()
            if self.path == "/":
                tag = f'<head><meta name="prawn-token" content="{self.server.token}">'
                data = data.replace(b"<head>", tag.encode(), 1)
            return self.send(data, mime=mime)
        if self.path == "/api/status":
            self.server.active = time.monotonic()
            return self.send(self.server.backend.status())
        if self.path == "/api/hardware":
            from prawn.hardware import analyze_hardware
            self.server.active = time.monotonic()
            return self.send(analyze_hardware())
        self.error(404, "Unknown route.")

    def do_POST(self):
        if not self.allowed():
            return self.error(403, "Reopen Prawn to reconnect.")
        if self.path == "/api/demo" and hasattr(self.server.backend, "demo"):
            self.server.backend.demo()
            return self.send(self.server.backend.status())
        if self.path == "/api/setup" and hasattr(self.server.backend, "start"):
            self.server.backend.start()
            return self.send(self.server.backend.status())
        if self.path != "/api/chat":
            return self.error(404, "Unknown route.")
        if self.headers.get_content_type() != "application/json":
            return self.error(415, "Expected JSON.")
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= 1024 * 1024:
                return self.error(413, "Please start a shorter chat.")
            messages = json.loads(self.rfile.read(size))["messages"]
            if not isinstance(messages, list) or not 1 <= len(messages) <= 24:
                raise ValueError
            for msg in messages:
                if (not isinstance(msg, dict) or set(msg) != {"role", "content"}
                        or msg["role"] not in ("user", "assistant")
                        or not isinstance(msg["content"], str)
                        or not msg["content"].strip() or len(msg["content"]) > 8000):
                    raise ValueError
                msg["content"].encode()
            if messages[-1]["role"] != "user":
                raise ValueError
        except (ValueError, KeyError, TypeError, RecursionError):
            return self.error(400, "Check your message and try again.")
        if not self.server.busy.acquire(False):
            return self.error(409, "Please wait for the current answer.")
        try:
            reply = self.server.backend.chat(messages)
            usage = getattr(self.server.backend, "usage", None)
        except (RuntimeError, ValueError) as exc:
            return self.error(502, str(exc))
        except Exception:
            return self.error(500, "Prawn couldn't answer. Try again or reopen the app.")
        finally:
            self.server.active = time.monotonic()
            self.server.busy.release()
        self.send({"reply": reply, **({"usage": usage} if isinstance(usage, dict) else {})})


def launch(url):
    for folder in ("ProgramFiles(x86)", "ProgramFiles", "LOCALAPPDATA"):
        if folder in os.environ:
            edge = Path(os.environ[folder]) / "Microsoft/Edge/Application/msedge.exe"
            if edge.is_file():
                subprocess.Popen([str(edge), "--app=" + url])
                return
    if not webbrowser.open(url):
        raise RuntimeError("Open your browser and visit " + url)


def main():
    from prawn.backend import Backend
    parser = argparse.ArgumentParser()
    parser.add_argument("--headless", type=Path, help="write local URL to a file for testing")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        os.environ.pop("PRAWN_MODEL", None)
        os.environ.pop("PRAWN_PREVIEW_WEIGHTS", None)
        for name, _ in ASSETS.values():
            if not (WEB / name).read_bytes():
                raise RuntimeError("Missing application files")
        if not Backend().chat([{"role": "user", "content": "Explain photosynthesis"}]):
            raise RuntimeError("Demo failed")
        return
    from contextlib import closing
    from prawn.preview import Preview
    import sys
    setup = (getattr(sys, "frozen", False) or os.environ.get("PRAWN_SETUP")) and not any(
        os.environ.get(k) for k in ("PRAWN_MODEL", "PRAWN_PREVIEW_WEIGHTS", "PRAWN_DEMO"))
    with closing(Preview() if setup else Backend()) as backend, Desktop(backend) as server:
        if args.headless:
            args.headless.write_text(server.origin, encoding="utf8")
        else:
            launch(server.origin)
        server.timeout = 2
        while server.busy.locked() or time.monotonic() - server.active < 180:
            server.handle_request()


if __name__ == "__main__":
    main()
