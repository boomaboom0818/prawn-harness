"""Own one bundled llama.cpp process. Never discover or attach to another server."""
from http.client import HTTPConnection, HTTPException
import json
import os
from pathlib import Path
import socket
import subprocess
import time


HOST = "127.0.0.1"


def _port():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind((HOST, 0))
        return sock.getsockname()[1]


def _ready(port):
    connection = HTTPConnection(HOST, port, timeout=1)
    try:
        connection.request("GET", "/health", headers={"Authorization": "Bearer local"})
        response = connection.getresponse()
        if response.status != 200:
            return False
        payload = json.loads(response.read(4096))
        return isinstance(payload, dict) and payload.get("status") == "ok"
    except (OSError, HTTPException, ValueError):
        return False
    finally:
        connection.close()


class ManagedEngine:
    def __init__(self, runtime: Path, weights: Path, gpu: bool = False):
        self.gpu = gpu
        self.exe = Path(runtime).absolute() / "llama-server.exe"
        self.weights = Path(weights).absolute()
        self._child = None
        self._port = None

    def start(self) -> int:
        if self._child is not None and self._child.poll() is None:
            return self._port
        if not self.exe.is_file() or self.exe.resolve() != self.exe:
            raise RuntimeError("Prawn's bundled model engine is missing. Reinstall the app.")
        if not self.weights.is_file() or self.weights.resolve() != self.weights:
            raise RuntimeError("Prawn's model file is missing. Check your download.")
        env = {k: os.environ[k] for k in ("SYSTEMROOT", "WINDIR", "TEMP", "TMP") if k in os.environ}
        try:
            self._port = _port()
            command = [
                str(self.exe), "--model", str(self.weights), "--alias", "prawn2b",
                "--host", HOST, "--port", str(self._port), "--api-key", "local",
                "--ctx-size", "4096", "-ngl", "99" if self.gpu else "0", "--parallel", "1",
                "--no-webui",
            ]
            self._child = subprocess.Popen(
                command, cwd=self.exe.parent, env=env, stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        except OSError as exc:
            raise RuntimeError("Prawn could not launch its model engine.") from exc
        try:
            deadline = time.monotonic() + 120
            while time.monotonic() < deadline:
                if self._child.poll() is not None:
                    raise RuntimeError("Prawn's model engine stopped while loading the model.")
                if _ready(self._port) and self._child.poll() is None:
                    return self._port
                time.sleep(0.25)
            raise RuntimeError("The model took too long to load. Close other apps and retry.")
        except BaseException:
            self.close()
            raise

    def close(self):
        child = self._child
        if child is not None and child.poll() is None:
            child.terminate()
            try:
                child.wait(timeout=5)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait(timeout=5)
        self._child = None
        self._port = None
