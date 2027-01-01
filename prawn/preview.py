"""Opt-in, revision-pinned MiniCPM preview setup. Never execute publisher code."""
from hashlib import file_digest
import os
from pathlib import Path
import shutil
import sys
import threading
from urllib.request import Request, urlopen

from .backend import Backend
from .hardware import analyze_hardware, available_ram

REV = "d51d4c66ed6602a87bb6db31e61f0517e04cac22"
BASE = f"https://huggingface.co/openbmb/MiniCPM5-2B/resolve/{REV}/"
FILES = {
    "config.json": (704, "59613157e5357d62bcb121e04cb90f2170b43d789b142380c12c3d4277d95180"),
    "tokenizer.json": (9894271, "3e065a558a034185fe299917b398685c1facd0169a9eea1e629eb30c171fed81"),
    "model.safetensors": (5033557096, "14fb8e7f0a18d53d1f239773758bf581cee7e456a4523a54622c3a245b64402c"),
}
TOTAL = sum(size for size, _ in FILES.values())


def verified(path, size, digest):
    if not path.is_file() or path.is_symlink() or path.stat().st_size != size:
        return False
    with path.open("rb") as f:
        return file_digest(f, "sha256").hexdigest() == digest


def obtain(path, size, digest, progress, cached=False):
    if verified(path, size, digest):
        progress(size)
        return
    if cached:
        raise ValueError("Cached file failed verification")
    remote = "model-00000-of-00001.safetensors" if path.name == "model.safetensors" else path.name
    part = path.with_name(path.name + ".part")
    if part.is_symlink() or path.is_symlink():
        raise OSError("Unsafe path")
    offset = part.stat().st_size if part.exists() else 0
    if offset > size:
        raise ValueError("Oversized partial")
    progress(offset)
    while offset < size:
        end = min(size, offset + 32 * 1024**2) - 1
        req = Request(BASE + remote + f"?part={offset}", headers={"Range": f"bytes={offset}-{end}"})
        with urlopen(req, timeout=90) as response:
            if not response.url.startswith("https://"):
                raise ValueError("Insecure redirect")
            if response.status == 206:
                if response.headers.get("Content-Range") != f"bytes {offset}-{end}/{size}":
                    raise ValueError("Wrong range")
            elif response.status == 200 and offset == 0:
                end = size - 1
            else:
                raise ValueError("Unexpected response")
            with part.open("ab") as f:
                while offset <= end:
                    data = response.read(min(end + 1 - offset, 1024**2))
                    if not data:
                        raise ValueError("Short response")
                    f.write(data)
                    offset += len(data)
                    progress(offset)
    if not verified(part, size, digest):
        part.unlink()
        raise ValueError("Digest mismatch")
    part.replace(path)


class Preview:
    def __init__(self, folder=None):
        base = Path(os.environ["LOCALAPPDATA"]) if os.name == "nt" else Path.home() / "Library/Application Support"
        self.folder = folder or base / "PrawnPreview" / REV
        self.lock = threading.RLock()
        self.backend = None
        self.closed = False
        self.hardware = analyze_hardware()
        self.info = dict(mode="setup", model="MiniCPM5-2B", bytes=TOTAL, downloaded=0,
                         state="blocked", error="",
                         accelerator=self.hardware["recommended"]["label"],
                         backend=self.hardware["recommended"]["backend"])
        self.refresh()

    def refresh(self):
        try:
            self.folder.mkdir(parents=True, exist_ok=True)
            cached = all((self.folder / name).is_file() for name in FILES)
            if available_ram() < 3 * 1024**3:
                self.info.update(error="Close other apps to make 3 GiB of memory available.")
                return
            if not cached and shutil.disk_usage(self.folder).free < TOTAL + 128 * 1024**2:
                self.info.update(error="Free up 5.2 GB of disk space to download the preview.")
                return
            self.info.update(state="ready", error="")
            if cached:
                self.start(True)
        except OSError:
            self.info.update(error="Check storage and folder access, then try again.")

    def status(self):
        with self.lock:
            if self.backend:
                return self.backend.status()
            if self.info["state"] == "blocked":
                self.refresh()
            return self.info.copy()

    def demo(self):
        with self.lock:
            if not self.backend and self.info["state"] in ("blocked", "ready", "error"):
                self.backend = Backend()

    def start(self, cached=False):
        with self.lock:
            if self.backend or self.info["state"] not in ("ready", "error"):
                return
            self.info.update(state="starting" if cached else "downloading", error="")
            threading.Thread(target=self.prepare, args=(cached,), daemon=True).start()

    def prepare(self, cached):
        try:
            done = 0
            def progress(count):
                with self.lock:
                    if self.closed:
                        raise InterruptedError()
                    self.info.update(downloaded=done + count)
            for name, (size, digest) in FILES.items():
                obtain(self.folder / name, size, digest, progress, cached)
                done += size
            with self.lock:
                if not self.closed:
                    self.info.update(state="starting")
                    self.backend = Backend(self.folder)
        except Exception:
            with self.lock:
                self.info.update(state="error", error="Could not verify or load the model. Check internet, storage and memory, then retry.")

    def chat(self, messages):
        if not self.backend:
            raise RuntimeError("Complete setup first.")
        result = self.backend.chat(messages)
        self.usage = self.backend.usage
        return result

    def close(self):
        with self.lock:
            self.closed = True
            if self.backend:
                self.backend.close()
