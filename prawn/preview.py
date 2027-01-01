"""Opt-in, revision-pinned MiniCPM 4-bit (Q4_K_M) preview setup. Never execute publisher code."""
from hashlib import file_digest
import os
from pathlib import Path
import shutil
import threading
from urllib.request import Request, urlopen

from .backend import Backend
from .hardware import analyze_hardware, available_ram

REV = "8ad02b786ab81e33d465e1c80562640c55ab2877"
TOK_REV = "d51d4c66ed6602a87bb6db31e61f0517e04cac22"
BASE = f"https://huggingface.co/openbmb/MiniCPM5-2B-GGUF/resolve/{REV}/"
TOK_BASE = f"https://huggingface.co/openbmb/MiniCPM5-2B/resolve/{TOK_REV}/"
FILES = {
    "tokenizer.json": (
        9894271,
        "3e065a558a034185fe299917b398685c1facd0169a9eea1e629eb30c171fed81",
        TOK_BASE + "tokenizer.json",
    ),
    "MiniCPM5-2B-Q4_K_M.gguf": (
        1561318368,
        "ec2d5801640099e97d8d7e8003ad4d81f336e757811f03a26173dddf386602fd",
        BASE + "MiniCPM5-2B-Q4_K_M.gguf",
    ),
}
TOTAL = sum(size for size, _, _ in FILES.values())
# Reserve extra ~1.8 GiB for the fast repacked model-q4km.prawnq cache created on first run.
DISK_REQUIRED = TOTAL + 1850 * 1024**2


def verified(path, size, digest):
    if not path.is_file() or path.is_symlink() or path.stat().st_size != size:
        return False
    with path.open("rb") as f:
        return file_digest(f, "sha256").hexdigest() == digest


def obtain(path, size, digest, progress, cached=False, url=None):
    if verified(path, size, digest):
        progress(size)
        return
    if cached:
        raise ValueError("Cached file failed verification")
    target_url = url or (BASE + path.name)
    part = path.with_name(path.name + ".part")
    if part.is_symlink() or path.is_symlink():
        raise OSError("Unsafe path")
    offset = part.stat().st_size if part.exists() else 0
    if offset > size:
        raise ValueError("Oversized partial")
    progress(offset)
    while offset < size:
        end = min(size, offset + 32 * 1024**2) - 1
        req = Request(target_url + f"?part={offset}", headers={"Range": f"bytes={offset}-{end}"})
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
        self.info = dict(mode="setup", model="MiniCPM5-2B (Q4_K_M)", bytes=TOTAL, downloaded=0,
                         state="blocked", error="",
                         accelerator=self.hardware["recommended"]["label"],
                         backend=self.hardware["recommended"]["backend"])
        self.refresh()

    def refresh(self):
        try:
            self.folder.mkdir(parents=True, exist_ok=True)
            cached = all((self.folder / name).is_file() for name in FILES)
            if available_ram() < 2560 * 1024**2:
                self.info.update(error="Close other apps to make 2.5 GiB of memory available.")
                return
            if not cached and shutil.disk_usage(self.folder).free < DISK_REQUIRED:
                self.info.update(error="Free up 3.5 GB of disk space to download the 4-bit preview.")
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
            for name, (size, digest, url) in FILES.items():
                obtain(self.folder / name, size, digest, progress, cached, url=url)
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
