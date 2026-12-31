"""First-run recommendation and setup. Model requirements come from the release catalog."""
import shutil
import threading

from .hardware import available_gpu, available_ram

MIB = 1024 * 1024


def recommend(models, ram, gpu, disk, cached, partial):
    candidates = []
    for item in models:
        name = item["file"]
        remaining = item["bytes"] - min(partial.get(name, 0), item["bytes"])
        if item["ram_mib"] * MIB > ram or item["vram_mib"] * MIB > gpu:
            continue
        if name in cached or remaining + 128 * MIB <= disk:
            candidates.append(item)
    return max(candidates, key=lambda item: (item["file"] in cached, item["rank"]), default=None)


class Setup:
    def __init__(self, catalog, folder, activate):
        from .weights import validate
        validate(catalog)
        self.catalog = catalog
        self.folder = folder
        self.activate = activate
        self.backend = None
        self.lock = threading.RLock()
        self.worker = None
        self.info = {}
        self.refresh()

    def refresh(self):
        with self.lock:
            self.info = dict(mode="setup", model="Prawn", state="blocked", bytes=0,
                             downloaded=0, error="")
            try:
                self.folder.mkdir(exist_ok=True, parents=True)
                cached, partial = set(), {}
                for item in self.catalog["models"]:
                    path = self.folder / item["file"]
                    part = path.with_suffix(".gguf.part")
                    if path.is_file() and path.stat().st_size == item["bytes"]:
                        cached.add(item["file"])
                    if part.is_file() and part.stat().st_size <= item["bytes"]:
                        partial[item["file"]] = part.stat().st_size
                self.choice = recommend(self.catalog["models"], available_ram(), available_gpu(),
                                        shutil.disk_usage(self.folder).free, cached, partial)
            except OSError:
                self.info["error"] = "Could not check memory or storage. Check folder access and try again."
                return
            if not self.choice:
                self.info["error"] = "No model fits right now. Close other apps or free disk space and check again."
                return
            item = self.choice
            self.info.update(state="ready", model=item["name"], bytes=item["bytes"],
                             downloaded=partial.get(item["file"], 0))
            if item["file"] in cached:
                self.start(cached=True)

    def status(self):
        with self.lock:
            if self.backend:
                return self.backend.status()
            if self.info["state"] == "blocked":
                self.refresh()
            return self.info.copy()

    def start(self, cached=False):
        with self.lock:
            if self.info["state"] not in ("ready", "error") or self.backend:
                return
            self.info.update(state="starting" if cached else "downloading", error="")
            self.worker = threading.Thread(target=self.prepare, args=(cached,), daemon=True)
            self.worker.start()

    def prepare(self, cached):
        from .weights import obtain, _verified

        def progress(count):
            with self.lock:
                self.info.update(downloaded=count)

        try:
            if cached:
                path = self.folder / self.choice["file"]
                if path.is_symlink() or not _verified(path, self.choice):
                    with self.lock:
                        self.info.update(state="error", error="The saved model is damaged. Retry to download it again.")
                    return
            else:
                path = obtain(self.catalog["tag"], self.choice, self.folder, progress)
            with self.lock:
                self.info.update(state="starting")
            backend = self.activate(path, self.choice)
            with self.lock:
                self.backend = backend
        except Exception:
            with self.lock:
                error = ("Prawn could not load the model. Close other apps and try again."
                         if self.info["state"] == "starting" else
                         "Check your connection and free disk space, then retry the download.")
                self.info.update(state="error", error=error)

    def chat(self, messages):
        if not self.backend:
            raise RuntimeError("Complete setup first.")
        return self.backend.chat(messages)
