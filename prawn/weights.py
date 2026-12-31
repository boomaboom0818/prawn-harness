"""Fetch only the pinned release assets named in the bundled catalog."""
from hashlib import file_digest
from pathlib import Path
import re
from shutil import disk_usage
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

BASE = "https://github.com/boomaboom0818/prawn-harness/releases/download"
FIELDS = {"name", "file", "bytes", "sha256", "ram_mib", "vram_mib", "rank"}


class ReleaseRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        url = urlsplit(newurl)
        if url.scheme != "https" or url.netloc not in {
            "github.com", "release-assets.githubusercontent.com", "objects.githubusercontent.com"
        }:
            raise ValueError("Unexpected model download destination.")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def validate(catalog):
    if (type(catalog) is not dict or set(catalog) != {"tag", "models"}
            or type(catalog["tag"]) is not str
            or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,100}", catalog["tag"])
            or type(catalog["models"]) is not list or not 1 <= len(catalog["models"]) <= 128):
        raise ValueError("Invalid Prawn release catalog.")
    seen = {}
    for item in catalog["models"]:
        if (type(item) is not dict or set(item) != FIELDS
                or any(type(item[k]) is not str for k in ("file", "name", "sha256"))
                or not 1 <= len(item["name"].strip()) <= 128 or not item["name"].isprintable()
                or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,150}\.gguf", item["file"])
                or re.match(r"(?i)(con|prn|aux|nul|com[0-9]|lpt[0-9])\.", item["file"])
                or not re.fullmatch("[0-9a-f]{64}", item["sha256"])
                or any(type(item[k]) is not int for k in ("bytes", "ram_mib", "vram_mib", "rank"))
                or not 0 < item["bytes"] <= 64 * 1024**3
                or not 0 < item["ram_mib"] <= 1048576 or not 0 <= item["vram_mib"] <= 1048576):
            raise ValueError("Invalid model in Prawn release catalog.")
        identity = item["file"], item["bytes"], item["sha256"]
        if seen.setdefault(item["file"].lower(), identity) != identity:
            raise ValueError("Conflicting entries for one model file.")
    return catalog


def _verified(path, entry):
    if not path.is_file() or path.stat().st_size != entry["bytes"]:
        return False
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest() == entry["sha256"]


def obtain(tag, entry, folder: Path, progress) -> Path:
    validate({"tag": tag, "models": [entry]})
    folder.mkdir(parents=True, exist_ok=True)
    folder = folder.resolve()
    target = folder / entry["file"]
    partial = target.with_suffix(".gguf.part")
    total = entry["bytes"]
    for path in (target, partial):
        if (path.is_symlink() or path.resolve() != path.absolute()
                or path.exists() and (not path.is_file() or path.stat().st_nlink != 1)):
            raise ValueError("Unsafe model cache location.")
    if _verified(target, entry):
        progress(total)
        return target
    offset = partial.stat().st_size if partial.exists() else 0
    if offset >= total and not _verified(partial, entry):
        partial.unlink()
        offset = 0
    if offset < total:
        if disk_usage(folder).free < total - offset:
            raise OSError("Free some disk space and retry the model download.")
        request = Request(f"{BASE}/{tag}/{entry['file']}")
        if offset:
            request.add_header("Range", f"bytes={offset}-")
        with build_opener(ReleaseRedirect()).open(request, timeout=45) as response:
            if response.status == 200:
                offset = 0
            elif (response.status != 206 or response.headers.get("Content-Range")
                  != f"bytes {offset}-{total-1}/{total}"):
                raise ValueError("Unexpected model download range.")
            with partial.open("ab" if offset else "wb") as stream:
                progress(offset)
                while offset < total:
                    chunk = response.read(min(1024**2, total - offset))
                    if not chunk:
                        raise OSError("Model download interrupted. Retry to resume.")
                    stream.write(chunk)
                    offset += len(chunk)
                    progress(offset)
                if response.read(1):
                    stream.truncate(0)
                    raise ValueError("Model download exceeds the expected size.")
    if not _verified(partial, entry):
        partial.unlink()
        raise ValueError("Model integrity check failed. Retry the download.")
    partial.replace(target)
    progress(total)
    return target
