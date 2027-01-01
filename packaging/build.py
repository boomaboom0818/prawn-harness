"""Build on Windows with Python 3.13 and NSIS 3."""
from pathlib import Path
import argparse
import os
import hashlib
import json
import re
import shutil
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
WORK = HERE / "work"


def runtime_files(root):
    files = [root / name for name in ("opencode.exe", "llama-server.exe", "models.json")]
    dlls = sorted(root.glob("*.dll"))
    licenses = sorted(p for p in root.glob("LICENSE*") if p.is_file() and p.suffix.lower() in ("", ".txt", ".md"))
    licenses += sorted(p for p in (root / "licenses").glob("*")
                       if p.is_file() and p.suffix.lower() in ("", ".txt", ".md"))
    for path in files + dlls + licenses:
        if (not path.is_file() or path.stat().st_size == 0
                or not path.resolve().is_relative_to(root.resolve())
                or not re.fullmatch(r"[\w .()+-]+", path.name, re.ASCII)):
            sys.exit(f"Missing, empty or unsafe runtime file: {path}")
    if not dlls or len(licenses) < 2:
        sys.exit("Supply runtime DLLs and licenses for both OpenCode and llama.cpp.")
    catalog = json.loads(files[2].read_text(encoding="utf-8-sig"))
    if (not isinstance(catalog, dict) or not isinstance(catalog.get("tag"), str)
            or not catalog["tag"] or not isinstance(catalog.get("models"), list)
            or not catalog["models"]):
        sys.exit("models.json requires a tag and a nonempty models list")
    return [p.relative_to(root) for p in files + dlls + licenses]


def write_macros(files):
    add = ["!macro AddRuntime"]
    remove = ["!macro RemoveRuntime"]
    for path in files:
        dest = Path("runtime") / path
        add.extend([f'  SetOutPath "$INSTDIR\\{dest.parent}"', f'  File "..\\{dest}"'])
        remove.append(f'  Delete "$INSTDIR\\{dest}"')
    if any(path.parent.name == "licenses" for path in files):
        remove.append(r'  RMDir "$INSTDIR\runtime\licenses"')
    remove.append(r'  RMDir "$INSTDIR\runtime"')
    WORK.mkdir(exist_ok=True)
    (WORK / "runtime.nsh").write_text(
        "\n".join([*add, "!macroend", *remove, "!macroend"]), encoding="ascii")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--release", action="store_true", help="include staged local runtime")
    release = parser.parse_args().release
    dist = HERE / ("release" if release else "dist")
    product = "Prawn" if release else "Prawn Preview"
    files = runtime_files(ROOT / "runtime") if release else []
    if release:
        sys.exit("Production requires real weights and a validated inference runtime.")
    binary = ROOT / "runtime/opencode.exe"
    if subprocess.check_output([binary, "--prawn-version"], timeout=45).strip() != b"prawn-opencode-1.4.4-1":
        sys.exit("Build the Prawn-specific OpenCode binary first.")
    shutil.copyfile(ROOT / "opencode/LICENSE", ROOT / "runtime/LICENSE-opencode.txt")
    subprocess.run(["cargo", "build", "--locked", "--release", "-j", "3"], cwd=ROOT / "engine", check=True)
    shutil.copyfile(ROOT / "engine/target/release/prawn-engine.exe", ROOT / "runtime/prawn-engine.exe")
    files = [Path("opencode.exe"), Path("LICENSE-opencode.txt"), Path("prawn-engine.exe")]
    write_macros(files)
    compiler = shutil.which("makensis") or HERE / ".venv/nsis/makensis.exe"
    if not Path(compiler).is_file():
        sys.exit("Install NSIS 3 and add makensis.exe to PATH.")
    assets = ["index.html", "app.js", "style.css"]
    for name in assets:
        if not (ROOT / "web" / name).is_file():
            sys.exit(f"Missing web/{name}")
    subprocess.run([
        sys.executable, "-m", "PyInstaller", "--noconfirm", "--onefile",
        "--windowed", "--noupx", "--name", "Prawn", "--log-level", "WARN",
        "--distpath", dist, "--workpath", WORK, "--specpath", WORK,
        *[arg for name in assets for arg in ("--add-data", f"{ROOT / 'web' / name};web")],
        *(["--add-data", f"{ROOT / 'runtime' / 'models.json'};release"] if release else []),
        ROOT / "desktop.py",
    ], cwd=ROOT, check=True)
    subprocess.run([dist / "Prawn.exe", "--self-test"], check=True, timeout=45)
    command = [compiler, "/V2"] + (["/DRELEASE"] if release else [])
    subprocess.run([*command, "installer.nsi"], cwd=HERE, check=True)
    subprocess.run([*command, "/DSMOKE", "installer.nsi"], cwd=HERE, check=True)
    with tempfile.TemporaryDirectory(prefix="Prawn check ", dir=WORK) as folder:
        setup = Path(folder) / "SmokeSetup.exe"
        shutil.copyfile(WORK / "SmokeSetup.exe", setup)
        dest = Path(folder) / "SmokeApp"
        subprocess.run([setup, "/S"], check=True, timeout=45)
        if not (dest / f"{product}.lnk").is_file():
            sys.exit("Start shortcut missing")
        for path in files:
            if (dest / "runtime" / path).stat().st_size != (ROOT / "runtime" / path).stat().st_size:
                sys.exit(f"Installed file size mismatch: {path}")
        subprocess.run([dest / "Prawn.exe", "--self-test"], check=True, timeout=45)
        subprocess.run([sys.executable, "-m", "fork.smoke"], cwd=ROOT, check=True,
                       env=dict(os.environ, PRAWN_TEST_BINARY=str(dest / "runtime/opencode.exe")))
        subprocess.run(f'"{dest / "Uninstall.exe"}" /S _?={dest}', check=True, timeout=45)
        if (dest / "runtime").exists() or (dest / "Prawn.exe").exists() or (dest / f"{product}.lnk").exists():
            sys.exit("Uninstall failed")
    for binary in [dist / "Prawn.exe", dist / "PrawnSetup.exe"]:
        digest = hashlib.sha256(binary.read_bytes()).hexdigest()
        binary.with_suffix(".exe.sha256").write_text(f"{digest}  {binary.name}\n", encoding="ascii")
        print(binary, digest)


if __name__ == "__main__":
    main()
