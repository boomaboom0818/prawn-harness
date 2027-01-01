"""Build an Apple Silicon preview on an arm64 Mac with Bun and PyInstaller."""
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys

root = Path(__file__).resolve().parents[1]
out = root / "packaging/dist"
work = root / "packaging/work/mac"


def run(*args, **kwargs):
    subprocess.run(args, check=True, **kwargs)


def main():
    if sys.platform != "darwin" or platform.machine() != "arm64":
        sys.exit("Build this preview on an Apple Silicon Mac.")
    work.mkdir(parents=True, exist_ok=True)
    run("bun", "script/student.ts", "--mac", cwd=root / "opencode/packages/opencode")
    run(sys.executable, "-m", "PyInstaller", "--noconfirm", "--windowed", "--onedir",
        "--name", "Prawn Preview", "--target-arch", "arm64", "--distpath", out,
        "--workpath", work, "--specpath", work, "--add-data", f"{root / 'web'}:web",
        root / "desktop.py", cwd=root)
    app = out / "Prawn Preview.app"
    runtime = app / "Contents/MacOS/runtime"
    runtime.mkdir(exist_ok=True)
    run("cargo", "build", "--locked", "--release", "-j", "3", cwd=root / "engine")
    engine = runtime / "prawn-engine"
    shutil.copy2(root / "engine/target/release/prawn-engine", engine)
    run("codesign", "--force", "--sign", "-", engine)
    binary = runtime / "opencode"
    shutil.copy2(root / "runtime/mac-arm64/opencode", binary)
    binary.chmod(0o755)
    shutil.copy2(root / "opencode/LICENSE", app / "Contents/Resources/LICENSE-opencode.txt")
    run("codesign", "--force", "--sign", "-", binary)
    run("codesign", "--force", "--sign", "-", app)
    run("codesign", "--verify", "--deep", "--strict", app)
    run(app / "Contents/MacOS/Prawn Preview", "--self-test")
    run(sys.executable, "-m", "fork.smoke", cwd=root, env=dict(os.environ, PRAWN_TEST_BINARY=str(binary)))
    run("hdiutil", "create", "-ov", "-format", "UDZO", "-srcfolder", app, out / "Prawn-arm64.dmg")


if __name__ == "__main__":
    main()
