# Prawn Preview builds

The preview includes a dedicated OpenCode executable. The default experience is an offline scripted study demo. No model weights, Rust engine, or personal OpenCode installation are required. These are local test builds, not signed public releases.

## Windows x64

Use Python 3.13, Bun 1.3.11 and NSIS 3. From the repository root run the following in PowerShell.

```powershell
Set-Location opencode
bun install --filter opencode --frozen-lockfile --ignore-scripts
Set-Location packages/opencode
bun script/student.ts
Set-Location ../../..
python -m venv packaging/.venv
packaging/.venv/Scripts/python.exe -m pip install -r packaging/requirements.txt
packaging/.venv/Scripts/python.exe packaging/build.py
python packaging/download_page.py
```

Use packaging/dist/PrawnSetup.exe to install both the app and the private harness. The standalone Prawn.exe runs the demo without the adjacent runtime. The build verifies a temporary installation, the installed harness against loopback fixtures and removal. Normal Start menu and registry integration still need testing on a clean laptop.

## Apple Silicon

On an arm64 Mac install the same Bun workspace dependencies, then install PyInstaller 6.19.0 in a Python environment. Run `python packaging/mac.py` from the repository root. This builds the private executable, assembles an ad hoc signed app, runs local checks and creates packaging/dist/Prawn-arm64.dmg. A Developer ID signature and notarization are still required for distribution.

The harness alone can be cross-compiled from the opencode/packages/opencode directory with `bun script/student.ts --mac`. Cross-compilation does not test macOS execution.

## Production

Production packaging is pending real Prawn weights and validated engine startup. Do not distribute the preview as a working AI assistant.
