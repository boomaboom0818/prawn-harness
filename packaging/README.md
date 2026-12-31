# Windows preview packaging

Build from the repository root on Windows x64 with Python 3.13 and NSIS 3 (makensis.exe on PATH).

```powershell
python -m venv packaging/.venv
packaging/.venv/Scripts/python.exe -m pip install -r packaging/requirements.txt
packaging/.venv/Scripts/python.exe packaging/build.py
```

The build writes an unsigned portable Prawn.exe, a per-user PrawnSetup.exe and SHA-256 checksums under packaging/dist. The installer adds a Start menu shortcut and a Windows uninstall entry. Close the app before replacing or uninstalling it. The target machine needs a web browser. Python and web assets are bundled. No model weights or OpenCode executable are included.

The build runs the portable self-test, then compiles a smoke installer with a temporary destination, a local shortcut and no Windows registration. It installs, reruns the self-test and checks removal. Test normal registration and the interactive flow on a clean Windows machine before distributing. Sign both binaries for release and regenerate checksums after signing.

## Managed runtime release (design under review)

Release builds are currently blocked pending fork and inference integration. The staging layout below is provisional.

Stage trusted Windows x64 files in the ignored runtime/ folder at the repository root. Include opencode.exe, llama-server.exe, required DLLs, models.json with tag and models, and both licenses under runtime/licenses/ as text or Markdown. The build checks the file list and catalog shape. Verify runtime provenance, completeness and redistribution rights separately.

Run `packaging/.venv/Scripts/python.exe packaging/build.py --release`. The unsigned installer at packaging/release/PrawnSetup.exe installs Prawn separately from Prawn Preview. It embeds the catalog in Prawn.exe and installs runtime files alongside it in runtime/. Model weights are excluded. Distribute only the installer after validation and signing. The bare release executable needs the runtime directory.
