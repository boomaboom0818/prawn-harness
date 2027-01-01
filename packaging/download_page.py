"""Generate the static preview page alongside a built installer. No upload."""
from pathlib import Path
from hashlib import sha256
import re

root = Path(__file__).resolve().parents[1]
dist = root / "packaging/dist"
binary = dist / "PrawnSetup.exe"
data = binary.read_bytes()
art = (root / "web/index.html").read_text(encoding="utf-8-sig")
mascot = re.search(r'<symbol id="mascot".*?</symbol>', art, re.S)[0]
mascot = mascot.replace('<symbol', '<svg aria-hidden="true" width="132"').replace('</symbol>', '</svg>')
page = """<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Download Prawn Preview for Windows</title>
<style>
*{box-sizing:border-box}body{margin:0;color:#332b40;background:#fcfbf8;font:17px/1.55 "Segoe UI",sans-serif}
main{margin:6vh auto;max-width:680px;padding:28px}h1{font-size:clamp(36px,6vw,56px);letter-spacing:-.045em;line-height:1.06;margin:.35em 0}
a{display:inline-block;background:#332b40;color:white;font-weight:600;text-decoration:none;border-radius:16px;padding:15px 22px;margin:12px 0}
a:hover{background:#534161}small{display:block;color:#64596c}details{margin-top:24px;border-top:1px solid #ddd;padding:16px 0}
summary{cursor:pointer}code{overflow-wrap:anywhere}strong{color:#a03b24}
</style><main>ART
<h1>Meet Prawn Preview.</h1>
<p>Try a study session offline. Solve a linear equation step by step, explore a circuit or practice writing an email.</p>
<p><strong>Choose a 5.04 GB MiniCPM5-2B download from Hugging Face or try the scripted demo.</strong> Local AI needs 3 GiB of available RAM. Chats disappear when you reload or close the window.</p>
<a href="PrawnSetup.exe" download>Download for Windows &nbsp; ↓</a>
<small>Windows x64 · SIZE MB · No account or developer tools required</small>
<p>Open PrawnSetup.exe, choose Install, then Finish. Try asking <b>Solve 3x + 7 = 22</b>.</p>
<details><summary>About this test build</summary>
<p>This installer is unsigned. Windows may warn you about the publisher. Only use a build you trust. Remove Prawn Preview through Windows Settings under Apps.</p>
<p>Installer SHA-256</p><code>DIGEST</code></details></main></html>"""
(dist / "index.html").write_text(page.replace("ART", mascot).replace("SIZE", f"{len(data)/1e6:.1f}")
                                 .replace("DIGEST", sha256(data).hexdigest()), encoding="utf8")
