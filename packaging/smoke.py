"""Optional developer smoke test. Requires Playwright and Edge."""
from pathlib import Path
import os
import subprocess
import sys
import tempfile
import time

from playwright.sync_api import sync_playwright

with tempfile.TemporaryDirectory() as folder:
    address = Path(folder) / "url"
    env = dict(os.environ, PRAWN_MODEL="", PRAWN_DEMO="1")
    cmd = sys.argv[1:] or [sys.executable, "desktop.py"]
    process = subprocess.Popen([*cmd, "--headless", str(address)], env=env)
    try:
        for _ in range(200):
            if address.exists() and address.stat().st_size:
                break
            assert process.poll() is None
            time.sleep(.1)
        url = address.read_text()
        with sync_playwright() as pw:
            browser = pw.chromium.launch(channel="msedge", headless=True)
            page = browser.new_page()
            page.set_default_timeout(5000)
            errors = []
            page.on("pageerror", lambda error: errors.append(str(error)))
            page.goto(url)
            page.get_by_text("Demo mode",exact=True).wait_for()
            page.get_by_text("Solve 3x + 7 = 22",exact=True).click()
            page.locator("#thread").get_by_text("x = 5",exact=False).first.wait_for()
            page.locator("#new").click()
            page.locator("textarea").fill("2x + 2 = 18")
            page.locator("#send").click()
            page.locator("#thread").get_by_text("x = 8",exact=False).first.wait_for()
            page.reload()
            page.get_by_text("Demo mode",exact=True).wait_for()
            assert not page.locator("#thread").inner_text()
            assert not errors, errors
            browser.close()
        print("Desktop smoke passed")
    finally:
        if process.poll() is None:
            if os.name == "nt" and len(cmd) == 1:
                subprocess.run(["taskkill", "/PID", str(process.pid), "/T", "/F"], check=True)
            else:
                process.terminate()
            process.wait(timeout=10)
