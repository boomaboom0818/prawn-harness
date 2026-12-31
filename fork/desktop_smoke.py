"""Exercise the local desktop API and compiled Prawn harness with a fixture model."""
from http.server import ThreadingHTTPServer
import os
from threading import Thread
from unittest.mock import patch

from playwright.sync_api import sync_playwright

from desktop import Desktop
from fork.smoke import Fixture
from prawn.backend import Backend

with ThreadingHTTPServer(("127.0.0.1", 0), Fixture) as model, patch.dict(
    os.environ, PRAWN_MODEL="prawn2b", PRAWN_MODEL_PORT=str(model.server_port), PRAWN_MCP_PORT=""
), Desktop(Backend()) as app:
    for server in (model, app):
        Thread(target=server.serve_forever, daemon=True).start()
    try:
        with sync_playwright() as pw:
            browser = pw.chromium.launch(channel="msedge", headless=True)
            page = browser.new_page()
            page.set_default_timeout(15000)
            page.goto(app.origin)
            page.locator("textarea").fill("calculate")
            page.locator("#send").click()
            page.get_by_text("Study answer", exact=True).wait_for()
            usage = page.locator("#usage").inner_text()
            assert "24 input tokens" in usage and "8 output tokens" in usage and "1 tool" in usage, usage
            print("Desktop and compiled harness passed", usage)
            browser.close()
    finally:
        app.shutdown()
        model.shutdown()
