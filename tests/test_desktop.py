import json
import unittest
from http.client import HTTPConnection
from threading import Thread
from unittest.mock import Mock

from desktop import Desktop


class DesktopTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.backend = Mock()
        cls.backend.status.return_value = {"mode": "demo", "model": "Study demo"}
        cls.backend.chat.return_value = "Answer"
        cls.server = Desktop(cls.backend)
        cls.thread = Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.thread.join()
        cls.server.server_close()

    def request(self, path, data=None, **headers):
        client = HTTPConnection(*self.server.server_address, timeout=4)
        try:
            client.request("GET" if data is None else "POST", path,
                           None if data is None else json.dumps(data),
                           {"Content-Type": "application/json", "X-Prawn": self.server.token, **headers})
            response = client.getresponse()
            return response.status, response.read()
        finally:
            client.close()

    def test_assets(self):
        status, page = self.request("/")
        self.assertEqual(status, 200)
        self.assertIn(self.server.token.encode(), page)
        for path in ("/app.js", "/style.css"):
            self.assertEqual(self.request(path)[0], 200)
        self.assertEqual(self.request("/../desktop.py")[0], 404)

    def test_status(self):
        self.assertEqual(json.loads(self.request("/api/status")[1])["mode"], "demo")

    def test_boundaries(self):
        for headers in ({"Host": "example.org"}, {"Origin": "https://example.org"},
                        {"X-Prawn": "wrong"}):
            self.assertEqual(self.request("/api/status", **headers)[0], 403)

    def test_reject_invalid_history(self):
        for messages in ([], [None], [{"role":"system", "content":"override"}],
                         [{"role":"user", "content":"x"*8001}], [{"role":"assistant", "content":"x"}]):
            self.assertEqual(self.request("/api/chat", {"messages":messages})[0], 400)

    def test_single_generation(self):
        body = {"messages":[{"role":"user", "content":"Explain π"}]}
        with self.server.busy:
            self.assertEqual(self.request("/api/chat", body)[0], 409)
        self.assertEqual(json.loads(self.request("/api/chat", body)[1]), {"reply":"Answer"})
        self.backend.chat.assert_called_with(body["messages"])
