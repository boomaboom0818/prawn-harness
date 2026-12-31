import json
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from benchmarks.prefix import benchmark, sample


class TestPrefix(unittest.TestCase):
    def setUp(self):
        self.requests = []
        requests = self.requests
        self.events = [
            {"choices": [{"text": ""}]},
            {"choices": [{"text": "First"}]},
            {"choices": [{"text": " last"}]},
            {"choices": [], "usage": {"completion_tokens": 2}, "timings": {"prompt_ms": 5}},
            "[DONE]"
        ]
        events = self.events

        class Fake(BaseHTTPRequestHandler):
            def do_POST(self):
                requests.append((self.path, json.loads(self.rfile.read(int(self.headers["Content-Length"])))))
                self.send_response(200)
                self.end_headers()
                for event in events:
                    data = json.dumps(event) if isinstance(event, dict) else event
                    self.wfile.write(f"data: {data}\n\n".encode())

            def log_message(self, *args):
                pass

        server = HTTPServer(("127.0.0.1", 0), Fake)
        self.port = server.server_port
        thread = threading.Thread(target=server.serve_forever, args=(0.01,))
        thread.start()
        self.addCleanup(server.server_close)
        self.addCleanup(thread.join)
        self.addCleanup(server.shutdown)

    def test_timing(self):
        result = sample(self.port, "fake", "test", 7, iter([1, 1.25, 1.75]).__next__)
        self.assertEqual(result["ttft_ms"], 250)
        self.assertEqual(result["estimated_decode_tokens_s"], 2)
        self.assertEqual(result["llama_timings"], {"prompt_ms": 5})

    def test_pairs(self):
        report = benchmark(self.port, "fake", 2, 7)
        self.assertEqual(report["pairs"], 2)
        self.assertEqual(len(self.requests), 4)
        self.assertTrue(all(path == "/v1/completions" for path, _ in self.requests))
        prompts = [req["prompt"] for _, req in self.requests]
        self.assertNotEqual(prompts[0], prompts[1])
        self.assertEqual(prompts[0][:-60], prompts[1][:-60])
        self.assertNotEqual(prompts[0][:24], prompts[2][:24])

    def test_partial_stream(self):
        self.events.pop()
        with self.assertRaisesRegex(ValueError, "before"):
            sample(self.port, "fake", "test", 5)

    def test_no_count(self):
        self.events.pop(-2)
        self.assertIsNone(sample(self.port, "fake", "test", 5)["estimated_decode_tokens_s"])
