import hashlib
import io
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from prawn.weights import obtain, validate, ReleaseRedirect


class WeightTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name).resolve()
        self.entry = dict(name="Test", file="tiny.gguf", bytes=6, ram_mib=1, vram_mib=0,
                          rank=0, sha256=hashlib.sha256(b"abcdef").hexdigest())
        self.target = self.folder / "tiny.gguf"
        self.part = self.folder / "tiny.gguf.part"
        opener = patch("prawn.weights.build_opener")
        self.fetch = opener.start().return_value.open
        self.addCleanup(opener.stop)
        self.progress = []

    def get(self):
        return obtain("v1.0", self.entry, self.folder, self.progress.append)

    def respond(self, data, content_range=None):
        stream = io.BytesIO(data)
        stream.status = 206 if content_range else 200
        stream.headers = {"Content-Range": content_range}
        self.fetch.return_value = stream

    def test_invalid(self):
        for changes in ({"file": "../x.gguf"}, {"file": "CON.gguf"}, {"bytes": True},
                        {"vram_mib": -1}, {"sha256": "x"*64}, {"extra": 1}):
            with self.assertRaises(ValueError):
                validate(dict(tag="v1", models=[self.entry | changes]))
        with self.assertRaises(ValueError):
            validate(dict(tag="../bad", models=[self.entry]))
        with self.assertRaises(ValueError):
            ReleaseRedirect().redirect_request(None, None, 302, "", {}, "http://github.com")

    def test_resume(self):
        self.respond(b"abc")
        with self.assertRaises(OSError):
            self.get()
        self.assertFalse(self.target.exists())
        self.respond(b"def", "bytes 3-5/6")
        self.assertEqual(self.get().read_bytes(), b"abcdef")
        request = self.fetch.call_args.args[0]
        self.assertEqual(request.get_header("Range"), "bytes=3-")
        self.assertEqual(request.full_url, "https://github.com/boomaboom0818/prawn-harness/releases/download/v1.0/tiny.gguf")
        self.assertEqual(self.progress[-1], 6)
        self.assertFalse(self.part.exists())

    def test_restart(self):
        self.part.write_bytes(b"abc")
        self.respond(b"bad", "bytes 1-3/6")
        with self.assertRaises(ValueError):
            self.get()
        self.assertEqual(self.part.read_bytes(), b"abc")
        self.respond(b"abcdef")
        self.assertEqual(self.get().read_bytes(), b"abcdef")

    def test_corrupt(self):
        self.target.write_bytes(b"prior!")
        self.respond(b"wrong!")
        with self.assertRaises(ValueError):
            self.get()
        self.assertFalse(self.part.exists())
        self.assertEqual(self.target.read_bytes(), b"prior!")

    def test_oversized(self):
        self.respond(b"abcdefg")
        with self.assertRaises(ValueError):
            self.get()
        self.assertFalse(self.target.exists())

    def test_offline(self):
        self.part.write_bytes(b"abcdef")
        self.assertEqual(self.get(), self.target)
        self.assertEqual(self.get(), self.target)
        self.fetch.assert_not_called()
