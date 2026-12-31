import hashlib
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from prawn.setup import MIB, Setup, recommend


class SetupTests(unittest.TestCase):
    def setUp(self):
        self.cpu = dict(name="Small", file="s.gguf", bytes=4, ram_mib=3000, vram_mib=0,
                        rank=1, sha256=hashlib.sha256(b"test").hexdigest())
        self.gpu = dict(self.cpu, name="Large", file="l.gguf", vram_mib=4000, rank=2)
        self.catalog = dict(tag="v1", models=[self.cpu, self.gpu])
        self.folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch("prawn.setup.available_ram", return_value=6000*MIB))
        self.enterContext(patch("prawn.setup.available_gpu", return_value=0))

    def test_recommendation(self):
        def pick(ram=6000, gpu=5000, disk=5000, cached=()):
            return recommend(self.catalog["models"], ram*MIB, gpu*MIB, disk*MIB, cached, {})
        self.assertEqual(pick(), self.gpu)
        self.assertEqual(pick(gpu=2000), self.cpu)
        self.assertEqual(pick(cached=["s.gguf"]), self.cpu)
        self.assertIsNone(pick(ram=2000))
        self.assertIsNone(pick(disk=50))

    def test_consent(self):
        with patch("prawn.weights.obtain") as obtain:
            app = Setup(self.catalog, self.folder, Mock())
            self.assertEqual(app.status()["state"], "ready")
            obtain.assert_not_called()
            app.start()
            app.worker.join(2)
            obtain.assert_called_once()

    def test_reopen(self):
        activate = Mock()
        activate.return_value.status.return_value = {"mode":"local"}
        with patch("prawn.weights.build_opener") as network:
            for data in (b"oops", b"test"):
                (self.folder / "s.gguf").write_bytes(data)
                app = Setup(self.catalog, self.folder, activate)
                app.worker.join(2)
                if data == b"oops":
                    self.assertEqual(app.status()["state"], "error")
                else:
                    self.assertEqual(app.status()["mode"], "local")
            activate.assert_called_once()
            network.assert_not_called()
