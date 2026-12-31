from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from prawn.engine import ManagedEngine


class EngineTests(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.exe = root / "llama-server.exe"
        self.exe.touch()
        self.model = root / "student model.gguf"
        self.model.touch()
        self.engine = ManagedEngine(root, self.model)
        self.popen = self.enterContext(patch("prawn.engine.subprocess.Popen"))
        self.child = self.popen.return_value
        self.child.poll.return_value = None
        self.enterContext(patch("prawn.engine._port", return_value=50301))
        self.enterContext(patch("prawn.engine.time.sleep"))
        self.conn = self.enterContext(patch("prawn.engine.HTTPConnection")).return_value
        self.response = self.conn.getresponse.return_value
        self.response.status = 200
        self.response.read.return_value = b'{"status":"ok"}'

    def test_launch_retry_and_close(self):
        self.conn.request.side_effect = [ConnectionRefusedError(), None]
        self.assertEqual(self.engine.start(), 50301)
        self.assertEqual(self.engine.start(), 50301)
        self.popen.assert_called_once()
        command = self.popen.call_args.args[0]
        self.assertEqual(command[0], str(self.exe))
        for key, value in {"--host": "127.0.0.1", "--port": "50301", "--alias": "prawn2b",
                           "--model": str(self.model), "--ctx-size": "4096",
                           "-ngl": "0", "--api-key": "local"}.items():
            self.assertEqual(command[command.index(key)+1], value)
        self.conn.request.assert_called_with("GET", "/health", headers={"Authorization": "Bearer local"})
        self.engine.close()
        self.engine.close()
        self.child.terminate.assert_called_once()
        self.child.kill.assert_not_called()

    def test_gpu_opt_in(self):
        engine = ManagedEngine(self.exe.parent, self.model, gpu=True)
        engine.start()
        command = self.popen.call_args.args[0]
        self.assertEqual(command[command.index("-ngl")+1], "99")
        engine.close()

    def test_missing_binary(self):
        self.exe.unlink()
        with self.assertRaises(RuntimeError):
            self.engine.start()
        self.popen.assert_not_called()

    def test_failed_start(self):
        self.child.poll.return_value = 1
        with self.assertRaises(RuntimeError):
            self.engine.start()
        self.conn.request.assert_not_called()
        self.child.terminate.assert_not_called()

    def test_timeout_reaps_stuck_child(self):
        self.response.status = 503
        self.child.wait.side_effect = [subprocess.TimeoutExpired("mock", 5), 0]
        with patch("prawn.engine.time.monotonic", side_effect=[0, 1, 121]):
            with self.assertRaisesRegex(RuntimeError, "too long"):
                self.engine.start()
        self.child.terminate.assert_called_once()
        self.child.kill.assert_called_once()
