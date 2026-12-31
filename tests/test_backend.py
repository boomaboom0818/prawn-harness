import json
import os
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import patch

from prawn.backend import Backend


def question(content):
    return [{"role": "user", "content": content}]


class BackendTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ, {"PRAWN_MODEL": "", "PRAWN_MODEL_PORT": "8080",
                                                  "PRAWN_MCP_PORT": "", "PRAWN_OPENCODE": sys.executable}))
        self.demo = Backend()

    def test_demo(self):
        self.assertEqual(self.demo.status()["mode"], "demo")
        with patch("subprocess.run") as run:
            for text, result in [("Solve 3x + 7 = 22", "x = 5"), ("2x-3=4", "7/2"),
                                 ("0x+3=4", "no solution"), ("Draft an extension email", "Dear Professor"),
                                 ("unknown", "offline demo")]:
                self.assertIn(result, self.demo.chat(question(text)))
            q = question("Explain how a circuit works")
            answer = self.demo.chat(q)
            self.assertIn("battery", answer)
            self.assertIn("goes out", self.demo.chat(q + [dict(role="assistant", content=answer)] + question("off")))
            run.assert_not_called()

    def test_limits(self):
        for messages in [[], question("x")*25, question(" "), question("x"*8001),
                         [dict(role="system", content="a")], question(None), "foo"]:
            with self.assertRaises(ValueError):
                self.demo.chat(messages)

    @patch("pathlib.Path.is_file", return_value=True)
    @patch("subprocess.run")
    def test_local(self, run, _file):
        os.environ.update(PRAWN_MODEL="prawn2b", OPENAI_API_KEY="fixture_secret")
        run.return_value = subprocess.CompletedProcess([], 0,
            b'{"type":"reasoning","part":{"text":"hidden"}}\n{"type":"text","part":{"text":"correct"}}')
        self.assertEqual(Backend().chat(question("test prompt")), "correct")
        args, kwargs = run.call_args
        self.assertNotIn("test prompt", args[0])
        self.assertIn(b"test prompt", kwargs["input"])
        self.assertNotIn("OPENAI_API_KEY", kwargs["env"])
        self.assertFalse(Path(kwargs["cwd"]).exists())
        config = json.loads(kwargs["env"]["OPENCODE_CONFIG_CONTENT"])
        self.assertEqual(config["permission"], {"*": "deny"})
        self.assertEqual(config["enabled_providers"], ["prawn"])
        self.assertNotIn("provider", config)
        self.assertEqual(kwargs["env"]["PRAWN_MODEL_PORT"], "8080")

    @patch("pathlib.Path.is_file", return_value=True)
    @patch("subprocess.run")
    def test_fail_closed(self, run, _file):
        os.environ["PRAWN_MODEL"] = "prawn2b"
        for port in ("0", "8080@evil", "65536"):
            os.environ["PRAWN_MODEL_PORT"] = port
            with self.assertRaises(RuntimeError):
                Backend().chat(question("hello"))
        run.assert_not_called()
        os.environ["PRAWN_MODEL_PORT"] = "8080"
        for data in [b'{"type":"error"}', b'{"type":"tool_use"}', b"invalid"]:
            run.return_value = subprocess.CompletedProcess([], 0, data)
            with self.assertRaises(RuntimeError):
                Backend().chat(question("hello"))

    def test_no_personal_runtime_fallback(self):
        os.environ.update(PRAWN_MODEL="prawn2b", OPENCODE_CONFIG="personal")
        with patch("pathlib.Path.is_file", return_value=False), patch("subprocess.run") as run:
            with self.assertRaisesRegex(RuntimeError, "own runtime"):
                Backend().chat(question("hello"))
            run.assert_not_called()

    @patch("subprocess.run")
    def test_no_other_models(self, run):
        os.environ["PRAWN_MODEL"] = "another-model"
        with self.assertRaises(RuntimeError):
            Backend().chat(question("hello"))
        run.assert_not_called()
