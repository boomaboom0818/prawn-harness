import unittest
import json
from pathlib import Path
from prawn.protocol import TOKENS, prompt, parse, validate, policy, visual_cost
from prawn.runtime import Mock, Local, run


def encode(text):
    return [256 + b for b in text.encode()]


def decode(ids):
    return bytes(i-256 for i in ids).decode()


class Tests(unittest.TestCase):
    def test_registry(self):
        self.assertEqual(len(set(TOKENS)), 256)
        self.assertEqual(TOKENS[255], "<|reserved_235|>")
        self.assertEqual(TOKENS[15], "<|image_crop|>")

    def test_injection(self):
        ids = prompt([("tool", "".join(TOKENS))], encode, "thinking")
        self.assertEqual([i for i in ids if i < 256], [1,4,10,11,5,4,6])
        with self.assertRaises(ValueError):
            prompt([("user","x")], lambda _: [8], "direct")

    def test_reply(self):
        self.assertEqual(parse(encode("abc")+[7,300,5], decode, "thinking", 3), ("answer", ","))
        for ids in ([8,5], [300], [6,300,7,5], [11,5]):
            with self.assertRaises(ValueError):
                parse(ids, decode, "direct")
        with self.assertRaises(ValueError):
            parse([300,300,7,300,5], decode, "thinking", 1)

    def test_crop(self):
        for bbox in ([0,0,0,2], [0,0,3,1001], [True,0,2,3], [0,1]):
            with self.assertRaises(ValueError):
                validate(json.dumps(dict(name="crop_image", arguments=dict(
                    image_id="a", bbox=bbox, contrast=False))))
        self.assertEqual(visual_cost([1024]*5), 1280)
        with self.assertRaises(ValueError):
            visual_cost([256]*6)

    def test_calls(self):
        raw = '{"name":"shell","arguments":{"command":"ls"}}'
        self.assertEqual(parse([8,*encode(raw),9,5], decode, "direct")[1][0], "shell")
        for invalid in (raw.replace('"ls"', '42'), raw.replace('{', '{"name":"x",', 1), '{}'):
            with self.assertRaises(ValueError):
                validate(invalid)

    def test_policy(self):
        self.assertEqual(policy("read", dict(path="../x.txt")), "deny")
        self.assertEqual(policy("edit", dict(path="a.txt")), "confirm")
        self.assertEqual(policy("shell", dict(command="ls; pwd")), "deny")

    def test_loop(self):
        seen = []
        model = Mock([("{",1), ('{"name":"read","arguments":{"path":"lab.txt"}}',2), ("17",1)])
        self.assertEqual(run(model,"read","direct",dict(read=lambda path: seen.append(path)),4),"17")
        self.assertEqual(seen, ["lab.txt"])
        with self.assertRaises(ValueError):
            run(Mock([("x",2)]),"x","direct",{},1)

    def test_local(self):
        with self.assertRaises(ValueError):
            Local("example.com")

    def test_tasks(self):
        rows = Path("eval/tasks.psv").read_text(encoding="utf-8-sig").splitlines()
        self.assertEqual(len({row.split("|")[1] for row in rows}),30)
        self.assertEqual(sum(row.startswith("vision|") for row in rows),2)

    def test_fixtures(self):
        from prawn.fixtures import fixtures
        tools = fixtures()
        self.assertEqual(tools["calculate"]("837 * 49"), 41013)
        self.assertEqual(tools["shell"]("ls"), ["draft.txt", "lab.txt"])
        self.assertEqual(tools["read"]("../grades.txt"), "missing")
        self.assertEqual(tools["mcp"]("course"), "Tue 14:00")
        self.assertIn("May 9", tools["search"]("grant"))

    def test_denied_never_dispatched(self):
        for name, args in [("edit", dict(path="draft.txt", text="Done")),
                           ("shell", dict(command="ls && erase"))]:
            model = Mock([(json.dumps(dict(name=name, arguments=args)), 10), ("blocked", 2)])
            self.assertEqual(run(model, "test", "direct", {name: self.fail}), "blocked")
