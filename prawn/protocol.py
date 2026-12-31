"""Native framing. Only trusted code emits control IDs."""
import json
import re

TOKENIZER_SHA256 = "0c2fa7e060f6543e60dddd0570d0dd5371094f3f5830f38e135f7dec6c6d5ef6"
REGISTRY_SHA256 = "f2daa2c2de31ae596581e746284d8abbef67c6a209bb5260861e2f1995f40306"
NAMES = ("pad bos eos unk im_start im_end think /think tool_call /tool_call "
         "tool_result /tool_result image_start image_patch image_end image_crop "
         "doc_start doc_end code_start code_end").split()
TOKENS = tuple(f"<|{s}|>" for s in NAMES + [f"reserved_{i:03}" for i in range(236)])


def ordinary(encode, text):
    ids = list(encode(text))
    if any(type(i) is not int or not 256 <= i < 49152 for i in ids):
        raise ValueError("ordinary encoding emitted a control or invalid ID")
    return ids


def prompt(messages, encode, mode):
    if mode not in ("direct", "thinking"):
        raise ValueError("mode")
    ids = [1]
    for index, (role, text) in enumerate(messages):
        if role not in ("user", "assistant", "tool") and not (role == "system" and index == 0):
            raise ValueError("role")
        ids.extend([4, *ordinary(encode, role + "\n")])
        body = ordinary(encode, text)
        ids.extend([10, *body, 11] if role == "tool" else body)
        ids.extend([5, *ordinary(encode, "\n")])
    ids.extend([4, *ordinary(encode, "assistant\n")])
    return ids + ([6] if mode == "thinking" else [])


def parse(ids, decode, mode, budget=512):
    ids = list(ids)
    if mode == "thinking":
        end = ids.index(7)
        if end > budget or any(i < 256 for i in ids[:end]):
            raise ValueError("invalid reasoning segment")
        ids = ids[end+1:]
    elif mode != "direct":
        raise ValueError("mode")
    if not ids or ids.pop() not in (2, 5):
        raise ValueError("incomplete reply")
    call = ids[:1] == [8] and ids[-1:] == [9]
    body = ids[1:-1] if call else ids
    if not body or any(type(i) is not int or not 256 <= i < 49152 for i in body):
        raise ValueError("invalid reply")
    return ("call", validate(decode(body))) if call else ("answer", decode(body))


def schema(**fields):
    return dict(type="object", properties=fields, required=list(fields), additionalProperties=False)


STRING = dict(type="string", minLength=1, maxLength=4096)
SCHEMAS = {
    "read": schema(path=STRING), "edit": schema(path=STRING, text=STRING),
    "shell": schema(command=STRING), "calculate": schema(expression=STRING),
    "search": schema(query=STRING), "mcp": schema(resource=STRING),
    "crop_image": schema(image_id=STRING, bbox=dict(type="array", minItems=4, maxItems=4,
                        items=dict(type="integer", minimum=0, maximum=1000)),
                         contrast=dict(type="boolean"))
}
CALL = {"oneOf": [schema(name={"const": name}, arguments=args) for name, args in SCHEMAS.items()]}


def unique(pairs):
    if len(dict(pairs)) != len(pairs):
        raise ValueError("duplicate field")
    return dict(pairs)


def validate(raw):
    if len(raw) > 32768:
        raise ValueError("oversized call")
    obj = json.loads(raw, object_pairs_hook=unique)
    if type(obj) != dict or set(obj) != {"name", "arguments"}:
        raise ValueError("expected name and arguments")
    name, args = obj["name"], obj["arguments"]
    if type(name) != str or name not in SCHEMAS or type(args) != dict:
        raise ValueError("unknown tool or invalid arguments")
    if args.keys() != SCHEMAS[name]["properties"].keys():
        raise ValueError("check required fields")
    for key, value in args.items():
        if key == "bbox":
            if (type(value) != list or len(value) != 4 or
                any(type(i) != int or not 0 <= i <= 1000 for i in value)
                or value[0] >= value[2] or value[1] >= value[3]):
                raise ValueError("invalid bbox")
        elif key == "contrast":
            if type(value) != bool:
                raise ValueError("expected boolean")
        elif type(value) != str or not 1 <= len(value) <= 4096:
            raise ValueError("expected short nonempty string")
    return name, args


def policy(name, args):
    if name in ("read", "edit") and not re.fullmatch(r"[A-Za-z0-9_-]+[.][a-z]+", args["path"]):
        return "deny"
    if name == "shell":
        return "allow" if args["command"] in ("pwd", "ls") else "deny"
    if name == "edit":
        return "confirm"
    return "allow" if name in ("read", "calculate", "search", "mcp", "crop_image") else "deny"


def visual_cost(patches):
    if not 1 <= len(patches) <= 5 or any(p not in (256, 1024) for p in patches):
        raise ValueError("overview plus at most four crops")
    return sum(patches) // 4
