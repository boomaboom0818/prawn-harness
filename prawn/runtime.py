import json
from http.client import HTTPConnection
from typing import Protocol


class ModelBackend(Protocol):
    def generate(self, messages, mode, limit): ...


class Mock:
    def __init__(self, replies):
        self.replies = iter(replies)

    def generate(self, messages, mode, limit):
        return next(self.replies)


class Local:
    def __init__(self, port, model="Qwen3.5-2B"):
        if type(port) != int or not 1 <= port <= 65535:
            raise ValueError("port")
        self.port, self.model = port, model

    def generate(self, messages, mode, limit):
        if mode not in ("direct", "thinking") or not 1 <= limit <= 8192:
            raise ValueError("mode or limit")
        payload = dict(model=self.model, messages=messages, max_tokens=limit,
                       temperature=0, stream=False,
                       chat_template_kwargs={"enable_thinking": mode == "thinking"})
        conn = HTTPConnection("127.0.0.1", self.port, timeout=120)
        try:
            conn.request("POST", "/v1/chat/completions", json.dumps(payload),
                         {"Content-Type": "application/json"})
            response = conn.getresponse()
            if response.status != 200:
                raise RuntimeError(response.status)
            data = json.loads(response.read(1048576))
            choice = data["choices"][0]
            used = data["usage"]["completion_tokens"]
            if choice["finish_reason"] != "stop" or not 0 < used <= limit:
                raise ValueError("incomplete or over budget")
            return choice["message"]["content"], used
        finally:
            conn.close()


def run(backend, task, mode, tools, budget=1024):
    from .protocol import validate, policy, SCHEMAS
    system = "Answer directly."
    if tools:
        system += " For tools emit only JSON with name and arguments. Schemas " + json.dumps(
            {name: SCHEMAS[name] for name in tools}, separators=(",", ":"))
    messages = [dict(role="system", content=system), dict(role="user", content=task)]
    for step in range(5):
        if budget <= 0:
            break
        reply, used = backend.generate(messages, mode, budget)
        if not 0 < used <= budget:
            raise ValueError("invalid usage")
        budget -= used
        if not tools or not reply.lstrip().startswith("{"):
            return reply
        if step == 4:
            break
        try:
            name, args = validate(reply)
        except ValueError as error:
            result = str(error)[:160]
        else:
            decision = policy(name, args) if name in tools else "deny"
            result = tools[name](**args) if decision == "allow" else decision
        raw = str(result).encode()
        messages.extend([dict(role="assistant", content=reply),
                         dict(role="user", content=json.dumps(dict(
                             untrusted_result=raw[:1024].decode(errors="replace"),
                             bytes_shown=min(len(raw), 1024), total_bytes=len(raw))))])
    raise RuntimeError("budget exhausted")
