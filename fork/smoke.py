"""End-to-end check using only the vendored source and loopback fixtures."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
from threading import Thread
from unittest.mock import patch

from prawn.backend import _profile

requests = []
rpc = []


class Fixture(BaseHTTPRequestHandler):
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path == "/mcp":
            rpc.append(body)
            method = body["method"]
            if method == "notifications/initialized":
                self.send_response(202)
                self.end_headers()
                return
            if method == "initialize":
                result = {"protocolVersion":"2025-06-18", "capabilities":{"tools":{}}}
            elif method == "tools/list":
                result = {"tools":[{"name":"course_lookup"}, {"name":"shell"}]}
            else:
                assert method == "tools/call" and body["params"] == {"name":"course_lookup","arguments":{"course":"ENG101"}}
                result = {"content":[{"type":"text","text":"Room 7"}]}
            self.send_response(200)
            self.send_header("Content-Type","application/json")
            self.end_headers()
            self.wfile.write(json.dumps(dict(jsonrpc="2.0",id=body["id"],result=result)).encode())
            return
        assert body["model"] == "prawn2b"
        requests.append(body)
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        question = body["messages"][1]["content"]
        delta = {"role":"assistant", "content":"Study answer"}
        finish = "stop"
        if len(body["messages"]) == 2 and question != "chat":
            args = {"course":"ENG101"} if question == "course_lookup" else {"a":3,"op":"*","b":7}
            delta = {"role":"assistant", "tool_calls":[dict(index=0,id="call_1",type="function",
                        function=dict(name=question, arguments=json.dumps(args)))]}
            finish = "tool_calls"
        for chunk, reason in [(delta,None),({},finish)]:
            packet = dict(id="id", model="prawn2b", created=1, object="chat.completion.chunk",
                          choices=[dict(index=0,delta=chunk,finish_reason=reason)])
            if reason:
                packet.update(usage=dict(prompt_tokens=12,completion_tokens=4,total_tokens=16))
            self.wfile.write(("data: "+json.dumps(packet)+"\n\n").encode())
        self.wfile.write(b"data: [DONE]\n\n")


if __name__ == '__main__':
    main = Path(__file__).resolve().parents[1] / "opencode/packages/opencode/src/index.ts"
    cmd = [os.environ["PRAWN_TEST_BINARY"]] if os.environ.get("PRAWN_TEST_BINARY") else [shutil.which("bun"), "--no-install", str(main)]
    with ThreadingHTTPServer(("127.0.0.1",0),Fixture) as server, ThreadingHTTPServer(("127.0.0.1",0),Fixture) as mcp:
        for service in [server,mcp]:
            Thread(target=service.serve_forever,daemon=True).start()
        for question in ["chat","calculate","course_lookup","shell"]:
            requests.clear()
            rpc.clear()
            with tempfile.TemporaryDirectory(prefix="prawn-") as folder:
                root = str(Path(folder).resolve())
                with patch.dict(os.environ, PRAWN_MCP_PORT=str(mcp.server_port) if question=="course_lookup" else ""):
                    env = _profile(root, "prawn2b", server.server_port)
                args = ["run","--standalone","--format","json","--agent","student","--model","prawn/prawn2b","--title","Study chat"]
                if question == "chat":
                    for invalid in [["serve"],["upgrade"],["auth"],["mcp"],args[:7]+["prawn/other"]+args[8:]]:
                        assert subprocess.run(cmd+invalid,env=env,cwd=root,timeout=10).returncode == 2
                result = subprocess.run(cmd+args,input=question.encode(),capture_output=True,env=env,cwd=root,timeout=30)
                assert result.returncode == 0, result.stderr.decode(errors="replace")[-1400:]
                event = json.loads(result.stdout)
                assert event["part"]["text"] == "Study answer"
                tools = [t["function"]["name"] for t in requests[0]["tools"]]
                assert tools == (["calculate","course_lookup"] if question=="course_lookup" else ["calculate"]), tools
                assert [m["role"] for m in requests[0]["messages"]] == ["system","user"]
                count = len(requests)
                assert count == (1 if question=="chat" else 2), count
                usage = event["usage"]
                assert usage["input"] == count*12 and usage["output"] == count*4, usage
                if question in ("calculate","course_lookup"):
                    assert usage["tools"] == 1
                    assert ("21" if question=="calculate" else "Room 7") in str(requests[-1]["messages"][-1])
                if question == "shell":
                    assert usage["tools"] == 0 and usage["failed"] == 1, usage
                if question != "course_lookup":
                    assert not rpc
                print(question, usage)
        server.shutdown()
        mcp.shutdown()
