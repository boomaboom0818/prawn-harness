"""Run the vendored source against an in-memory loopback model, never the installed CLI."""
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
from threading import Thread

from prawn.backend import _profile

requests = []
class Fixture(BaseHTTPRequestHandler):
    def do_POST(self):
        requests.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        for delta, finish in [({"role":"assistant", "content":"Study answer"}, None), ({}, "stop")]:
            packet = dict(id="id", model="test", created=1, object="chat.completion.chunk",
                          choices=[dict(index=0,delta=delta,finish_reason=finish)])
            self.wfile.write(("data: "+json.dumps(packet)+"\n\n").encode())
        self.wfile.write(b"data: [DONE]\n\n")

main = Path(__file__).resolve().parents[1] / "opencode/packages/opencode/src/index.ts"
cmd = [shutil.which("bun"), "--no-install", str(main)]
with tempfile.TemporaryDirectory(prefix="prawn-") as root, HTTPServer(("127.0.0.1",0),Fixture) as server:
    root = str(Path(root).resolve())
    env = _profile(root, "test", server.server_port)
    Thread(target=server.serve_forever,daemon=True).start()
    for option in ["serve","upgrade","auth","mcp","run","--help"]:
        assert subprocess.run(cmd+[option],env=env,cwd=root,timeout=10).returncode == 2
    result = subprocess.run(cmd+["run","--standalone","--format","json","--agent","student","--model",
                                "prawn/test","--title","Study chat"],input=b"Explain gravity",capture_output=True,
                            env=env,cwd=root,timeout=40)
    server.shutdown()
    assert result.returncode == 0, result.stderr.decode(errors="replace")[-1600:]
    assert json.loads(result.stdout)["part"]["text"] == "Study answer"
    assert len(requests)==1 and not requests[0].get("tools")
    assert [m["role"] for m in requests[0]["messages"]] == ["system","user"]
    print(requests[0]["messages"])
