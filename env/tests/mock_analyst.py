"""Scripted SSE fixture for an offline end-to-end nano-rlm check, no paid inference."""

import json
from http.server import BaseHTTPRequestHandler, HTTPServer

steps = [
    """from library import Library
from pathlib import Path
import os,socket
db=Library()
assert len(db.records)==633 and len(db.list(form="market"))==6
assert len(db.list("GOOG","market"))==1
prices=db.read("market_GOOG").splitlines()
assert prices[-1].startswith("2021-06-30") and "adj_close" in prices[0]
assert "total_return_index" not in prices[0]
print("MARKET_PASS")
assert 'OPENROUTER_API_KEY' not in os.environ and not Path('/evidence/../outcomes').exists()
try: Path('/evidence/test').write_text('X')
except OSError: pass
else: raise RuntimeError('writable source')
assert socket.socket().connect_ex(('192.0.2.1',443)) != 0
saved=db.search('operating income','AAPL','10-Q',limit=2)
assert saved
print('READ_PASS')""",
    """assert saved and db.read(saved[0][0])
p=Path('submission')
p.mkdir()
(p/'notes.md').write_text(str(saved))
print('STATE_PASS')""",
    """assert 'operating income' in (p/'notes.md').read_text().lower()
(p/'notes.md').write_text('REVISED '+str(saved))
print('EDIT_PASS')
worker=await rlm.agent.spawn(task='LOOKUP_PEER', name='peer')
res=await worker.result(yield_after=60)
assert res.answer=='PEER_OK',res
print('RECURSION_PASS')""",
]


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(
            b'{"object":"list","data":[{"id":"fixture","context_length":131072}]}'
        )

    def do_POST(self):
        x = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        replies = [m for m in x["messages"] if m["role"] == "tool"]
        n = len(replies)
        if replies:
            print(str(replies[-1]["content"])[-600:], flush=True)
        d = {"role": "assistant"}
        peer = any(
            m["role"] == "user" and "LOOKUP_PEER" in str(m["content"])
            for m in x["messages"]
        )
        script = (
            [
                "from library import Library; assert Library().search('revenue','GOOG','10-K'); print('PEER_READ_PASS')"
            ]
            if peer
            else steps
        )
        if n < len(script):
            d["tool_calls"] = [
                {
                    "index": 0,
                    "id": f"call{n}",
                    "type": "function",
                    "function": {
                        "name": "ipython",
                        "arguments": json.dumps({"code": script[n]}),
                    },
                }
            ]
        else:
            d["content"] = "PEER_OK" if peer else "submitted"
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        for delta, finish in [
            (d, None),
            ({}, "tool_calls" if n < len(script) else "stop"),
        ]:
            obj = {
                "id": "test",
                "model": "fixture",
                "created": 1,
                "object": "chat.completion.chunk",
                "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
                "usage": {
                    "prompt_tokens": 800,
                    "completion_tokens": 200,
                    "total_tokens": 1000,
                },
            }
            self.wfile.write(("data: " + json.dumps(obj) + "\n\n").encode())
        self.wfile.write(b"data: [DONE]\n\n")


if __name__ == "__main__":
    HTTPServer(("127.0.0.1", 18764), Handler).serve_forever()
