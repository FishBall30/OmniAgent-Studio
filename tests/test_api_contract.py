"""Exercise the actual SDK/HTTP adapter against a declared local fake server."""
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import httpx

from agent.backends import OpenAIBackend


def test_openai_http_contract(monkeypatch):
    # A local HTTP contract must not route its fixture through workstation proxies.
    monkeypatch.setenv('HTTP_PROXY', 'http://127.0.0.1:1')
    monkeypatch.setenv('HTTPS_PROXY', 'http://127.0.0.1:1')
    monkeypatch.setenv('ALL_PROXY', 'http://127.0.0.1:1')
    captured = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            return

        def do_POST(self):
            captured.append((self.path, json.loads(self.rfile.read(int(self.headers["Content-Length"])))))
            payload = {"id": "fake-contract-test", "object": "chat.completion", "created": 0,
                       "model": "fixture", "choices": [{"index": 0, "finish_reason": "stop",
                       "message": {"role": "assistant", "content": '{"action":"final","answer":"fixture"}'}}]}
            data = json.dumps(payload).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    client = httpx.Client(trust_env=False)
    try:
        backend = OpenAIBackend(base_url=f"http://127.0.0.1:{server.server_port}/v1", model="fixture",
                                http_client=client, api_key='contract-test-only')
        messages = [{"role": "user", "content": [
            {"type": "text", "text": "test"},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,FAKE_FIXTURE"}},
        ]}]
        assert json.loads(backend.complete(messages))["answer"] == "fixture"
        assert captured[0][0] == "/v1/chat/completions"
        assert captured[0][1]["messages"] == messages
        assert captured[0][1]["response_format"] == {"type": "json_object"}
        assert captured[0][1]["model"] == "fixture"
        backend.client.close()
    finally:
        client.close()
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)
