from __future__ import annotations

import json
import socket
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

from aci.benchmark.prompt_benchmark import run_prompt_benchmark
from aci.benchmark.runtime_health import check_runtime_health
from aci.models import RuntimeProfile


class MockLlamaHandler(BaseHTTPRequestHandler):
    def log_message(self, *_args):
        pass

    def do_GET(self):
        if self.path == "/health":
            self._json({"status": "ok"})
        elif self.path == "/v1/models":
            self._json({"data": [{"id": "mock"}]})
        else:
            self.send_response(404)
            self.end_headers()

    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        self.rfile.read(length)
        if self.path == "/v1/chat/completions":
            self._json({
                "choices": [{"message": {"content": "Photosynthese wandelt Licht in chemische Energie um."}}],
                "usage": {"completion_tokens": 8},
            })
        else:
            self.send_response(404)
            self.end_headers()

    def _json(self, payload):
        raw = json.dumps(payload).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def start_mock_server():
    port = free_port()
    server = HTTPServer(("127.0.0.1", port), MockLlamaHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, port


def profile_for_port(port: int) -> RuntimeProfile:
    return RuntimeProfile(id="p", model_id="m", label="Mock", model_path="mock.gguf", llama_server="mock.exe", port=port)


def test_runtime_health_detects_ready_mock_server():
    server, port = start_mock_server()
    try:
        result = check_runtime_health(profile_for_port(port))
        assert result.ok is True
        assert result.ready is True
        assert result.tcp_open is True
        assert result.checks["/v1/models"]["ok"] is True
    finally:
        server.shutdown()


def test_prompt_benchmark_reads_chat_completion_text():
    server, port = start_mock_server()
    try:
        result = run_prompt_benchmark(profile_for_port(port), prompt="test", max_tokens=16)
        assert result.ok is True
        assert result.endpoint == "/v1/chat/completions"
        assert "Photosynthese" in result.response_text
        assert result.completion_tokens == 8
        assert result.tokens_per_second is not None
    finally:
        server.shutdown()
