"""실행: python -m unittest discover -s prototype/tests -p test_proxy.py"""

from __future__ import annotations

import http.client
import json
import sys
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from token_gateway.proxy import compress_messages, make_server, parse_upstream


def sample(text: str) -> list[dict]:
    return [
        {"role": "system", "content": "규칙을 지켜 주세요."},
        {"role": "user", "content": "한글 🙂 " * 300},
        {"role": "assistant", "content": None, "tool_calls": [
            {"id": "a", "type": "function", "function": {"name": "lookup", "arguments": "{}"}},
            {"id": "b", "type": "function", "function": {"name": "other", "arguments": "{}"}},
        ]},
        {"role": "tool", "tool_call_id": "b", "content": text},
        {"role": "tool", "tool_call_id": "a", "content": text},
    ]


TEXT = "the result of the search for the name in a report is Jupiter"


class ProxyTests(unittest.TestCase):
    def test_only_matched_result_changes(self) -> None:
        messages = sample(TEXT)
        out = compress_messages(messages, {"lookup"}, ["Jupiter"])
        self.assertEqual(out, compress_messages(messages, {"lookup"}, ["Jupiter"]))
        self.assertEqual(out[:-1], messages[:-1])
        self.assertEqual(out[-1]["tool_call_id"], "a")
        self.assertLess(len(out[-1]["content"]), len(TEXT))
        self.assertIn("Jupiter", out[-1]["content"])
        self.assertEqual(messages, sample(TEXT))

    def test_preserve_non_text_and_unmatched_results(self) -> None:
        for value in ['{"key": "value"}', "you must keep this", "def keep(): pass", "  ", [{"type": "text"}]]:
            messages = sample(TEXT)
            messages[-1]["content"] = value
            self.assertEqual(compress_messages(messages, {"lookup"}, []), messages)
        messages = sample(TEXT)
        messages.insert(-1, {"role": "user", "content": "new turn"})
        self.assertEqual(compress_messages(messages, {"lookup"}, []), messages)

    def test_bad_destination(self) -> None:
        for value in ["http://example.org", "https://@example.org", "https://host/v1?x",
                      "https://host#x", "http://[::1]extra", "file:///tmp"]:
            with self.assertRaises(ValueError):
                parse_upstream(value)

    def test_round_trip(self) -> None:
        calls = []
        reply = b'data: {"choices":[]}\n\ndata: [DONE]\n\n'

        class Upstream(BaseHTTPRequestHandler):
            status = 200

            def do_POST(self) -> None:
                data = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                calls.append((self.path, self.headers.get("Authorization"), data))
                self.send_response(self.status)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Location", "/unexpected")
                self.end_headers()
                self.wfile.write(reply)

            def log_message(self, format: str, *args: object) -> None:
                pass

        def start(server: HTTPServer) -> None:
            thread = threading.Thread(target=server.serve_forever, args=(0.01,), daemon=True)
            thread.start()
            self.addCleanup(server.server_close)
            self.addCleanup(thread.join)
            self.addCleanup(server.shutdown)

        upstream = HTTPServer(("127.0.0.1", 0), Upstream)
        start(upstream)
        proxy = make_server(0, f"http://127.0.0.1:{upstream.server_port}/nested/v1/", {"lookup"}, ["Jupiter"])
        start(proxy)
        data = {"model": "tiny", "stream": True, "temperature": 0.25, "messages": sample(TEXT)}

        def post(body: bytes, **extra: str) -> tuple[int, bytes]:
            conn = http.client.HTTPConnection("127.0.0.1", proxy.server_port, timeout=3)
            try:
                conn.request("POST", "/v1/chat/completions", body,
                             {"Content-Type": "application/json", "Authorization": "Bearer example", **extra})
                response = conn.getresponse()
                self.assertIsNone(response.getheader("Location"))
                return response.status, response.read()
            finally:
                conn.close()

        raw = json.dumps(data).encode()
        self.assertEqual(post(b"{}")[0], 400)
        self.assertEqual(post(raw, Origin="https://example.org")[0], 403)
        self.assertEqual(calls, [])
        self.assertEqual(post(raw), (200, reply))
        self.assertEqual(calls[0][:2], ("/nested/v1/chat/completions", "Bearer example"))
        sent = calls[0][2]
        self.assertLess(len(sent["messages"][-1]["content"]), len(TEXT))
        sent["messages"][-1]["content"] = TEXT
        self.assertEqual(sent, data)
        Upstream.status = 307
        self.assertEqual(post(raw)[0], 502)
        Upstream.status = 429
        self.assertEqual(post(raw)[0], 429)
        self.assertEqual(len(calls), 3)
