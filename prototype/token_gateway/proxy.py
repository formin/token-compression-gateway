"""로컬 Chat Completions 어댑터. 지정한 도구의 자연어 결과만 L1에 전달한다."""

from __future__ import annotations

import argparse
import http.client
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import SplitResult, urlsplit

from token_gateway.gateway import Gateway, Request, Segment
from token_gateway.router import ContentType, classify


def compress_messages(messages: list[dict], tools: set[str], keep: list[str]) -> list[dict]:
    """도구 호출 ID로 결과를 매칭하고, 요청마다 독립된 게이트웨이를 사용한다."""
    calls: dict[str, str] = {}
    segments: list[Segment] = []
    indices: list[int] = []
    query = ""
    for i, message in enumerate(messages):
        role, text = message.get("role"), message.get("content")
        if role == "user" and isinstance(text, str):
            query = text
        if role == "assistant":
            calls.clear()
            for call in message.get("tool_calls") or []:
                if call.get("type") == "function" and call.get("id"):
                    calls[call["id"]] = call["function"]["name"]
        elif role == "tool":
            if calls.pop(message.get("tool_call_id"), None) not in tools:
                continue
            if isinstance(text, str) and classify(text) == ContentType.NATURAL and text.strip():
                segments.append(Segment(text=text, required_terms=keep))
                indices.append(i)
        else:
            calls.clear()

    output = messages.copy()
    if segments:
        report = Gateway().process(Request(query=query, segments=segments))
        for index, result in zip(indices, report.l1, strict=True):
            if (result.tokens_after < result.tokens_before and result.text.strip()
                    and all(term in result.text for term in keep if term in messages[index]["content"])):
                output[index] = {**messages[index], "content": result.text}
    return output


def parse_upstream(value: str) -> SplitResult:
    """요청에서 목적지를 받지 않는다. 평문 HTTP는 로컬 서버로 제한한다."""
    url = urlsplit(value)
    host = url.hostname
    port = url.port
    if (not host or url.username is not None or port == 0 or "?" in value or "#" in value
            or "\\" in value or not value.isascii() or any(ord(c) <= 32 or ord(c) == 127 for c in value)):
        raise ValueError("API 기본 주소를 확인하세요.")
    expected = f"[{host}]" if ":" in host else host
    if url.netloc.lower() != expected + (f":{port}" if port else ""):
        raise ValueError("서버 주소와 포트를 확인하세요.")
    if url.scheme != "https" and not (url.scheme == "http" and host in {"127.0.0.1", "::1", "localhost"}):
        raise ValueError("로컬 서버 외에는 HTTPS를 사용하세요.")
    return url


def make_server(port: int, upstream: str, tools: set[str], keep: list[str]) -> ThreadingHTTPServer:
    url = parse_upstream(upstream)
    path = url.path.rstrip("/") + "/chat/completions"
    connection = http.client.HTTPSConnection if url.scheme == "https" else http.client.HTTPConnection

    class Handler(BaseHTTPRequestHandler):
        timeout = 30

        def log_message(self, format: str, *args: object) -> None:
            pass

        def do_POST(self) -> None:
            if self.path != "/v1/chat/completions":
                return self.send_error(404)
            if "Origin" in self.headers or self.headers.get("Host") not in {
                f"127.0.0.1:{self.server.server_port}", f"localhost:{self.server.server_port}"
            }:
                return self.send_error(403)
            if (self.headers.get_content_type() != "application/json" or "Transfer-Encoding" in self.headers
                    or "Content-Encoding" in self.headers):
                return self.send_error(415)
            sizes = self.headers.get_all("Content-Length", [])
            if len(sizes) != 1 or not sizes[0].isascii() or not sizes[0].isdigit() or len(sizes[0]) > 9:
                return self.send_error(400)
            size = int(sizes[0])
            if size > 16 * 1024 * 1024:
                return self.send_error(413)
            try:
                raw = self.rfile.read(size)
                if len(raw) != size:
                    return self.send_error(400)
                data = json.loads(raw)
                messages = data["messages"]
                if not isinstance(messages, list) or not messages:
                    return self.send_error(400)
                data["messages"] = compress_messages(messages, tools, keep)
                body = json.dumps(data, allow_nan=False).encode()
            except (ValueError, KeyError, TypeError, AttributeError, RecursionError):
                return self.send_error(400)

            headers = {"Content-Type": "application/json"}
            for name in ("Authorization", "Idempotency-Key"):
                if name in self.headers:
                    headers[name] = self.headers[name]
            conn = connection(url.hostname, url.port, timeout=120)
            sent = False
            try:
                conn.request("POST", path, body, headers)
                response = conn.getresponse()
                if 300 <= response.status < 400:
                    raise http.client.HTTPException()
                self.send_response(response.status)
                for name in ("Content-Type", "X-Request-ID", "Retry-After"):
                    if name in response.headers:
                        self.send_header(name, response.headers[name])
                if response.length is not None:
                    self.send_header("Content-Length", str(response.length))
                self.send_header("Connection", "close")
                self.end_headers()
                sent = True
                while chunk := response.read1(65536):
                    self.wfile.write(chunk)
            except (http.client.HTTPException, OSError, ValueError):
                if not sent:
                    self.send_error(502)
            finally:
                conn.close()

    return ThreadingHTTPServer(("127.0.0.1", port), Handler)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", required=True, help="API 기본 주소 (예: http://127.0.0.1:1234/v1)")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--compress-tool", action="append", required=True, help="압축할 도구 이름 (반복 가능)")
    parser.add_argument("--keep", action="append", default=[], help="보존할 단어 (반복 가능)")
    args = parser.parse_args()
    try:
        with make_server(args.port, args.upstream, set(args.compress_tool), args.keep) as server:
            print(f"http://127.0.0.1:{server.server_port}/v1", flush=True)
            server.serve_forever()
    except (ValueError, OverflowError, OSError) as exc:
        parser.error(str(exc))
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
