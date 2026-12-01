"""Small loopback HTTP transport shared by the three processes."""
import argparse
from contextlib import closing
from http.client import HTTPConnection
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import signal
from urllib.parse import urlsplit

JSON = "application/json"
RGB = "application/vnd.sh-infer.rgb"
MAX_IMAGES = 32 * 1024 * 1024
MAX_JSON = 128 * 1024


def request(base, path, data=None, timeout=5):
    url = urlsplit(base)
    if url.scheme != "http" or not url.hostname or url.path.strip("/") or url.query or url.fragment or url.username:
        raise ValueError("Expected an HTTP service origin")
    binary = isinstance(data, bytes)
    body = data if binary or data is None else json.dumps(data, allow_nan=False).encode()
    with closing(HTTPConnection(url.hostname, url.port, timeout=timeout)) as conn:
        conn.request("GET" if data is None else "POST", path, body, {"Content-Type": RGB if binary else JSON})
        response = conn.getresponse()
        raw = response.read(MAX_JSON + 1)
        if len(raw) > MAX_JSON:
            raise ValueError("Oversized service response")
        if response.status != 200:
            raise RuntimeError(f"{path}: HTTP {response.status}: {raw[:1024].decode(errors='replace')}")
        doc = json.loads(raw)
        if not isinstance(doc, dict):
            raise ValueError("Expected a JSON response object")
        return doc


def service_args(role, port):
    parser = argparse.ArgumentParser(description=f"Independent SH {role} HTTP service")
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("config.json"))
    parser.add_argument("--port", type=int, default=port)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--ready-file", type=Path, help=argparse.SUPPRESS)
    return parser


def serve(app, args):
    class Handler(BaseHTTPRequestHandler):
        timeout = 5

        def reply(self, status, result):
            body = json.dumps(result, allow_nan=False).encode()
            self.send_response(status)
            self.send_header("Content-Type", JSON)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/health":
                self.reply(200, app.health)
            else:
                self.reply(404, {"error": "Unknown route"})

        def do_POST(self):
            try:
                kind = self.headers.get_content_type()
                expected = app.routes.get(self.path)
                if expected is None:
                    self.reply(404, {"error": "Unknown route"})
                    return
                if kind != expected:
                    self.reply(415, {"error": "Invalid content type"})
                    return
                length = int(self.headers.get("Content-Length", "-1"))
                if not 0 < length <= (MAX_IMAGES if kind == RGB else MAX_JSON):
                    raise ValueError("Invalid request length")
                data = self.rfile.read(length)
                if len(data) != length:
                    raise ValueError("Truncated request")
                if kind == JSON:
                    data = json.loads(data)
                    if not isinstance(data, dict):
                        raise ValueError("Expected a JSON object")
                result = app.handle(self.path, data)
            except (ValueError, KeyError, TypeError) as exc:
                self.reply(400, {"error": str(exc)})
            except Exception as exc:
                self.reply(409, {"error": str(exc)})
            else:
                self.reply(200, result)

        def log_message(self, format, *args):
            pass

    def terminate(signum, frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, terminate)
    with ThreadingHTTPServer(("127.0.0.1", args.port), Handler) as server:
        origin = f"http://127.0.0.1:{server.server_port}"
        if args.ready_file:
            tmp = args.ready_file.with_suffix(".tmp")
            tmp.write_text(origin, encoding="utf-8")
            tmp.replace(args.ready_file)
        print(f"{app.health['role']} listening on {origin}", flush=True)
        try:
            server.serve_forever(poll_interval=0.1)
        except KeyboardInterrupt:
            pass
        finally:
            app.close()
