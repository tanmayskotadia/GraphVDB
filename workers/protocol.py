"""Loopback transport and immutable float32 export shared by CPU workers."""
import argparse
import array
import json
import math
import re
import sys
import uuid
import zlib
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path


def check(condition):
    if not condition:
        raise ValueError("Worker contract mismatch")


def read_export(root, manifest, engine, cap):
    build = manifest["buildId"]
    check(re.fullmatch(r"[0-9]{1,10}(-[0-9]{1,10}){3}", build))
    directory = root / build
    check(not directory.is_symlink() and directory.resolve().parent == root)
    path = directory / "manifest.json"
    check(not path.is_symlink() and path.stat().st_size <= 16384)
    check(json.loads(path.read_bytes()) == manifest)
    limits = cap["limits"]
    check(manifest["v"] == 1 and manifest["indexType"] == engine and
          manifest["metric"] in cap["metrics"] and manifest["layout"] == "float32-le" and
          manifest["idMapping"] == "uint32-le" and manifest["settings"] == cap["settings"] and
          manifest["runtime"] == cap["runtime"] and manifest["version"] == cap["version"] and
          manifest["normalization"] == "none-v1")
    n, d = manifest["count"], manifest["dimension"]
    check(0 < n <= limits["maxRows"] and 0 < d <= limits["maxDimension"])
    check(4 * n * (d + 1) <= limits["scratchBytes"])

    def load(name, size, crc, code):
        path = directory / name
        check(not path.is_symlink() and path.stat().st_size == size)
        values = array.array(code)
        check(values.itemsize == 4)
        with path.open("rb") as source:
            values.fromfile(source, size // 4)
        check(zlib.crc32(values) == crc)
        if sys.byteorder != "little":
            values.byteswap()
        return values

    ids = load("ids.bin", n * 4, manifest["idsCrc32"], "I")
    check(len(set(ids)) == n and min(ids) > 0 and max(ids) <= 2**31 - 1)
    matrix = load("vectors.bin", n * d * 4, manifest["vectorsCrc32"], "f")
    check(all(map(math.isfinite, matrix)))
    return matrix, ids


class Engine:
    def __init__(self, root):
        self.root = root.resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.process = uuid.uuid4().hex
        self.handle = None

    def execute(self, request):
        check(request["v"] == 1 and request["engine"] == self.name)
        op = request["op"]
        reply = dict(v=1, engine=self.name, op=op, requestId=request["requestId"],
                     process=self.process, status="ok")
        if op in ("capabilities", "status"):
            return dict(reply, capabilities=self.capabilities(),
                        active=self.handle[0]["buildId"] if self.handle else "")
        check(request["process"] == self.process)
        manifest = request["manifest"]
        reply["manifest"] = manifest
        if op in ("build", "open"):
            handle, details = self.load(request)
            self.handle = manifest, handle
            reply.update(details)
        else:
            check(self.handle and self.handle[0] == manifest)
            if op == "close":
                self.handle = None
            else:
                check(op == "search")
                reply.update(self.search(request, self.handle[1]))
        return reply


class Handler(BaseHTTPRequestHandler):
    def do_POST(self):
        try:
            length = int(self.headers["Content-Length"])
            check(self.path == "/engine" and not self.headers.get("Origin"))
            check(self.headers.get_content_type() == "application/json" and 0 < length <= 256*1024)
            request = json.loads(self.rfile.read(length))
            payload = json.dumps(self.server.engine.execute(request), allow_nan=False).encode()
        except (ValueError, TypeError, KeyError, OSError, EOFError, OverflowError, RuntimeError):
            self.send_error(400)
            return
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)


class Server(HTTPServer):
    request_queue_size = 1

    def get_request(self):
        connection, address = super().get_request()
        connection.settimeout(self.engine.limits["runtimeMs"]/1000)
        return connection, address


def serve(engine, port):
    with Server(("127.0.0.1", port), Handler) as server:
        server.engine = engine
        print(json.dumps(dict(port=server.server_port, **engine.capabilities())), flush=True)
        server.serve_forever()


def main(engine, description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--root", type=Path, default=Path(".graphvdb/workers"))
    args = parser.parse_args()
    serve(engine(args.root), args.port)
