"""Opt-in, standard-library CPU scan for testing the local engine protocol."""
import argparse
import array
import heapq
import json
import math
import os
import platform
import re
import shutil
import struct
import sys
import time
import uuid
import zlib
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

LIMITS = dict(maxRows=100_000, maxDimension=4096, maxCandidates=1000,
              threads=1, memoryBytes=64 << 20, scratchBytes=16 << 20, runtimeMs=5000)
ENGINE = "fixture"
VERSION = "1.1"
SETTINGS = {"implementation": "scalar scan", "threads": 1}


def check(condition):
    if not condition:
        raise ValueError("Worker contract mismatch")


def capabilities(root):
    # Scalar math needs IEEE binary32 and no optional SIMD extensions.
    check(array.array("f").itemsize == 4 and struct.pack("<f", 1.) == b"\0\0\x80?")
    check(sys.float_info.mant_dig >= 53 and (os.cpu_count() or 0) >= LIMITS["threads"])
    return dict(label="CPU scan (fixture)", version=VERSION, device="cpu",
                architecture=platform.machine(), features="scalar IEEE 754",
                runtime=platform.python_implementation() + " " + platform.python_version(),
                metrics=["euclidean"], exact=True, filters=False, scoreKind="squared_l2",
                settings=SETTINGS, limits=LIMITS, freeBytes=shutil.disk_usage(root).free)


def read_export(root, manifest):
    build = manifest["buildId"]
    check(re.fullmatch(r"[0-9]{1,10}(-[0-9]{1,10}){3}", build))
    directory = root / build
    check(not directory.is_symlink() and directory.resolve().parent == root)
    path = directory / "manifest.json"
    check(not path.is_symlink() and path.stat().st_size <= 16384)
    check(json.loads(path.read_bytes()) == manifest)
    cap = capabilities(root)
    check(manifest["v"] == 1 and manifest["indexType"] == ENGINE and
          manifest["metric"] in cap["metrics"] and manifest["layout"] == "float32-le" and
          manifest["idMapping"] == "uint32-le" and manifest["settings"] == SETTINGS and
          manifest["runtime"] == cap["runtime"] and manifest["version"] == VERSION and
          manifest["normalization"] == "none-v1")
    n, d = manifest["count"], manifest["dimension"]
    check(0 < n <= LIMITS["maxRows"] and 0 < d <= LIMITS["maxDimension"])
    check(4 * n * (d + 1) <= LIMITS["scratchBytes"])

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


def cutoff_distance(query, vector, bits):
    """Reproduce the host's rounded Euclidean distance for ambiguous cutoffs."""
    # Float32 coordinates are multiples of 2^-149. Extra low bits let us
    # round the square root with integer arithmetic even for subnormals.
    def units(x):
        return int(math.ldexp(x, 149 + bits))

    def rounded(n):
        shift = n.bit_length() - bits
        if shift <= 0:
            return n
        top, rest = divmod(n, 1 << shift)
        half = 1 << (shift - 1)
        return (top + (rest > half or (rest == half and top & 1))) << shift

    total = 0
    for x, y in zip(query, vector):
        delta = rounded(abs(units(x) - units(y)))
        total = rounded(total + rounded(delta * delta))
    if not total:
        return 0
    root = math.isqrt(total)
    shift = root.bit_length() - bits
    top = root >> shift
    midpoint = ((2 * top + 1) << (shift - 1)) ** 2
    return (top + (total > midpoint or (total == midpoint and top & 1))) << shift


class Fixture:
    def __init__(self, root):
        self.root = root.resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.process = uuid.uuid4().hex
        self.handle = None

    def execute(self, request):
        check(request["v"] == 1 and request["engine"] == ENGINE)
        op = request["op"]
        reply = dict(v=1, engine=ENGINE, op=op, requestId=request["requestId"],
                     process=self.process, status="ok")
        if op in ("capabilities", "status"):
            return dict(reply, capabilities=capabilities(self.root),
                        active=self.handle[0]["buildId"] if self.handle else "")
        check(request["process"] == self.process)
        manifest = request["manifest"]
        reply["manifest"] = manifest
        if op in ("build", "open"):
            matrix, ids = read_export(self.root, manifest)
            self.handle = manifest, matrix, ids
        else:
            check(self.handle and self.handle[0] == manifest)
            if op == "close":
                self.handle = None
            else:
                check(op == "search")
                _, matrix, ids = self.handle
                query, d = array.array("f", request["vector"]), manifest["dimension"]
                count = request["candidateCount"]
                bits = request.get("scoreBits", 64)
                check(type(bits) is int and bits in (53, 64, 113))
                check(len(query) == d and all(map(math.isfinite, query)))
                check(1 <= request["k"] <= count <= LIMITS["maxCandidates"])
                started = time.perf_counter_ns()

                def check_time():
                    check(time.perf_counter_ns() - started < LIMITS["runtimeMs"] * 1_000_000)

                scores = array.array("d")
                for row in range(len(ids)):
                    if row % 256 == 0:
                        check_time()
                    offset = row * d
                    scores.append(math.fsum((matrix[offset+i] - x)**2 for i, x in enumerate(query)))

                # Only a tie across the shortlist boundary can drop a true
                # neighbor before host rescoring. Include accumulation error.
                hits = heapq.nsmallest(count + 1, range(len(ids)), key=lambda r: (scores[r], ids[r]))
                if len(hits) > count:
                    boundary = hits[count-1]
                    cutoff = scores[boundary]
                    next_score = scores[hits.pop()]
                    tolerance = (d + 8) * sys.float_info.epsilon
                    if cutoff and math.isclose(next_score, cutoff, rel_tol=tolerance):
                        # Duplicated vectors have identical host distances.
                        # Round the boundary vector only once, even on large ties.
                        pivot = matrix[boundary*d:(boundary+1)*d]
                        distance = cutoff_distance(query, pivot, bits)

                        def rank(row):
                            if not math.isclose(scores[row], cutoff, rel_tol=tolerance):
                                return (0 if scores[row] < cutoff else 2, scores[row], ids[row])
                            check_time()
                            vector = matrix[row*d:(row+1)*d]
                            value = distance if vector == pivot else cutoff_distance(query, vector, bits)
                            return (1, value, ids[row])

                        hits = heapq.nsmallest(count, range(len(ids)), key=rank)
                check_time()
                reply.update(backendUs=(time.perf_counter_ns()-started)//1000,
                             scoreKind="squared_l2", rows=hits, scores=[scores[r] for r in hits])
        return reply


class Handler(BaseHTTPRequestHandler):
    def do_POST(self):
        try:
            length = int(self.headers["Content-Length"])
            check(self.path == "/engine" and not self.headers.get("Origin"))
            check(self.headers.get_content_type() == "application/json" and 0 < length <= 256*1024)
            request = json.loads(self.rfile.read(length))
            payload = json.dumps(self.server.engine.execute(request), allow_nan=False).encode()
        except (ValueError, TypeError, KeyError, OSError, EOFError, OverflowError):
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
        connection.settimeout(LIMITS["runtimeMs"]/1000)
        return connection, address


def serve(engine, port):
    with Server(("127.0.0.1", port), Handler) as server:
        server.engine = engine
        print(json.dumps(dict(port=server.server_port, **capabilities(engine.root))), flush=True)
        server.serve_forever()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--root", type=Path, default=Path(".graphvdb/workers"))
    args = parser.parse_args()
    serve(Fixture(args.root), args.port)
