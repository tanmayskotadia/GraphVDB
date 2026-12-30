"""Single-process loopback scorer. No model download or upstream inference."""
import argparse
import json
import math
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from importlib.metadata import version
from pathlib import Path

from model import BATCH_SIZE, DEFAULT_DIR, MODEL, REVISION, CrossEncoder


MAX_PAIRS = 8
MAX_BYTES = 128 * 1024


def score(model, request, timeout=None):
    start = time.perf_counter()
    deadline = start + timeout if timeout is not None else None
    if "deadlineMs" in request:
        expires = request["deadlineMs"]
        if type(expires) is not int or not 0 < expires < 2**63:
            raise ValueError("Invalid deadline")
        remaining = expires / 1000 - time.time()
        deadline = start + (min(timeout, remaining) if timeout is not None else remaining)
    query = request["query"]
    passages = request["passages"]
    if not isinstance(query, str) or not query.strip() or len(query.encode()) > 2000:
        raise ValueError("Invalid query")
    if not isinstance(passages, list) or not 1 <= len(passages) <= MAX_PAIRS:
        raise ValueError("Invalid passage count")
    pairs = []
    ids = set()
    for passage in passages:
        key, text = passage["id"], passage["text"]
        title = passage.get("title", "")
        if type(key) is not int or not 1 <= key <= 2147483647 or key in ids:
            raise ValueError("Invalid passage ID")
        if not isinstance(text, str) or not text.strip() or not isinstance(title, str):
            raise ValueError("Invalid passage")
        ids.add(key)
        pairs.append((query, title + "\n" + text if title else text))

    scores = []
    batches = 0
    for i in range(0, len(pairs), BATCH_SIZE):
        if deadline is not None and time.perf_counter() >= deadline:
            raise TimeoutError("Scoring deadline expired")
        batch = model.predict(pairs[i:i + BATCH_SIZE], deadline=deadline)
        batches += 1
        for passage, prediction in zip(passages[i:i + BATCH_SIZE], batch, strict=True):
            scores.append(dict(id=passage["id"], **prediction))
    end = time.perf_counter()
    if deadline is not None and end >= deadline:
        raise TimeoutError("Scoring deadline expired")
    return dict(scores=scores, elapsedMs=(end - start) * 1000, batches=batches,
                model=model.model_id, revision=model.revision, device=model.device, maxTokens=model.limit)


def calibrate(model):
    import psutil

    # Exercise full-length pairs even when the first live query is short.
    passages = [dict(id=i+1, text="word " * model.limit) for i in range(MAX_PAIRS)]
    def measure(count):
        return score(model, dict(query="word", passages=passages[:count]))["elapsedMs"]

    measure(BATCH_SIZE)
    timings = {n: measure(n) for n in (1, BATCH_SIZE, MAX_PAIRS)}
    # Allow for scheduling and loopback overhead on a busy machine.
    timeout = math.ceil(3 * max(timings.values()))
    return dict(model=MODEL, revision=REVISION, tokenizerRevision=REVISION,
                packages={name: version(name) for name in ("onnxruntime", "tokenizers", "numpy", "psutil")},
                device=model.device, providers=model.providers, maxTokens=model.limit,
                batchSize=BATCH_SIZE, warmRssBytes=psutil.Process().memory_info().rss,
                calibrationMs=timings, timeoutMs=timeout)


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def reject_size(self, size):
        self.send_error(413)
        # Closing a Windows socket while the client is still writing can
        # replace the 413 response with a connection reset. Discard only a
        # bounded amount after sending the error, without parsing the body.
        remaining = min(size, 2 * MAX_BYTES)
        deadline = time.monotonic() + 0.25
        try:
            while remaining > 0:
                timeout = deadline - time.monotonic()
                if timeout <= 0:
                    break
                self.connection.settimeout(timeout)
                part = self.rfile.read1(min(remaining, 16384))
                if not part:
                    break
                remaining -= len(part)
        except OSError:
            pass  # Client already closed or stopped sending.

    def do_POST(self):
        if self.path != "/score" or self.headers.get_content_type() != "application/json" or "Origin" in self.headers:
            self.send_error(400)
            return
        try:
            size = int(self.headers["Content-Length"])
            if not 0 < size <= MAX_BYTES:
                return self.reject_size(size)
            request = json.loads(self.rfile.read(size))
            result = score(self.server.model, request, self.timeout)
            payload = json.dumps(result, allow_nan=False).encode()
        except (ValueError, KeyError, TypeError, RecursionError):
            self.send_error(400)
            return
        except TimeoutError:
            self.send_error(504)
            return
        except Exception:
            self.send_error(503)
            return
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_DIR)
    parser.add_argument("--port", type=int, default=0)
    args = parser.parse_args()
    model = CrossEncoder(args.model_dir)
    info = calibrate(model)
    Handler.timeout = info["timeoutMs"] / 1000
    with HTTPServer(("127.0.0.1", args.port), Handler) as server:
        server.model = model
        print(json.dumps(dict(port=server.server_port, **info)), flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()
