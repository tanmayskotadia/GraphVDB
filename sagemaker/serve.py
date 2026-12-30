"""SageMaker HTTP contract for VectorDB's two bundled CPU models."""
import json
import os
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event, Thread
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.error import HTTPError
from urllib.request import Request, urlopen


ready = Event()
options = {"num_ctx": 2048, "num_predict": 96, "temperature": 0.2, "num_thread": 2}


def ollama(path, payload=None, timeout=None):
    body = None if payload is None else json.dumps(payload).encode()
    req = Request("http://127.0.0.1:11434/api/" + path, body,
                  {"Content-Type": "application/json"})
    with urlopen(req, timeout=timeout or (53 if body else 2)) as response:
        return json.load(response)


def prefetch_weights(directory):
    # Serverless fetches container image blocks on demand. Read independent
    # ranges concurrently so Ollama can load from the OS page cache.
    def read_range(path, start, count):
        with path.open("rb", buffering=0) as f:
            f.seek(start)
            while count:
                n = len(f.read(min(count, 1024 * 1024)))
                if not n:
                    raise OSError("Incomplete model blob")
                count -= n

    span = 8 * 1024 * 1024
    with ThreadPoolExecutor(max_workers=24) as pool:
        jobs = []
        for path in sorted(directory.glob("sha256-*")):
            size = path.stat().st_size
            if size >= span:
                for start in range(0, size, span):
                    jobs.append(pool.submit(read_range, path, start, min(span, size - start)))
        for job in jobs:
            job.result()


def warmup():
    # Load weights in the startup window, outside the per-invocation deadline.
    try:
        start = time.monotonic()
        prefetch_weights(Path(os.environ["OLLAMA_MODELS"]) / "blobs")
        print("Weights cached in", round(time.monotonic() - start, 2), "s")
        ollama("generate", {"model": "llama3.2:1b", "prompt": "Hi", "stream": False,
                            "options": {**options, "num_predict": 1}}, timeout=130)
        print("Llama loaded")
        result = ollama("embeddings", {"model": "nomic-embed-text", "prompt": "Hi"}, timeout=40)
        if len(result["embedding"]) == 768:
            print("Embeddings ready")
            ready.set()
    except Exception as error:
        print("Model startup failed", type(error).__name__, str(error)[:120])


def invoke(data):
    text = data.get("prompt")
    if not isinstance(text, str) or not text.strip() or len(text) > 32000:
        raise ValueError("Invalid prompt")
    if "grounded" in data:
        if data.get("model") != "llama3.2:1b" or data["grounded"] not in ("measure", "extract"):
            raise ValueError("Invalid extraction request")
        measure = data["grounded"] == "measure"
        settings = dict(options, num_gpu=0, temperature=0)
        if measure:
            settings["num_predict"] = 1
        try:
            reply = ollama("generate", {
                "model": data["model"], "prompt": text, "stream": False, "options": settings,
                "format": "json", "truncate": False, "shift": False,
            })
        except HTTPError as error:
            if measure and error.code == 400:
                return {"status": "source_only"}
            raise
        return {k: reply.get(k) for k in ("model", "done", "done_reason", "prompt_eval_count",
                                         "eval_count", "response")}
    if data.get("model") == "nomic-embed-text":
        vector = ollama("embeddings", {"model": "nomic-embed-text", "prompt": text})["embedding"]
        if len(vector) != 768:
            raise RuntimeError("Unexpected dimensions")
        return {"embedding": vector}
    if data.get("model") in ("llama3.2", "llama3.2:1b"):
        generated = ollama("generate", {
            "model": "llama3.2:1b", "prompt": text, "stream": False, "options": options,
        })
        if (generated.get("model") != "llama3.2:1b" or generated.get("done") is not True
                or generated.get("done_reason") != "stop"
                or not isinstance(generated.get("response"), str) or not generated["response"].strip()):
            raise RuntimeError("Incomplete or unexpected generation")
        return {"response": generated["response"]}
    raise ValueError("Unknown model")


class Handler(BaseHTTPRequestHandler):
    def reply(self, code, data):
        body = json.dumps(data, ensure_ascii=False, allow_nan=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path != "/ping":
            return self.reply(404, {})
        try:
            models = {m["name"] for m in ollama("tags")["models"]}
            healthy = ready.is_set() and {"llama3.2:1b", "nomic-embed-text:latest"} <= models
        except Exception:
            healthy = False
        self.reply(200 if healthy else 503, {"ready": healthy})

    def do_POST(self):
        if self.path != "/invocations":
            return self.reply(404, {})
        if not ready.is_set():
            return self.reply(503, {"error": "Starting models"})
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 1 <= size <= 160000:
                return self.reply(413, {})
            output = invoke(json.loads(self.rfile.read(size)))
        except (ValueError, AttributeError):
            return self.reply(400, {"error": "Invalid input"})
        except Exception as error:
            print("Inference failed", type(error).__name__)
            return self.reply(502, {"error": "Inference unavailable"})
        self.reply(200, output)


if __name__ == "__main__":
    server = ThreadingHTTPServer(("0.0.0.0", 8080), Handler)
    with subprocess.Popen(["ollama", "serve"]) as process:
        try:
            for _ in range(100):
                if process.poll() is not None:
                    raise RuntimeError("Model server stopped")
                try:
                    ollama("version")
                    break
                except OSError:
                    time.sleep(0.1)
            Thread(target=warmup, daemon=True).start()
            server.serve_forever()
        finally:
            process.terminate()
