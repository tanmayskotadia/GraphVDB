"""SageMaker HTTP contract for GraphVDB's two bundled CPU models."""
import json
import subprocess
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.request import Request, urlopen


def ollama(path, payload=None):
    body = None if payload is None else json.dumps(payload).encode()
    req = Request("http://127.0.0.1:11434/api/" + path, body,
                  {"Content-Type": "application/json"})
    with urlopen(req, timeout=53 if body else 2) as response:
        return json.load(response)


def invoke(data):
    text = data.get("prompt")
    if not isinstance(text, str) or not 0 < len(text) <= 32000:
        raise ValueError("Invalid prompt")
    if data.get("model") == "nomic-embed-text":
        vector = ollama("embeddings", {"model": "nomic-embed-text", "prompt": text})["embedding"]
        if len(vector) != 768:
            raise RuntimeError("Unexpected dimensions")
        return {"embedding": vector}
    if data.get("model") == "llama3.2":
        generated = ollama("generate", {
            "model": "llama3.2", "prompt": text, "stream": False,
            "options": {"num_ctx": 4096, "num_predict": 128, "temperature": 0.2},
        })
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
            ready = {"llama3.2:latest", "nomic-embed-text:latest"} <= models
        except Exception:
            ready = False
        self.reply(200 if ready else 503, {"ready": ready})

    def do_POST(self):
        if self.path != "/invocations":
            return self.reply(404, {})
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
            server.serve_forever()
        finally:
            process.terminate()
