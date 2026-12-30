"""Record paired Search and Ask requests using the local CPU models. No downloads."""
import argparse
import hashlib
import json
import platform
import sys
import time
from http.client import HTTPConnection
from http.server import BaseHTTPRequestHandler
from pathlib import Path

from answers_eval import FIXTURE, configurations, load_cases
from grounded_cpu import scorer
from hybrid_cpu import check_cpu, local_models, request
from phase00 import vector_server
from reranker_api import serving


class Meter(BaseHTTPRequestHandler):
    """Forward local requests unchanged. Count preflights as well as completions."""

    def log_message(self, *args):
        pass

    def forward(self):
        conn = HTTPConnection("127.0.0.1", self.server.model, timeout=200)
        try:
            body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
            conn.request(self.command, self.path, body, {"Content-Type": "application/json"})
            response = conn.getresponse()
            payload = response.read()
            if self.path in ("/api/embeddings", "/api/generate"):
                data = json.loads(payload)
                self.server.calls.append(dict(path=self.path, status=response.status,
                                              input=data.get("prompt_eval_count"),
                                              output=data.get("eval_count")))
            self.send_response(response.status)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(payload)
        finally:
            conn.close()

    do_POST = do_GET = forward


def measure(port, meter, path, body):
    meter.calls = []
    start = time.perf_counter()
    try:
        result = request(port, path, body)
    except TimeoutError as exc:
        result = dict(error=str(exc), failure="timeout")
    except (OSError, RuntimeError) as exc:
        result = dict(error=str(exc), failure="provider")
    return dict(body=body, result=result, ms=(time.perf_counter()-start)*1000, calls=meter.calls)


def run_space(port, meter, name, space, context, k, save):
    parents = {}
    for key, text in space["documents"].items():
        row = measure(port, meter, "/doc/insert", dict(text=text, title=key, contextMode=context))
        save(kind="index", workspace=name, context=context, source=key, **row)
        reply = row["result"]
        if "error" in reply:
            raise RuntimeError(reply)
        parents[key] = reply["documentId"]
    version = {key: reply[key] for key in ("instanceId", "revision")}
    for case in space["cases"]:
        base = dict(question=case["question"], k=k)
        if "only" in case:
            base["filter"] = dict(documentIds=[parents[key] for key in case["only"]])
        for kind, method, settings in configurations(context):
            body = dict(base, **settings)
            if method != "legacy":
                body.update(version)
            row = measure(port, meter, "/doc/" + kind, body)
            save(kind=kind, workspace=name, context=context, case=case["id"], method=method, **row)
            result = row["result"]
            print(name, context, case["id"], kind, method, round(row["ms"], 1),
                  result.get("error", result.get("answer", "")), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if not __debug__:
        parser.error("Enable assertions for CPU verification")
    data = load_cases()
    binary = args.binary.resolve(strict=True)
    args.output.mkdir(parents=True)
    with (args.output / "samples.jsonl").open("x", encoding="utf8") as log:
        def save(**row):
            print(json.dumps(row), file=log, flush=True)

        with scorer(sys.executable) as (_, worker), local_models() as model, serving(Meter) as meter:
            meter.model, meter.calls = model, []
            # The executable pins the actual selection, review and legacy prompt versions.
            save(kind="build", binary=hashlib.sha256(binary.read_bytes()).hexdigest(),
                 fixture=hashlib.sha256(FIXTURE.read_bytes()).hexdigest(), cpu=platform.processor(),
                 platform=platform.platform(), python=platform.python_version(),
                 ollama=request(model, "/api/version"), worker=worker)
            for context in ("none", "metadata", "generated"):
                for name, space in data["workspaces"].items():
                    with vector_server(binary, model_port=meter.server_port, context_window=4096,
                                       reranker=worker) as port:
                        status = request(port, "/status")
                        assert status["ollamaAvailable"] and status["provider"] == "Ollama"
                        run_space(port, meter, name, space, context, data["k"], save)
                        for key in ("embedModel", "genModel"):
                            check_cpu(model, status[key])
                        save(kind="models", context=context, workspace=name,
                             models=[{key: m[key] for key in ("name","digest","size_vram")}
                                     for m in request(model, "/api/ps")["models"]])
            save(kind="end")


if __name__ == "__main__":
    main()
