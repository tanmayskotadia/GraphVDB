"""Opt-in CPU check with already installed Ollama models and two temporary local servers."""
import argparse
import json
import os
import socket
import subprocess
import time
from contextlib import contextmanager
from http.client import HTTPConnection
from pathlib import Path

from phase00 import vector_server
from rag_api import DOC


def request(port, path, body=None):
    conn = HTTPConnection("127.0.0.1", port, timeout=210)
    try:
        conn.request("GET" if body is None else "POST", path,
                     json.dumps(body) if body is not None else None, {"Content-Type": "application/json"})
        response = conn.getresponse()
        data = json.load(response)
        if response.status != 200 or "error" in data:
            raise RuntimeError(f"{path} returned {response.status} {data}")
        return data
    finally:
        conn.close()


@contextmanager
def local_models():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    env = dict(os.environ, OLLAMA_HOST=f"127.0.0.1:{port}", OLLAMA_NO_CLOUD="1",
               CUDA_VISIBLE_DEVICES="-1", ROCR_VISIBLE_DEVICES="-1", HIP_VISIBLE_DEVICES="-1",
               OLLAMA_VULKAN="0", GGML_VK_VISIBLE_DEVICES="-1", OLLAMA_NUM_PARALLEL="1")
    with subprocess.Popen(["ollama", "serve"], env=env, stderr=subprocess.DEVNULL) as process:
        try:
            deadline = time.monotonic() + 20
            while process.poll() is None:
                try:
                    print("Ollama", request(port, "/api/version"))
                    break
                except ConnectionRefusedError:
                    if time.monotonic() >= deadline:
                        raise
                    time.sleep(0.25)
            else:
                raise RuntimeError("Temporary Ollama process exited during startup")
            yield port
        finally:
            process.terminate()
            process.wait(timeout=15)


def check_cpu(port, model):
    active = request(port, "/api/ps")["models"]
    print("Models", [(m["name"], m["digest"], m["size_vram"]) for m in active])
    assert any(m["name"].split(":")[0] == model for m in active)
    assert all(m["size_vram"] == 0 for m in active)


def check_retrieval(port, model_port):
    status = request(port, "/status")
    assert status["ollamaAvailable"] and status["provider"] == "Ollama"
    source = request(port, "/doc/insert", dict(DOC, category="ops"))
    assert source["dims"] == 768
    request(port, "/doc/insert", dict(title="Transit", text="Red trains stop at platform 8.", category="rail"))
    check_cpu(model_port, status["embedModel"])
    listing = request(port, "/doc/list?details=1")
    version = {k: listing[k] for k in ("instanceId", "revision")}
    ready = request(port, "/doc/indexes", dict(version, type="ivfflat", nlist=2))
    question = "Which room hosts the Project Lanternbay planning meetings? Give just the room name and number."
    for mode, lexical in ((None, None), ("dense", None), ("bm25", None), ("tfidf", None),
                          ("hybrid", None), ("hybrid", "tfidf")):
        methods = ("bruteforce", "hnsw", "ivfflat") if mode in ("dense", "hybrid") else (None,)
        for method in methods:
            body = dict(question=question, k=1)
            if mode:
                body.update(version, retrieval=mode)
            if lexical:
                body.update(lexicalMethod=lexical)
            if method:
                body.update(denseAlgorithm=method)
            if method == "ivfflat":
                body.update(nprobe=2, buildId=ready["buildId"])
            result = request(port, "/doc/search", body)
            hit, = result["contexts"]
            print(mode, method, hit)
            assert hit["id"] == source["ids"][0]
            if mode == "hybrid":
                assert result["lexicalMethod"] == (lexical or "bm25")
                assert hit[result["lexicalMethod"]+"Rank"] == hit["fusedRank"] == 1
            if method:
                assert result["denseAlgorithm"] == method
            if method == methods[0]:
                answer = request(port, "/doc/ask", body)
                print("Answer", answer["model"], answer["answer"])
                assert answer["contexts"][0]["id"] == hit["id"]
                assert "bluebird" in answer["answer"].lower() and "47" in answer["answer"]
                check_cpu(model_port, status["genModel"])
    print("PASS real local CPU provider, classic, both hybrid choices and all dense indexes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path, help="Freshly compiled backend/main.cpp server")
    if not __debug__:
        parser.error("Run without -O to enable assertions")
    binary = parser.parse_args().binary.resolve()
    with local_models() as model, vector_server(binary, model_port=model) as server:
        check_retrieval(server, model)
