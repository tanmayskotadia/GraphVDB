"""Build from source and run the engine, vector HTTP and offline RAG checks."""

import os
import socket
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
WINDOWS = os.name == "nt"


def run(*args):
    print("+", *args, flush=True)
    subprocess.run(args, cwd=ROOT, check=True)


def build(folder, name, source, *, server=False):
    binary = folder / (name + ".exe" if WINDOWS else name)
    flags, libs = [], []
    if WINDOWS and server:
        flags = ["-D_WIN32_WINNT=0x0A00", "-static"]
        libs = ["-lws2_32", "-lcrypt32"]
    elif not WINDOWS:
        flags = ["-pthread"]
    run("g++", "-std=c++17", "-O2", *flags, source, "-o", binary, *libs)
    return binary


@contextmanager
def vector_server(binary, *, demo_file=None, snapshot_dir=None, model_port=None, context_window=0,
                  reranker=None, worker=None):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    env = dict(os.environ, PORT=str(port), GRAPHVDB_SNAPSHOT_DIR=str(snapshot_dir or binary.parent/"snapshots"))
    env["GRAPHVDB_CONTEXT_WINDOW"] = str(context_window)
    for name in ("APP_ORIGIN", "MODEL_ORIGIN", "INFERENCE_KEY"):
        env.pop(name, None)
    for key in ("GRAPHVDB_DEMO_FILE","OLLAMA_URL","OLLAMA_EMBED_MODEL","OLLAMA_GEN_MODEL","OLLAMA_EMBED_DIMS"):
        env.pop(key, None)
    if demo_file:
        env["GRAPHVDB_DEMO_FILE"] = str(demo_file)
    if model_port is not None:
        env["OLLAMA_URL"] = f"http://127.0.0.1:{model_port}"
    env.pop("GRAPHVDB_RERANK_PORT", None)
    env.pop("GRAPHVDB_RERANK_TIMEOUT_MS", None)
    for key in list(env):
        if key.startswith("GRAPHVDB_WORKER_"):
            del env[key]
    if worker:
        env.update({f"GRAPHVDB_WORKER_{key}": str(value) for key, value in worker.items()})
    if reranker:
        env["GRAPHVDB_RERANK_PORT"] = str(reranker["port"])
        env["GRAPHVDB_RERANK_TIMEOUT_MS"] = str(reranker["timeoutMs"])
    with subprocess.Popen([binary], cwd=ROOT, env=env) as app:
        try:
            deadline = time.monotonic() + 10
            while app.poll() is None:
                try:
                    with socket.create_connection(("127.0.0.1", port), timeout=1):
                        break
                except ConnectionRefusedError:
                    if time.monotonic() >= deadline:
                        raise
                    time.sleep(0.05)
            if app.poll() is not None:
                raise RuntimeError(f"New server exited with code {app.returncode}")
            yield port
        finally:
            app.terminate()
            app.wait(timeout=5)


def main():
    evidence = ROOT / "build" / "evidence"
    evidence.mkdir(parents=True, exist_ok=True)
    folder = Path(tempfile.mkdtemp(prefix="phase00-", dir=evidence))
    print("Fresh build in", folder, flush=True)
    run(build(folder, "vector_tests", "tests/vector_tests.cpp"))
    run(build(folder, "document_tests", "tests/document_tests.cpp"))
    run(build(folder, "exact_tests", "tests/exact_tests.cpp"))
    run(build(folder, "hnsw_tests", "tests/hnsw_tests.cpp"))
    run(build(folder, "vamana_tests", "tests/vamana_tests.cpp"))
    run(build(folder, "ivf_tests", "tests/ivf_tests.cpp"))
    run(build(folder, "ivfpq_tests", "tests/ivfpq_tests.cpp"))
    run(build(folder, "compact_tests", "tests/compact_tests.cpp"))
    run(build(folder, "trace_tests", "tests/trace_tests.cpp"))
    run(build(folder, "filter_tests", "tests/filter_tests.cpp"))
    run(build(folder, "snapshot_tests", "tests/snapshot_tests.cpp"), folder)
    run(build(folder, "collection_tests", "tests/collection_tests.cpp"))
    server = build(folder, "graphvdb", "main.cpp", server=True)
    with vector_server(server) as port:
        run(sys.executable, "tests/vector_api.py", f"http://127.0.0.1:{port}")
        run(sys.executable, "tests/collection_api.py", str(port))
        run(sys.executable, "tests/trace_api.py", str(port))
        run(sys.executable, "tests/filter_api.py", str(port))
    run(sys.executable, "-u", "tests/worker_api.py", server)
    run(sys.executable, "-u", "tests/vamana_api.py", server)
    run(sys.executable, "tests/snapshot_api.py", server)
    run(sys.executable, "tests/ivfpq_api.py", server)
    run(sys.executable, "-u", "tests/reranker_api.py", server)
    fixture = build(folder, "rag_server", "tests/rag_server.cpp", server=True)
    run(sys.executable, "-u", "tests/rag_api.py", fixture)
    run(sys.executable, "-u", "tests/hybrid_api.py", fixture)
    run(sys.executable, "-u", "tests/context_api.py", fixture)
    run(sys.executable, "-u", "tests/grounded_api.py", fixture)
    run(sys.executable, "-u", "tests/grounded_hosted.py")
    print("PASS Phase 00 offline checks")


if __name__ == "__main__":
    main()
