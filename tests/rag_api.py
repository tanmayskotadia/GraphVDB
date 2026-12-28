"""Run the legacy document contract against a test binary and local HTTP doubles."""

import argparse
import json
import os
import subprocess
from contextlib import contextmanager
from http.client import HTTPConnection
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from threading import Thread
from unittest.mock import patch
from urllib.request import ProxyHandler, build_opener

import smoke


FIXTURE = json.loads((Path(__file__).parent / "fixtures/bluebird.json").read_text("utf-8"))
DOC, ASK = FIXTURE["document"], FIXTURE["request"]
EMBED = "nomic-embed-text"
A, B = "a" * 32, "b" * 32


class Provider(BaseHTTPRequestHandler):
    """Synthetic 768D vectors and deterministic generation, with no upstream."""

    def log_message(self, *args):
        pass

    def respond(self, route, data, payload=None):
        expected = "/api/inference" if self.server.hosted else "/api/" + route
        auth = "Bearer fixture" if self.server.hosted else None
        self.server.calls.append((self.path, payload))
        if self.path != expected or self.headers.get("Authorization") != auth:
            self.send_error(400)
            return
        self.send_response(200 if self.server.available else 503)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(json.dumps(data).encode())

    def do_GET(self):
        self.respond("tags", {"ready": True})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        prompt = body["prompt"]
        if body["model"] == EMBED:
            # Only the last two coordinates carry information. Truncating to the
            # demo's 16 dimensions would lose every match.
            tail = self.server.vectors.get(prompt, [1, 0])
            self.respond("embeddings", {"embedding": [0] * 766 + tail}, body)
        elif body["model"] == self.server.generator and body.get("stream") is False:
            answer = "Bluebird 47" if DOC["text"] in prompt else "General answer"
            self.respond("generate", {"response": answer}, body)
        else:
            self.send_error(400)


@contextmanager
def fixture_server(binary, hosted):
    with HTTPServer(("127.0.0.1", 0), Provider) as model:
        model.hosted = hosted
        model.generator = "llama3.2:1b" if hosted else "llama3.2"
        model.calls, model.vectors, model.available = [], {}, True
        thread = Thread(target=model.serve_forever, daemon=True)
        thread.start()
        # The sentinel deliberately fails production HTTPS configuration. The
        # test entry point accepts only a port, never a remote URL or secret.
        env = dict(os.environ, MODEL_ORIGIN="test" if hosted else "", PORT="0",
                   APP_ORIGIN="https://fixture.invalid", INFERENCE_KEY="")
        for name in ("GRAPHVDB_DEMO_FILE","OLLAMA_URL","OLLAMA_EMBED_MODEL","OLLAMA_GEN_MODEL","OLLAMA_EMBED_DIMS"):
            env.pop(name, None)
        try:
            with subprocess.Popen([binary, str(model.server_port)], env=env,
                                  stdout=subprocess.PIPE, text=True) as server:
                try:
                    line = server.stdout.readline().strip()
                    if not line.startswith("fixture "):
                        raise RuntimeError(f"Expected the rag_server test binary, got {line!r}")
                    port = int(line.split()[1])
                    print("Local doubles on", model.server_port, "GraphVDB on", port,
                          "hosted" if hosted else "local", flush=True)
                    yield port, model
                finally:
                    server.terminate()
                    server.wait(timeout=5)
        finally:
            model.shutdown()
            thread.join()


class Contract:
    def __init__(self, port, model):
        self.port, self.model = port, model
        self.checks = self.requests = 0

    def expect(self, actual, expected, label):
        if actual != expected:
            raise AssertionError(f"{label}: expected {expected!r}, got {actual!r}")
        self.checks += 1

    def api(self, path, data=None, *, session=A, method=None, status=200, capture=False):
        headers = {"Content-Type": "application/json"}
        if session:
            headers["X-GraphVDB-Session"] = session
        conn = HTTPConnection("127.0.0.1", self.port, timeout=5)
        try:
            body = json.dumps(data).encode() if data is not None else None
            conn.request(method or ("POST" if body else "GET"), path, body, headers)
            result = conn.getresponse()
            self.requests += 1
            self.expect(result.status, status, path)
            if status == 413:
                return  # cpp-httplib rejects oversized bodies before the JSON handler.
            reply = json.load(result)
            if capture:
                print(path, json.dumps(reply))
            return reply
        finally:
            conn.close()

    def bluebird(self):
        api, expect, model = self.api, self.expect, self.model
        status = api("/status")
        expect(status, {"ollamaAvailable": True, "embedModel": EMBED,
                        "provider": "SageMaker" if model.hosted else "Ollama",
                        "genModel": model.generator, "docCount": 0, "docDims": 0,
                        "demoDims": 16, "demoCount": 20}, "initial status")
        if model.hosted:
            for key in (None, "bad", "A" * 32):
                expect(api("/doc/list", session=key, status=400),
                       {"error": "Missing session key"}, "session header")
            api("/doc/insert", DOC, session=None, status=400)
        inserted = api("/doc/insert", DOC, capture=True)
        chunk, = inserted["ids"]
        expect(type(chunk) is int and chunk > 0, True, "numeric chunk ID")
        expect(inserted, {"ids": [chunk], "dims": 768, "chunks": 1}, "insert")
        listing = [{"id": chunk, "title": DOC["title"], "preview": DOC["text"], "words": 13}]
        expect(api("/doc/list", capture=True), listing, "list")
        context = {"id": chunk, "title": DOC["title"], "distance": 0}
        expect(api("/doc/search", ASK, capture=True), {"contexts": [context]}, "search")
        expect(api("/doc/ask", ASK, capture=True),
               {"answer": "Bluebird 47", "model": model.generator,
                "contexts": [dict(context, text=DOC["text"])], "docCount": 1}, "ask")
        # Search embeds once and never generates. Ask embeds and generates once.
        embed = "/api/inference" if model.hosted else "/api/embeddings"
        expect(model.calls, [
            ("/api/inference" if model.hosted else "/api/tags", None),
            (embed, {"model": EMBED, "prompt": DOC["text"]}),
            (embed, {"model": EMBED, "prompt": ASK["question"]}),
            (embed, {"model": EMBED, "prompt": ASK["question"]}),
            ("/api/inference" if model.hosted else "/api/generate",
             {"model": model.generator, "prompt": FIXTURE["prompt"], "stream": False})
        ], "model routes, calls and legacy general prompt")
        print("Captured generation request", json.dumps(model.calls[-1]))
        if model.hosted:
            expect(api("/doc/list", session=B), [], "isolated list")
            expect(api("/doc/search", ASK, session=B), {"contexts": []}, "isolated search")
            expect(api("/doc/ask", ASK, session=B),
                   {"answer": "General answer", "contexts": [], "docCount": 0,
                    "model": model.generator}, "general mode without another tab's context")
            other = api("/doc/insert", dict(DOC, text="Separate meeting."), session=B)
            expect(other["ids"], [chunk], "independent ID spaces")
        else:
            expect(api("/doc/list", session=B), listing, "shared local workspace")
        expect(api(f"/doc/delete/{chunk}", method="DELETE", capture=True), {"ok": True}, "delete")
        expect(api("/doc/list"), [], "list after delete")
        expect(api("/doc/search", ASK), {"contexts": []}, "search after delete")
        if model.hosted:
            expect(api("/doc/list", session=B)[0]["preview"], "Separate meeting.", "isolated delete")
            expect(api(f"/doc/delete/{chunk}", method="DELETE", session=B), {"ok": True}, "B cleanup")

    def input_validation(self):
        session = "f" * 32
        def request(path, data=None, **kwargs):
            return self.api(path, data, session=session, **kwargs)
        self.expect("error" in request("/doc/insert",dict(DOC,text="   ")),True,"blank document")
        # The second chunk fails. The first must never become a committed record.
        self.model.vectors[" ".join(["word"]*31)] = [1]
        failure = request("/doc/insert",dict(DOC,text=" ".join(["word"]*251)))
        self.expect("error" in failure,True,"failed second embedding")
        self.expect(request("/doc/list"),[],"partial document visible")
        title = 'Unicode \u00e9 \U0001f7e6'
        text = "x"*119 + "\U0001f7e6" + "y"
        inserted = request("/doc/insert",dict(title=title,text=text))
        chunk, = inserted["ids"]
        self.expect(request("/doc/list")[0],dict(id=chunk,title=title,preview=text[:120]+"\u2026",words=1),
                    "preview cuts UTF-8 safely")
        self.expect(request(f"/doc/delete/{chunk}",method="DELETE"),{"ok":True},"cleanup")
        request("/doc/delete/"+("9"*30),method="DELETE",status=400)
        print("PASS multi-chunk failure, Unicode preview and ID validation")

    def retrieval(self):
        api, expect = self.api, self.expect
        # Cosine distances 0, 0.7, 0.72 and 1 for query (1, 0).
        self.model.vectors.update({"boundary": [3, 91 ** 0.5], "far": [7, 24], "other": [0, 1]})
        ids = []
        for text in ["match", "boundary", "far"] + ["other"] * 7:
            ids.extend(api("/doc/insert", {"title": text, "text": text})["ids"])
            if len(ids) in (9, 10):
                hits = api("/doc/search", dict(ASK, k=5))["contexts"]
                expect([(h["id"], h["distance"]) for h in hits],
                       [(ids[0], 0), (ids[1], 0.7)], f"cutoff at {len(ids)} chunks")
        for _ in range(5):
            api("/doc/insert", {"title": "more", "text": "match"})
        for path in ("/doc/search", "/doc/ask"):
            for k, count in [(None, 3), (0, 1), (6, 5)]:
                data = {"question": ASK["question"]} if k is None else dict(ASK, k=k)
                expect(len(api(path, data)["contexts"]), count, f"{path} k={k}")

    def limits(self):
        api, expect = self.api, self.expect
        session = "c" * 32
        before = len(self.model.calls)
        api("/doc/insert", dict(DOC, text="x" * 32768), session=session, status=413)
        for doc in [dict(DOC, title="x" * 301), dict(DOC, text="x" * 16001),
                    dict(DOC, text="word " * 911)]:
            expect("error" in api("/doc/insert", doc, session=session), True, "document limit")
        for route in ("/doc/ask", "/doc/search"):
            expect(api(route, {"question": "q" * 2001}, session=session),
                   {"error": "need question"}, "question limit")
        expect(len(self.model.calls), before, "rejected requests should not invoke the model")
        for _ in range(6):
            result = api("/doc/insert", dict(DOC, text="word " * 910), session=session)
            expect(result["chunks"], 4, "four-chunk insert")
        expect("error" in api("/doc/insert", DOC, session=session), True, "session limit")
        expect(len(api("/doc/list", session=session)), 24, "session size")

    def hosted_vectors(self):
        api, expect = self.api, self.expect
        row = {"metadata": "marker", "category": "cs", "embedding": [1] + [0] * 15}
        expect(api("/items?versioned=1")["localCollections"], False, "custom collections local only")
        for method,path in (("GET","/collections"),("POST","/collections"),("GET","/snapshots"),
                            ("POST","/snapshots/open"),("POST","/collections/1/save")):
            conn = HTTPConnection("127.0.0.1", self.port, timeout=5)
            try:
                conn.request(method, path, body="{}" if method == "POST" else None)
                expect(conn.getresponse().status, 404, "hosted collections unavailable")
            finally:
                conn.close()
        first = api("/stats")
        second = api("/stats", session=B)
        expect(first["revision"], second["revision"], "equal starting revisions")
        expect(first["instanceId"] != second["instanceId"], True, "workspace identity")
        a = api("/search?sourceId=1")["hnsw"]
        b = api("/search?sourceId=1", session=B)["hnsw"]
        expect(a["buildId"] != b["buildId"], True, "independent workspace graphs")
        expect(a["instanceId"], first["instanceId"], "graph belongs to first workspace")
        expect(b["instanceId"], second["instanceId"], "graph belongs to second workspace")
        for path in ("/search", "/benchmark"):
            api(f"{path}?sourceId=1&instanceId={first['instanceId']}&revision={first['revision']}",
                session=B, status=409)
        api("/insert", row, session=None, status=400)
        for invalid in (dict(row, metadata="x" * 501), dict(row, category="x" * 33)):
            expect("error" in api("/insert", invalid), True, "hosted vector field limit")
        marker = api("/insert", row)["id"]
        expect(api("/stats")["count"], 21, "session A insert")
        expect(api("/stats", session=B)["count"], 20, "session B count")
        expect(api(f"/delete/{marker}", method="DELETE", session=B), {"ok": False}, "foreign delete")
        expect(api(f"/delete/{marker}", method="DELETE"), {"ok": True}, "own delete")
        session = "d" * 32
        for _ in range(80):
            expect("id" in api("/insert", row, session=session), True, "below demo limit")
        expect("error" in api("/insert", row, session=session), True, "demo limit")
        expect(api("/stats", session=session)["count"], 100, "demo size")

    def outage(self):
        api, expect = self.api, self.expect
        self.model.vectors["short"] = [1]
        expect("error" in api("/doc/insert", dict(DOC, text="short")), True, "reject 767D")
        self.model.vectors["nonfinite"] = [1, float("nan")]
        expect("error" in api("/doc/insert", dict(DOC, text="nonfinite")), True, "reject NaN")
        expect(api("/doc/list"), [], "failed insert")
        self.model.available = False
        expect(api("/status")["ollamaAvailable"], False, "provider offline")
        expect("error" in api("/doc/ask", ASK), True, "embedding unavailable")
        calls = len(self.model.calls)
        query = ",".join(map(str, api("/items")[0]["embedding"]))
        for method in ("bruteforce", "kdtree", "hnsw"):
            result = api(f"/search?v={query}&algo={method}&k=1")
            expect(len(result["results"]), 1, "numeric search during outage")
        expect(len(self.model.calls), calls, "numeric search invoked the model")
        self.model.available = True


def run(binary):
    for hosted in (True, False):
        with fixture_server(binary, hosted) as (port, model):
            contract = Contract(port, model)
            contract.bluebird()
            contract.outage()
            contract.input_validation()
            if hosted:
                contract.limits()
                contract.hosted_vectors()
            contract.retrieval()
            print(f"PASS document API ({contract.checks} checks, {contract.requests} requests)")
            if hosted:
                # The existing smoke test always calls /status. Use its own fresh
                # session and direct loopback connections for the entire AI path.
                with patch.object(smoke, "urlopen", build_opener(ProxyHandler({})).open):
                    smoke.run(f"http://127.0.0.1:{port}", ai=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path, help="Compiled tests/rag_server.cpp")
    if not __debug__:
        parser.error("Run without -O so tests/smoke.py assertions are active")
    run(parser.parse_args().binary.resolve())
