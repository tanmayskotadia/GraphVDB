"""Run the legacy document contract against a test binary and local HTTP doubles."""

import argparse
import json
import os
import subprocess
from contextlib import contextmanager
from http.client import HTTPConnection
from http.server import BaseHTTPRequestHandler, HTTPServer, ThreadingHTTPServer
from pathlib import Path
from threading import Event, Thread
from concurrent.futures import ThreadPoolExecutor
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
        self.respond("tags", getattr(self.server,"tags",{"ready":True}))

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        prompt = body["prompt"]
        if self.server.pause == prompt or (self.server.pause == "generate" and body["model"] != EMBED):
            self.server.paused.set()
            if not self.server.resume.wait(5):
                self.send_error(503)
                return
        if body["model"] == EMBED:
            # Only the last two coordinates carry information. Truncating to the
            # demo's 16 dimensions would lose every match.
            tail = self.server.vectors.get(prompt, [1, 0])
            result = {"embedding": [0] * 766 + tail}
            if prompt in self.server.reported_models:
                result["model"] = self.server.reported_models[prompt]
            self.respond("embeddings", result, body)
        elif body["model"] == self.server.generator and body.get("stream") is False:
            answer = "Bluebird 47" if DOC["text"] in prompt else "General answer"
            self.respond("generate", getattr(self.server, "generation_reply", {"response": answer}), body)
        else:
            self.send_error(400)


@contextmanager
def fixture_server(binary, hosted, *, provider=Provider, context_window=0):
    server_class = ThreadingHTTPServer if getattr(provider, "concurrent", False) else HTTPServer
    with server_class(("127.0.0.1", 0), provider) as model:
        model.hosted = hosted
        model.pause = None
        model.paused, model.resume = Event(), Event()
        model.generator = "llama3.2:1b" if hosted else "llama3.2"
        model.calls, model.vectors, model.available = [], {}, True
        model.reported_models = {}
        thread = Thread(target=model.serve_forever, daemon=True)
        thread.start()
        # The sentinel deliberately fails production HTTPS configuration. The
        # test entry point accepts only a port, never a remote URL or secret.
        env = dict(os.environ, MODEL_ORIGIN="test" if hosted else "", PORT="0",
                   VECTORDB_CONTEXT_WINDOW=str(context_window),
                   APP_ORIGIN="https://fixture.invalid", INFERENCE_KEY="")
        for name in ("VECTORDB_DEMO_FILE","OLLAMA_URL","OLLAMA_EMBED_MODEL","OLLAMA_GEN_MODEL","OLLAMA_EMBED_DIMS"):
            env.pop(name, None)
        try:
            with subprocess.Popen([binary, str(model.server_port)], env=env,
                                  stdout=subprocess.PIPE, text=True) as server:
                try:
                    line = server.stdout.readline().strip()
                    if not line.startswith("fixture "):
                        raise RuntimeError(f"Expected the rag_server test binary, got {line!r}")
                    port = int(line.split()[1])
                    print("Local doubles on", model.server_port, "VectorDB on", port,
                          "hosted" if hosted else "local", flush=True)
                    yield port, model
                finally:
                    server.terminate()
                    server.wait(timeout=5)
        finally:
            model.shutdown()
            thread.join()


class Contract:
    def __init__(self, port, model, timeout=5):
        self.port, self.model = port, model
        self.timeout = timeout
        self.checks = self.requests = 0

    def expect(self, actual, expected, label):
        if actual != expected:
            raise AssertionError(f"{label}: expected {expected!r}, got {actual!r}")
        self.checks += 1

    def api(self, path, data=None, *, session=A, method=None, status=200, capture=False):
        headers = {"Content-Type": "application/json"}
        if session:
            headers["X-VectorDB-Session"] = session
        conn = HTTPConnection("127.0.0.1", self.port, timeout=self.timeout)
        try:
            body = json.dumps(data).encode() if data is not None else None
            conn.request(method or ("POST" if body else "GET"), path, body, headers)
            result = conn.getresponse()
            self.requests += 1
            if isinstance(status, tuple):
                self.expect(result.status in status, True, f"{path} status {result.status} not in {status}")
            else:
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
            expect(api("/"), {"service": "VectorDB"}, "hosted service name")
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
        expect = self.expect
        def api(path, body):
            return self.api(path, body, session="1"*32)
        # Cosine distances 0, 0.7, 0.72 and 1 for query (1, 0).
        self.model.vectors.update({"boundary": [3, 91 ** 0.5], "far": [7, 24], "other": [0, 1]})
        ids = []
        for text in ["match", "boundary", "far"] + ["other"] * 7:
            ids.extend(api("/doc/insert", {"title": text, "text": text})["ids"])
            if len(ids) in (9, 10):
                hits = api("/doc/search", dict(ASK, k=5))["contexts"]
                enhanced = api("/doc/search", dict(ASK, k=5, filter={}))
                expect(enhanced["denseAlgorithm"], "bruteforce" if len(ids) == 9 else "hnsw", "method")
                expect([row["id"] for row in enhanced["contexts"]], [ids[0], ids[1]], "enhanced cutoff")
                expect([(h["id"], h["distance"]) for h in hits],
                       [(ids[0], 0), (ids[1], 0.7)], f"cutoff at {len(ids)} chunks")
        for _ in range(5):
            ids.extend(api("/doc/insert", {"title": "more", "text": "match"})["ids"])
        for path in ("/doc/search", "/doc/ask"):
            for k, count in [(None, 3), (0, 1), (6, 5)]:
                data = {"question": ASK["question"]} if k is None else dict(ASK, k=k)
                expect(len(api(path, data)["contexts"]), count, f"{path} k={k}")

        for id in ids:
            self.api(f"/doc/delete/{id}", session="1"*32, method="DELETE")

    def passages(self):
        api, expect, model = self.api, self.expect, self.model
        session = "e" * 32
        def request(path, body=None, **kwargs):
            return api(path, body, session=session, **kwargs)

        def listing():
            return request("/doc/list?details=1")

        def source(id, view, **kwargs):
            return request(f"/doc/source/{id}?instanceId={view['instanceId']}&revision={view['revision']}", **kwargs)

        words = [f"é{i}🟦" for i in range(251)]
        prefix = "  "
        separator = "  \n\t"
        first = prefix + separator.join(words[:250]) + "  "
        second = prefix + separator.join(words) + "  "
        left = request("/doc/insert", dict(title="same", category="ops", text=first), capture=True)
        expect(left["chunks"], 1, "250 words")
        expect(model.calls[-1][1]["prompt"], first, "legacy single window")
        before = listing()
        initial = request("/status")
        last = " ".join(words[220:])
        for invalid in ([1], [1, float("nan")], [[1], 0]):
            model.vectors[last] = invalid
            request("/doc/insert", dict(title="same", category="cs", text=second), status=503)
            expect(listing(), before, "no partial commit")
            expect(request("/status"), initial, "no partial stats")
        del model.vectors[last]
        model.reported_models[last] = "other-encoder"
        request("/doc/insert", dict(title="same", category="cs", text=second), status=503)
        expect(listing(), before, "wrong model on second embedding")
        del model.reported_models[last]
        right = request("/doc/insert", dict(title="same", category="cs", text=second), capture=True)
        expect(right["chunks"], 2, "251 words")
        expect([call[1]["prompt"] for call in model.calls[-2:]], [" ".join(words[:250]), last], "legacy windows")
        view = listing()
        rows = {row["id"]: row for row in view["documents"]}
        expect(list(rows), left["ids"] + right["ids"], "parent and chunk reading order")
        expect([rows[id]["words"] for id in left["ids"] + right["ids"]],
               [250, 250, 31], "count words across whitespace")
        expect([rows[id]["documentTitle"] for id in right["ids"]], ["same", "same"], "parent title")
        expect([rows[id]["title"] for id in right["ids"]], ["same [1/2]", "same [2/2]"], "chunk titles")
        expect(rows[left["ids"][0]]["preview"], first[:120]+"…", "original whitespace in preview")
        expect(next(row["words"] for row in request("/doc/list") if row["id"] == left["ids"][0]),
               first.count(" ")+1, "legacy list remains compatible")
        expect(view["revision"], before["revision"]+1, "one revision for batch")
        request(f"/doc/delete/{left['ids'][0]}?instanceId={view['instanceId']}&revision={before['revision']}",
                method="DELETE", status=409)
        expect(listing(), view, "stale deletion modified the document set")
        expect([row["ordinal"] for row in right["passages"]], [0, 1], "ordered chunks")
        expect(left["documentId"] != right["documentId"], True, "duplicate title parents")
        for result, text, starts in [(left, first, [0]), (right, second, [0, 220])]:
            encoded = text.encode()
            for row, start in zip(result["passages"], starts):
                begin = len(text[:text.index(words[start])].encode()) if start else 0
                end = len(text[:text.index(words[250])].encode()) if len(starts)==2 and not start else len(encoded)
                expect((row["startByte"], row["endByte"]), (begin, end), "UTF-8 half-open offsets")
                expect(source(row["id"], view)["text"], encoded[begin:end].decode(), "raw passage")

        parent = right["documentId"]
        for filter, expected in [({"category":"cs","documentIds":[parent]}, right["ids"]),
                                 ({"category":"ops","documentIds":[parent]}, []),
                                 ({"documentIds":[]}, []), ({"documentIds":[left["documentId"]]}, left["ids"])]:
            calls = len(model.calls)
            result = request("/doc/search", dict(ASK, filter=filter, k=5))
            expect([row["id"] for row in result["contexts"]], expected, "pre-ranking intersection")
            if not expected:
                result = request("/doc/ask", dict(ASK, filter=filter, k=5))
                expect(result["contexts"], [], "empty eligibility")
                expect(len(model.calls), calls, "no model for empty eligibility")
        for filter in ({"documentIds":[0]}, {"documentIds":"all"}, {"category":1}, {"unknown":1}):
            request("/doc/search", dict(ASK, filter=filter, k=5), status=400)
        for k in (0, 6, 1.5):
            request("/doc/ask", dict(ASK, filter={}, k=k), status=400)
        if model.hosted:
            api(f"/doc/source/{left['ids'][0]}?instanceId={view['instanceId']}&revision={view['revision']}",
                session=B, status=409)
            api("/doc/search", dict(ASK, filter={}, instanceId=view["instanceId"]), session=B, status=409)

        def race(pause, path, body, id):
            model.pause = pause
            model.paused.clear()
            model.resume.clear()
            with ThreadPoolExecutor(1) as pool:
                pending = pool.submit(request, path, body, status=409)
                try:
                    assert model.paused.wait(3), "provider did not pause"
                    expect(request(f"/doc/delete/{id}", method="DELETE"), {"ok":True}, "concurrent delete")
                finally:
                    model.resume.set()
                expect("error" in pending.result(), True, "stale reply")
            model.pause = None

        deleted, kept = right["ids"]
        race("generate", "/doc/ask", dict(ASK, filter={"documentIds":[parent]}), deleted)
        after = listing()
        expect(next(row["documentTitle"] for row in after["documents"] if row["id"] == kept),
               "same", "parent title survives deletion")
        expect(request(f"/doc/delete/{deleted}", method="DELETE"), {"ok":False}, "repeat delete")
        expect(listing(), after, "no revision on repeated delete")
        source(deleted, after, status=404)
        source(kept, view, status=409)
        expect(source(kept, after)["text"], second[second.index(words[220]):], "overlap retained")
        race(last, "/doc/insert", dict(title="same", text=second, category="cs"), left["ids"][0])
        expect([row["id"] for row in listing()["documents"]], [kept], "stale batch rejected")
        fresh = request("/doc/insert", dict(title="same", text="new", category="ops"))
        expect(fresh["ids"], [kept+1], "no recycled IDs")
        expect(source(kept, listing())["text"], second[second.index(words[220]):], "source after reinsertion")
        expect([row["id"] for row in request("/doc/search", dict(ASK, filter={"documentIds":[parent]}, k=5))["contexts"]],
               [kept], "surviving parent")
        for id in [kept, *fresh["ids"]]:
            request(f"/doc/delete/{id}", method="DELETE")
        print("PASS 250/251 UTF-8, atomic faults, duplicate titles, pinned filters, deletion and stale generation")

    def large_coordinates(self):
        session = "2"*32
        self.model.vectors["large"] = [1e30, 0]
        inserted = self.api("/doc/insert", {"title":"Large", "text":"large"}, session=session)
        contexts = self.api("/doc/search", {"question":"large"}, session=session)["contexts"]
        self.expect(contexts, [{"id":inserted["ids"][0], "title":"Large", "distance":0}],
                    "finite cosine for large float coordinates")
        self.api(f"/doc/delete/{inserted['ids'][0]}", session=session, method="DELETE")

    def provider_edges(self):
        model, api, expect = self.model, self.api, self.expect
        for path in ("/doc/search", "/doc/ask"):
            api(path, dict(question=" \n\t", retrieval="dense"), status=400)
        expect(len(model.calls), 0, "blank requests rejected before embedding")
        model.vectors.update(zero=[0, 0], tiny=[1e-32, 0], perpendicular=[0, 1e-32])
        api("/doc/insert", dict(title="Empty", text="zero", category="notes"), status=503)
        expect(api("/doc/list"), [], "zero direction cannot be indexed")
        for text in ("perpendicular", "tiny"):
            doc = api("/doc/insert", dict(title="Tiny", text=text, category="notes"))
        query = dict(question="tiny", retrieval="dense")
        build = api("/doc/indexes", dict(instanceId=doc["instanceId"], revision=doc["revision"],
                                         type="ivfflat", nlist=2))
        for method in ("bruteforce", "hnsw", "ivfflat"):
            options = dict(denseAlgorithm=method)
            if method == "ivfflat":
                options.update(buildId=build["buildId"], nprobe=2)
            contexts = api("/doc/search", dict(query, **options))["contexts"]
            expect([(hit["id"], hit["denseScore"]) for hit in contexts], [(2, 0), (1, 1)],
                   "tiny vectors keep direction in "+method)
        api("/doc/search", dict(query, question="zero"), status=503)
        for bad in (dict(model="wrong"), dict(done=False), dict(done_reason="length"),
                    dict(response="  \n")):
            model.generation_reply = dict({"response": "partial"}, **bad)
            expect(set(api("/doc/ask", query, status=503)), {"error"}, "unverified general answer")
        model.generation_reply = dict(response="Ready", done=True, done_reason="stop", model=model.generator)
        expect(api("/doc/ask", query)["answer"], "Ready", "complete general answer")
        print("PASS provider validation, tiny cosine vectors, empty direction, blank questions and incomplete answers")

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
        if not self.model.hosted:
            self.model.tags = {"models":[{"name":EMBED+":latest"}]}
            status = api("/status")
            expect(status["missingModels"], [self.model.generator], "missing generator")
            expect(status["ollamaAvailable"], False, "missing models are not ready")
            self.model.tags["models"].append({"name":self.model.generator+":latest"})
            expect(api("/status")["ollamaAvailable"], True, "installed tags")
            del self.model.tags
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
            Contract(port, model).provider_edges()
        with fixture_server(binary, hosted) as (port, model):
            contract = Contract(port, model)
            contract.bluebird()
            contract.outage()
            contract.input_validation()
            if hosted:
                contract.limits()
                contract.hosted_vectors()
            contract.retrieval()
            contract.passages()
            contract.large_coordinates()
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
