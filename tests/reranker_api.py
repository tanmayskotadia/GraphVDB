"""Exercise the production adapter and real worker protocol without ML dependencies."""
import json
import sys
from contextlib import contextmanager
from http.client import HTTPConnection
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from threading import Event, Thread
from unittest.mock import patch

from phase00 import ROOT, vector_server
from rag_api import Contract, Provider

sys.path.insert(0, str(ROOT / "reranker"))
from worker import Handler, score


QUESTION = "What is the capital of France?"
TEXTS = ["What is the capital of France? See the next page.", "Paris is the capital of France."]
TITLE = "Geography"


@contextmanager
def serving(handler, port=0):
    with HTTPServer(("127.0.0.1", port), handler) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield server
        finally:
            server.shutdown()
            thread.join()


@contextmanager
def application(binary, settings):
    with serving(Provider) as provider:
        provider.hosted, provider.available, provider.pause = False, True, None
        provider.generator = "llama3.2"
        provider.calls, provider.vectors, provider.reported_models = [], {}, {}
        with vector_server(binary, model_port=provider.server_port, reranker=settings) as port:
            yield Contract(port, provider, timeout=65)


def exercise(c, fake=None):
    ids = [c.api("/doc/insert", dict(title=TITLE, text=text, contextMode="metadata"))["ids"][0]
           for text in TEXTS]
    query = dict(question=QUESTION, retrieval="hybrid", k=1)
    prior = c.api("/doc/search", query)
    c.expect(prior["contexts"][0]["id"], ids[0], "fusion order")
    c.expect("rerankTruncated" in prior["contexts"][0], False, "no scoring metadata when off")
    c.expect(c.api("/doc/search", dict(query, rerank="off")), prior, "off")
    if fake:
        for invalid in ("auto", "", None, True, 1):
            c.api("/doc/search", dict(query, rerank=invalid), status=400)
        for mode in ("bm25", "dense"):
            c.api("/doc/ask", dict(query, retrieval=mode, rerank="prefer"), status=400)
        c.api("/doc/ask", dict(query, rerank="off"))
        for mode in ("prefer", "require"):
            empty = c.api("/doc/ask", dict(query, rerank=mode, filter={"documentIds": []}))
            c.expect((empty["contexts"], empty["warnings"]), ([], []), "empty selection")
        c.expect(fake.calls, [], "no implicit scoring")
    required = dict(query, rerank="require")
    for route in ("/doc/search", "/doc/ask"):
        hit, = c.api(route, required)["contexts"]
        c.expect(hit["id"], ids[1], "scored winner before k")
        c.expect(hit["rerankTruncated"], False, "short pair fits")
        c.expect(hit["rerankTokens"] > 0, True, "actual pair length")
    c.expect(hit["text"], TEXTS[1], "original text for Ask")
    if fake:
        expected = [(QUESTION, TITLE + "\n" + text) for text in TEXTS]
        c.expect(fake.calls, [expected, expected], "unaltered pairs on both routes")
        fake.fail = True
        before = len(c.model.calls)
        c.api("/doc/ask", required, status=503)
        c.expect(len(c.model.calls), before + 1, "no generation after failure")
        result = c.api("/doc/ask", dict(query, rerank="prefer"))
        c.expect(result["contexts"], [dict(prior["contexts"][0], text=TEXTS[0])], "generate from fusion")
        c.expect("unavailable" in result["warnings"][-1], True, "worker outage explained")
        c.expect(TEXTS[0] in c.model.calls[-1][1]["prompt"], True, "original winner in prompt")
        c.expect(c.api("/doc/search", query), prior, "worker failure leaves hybrid usable")
    print("PASS Search and Ask", ids[0], "->", ids[1], c.checks, "checks")


class Fake:
    model_id, revision, device, limit = "test-double", "fixture-v1", "CPU", 128

    def __init__(self):
        self.calls = []
        self.fail = False

    def predict(self, pairs, deadline=None):
        self.calls.append(pairs)
        if self.fail:
            raise RuntimeError("offline")
        return [dict(score=float(text.endswith(TEXTS[1])), tokens=len(text.split()), truncated=False)
                for _, text in pairs]


def limits(rows):
    for count in range(1, 9):
        fake = Fake()
        result = score(fake, dict(query=QUESTION, passages=rows[:count]))
        assert [len(call) for call in fake.calls] == [min(4, count-i) for i in range(0, count, 4)]
        assert [row["id"] for row in result["scores"]] == list(range(1, count+1))
    fake = Fake()
    request = dict(query=QUESTION, passages=rows)
    for bad in (dict(request, passages=rows + [dict(id=9, text="extra")]),
                dict(request, query="é" * 1001), dict(request, deadlineMs=True)):
        try:
            score(fake, bad)
        except ValueError:
            continue
        raise AssertionError("invalid size or deadline accepted")
    assert not fake.calls
    # Expiration in the queue, between batches and after the last batch.
    for clock, calls in [([0, 1], 0), ([0, 0, 1], 1), ([0, 0, 0, 1], 2)]:
        fake.calls.clear()
        with patch("worker.time.perf_counter", side_effect=clock):
            try:
                score(fake, request, timeout=1)
            except TimeoutError:
                assert len(fake.calls) == calls
            else:
                raise AssertionError("returned expired scores")
    print("PASS 14c batch sizes 1-8, byte and pair limits, shared deadline and late batch rejection")


class Shuffled(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.last = request
        if self.server.disconnect:
            self.close_connection = True
            return
        if self.server.pause:
            self.server.started.set()
            self.server.wait_expired = not self.server.release.wait(5)
            return
        rows = [dict(id=p["id"], score=i, tokens=100+i, truncated=i == 7)
                for i, p in enumerate(request["passages"])]
        rows[0].update(self.server.invalid)
        reply = dict(scores=rows[3:] + rows[:3], model="shuffled", revision="v3", device="CPU",
                     maxTokens=107, elapsedMs=0.25, batches=2)
        reply.update(self.server.metadata)
        payload = json.dumps(reply).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)


def shuffled(binary):
    with serving(Shuffled) as server:
        server.pause, server.wait_expired, server.invalid, server.metadata = False, False, {}, {}
        server.disconnect = False
        server.started, server.release = Event(), Event()
        settings = dict(port=server.server_port, timeoutMs=500)
        with application(binary, settings) as c:
            # Equal dense vectors and no lexical match preserve insertion order.
            question = "Which city?"
            title = "Café 東京"
            source = "alpha\t  beta\n" * 130
            ids = c.api("/doc/insert", dict(title=title, text=source, contextMode="metadata"))["ids"]
            c.expect(len(ids), 2, "overlapping chunks")
            texts = ["alpha\t  beta\n" * 125, "alpha\t  beta\n" * 20]
            for i in range(7):
                text = f"note {i}"
                texts.append(text)
                ids.extend(c.api("/doc/insert", dict(title=title, text=text))["ids"])
            query = dict(question=question, retrieval="hybrid", k=2, rerank="require")
            for path in ("/doc/search", "/doc/ask"):
                response = c.api(path, query)
                hits, report = response["contexts"], response["rerank"]
                c.expect(report.pop("elapsedMs") > 0, True, "measured adapter time")
                c.expect(report, dict(mode="require", status="applied", model="shuffled", revision="v3",
                                      device="CPU", maxTokens=107, workerMs=0.25, pairs=8, batches=2),
                         "identity and time from this response")
                c.expect([(h["fusedRank"], h["rank"], h["rerankScore"]) for h in hits],
                         [(8, 1, 7), (7, 2, 6)], "before and after ranks, raw logits")
                c.expect(server.last["query"], question, "original question")
                c.expect(server.last["deadlineMs"] > 0, True, "deadline propagated")
                c.expect(server.last["passages"], [dict(id=i, title=title, text=t)
                         for i, t in zip(ids[:8], texts[:8])], "source title and original slices, no prefix")
                c.expect([(h["id"], h["rerankTokens"], h["rerankTruncated"]) for h in hits],
                         [(ids[7], 107, True), (ids[6], 106, False)], "shuffled ID and metadata")
            preferred = dict(query, rerank="prefer", k=5)
            off = dict(preferred, rerank="off")
            prior = c.api("/doc/search", off)
            c.expect([r["id"] for r in prior["contexts"]], ids[:5], "full prior top k")
            for invalid in (dict(tokens=0), dict(tokens=108), dict(tokens=1.5), dict(truncated=1),
                            dict(id=ids[1]), dict(id=ids[8]), dict(score="NaN"),
                            dict(score=float("nan")), dict(score=float("inf"))):
                server.invalid = invalid
                c.api("/doc/search", query, status=503)
                result = c.api("/doc/search", preferred)
                c.expect(result["contexts"], prior["contexts"], "discard entire invalid batch")
                c.expect("invalid response" in result["warnings"][-1], True, "malformed response explained")
            server.invalid = {}
            for bad in (dict(model=""), dict(revision=None), dict(device="GPU"), dict(maxTokens=0),
                        dict(elapsedMs=-1), dict(elapsedMs="fast"), dict(batches=9)):
                server.metadata = bad
                c.api("/doc/search", query, status=503)
                fallback = c.api("/doc/search", preferred)
                c.expect(fallback["contexts"], prior["contexts"], "untrusted metadata discarded")
                c.expect(fallback["rerank"]["status"], "fallback", "no false success")
                c.expect("model" in fallback["rerank"], False, "no model on failure")
            server.metadata = {}
            server.disconnect = True
            result = c.api("/doc/search", preferred)
            c.expect(result["contexts"], prior["contexts"], "disconnect retains all five results")
            c.expect("unavailable" in result["rerank"]["reason"], True, "early disconnect is not a timeout")
            server.disconnect = False
            for mode in ("prefer", "require"):
                server.pause = True
                server.started.clear()
                server.release = Event()
                try:
                    before = len(c.model.calls)
                    if mode == "prefer":
                        result = c.api("/doc/search", preferred)
                        c.expect(result["contexts"], prior["contexts"], "timeout retains all five results")
                        c.expect("timed out" in result["warnings"][-1], True, "timeout explained")
                        report = result["rerank"]
                        c.expect((report["status"], report["mode"]), ("fallback", "prefer"), "fallback status")
                        c.expect(report["reason"] in result["warnings"][-1], True, "timeout reason")
                    else:
                        error = c.api("/doc/ask", query, status=503)
                        c.expect("timed out" in error["error"], True, "required timeout")
                    assert server.started.is_set() and not server.wait_expired
                    c.expect(len(c.model.calls), before+1, "no retry or generation after timeout")
                finally:
                    server.pause = False
                    server.release.set()
                c.expect(c.api("/doc/search", preferred)["contexts"][0]["id"], ids[7], "scoring recovers")
            c.expect(c.api("/doc/search", off), prior, "unchanged fusion")
            print("PASS original spans, shuffled scores, invalid metadata, timeout and recovery", c.checks)


def main(binary):
    fake = Fake()
    rows = [dict(id=i+1, text=text) for i, text in enumerate(TEXTS * 4)]
    limits(rows)
    shuffled(binary)
    for bad in ([], rows * 2, rows[:1] * 2, [dict(id=True, text="test")]):
        try:
            score(fake, dict(query=QUESTION, passages=bad))
        except ValueError:
            continue
        raise AssertionError("invalid batch accepted")
    with serving(Handler) as server:
        server.model = fake
        settings = dict(port=server.server_port, timeoutMs=2000)
        for size in (128 * 1024 + 1, 192 * 1024):
            client = HTTPConnection("127.0.0.1", server.server_port, timeout=2)
            try:
                client.request("POST", "/score", b"x" * size, {"Content-Type": "application/json"})
                response = client.getresponse()
                assert response.status == 413 and response.read() and not fake.calls
            finally:
                client.close()
        with application(binary, settings) as c:
            exercise(c, fake)
    for config in (None, dict(port="invalid", timeoutMs=1), settings):
        with application(binary, config) as c:
            c.api("/doc/insert", dict(title=TITLE, text=TEXTS[0]))
            query = dict(question=QUESTION, retrieval="hybrid")
            c.api("/doc/search", dict(query, rerank="require"), status=503)
            prior = c.api("/doc/search", query)
            c.expect(len(prior["contexts"]), 1, "ordinary hybrid")
            result = c.api("/doc/search", dict(query, rerank="prefer"))
            c.expect(result["contexts"], prior["contexts"], "prior order without worker")
            c.expect(bool(result["warnings"]), True, "outage warning")
            if config == settings:
                with serving(Handler, settings["port"]) as restarted:
                    restarted.model = Fake()
                    result = c.api("/doc/search", dict(query, rerank="prefer"))
                    c.expect(result["warnings"], [], "no stale warning after restart")
                    c.expect(len(restarted.model.calls), 1, "same app reconnects to new worker")
    print("PASS controlled batches, invalid input, unconfigured, misconfigured, stopped and restarted worker")


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
