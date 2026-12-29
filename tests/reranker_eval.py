"""Pair real local CPU searches on a fixed, labeled set. No downloads or generation."""
import argparse
import json
import math
import statistics
import subprocess
import sys
import time
from http.server import BaseHTTPRequestHandler
from pathlib import Path

from hybrid_cpu import check_cpu, local_models, request
from phase00 import ROOT, vector_server
from reranker_api import serving
from model import DEFAULT_DIR, MODEL, REVISION


class CountEmbeddings(BaseHTTPRequestHandler):
    """Count real Ollama calls and use the same loopback hop on both paths."""

    def log_message(self, *args):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.calls.append((self.path, body["prompt"]))
        if self.path != "/api/embeddings":
            self.send_error(400)
            return
        result = request(self.server.ollama, self.path, body)
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(json.dumps(result).encode())


def p95(samples):
    return sorted(samples)[math.ceil(len(samples) * .95) - 1]


def quality(ranks):
    # Each question has one relevant passage among five fully returned candidates.
    return dict(recallAt1=statistics.mean(r == 1 for r in ranks),
                recallAt3=statistics.mean(r <= 3 for r in ranks),
                mrrAt5=statistics.mean(1 / r for r in ranks))


def evaluate(port, proxy, worker, repeats):
    groups = json.loads((ROOT / "tests/fixtures/reranker.json").read_text("utf-8"))
    cases = []
    for group in groups:
        category = group["category"]
        ids = {}
        for title, text in group["documents"].items():
            inserted = request(port, "/doc/insert", dict(title=title, text=text, category=category))
            ids[title], = inserted["ids"]
        for question, title in group["questions"].items():
            cases.append((question, category, ids[title], set(ids.values())))
    listing = request(port, "/doc/list?details=1")
    version = {key: listing[key] for key in ("instanceId", "revision")}
    config = request(port, "/items?versioned=1")["demo"]["documents"]
    check_cpu(proxy.ollama, config["embedModel"])

    def search(case, mode):
        question, category, target, candidates = case
        body = dict(version, question=question, retrieval="hybrid", denseAlgorithm="bruteforce",
                    filter={"category": category}, k=len(candidates), rerank=mode)
        proxy.calls.clear()
        start = time.perf_counter()
        result = request(port, "/doc/search", body)
        ms = (time.perf_counter() - start) * 1000
        assert proxy.calls == [("/api/embeddings", question)]
        assert all(result[key] == value for key, value in version.items()) and not result["warnings"]
        hits = result["contexts"]
        ids = [h["id"] for h in hits]
        assert len(ids) == len(candidates) and set(ids) == candidates
        assert [h["rank"] for h in hits] == list(range(1, len(ids) + 1))
        report = result.get("rerank", {})
        if mode == "require":
            assert report["status"] == "applied" and report["pairs"] == len(ids)
            assert report["batches"] == math.ceil(len(ids) / worker["batchSize"])
            assert all(report[key] == worker[key] for key in ("model", "revision", "device"))
            assert hits == sorted(hits, key=lambda h: (-h["rerankScore"], h["fusedRank"], h["id"]))
        else:
            assert not report and all("rerankScore" not in h for h in hits)
        sample = dict(ids=ids, relevantRank=ids.index(target)+1, ms=ms, embeddings=len(proxy.calls),
                      batches=report.get("batches", 0), pairs=report.get("pairs", 0))
        return hits, sample

    modes = ("off", "require")
    for mode in modes:
        search(cases[0], mode)  # warm up both paths outside measurement
    samples = {mode: [] for mode in modes}
    changes = {}
    for run in range(repeats):
        for i, case in enumerate(cases):
            order = modes if (i + run) % 2 == 0 else modes[::-1]
            results = {mode: search(case, mode) for mode in order}
            before, base = results["off"]
            after, scored = results["require"]
            # Verify the complete fusion order and both branch contributions by ID.
            for hit in after:
                source = before[hit["fusedRank"]-1]
                assert all(hit[k] == source[k] for k in
                           ("id", "denseRank", "bm25Rank", "denseScore", "bm25Score", "rrfScore"))
            for mode in modes:
                samples[mode].append(results[mode][1])
            changed = base["ids"][0] != scored["ids"][0]
            assert changes.setdefault(case[0], changed) == changed
            print(json.dumps(dict(run=run+1, question=case[0], relevant=case[2], changed=changed,
                                  fusion=base, reranked=scored)))
    print("Winners", json.dumps(dict(changed=sum(changes.values()), unchanged=len(changes)-sum(changes.values()))))
    for mode, rows in samples.items():
        stats = quality([row["relevantRank"] for row in rows])
        stats.update(requests=len(rows), p95Ms=p95([row["ms"] for row in rows]))
        for key in ("embeddings", "batches", "pairs"):
            stats[key] = sum(row[key] for row in rows)
        print(mode, json.dumps(stats))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_DIR)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if not __debug__ or args.repeats < 1:
        parser.error("Enable assertions and select a positive repeat count")
    assert p95(range(100, 0, -1)) == 95
    assert quality([1, 2, 4]) == dict(recallAt1=1/3, recallAt3=2/3, mrrAt5=1.75/3)
    command = [sys.executable, ROOT / "reranker/worker.py", "--model-dir", args.model_dir]
    with subprocess.Popen(command, text=True, stdout=subprocess.PIPE) as worker:
        try:
            info = json.loads(worker.stdout.readline())
            assert (info["model"], info["revision"], info["device"]) == (MODEL, REVISION, "CPU")
            print("Worker", json.dumps(info))
            with local_models() as ollama, serving(CountEmbeddings) as proxy:
                proxy.ollama, proxy.calls = ollama, []
                with vector_server(args.binary.resolve(), model_port=proxy.server_port, reranker=info) as port:
                    evaluate(port, proxy, info, args.repeats)
        finally:
            worker.terminate()
            worker.wait(timeout=10)
    print("PASS paired CPU retrieval, identical candidates, ranks, calls and nearest-rank p95")


if __name__ == "__main__":
    main()
