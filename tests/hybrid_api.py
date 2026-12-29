"""Check both document routes against the real handler and loopback models."""
import math
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from rag_api import B, Contract, EMBED, fixture_server


def ranking(c):
    api, expect, model = c.api, c.expect, c.model
    query = {"question": "Graph... GRAPH", "k": 1}
    rows = ["graph graph search", "graph search query", "sparse search query", "near neighbors index"]
    # Use the last two coordinates of 768D cosine vectors to induce B1's ordering.
    model.vectors.update(dict(zip(rows, [[-1, 0], [1, 1], [1, 0], [0, 1]])))
    ids = [api("/doc/insert", dict(title="same", category="a" if i < 2 else "b",
                                    text=text))["ids"][0] for i, text in enumerate(rows)]
    first, winner, closest, _ = ids
    for mode, best in [("dense", closest), ("bm25", first), ("hybrid", winner)]:
        before = len(model.calls)
        body = dict(query, retrieval=mode)
        search = api("/doc/search", body, capture=True)
        ask = api("/doc/ask", body)
        expected = [] if mode == "bm25" else [EMBED]
        expect([call["model"] for _, call in model.calls[before:]],
               expected * 2 + [model.generator], "model calls for search then ask")
        hit, = search["contexts"]
        expect(hit["id"], best, mode)
        expect(search["candidateDepth"], 4, "full candidate depth")
        text = rows[ids.index(best)]
        expect(ask["contexts"], [dict(hit, text=text)], "same contexts on ask")
        expect(text in model.calls[-1][1]["prompt"], True, "winner in prompt")
        expect(ask["answerMode"], "general", "legacy generation mode")
        if mode == "bm25":
            expect((hit["denseRank"], hit["distance"], hit["denseScore"], hit["rrfScore"],
                    search["denseAlgorithm"]), (None,) * 5, "absent dense and fusion")
            expect(hit["matchedTerms"], ["graph"], "deduplicated terms")
            expect(math.isclose(hit["bm25Score"], 1.375 * math.log(2)), True, "BM25")
        if mode == "hybrid":
            expect((hit["denseRank"],hit["bm25Rank"],hit["rrfScore"]), (2,2,2/62), "B1 RRF")
            expect(search["comparison"], {"dense": [closest], "bm25": [first]}, "branch top k")

    hybrid = dict(query, retrieval="hybrid")
    for method in ("bruteforce", "hnsw"):
        result = api("/doc/search", dict(hybrid, denseAlgorithm=method, filter={
            "category": "a", "documentIds": [first, closest]}))
        hit, = result["contexts"]
        expect((result["denseAlgorithm"],hit["id"],hit["distance"]), (method, first, 2), "prefilter")
        expect(math.isclose(hit["bm25Score"], 1.375 * math.log(4/3)), True, "filtered df and mean")
    if model.hosted:
        api("/doc/insert", {"title":"same", "text":"private"}, session=B)
        expect(api("/doc/search", dict(query, retrieval="bm25"), session=B)["contexts"], [], "isolated postings")
    api(f"/doc/delete/{winner}", method="DELETE")
    after = api("/doc/search", hybrid)
    expect(after["contexts"][0]["id"], first, "B1 after delete")
    expect(after["eligibleCount"], 3, "live N")
    expect(math.isclose(after["contexts"][0]["bm25Score"], 1.375 * math.log(8/3)), True, "live df")
    paraphrase = api("/doc/search", dict(hybrid, question="location", k=5))
    expect([r["id"] for r in paraphrase["contexts"]], [closest,ids[-1],first], "no lexical overlap")
    for i, row in enumerate(paraphrase["contexts"], 1):
        expect((row["bm25Score"],row["bm25Rank"],row["rrfScore"],bool(row["reason"])),
               (None,None,1/(60+i),True), "missing BM25 contribution")

    model.available = False
    before = len(model.calls)
    for question in ("...", "  ", "absent", "GRAPH"):
        result = api("/doc/search", {"question":question, "retrieval":"bm25"})
        expect(len(result["contexts"]), int(question == "GRAPH"), "offline BM25")
    expect(len(model.calls), before, "no model for keywords")
    api("/doc/search", hybrid, status=503)
    api("/doc/ask", dict(query, retrieval="bm25"), status=503)
    expect([call["model"] for _, call in model.calls[before:]], [EMBED, model.generator], "no fallback")
    model.available = True
    before = len(model.calls)
    for path in ["/doc/ask", "/doc/search"]:
        expect(api(path, dict(hybrid, filter={"documentIds":[]}))["contexts"], [], "empty eligibility")
    expect(len(model.calls), before, "no model on empty selection")

    # Hold a provider response until a concurrent write invalidates the pinned view.
    for path, mode, pause, deleted in [("/doc/search", "hybrid", query["question"], closest),
                                        ("/doc/ask", "bm25", "generate", first)]:
        model.pause = pause
        model.paused.clear()
        model.resume.clear()
        with ThreadPoolExecutor(1) as pool:
            future = pool.submit(api, path, dict(query, retrieval=mode), status=409)
            try:
                expect(model.paused.wait(3), True, "provider barrier")
                api(f"/doc/delete/{deleted}", method="DELETE")
            finally:
                model.resume.set()
            expect("error" in future.result(), True, "in-flight deletion")
        model.pause = None
    print("PASS branch winners, filtered scores, call counts, faults, no overlap and stale results")


def pair_scoring(c):
    api, expect, model = c.api, c.expect, c.model
    # Equal vectors and identical tokens give a known fusion order. Only the
    # original source slice (including whitespace) distinguishes the target.
    title = "Notes"
    texts = [f"shared\ttext{'!' * i}" for i in range(9)]
    ids = [api("/doc/insert", dict(title=title, text=text, contextMode="metadata"))["ids"][0]
           for text in texts]
    query = dict(question=title + "\n" + texts[1], retrieval="hybrid", k=1)
    original = api("/doc/search", query)
    expect(original["contexts"][0]["id"], ids[0], "fusion winner")
    expect(api("/doc/search", dict(query, rerank="off")), original, "explicit off")
    scored = dict(query, rerank="require")
    if model.hosted:
        # The hosted-style fixture, like the normal server, has no scorer.
        before = len(model.calls)
        api("/doc/search", scored, status=503)
        expect(len(model.calls), before, "no request to the hosted model gateway")
        preferred = api("/doc/search", dict(query, rerank="prefer"))
        expect(preferred["contexts"], original["contexts"], "hosted fusion fallback")
        expect("not configured" in preferred["warnings"][-1], True, "missing scorer explained")
        print("PASS 14a unavailable scorer leaves ordinary fusion usable")
        return

    before = len(model.calls)
    hit, = api("/doc/search", scored, capture=True)["contexts"]
    expect((hit["id"], hit["rank"], hit["denseRank"], hit["bm25Rank"]),
           (ids[1], 1, 2, 2), "second fused passage wins before k=1")
    answer = api("/doc/ask", scored)
    expect(answer["contexts"], [dict(hit, text=texts[1])], "same reranked passage for Ask AI")
    expect([call["model"] for _, call in model.calls[before:]], [EMBED, EMBED, model.generator],
           "scoring is separate from embedding and generation")
    prompt = model.calls[-1][1]["prompt"].split("Question:")[0]
    expect(texts[1] in prompt, True, "reranked original passage in prompt")
    expect(prompt.count("shared"), 1, "only the final k reaches generation")
    for index, winner in [(7, ids[7]), (8, ids[0])]:
        result = api("/doc/search", dict(scored, question=title + "\n" + texts[index]))
        expect(result["contexts"][0]["id"], winner, "eighth included and ninth excluded")
    subset = dict(scored, question=title + "\n" + texts[8], filter={"documentIds": ids[1:]})
    expect(api("/doc/search", subset)["contexts"][0]["id"], ids[8], "filter before scoring")
    expect(api("/doc/search", dict(scored, filter={"documentIds": []}))["contexts"], [], "no candidates")
    before = len(model.calls)
    error = api("/doc/ask", dict(scored, question="missing score"), status=503)
    expect(set(error), {"error"}, "invalid batch exposes no partial result")
    expect([call["model"] for _, call in model.calls[before:]], [EMBED], "no generation after failure")
    expect(api("/doc/search", query), original, "unmodified fusion after scoring failure")

    # A keyword hit outside the first eight dense results makes the fused window.
    text = "shared text beacon"
    target = api("/doc/insert", dict(title=title, text=text, contextMode="metadata"))["ids"][0]
    mixed = dict(query, question=title + "\n" + text, denseAlgorithm="bruteforce")
    prior = api("/doc/search", dict(mixed, k=5))["contexts"]
    expect([row["id"] for row in prior], ids[:4] + [target], "fusion puts the target fifth")
    winner, = api("/doc/search", dict(mixed, rerank="require"), capture=True)["contexts"]
    expect((winner["id"], winner["denseRank"], winner["bm25Rank"]), (target, 10, 1),
           "score after fusion, before top k")
    print("PASS 14a both routes, original text, k=1, eight-candidate boundary, filtering and invalid batch")


def indexes(c):
    api, expect, model = c.api, c.expect, c.model
    query = dict(question="A12", retrieval="hybrid", denseAlgorithm="ivfflat")
    expect(api("/doc/search", dict(question="A12",retrieval="bm25"))["contexts"], [], "empty corpus")
    model.vectors["A12 zinc"] = [-1,0]
    one, two = [api("/doc/insert", dict(title="same", text=t))["ids"][0] for t in ("unrelated", "A12 zinc")]
    listing = api("/doc/list?details=1")
    build = {k: listing[k] for k in ("revision","instanceId")}
    build.update(type="ivfflat", nlist=2)
    before = len(model.calls)
    api("/doc/search", query, status=409)
    api("/doc/indexes", dict(build, metric="euclidean"), status=400)
    ready = api("/doc/indexes", build)
    expect((ready["ready"],ready["metric"],ready["revision"]), (True,"cosine",listing["revision"]), "ready")
    api("/doc/indexes", dict(build,nlist=3), status=400)
    expect(api("/doc/list?details=1")["ivfflat"]["buildId"], ready["buildId"], "retain prior build")
    query["buildId"] = ready["buildId"]
    for invalid in [dict(retrieval="invalid"),dict(retrieval="bm25"),dict(denseAlgorithm="kdtree"),
                    dict(denseAlgorithm=None),dict(nprobe=0),dict(nprobe=3),dict(nprobe=1.5),
                    dict(k=True),dict(k=0),dict(k=6),dict(k=1.5),dict(k="2")]:
        api("/doc/search", dict(query, **invalid), status=400)
    api("/doc/ask", dict(question="A12",retrieval="bm25",denseAlgorithm="bruteforce"), status=400)
    api("/doc/search", dict(query, buildId="stale"), status=409)
    expect(len(model.calls), before, "bad requests and builds do not embed")
    before = api("/doc/list?details=1")
    model.vectors[" ".join(["lost"] * 31)] = [1]
    api("/doc/insert", dict(title="fail", category="a", text="lost " * 251), status=503)
    expect(api("/doc/list?details=1"), before, "failed batch preserves revision and IVF")
    expect(api("/doc/search", dict(question="lost", retrieval="bm25"))["contexts"], [], "no partial postings")
    partial = api("/doc/search", dict(query, nprobe=1), capture=True)
    expect([r["id"] for r in partial["contexts"]], [one,two], "tie by ID")
    lexical = partial["contexts"][1]
    expect((lexical["distance"],lexical["denseRank"],bool(lexical["reason"])), (None,None,True), "lexical only")
    filtered = api("/doc/search", dict(query, nprobe=2, filter={"documentIds":[two]}))
    hit, = filtered["contexts"]
    expect((hit["id"],hit["distance"],hit["denseRank"]), (two,2,1), "IVF filter before ranking")
    expect(filtered["buildId"], ready["buildId"], "same build, new probes")
    rebuilt = api("/doc/indexes", build)
    api("/doc/search", query, status=409)
    api(f"/doc/delete/{one}", method="DELETE")
    api("/doc/search", dict(query, buildId=rebuilt["buildId"]), status=409)
    api("/doc/indexes", build, status=409)
    print("PASS cosine IVF-Flat, probes, lexical-only nulls, invalid combinations and stale builds")


def depth(c):
    api, expect = c.api, c.expect
    # The identifier is outside even the widened dense list. The lexical-only
    # hit ties the dense winner at 1/61 and wins by ascending stable ID.
    c.model.vectors["asset-47"] = [-1,0]
    target = api("/doc/insert", dict(title="record",text="asset-47"))["ids"][0]
    for count in range(2,22):
        api("/doc/insert", dict(title="asset-47",text="other"))
        if count in (9,10):
            result = api("/doc/search", dict(question="asset", retrieval="dense"))
            expect(result["denseAlgorithm"], "hnsw" if count == 10 else "bruteforce", "enhanced routing")
            expect(len(result["contexts"]), 3, "enhanced default k")
            if count == 10:
                old_graph = result["buildId"]
    api("/doc/search", dict(question="asset", denseAlgorithm="hnsw", buildId=old_graph), status=409)
    result = api("/doc/search", dict(question="asset", denseAlgorithm="bruteforce",
                                     filter={"documentIds":[target]}))
    expect((result["retrieval"],result["contexts"][0]["distance"]), ("dense",2), "implicit dense, no cutoff")
    query = dict(question="ASSET 47", retrieval="hybrid", k=1)
    result = api("/doc/search", query)
    hit, = result["contexts"]
    expect((result["denseAlgorithm"],result["candidateDepth"],hit["id"],hit["distance"]),
           ("hnsw",20,target,None), "exact identifier outside wide dense list")
    expect(hit["matchedTerms"], ["asset","47"], "identifier and digits")
    expect(api("/doc/search", dict(query, retrieval="bm25"))["contexts"][0]["id"], target, "keyword winner")
    print("PASS 20-candidate cap, auto HNSW, identifier outside dense candidates")


if __name__ == "__main__":
    for hosted in (True, False):
        for case in (ranking, indexes, depth, pair_scoring):
            with fixture_server(Path(sys.argv[1]).resolve(), hosted) as (port, model):
                contract = Contract(port, model)
                case(contract)
                print(f"PASS {case.__name__} ({contract.checks} checks, {contract.requests} requests)")
