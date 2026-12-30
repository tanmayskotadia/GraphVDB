"""Check keyword retrieval against a fresh scan of the selected passages."""
import math
import re
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from rag_api import B, Contract, EMBED, fixture_server


MODES = ("bm25", "tfidf")
K1 = ("bluebird room", "room", "room room")
QUESTION = "Bluebird room"


def scan(texts, question, mode):
    def tokens(text):
        return [word.lower() for word in re.findall("[A-Za-z0-9]+", text)]

    counts = {key: Counter(tokens(text)) for key, text in texts.items()}
    df = Counter(term for row in counts.values() for term in row)
    terms = [term for term in dict.fromkeys(tokens(question)) if df[term]]
    if not terms:
        return []
    n = len(texts)
    mean = sum(row.total() for row in counts.values()) / n
    idf = {t: 1 + math.log((n + 1) / (freq + 1)) for t, freq in df.items()}
    query_norm = math.hypot(*(idf[t] for t in terms))
    hits = []
    for key, row in counts.items():
        matched = [t for t in terms if row[t]]
        if not matched:
            continue
        if mode == "bm25":
            length = 0.3 + 0.9 * row.total() / mean
            score = sum(math.log((n + 1) / (df[t] + 0.5)) * 2.2 * row[t] / (row[t] + length)
                        for t in matched)
        else:
            vector = {t: freq * idf[t] for t, freq in row.items()}
            score = sum(idf[t] * vector[t] for t in matched) / (query_norm * math.hypot(*vector.values()))
        hits.append((key, score, matched))
    return sorted(hits, key=lambda hit: (-hit[1], hit[0]))


def verify(result, texts, query):
    mode = query["retrieval"]
    other = "tfidf" if mode == "bm25" else "bm25"
    assert result["retrieval"] == mode and result["tokenizer"] == "ascii-alnum-v1"
    assert result["denseAlgorithm"] is None and result["eligibleCount"] == len(texts)
    expected = scan(texts, query["question"], mode)[:query.get("k", 3)]
    for rank, (row, (key, score, matched)) in enumerate(zip(result["contexts"], expected, strict=True), 1):
        assert row["id"] == key and row["rank"] == row[mode+"Rank"] == rank
        assert math.isclose(row[mode+"Score"], score, abs_tol=1e-12, rel_tol=1e-12), (row, score)
        assert row["matchedTerms"] == matched
        for field in ("denseRank", "denseScore", "distance", "rrfScore", other+"Score", other+"Rank"):
            assert row[field] is None, row


def ranking(c):
    api, model = c.api, c.model
    texts = {}
    for i, text in enumerate(K1):
        doc = api("/doc/insert", dict(title="Note", text=text, category="one" if i == 0 else "other"))
        texts[doc["ids"][0]] = text
    first, second, third = texts
    subset = {second: texts[second], third: texts[third]}
    model.calls.clear()
    for mode in MODES:
        query = dict(question=QUESTION, retrieval=mode)
        result = api("/doc/search", query, capture=True)
        verify(result, texts, query)
        order = [first, third, second] if mode == "bm25" else [first, second, third]
        assert [hit["id"] for hit in result["contexts"]] == order
        answer = api("/doc/ask", query)
        assert answer["contexts"] == [dict(row, text=texts[row["id"]]) for row in result["contexts"]]
        assert answer["revision"] == result["revision"]
        assert [body["model"] for _, body in model.calls] == [model.generator]
        model.calls.clear()
        if model.hosted:
            assert not api("/doc/search", dict(query, question="room"), session=B)["contexts"]
        for words in ("room", "ROOM, room!", "bluebird", QUESTION):
            filtered = dict(query, question=words, filter=dict(category="other", documentIds=list(texts)))
            verify(api("/doc/search", filtered), subset, filtered)
        only = dict(query, filter=dict(category="other", documentIds=[first, third]))
        verify(api("/doc/search", only), {third: texts[third]}, only)
        assert not model.calls
    api(f"/doc/delete/{first}", method="DELETE")
    model.available = False
    for mode in MODES:
        for question in (QUESTION, "bluebird", "", "?!"):
            q = dict(question=question, retrieval=mode)
            verify(api("/doc/search", q), subset, q)
        grounded = api("/doc/ask", dict(question="bluebird", retrieval=mode, answerMode="grounded"))
        assert not grounded["contexts"] and not grounded["citations"]
    assert not model.calls
    api("/doc/search", dict(question=QUESTION, retrieval="hybrid"), status=503)
    assert [body["model"] for _, body in model.calls] == [EMBED]
    print("PASS K1, filter, deletion, repeats, isolation and provider outage")


def validation(c):
    for mode in MODES:
        query = dict(question=QUESTION, retrieval=mode)
        for path in ("/doc/search", "/doc/ask"):
            for bad in (dict(denseAlgorithm="hnsw"), dict(nprobe=1), dict(buildId="old"),
                        dict(rerank="prefer"), dict(question=None)):
                c.api(path, dict(query, **bad), status=400)
            verify(c.api(path, query), {}, query)
    assert not c.model.calls
    print("PASS invalid options and empty workspace on both routes")


def edits(c):
    api = c.api
    texts = {}

    def check():
        results = []
        for mode in MODES:
            query = dict(question="BLUEBIRD, room 47! room hidden retired", retrieval=mode, k=5)
            result = api("/doc/search", query)
            verify(result, texts, query)
            results.append(result)
        return results

    for text in (*K1, "47 extra extra", "..."):
        doc = api("/doc/insert", dict(title="Hidden 47", category="ops", text=text))
        texts[doc["ids"][0]] = text
        before = check()
    first = next(iter(texts))
    options = dict(documentId=first, instanceId=doc["instanceId"], revision=doc["revision"], contextMode="metadata")
    c.model.vectors[" ".join(["retired"] * 31)] = [1]
    bad = dict(title="Ignored", text="retired " * 251, contextMode="none")
    api("/doc/insert", bad, status=503)
    assert check() == before
    api("/doc/reindex", dict(options, **bad), status=503)
    assert check() == before
    updated = api("/doc/reindex", options)
    assert updated["ids"] == [first]
    texts[first] = "Hidden 47\n\n" + texts[first]
    check()
    changed = api("/doc/reindex", dict(options, revision=updated["revision"], contextMode="none", text="room 47"))
    new, = changed["ids"]
    assert new > max(texts) and changed["documentId"] == first
    del texts[first]
    texts[new] = "room 47"
    check()
    # Delete the matching chunk after retrieval but before the answer returns.
    c.model.pause = "generate"
    with ThreadPoolExecutor(1) as pool:
        pending = pool.submit(api, "/doc/ask", dict(question="room 47", retrieval="tfidf"), status=409)
        try:
            assert c.model.paused.wait(3)
            api(f"/doc/delete/{new}", method="DELETE")
            del texts[new]
        finally:
            c.model.resume.set()
        assert set(pending.result()) == {"error"}
    check()
    for key in list(texts):
        api(f"/doc/delete/{key}", method="DELETE")
        del texts[key]
        check()
    print("PASS independent scans after every insert, failed batch, prefix change, replacement and deletion")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    for hosted in (True, False):
        for case in ([ranking, validation] if hosted else [ranking, validation, edits]):
            with fixture_server(Path(sys.argv[1]).resolve(), hosted) as (port, model):
                contract = Contract(port, model)
                case(contract)
                print(case.__name__, contract.requests, "requests")
