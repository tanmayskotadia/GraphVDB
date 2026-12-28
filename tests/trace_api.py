"""T1 on disposable demo and collection workspaces."""
import json
import sys
from http.client import HTTPConnection
from pathlib import Path
from urllib.parse import urlencode

from collection_api import version
from phase00 import vector_server


def run(port):
    def call(path, data=None, status=200):
        conn = HTTPConnection("127.0.0.1", port, timeout=10)
        try:
            conn.request("GET" if data is None else "POST", path,
                         None if data is None else json.dumps(data), {"Content-Type": "application/json"})
            reply = conn.getresponse()
            body = json.load(reply)
            assert reply.status == status, (path, reply.status, str(body)[:200])
            return body
        finally:
            conn.close()

    def verify(method, search):
        plain, full, capped = search(), search(trace=True), search(trace=True, traceLimit=1)
        assert plain["results"] == full["results"] == capped["results"]
        assert "trace" not in plain and version(plain) == version(full) == version(capped)
        trace = full["trace"]
        events = trace["events"]
        assert not trace["truncated"] and events[-1]["type"] == "stop"
        assert capped["trace"] == dict(trace, limit=1, truncated=True, events=events[:1])
        build = full.get("buildId") or full.get("hnsw", {}).get("buildId")
        best, count = [], 0
        for i, e in enumerate(events, 1):
            assert e["ordinal"] == i and e["method"] == method and e["buildId"] == build and e["reason"]
            if "scored" in e:
                count += 1
                assert count == e["scored"] and e["distance"] >= 0
            if "displaced" in e:
                assert best.pop() == e["displaced"]
            if "rank" in e:
                best.insert(e["rank"]-1, e["id"])
        hits = [x["id"] for x in full["results"]]
        assert 1 not in hits
        if method == "hnsw":
            assert {"entry", "expand", "candidate", "stop"} <= {e["type"] for e in events}
            assert set(hits) <= {e["id"] for e in events if e["type"] in ("entry","candidate")}
            assert all("layer" in e for e in events)
            if events[0]["layer"]:
                assert any(e["type"] == "descend" for e in events)
        else:
            assert best == hits
        if method == "kdtree":
            assert any(e["type"] == "split" and e["side"] and e["axis"] >= 0 for e in events)
        if method == "ivfflat":
            ivf = full.get("ivfflat", full)
            assert count == ivf["candidatesEvaluated"]
            assert [e["list"] for e in events if e["type"] == "probe"] == ivf["listsScanned"]
            skipped = {e["list"] for e in events if e["type"] == "skip"}
            assert skipped and {m["id"] for m in trace.get("misses", [])} == set(full["missingIds"])
            assert all(m["list"] in skipped for m in trace.get("misses", []))
        return full

    config = call("/items?versioned=1")["demo"]
    for method in config["algorithms"]:
        def demo(**opts):
            if "trace" in opts:
                opts["trace"] = int(opts["trace"])
            return call("/search?" + urlencode(dict(algo=method, metric="euclidean",
                        sourceId=1, excludeId=1, k=8, **opts)))
        row = verify(method, demo)
        if method == "ivfflat":
            assert row["trace"]["misses"]
            assert row["buildId"] in call("/stats")["buildIds"]
    for arg in ["trace=2", "traceLimit=1", "trace=1&traceLimit=0",
                "trace=1&traceLimit="+str(config["maxTraceEvents"]+1)]:
        call("/search?sourceId=1&"+arg, status=400)
    call("/benchmark?sourceId=1&trace=1", status=400)
    assert all("trace" not in x for x in call("/benchmark?sourceId=1")["methods"])
    assert "trace" not in call("/hnsw-info")
    print("PASS demo T1, event deltas, missed lists, caps, benchmark isolation")

    created = call("/collections", dict(name="traces", source="fixture", dimension=2, metric="euclidean"))
    path = "/collections/"+created["collectionId"]
    rows = [dict(vector=[i, i%3], category="a" if i%2 else "b") for i in range(1, 41)]
    stamp = version(call(path+"/vectors", dict(version(created), records=rows)))
    for method in config["algorithms"]:
        spec = dict(stamp, algorithm=method, sourceId=1, excludeId=1, k=4, filter={"category":"a"})
        if method != "bruteforce":
            build = dict(stamp, type=method, metric="euclidean", seed=42)
            if method == "ivfflat":
                build["nlist"] = 4
            spec["buildId"] = call(path+"/indexes", build)["buildId"]
        row = verify(method, lambda **opts: call(path+"/search", dict(spec, **opts)))
        assert row["vector"] == rows[0]["vector"] and row["collectionId"] == created["collectionId"]
        assert all(hit["category"] == "a" for hit in row["results"])
    for opts in [dict(trace=1), dict(traceLimit=1), dict(trace=True, traceLimit=-1),
                 dict(trace=True, traceLimit=config["maxTraceEvents"]+1)]:
        call(path+"/search", dict(spec, **opts), 400)
    call(path+"/compare", dict(stamp, sourceId=1, k=2, methods=[dict(algorithm="bruteforce")], trace=True), 400)
    call(path+"/vectors", dict(stamp, records=[dict(vector=[100,100])]))
    call(path+"/search", dict(spec, trace=True), 409)
    print("PASS collection T1, filter, exclusion, version, query and build identity")


if __name__ == "__main__":
    if sys.argv[1].isdigit():
        run(int(sys.argv[1]))
    else:
        with vector_server(Path(sys.argv[1]).resolve()) as port:
            run(port)
