"""Collection contract on a disposable server. No external data or services."""
import json
import sys
from http.client import HTTPConnection


def version(result):
    return {k: result[k] for k in ("instanceId", "revision")}


def run(port):
    count = 0

    def call(method, path, data=None, status=200):
        nonlocal count
        client = HTTPConnection("127.0.0.1", port, timeout=10)
        try:
            body = data if isinstance(data, str) else json.dumps(data) if data is not None else None
            client.request(method, path, body, {"Content-Type": "application/json"})
            reply = client.getresponse()
            raw = reply.read()
            assert reply.status == status, (method, path, status, reply.status, raw[:500])
            count += 1
            if method == "OPTIONS":
                assert "PUT" in reply.getheader("Access-Control-Allow-Methods")
                return
            result = json.loads(raw)
            if status >= 400:
                assert result["code"] and result["field"] and result["message"], result
            return result
        finally:
            client.close()

    def create(name, dimension=2, metric="euclidean"):
        data = dict(name=name, dimension=dimension, source="fixture", metric=metric)
        result = call("POST", "/collections", data)
        assert result["count"] == result["revision"] == result["highestId"] == 0
        return "/collections/" + result["collectionId"], version(result)

    demo = call("GET", "/items?versioned=1")
    assert demo["localCollections"]
    catalog = call("GET", "/collections")
    supported = ["bruteforce", "kdtree", "hnsw", "ivfflat", "ivfpq"]
    assert catalog["algorithms"] == supported and catalog["indexTypes"] == supported[1:]
    assert demo["demo"]["algorithms"] == supported[:-1]
    assert demo["demo"]["defaultAlgorithm"] == "hnsw" and "worker" not in catalog
    for bad in ('null', '{}x', '{"dimension":2.}', '{"a":1,"a":2}', '{}'+chr(0),
                '{"nested":{"a":1,"\\u0061":2}}', '{"dimension":1e999}', '[]', '{"name":NaN}'):
        call("POST", "/collections", bad, 400)
    for dim in (0, -1, 1.5, "2", True):
        call("POST", "/collections", dict(name="bad", source="test", metric="cosine", dimension=dim), 400)
    assert not call("GET", "/collections")["collections"]
    base, start = create("demo2")
    vectors = base + "/vectors"
    call("GET", "/collections/missing/vectors", status=404)
    call("OPTIONS", vectors + "/1", status=204)
    rows = [dict(id=1, vector=[1, 0], category="cs", metadata="first"),
            dict(id=2, vector=[3, 0], category="math", metadata="second")]
    for bad in ([], rows + [dict(vector=[2])], [rows[0]]*2, [dict(vector=[0, "1"])],
                [dict(vector=[True, 0])], [dict(vector=[1e100, 0])], [dict(id=0, vector=[1, 2])],
                rows + [dict(vector=[1, -1e-90])]):
        call("POST", vectors, dict(start, records=bad), 400)
    assert call("GET", vectors)["highestId"] == 0
    first = call("POST", vectors, dict(start, records=rows))
    assert first["ids"] == [1, 2] and first["revision"] == 1
    query = dict(version(first), sourceId=1, k=1)
    for name in ("vamana", "ivfrabitq", "fixture", "cpu-custom"):
        build = dict(version(first), type=name, metric="euclidean")
        for extra in ({}, {"R": 8} if name == "vamana" else {"op": "open"}):
            error = call("POST", base+"/indexes", build | extra, 400)
            assert error["field"] == "type" and name in error["message"]
        method = dict(algorithm=name)
        settings = {"searchList": 8} if name == "vamana" else {"candidateCount": 8}
        for extra in ({}, settings):
            for trace in (False, True):
                error = call("POST", base+"/search", dict(query, trace=trace) | method | extra, 400)
                assert error["field"] == "algorithm" and name in error["message"]
            methods = [dict(algorithm="bruteforce"), method | extra]
            error = call("POST", base+"/compare", dict(query, methods=methods), 400)
            assert error["field"] == "algorithm" and name in error["message"]
    for field in ("R", "constructionList", "alpha", "op"):
        body = dict(version(first), type="hnsw", metric="euclidean")
        assert call("POST", base+"/indexes", body | {field: 1}, 400)["field"] == field
    for field in ("searchList", "candidateCount"):
        method = {"algorithm": "bruteforce", field: 1}
        assert call("POST", base+"/search", query | method, 400)["field"] == field
        assert call("POST", base+"/compare", dict(query, methods=[method]), 400)["field"] == field
    assert call("GET", base+"/indexes")["indexes"] == []
    print("PASS server catalogs, retired builds, queries, traces, comparisons and settings")
    call("POST", vectors, dict(start, records=rows), 409)
    assert call("GET", vectors)["records"] == [dict(row, position=i) for i, row in enumerate(rows, 1)]
    wide, stamp = create("wide", 768, "cosine")
    for v in ([1]*16, [0]*768):
        call("POST", wide+"/vectors", dict(stamp, records=[dict(vector=v)]), 400)
    ok = call("POST", wide+"/vectors", dict(stamp, records=[dict(vector=[1]*768)]*3))
    assert ok["revision"] == 1 and ok["ids"] == [1,2,3]
    assert call("GET", "/items?versioned=1") == demo
    assert len(call("GET", "/collections")["collections"]) == 2
    print("PASS W1, page 40 create/insert, strict JSON and isolated 768D")
    # Page 40 uses KD-Tree for Phase 04. Preserve requested order and partial errors.
    def search(stamp, algorithm="bruteforce", status=200, **extra):
        body = dict(stamp, algorithm=algorithm, vector=[0, 0], k=2, metric="euclidean")
        body.update(extra)
        return call("POST", base+"/search", body, status)

    def build(stamp, kind="kdtree", **extra):
        body = dict(stamp, type=kind, metric="euclidean", seed=42)
        body.update(extra)
        result = call("POST", base+"/indexes", body)
        assert result["state"] == "Ready" and version(result) == stamp
        listed = call("GET", base+"/indexes")["indexes"]
        assert listed[-1] == result
        return result["buildId"]

    def compare(stamp):
        return call("POST", base+"/compare", dict(stamp, vector=[0, 0], k=2, metric="euclidean",
                    methods=[dict(algorithm="bruteforce"),dict(algorithm="kdtree")]))["methods"]

    def ivf_compare(stamp, expected, lists):
        result = call("POST",base+"/compare",dict(stamp,vector=[0,0],k=2,metric="euclidean",
                      methods=[dict(algorithm="bruteforce"),dict(algorithm="ivfflat",nprobe=lists)]))
        scan, ivf = result["methods"]
        assert version(result) == stamp == version(scan)
        assert [(x["id"],x["distance"]) for x in scan["results"]] == expected
        if ivf["status"] == "error":
            assert ivf["code"] == "stale_build" and "latencyUs" not in ivf
            return None
        assert ivf["algorithm"] == "ivfflat" and version(ivf) == stamp and ivf["exact"]
        assert ivf["results"] == scan["results"] and ivf["recall"] == 1 and not ivf["missingIds"]
        assert ivf["nlist"] == ivf["nprobe"] == lists and ivf["candidatesEvaluated"] == len(expected)
        return ivf["buildId"]

    stamp = version(first)
    search(stamp,"ivfflat",409)
    ivf = build(stamp,"ivfflat",nlist=2)
    assert ivf_compare(stamp,[(1,1),(2,3)],2) == ivf
    limited = search(stamp,"ivfflat",nprobe=1,buildId=ivf)
    assert limited["buildUs"] == call("GET",base+"/indexes")["indexes"][-1]["buildUs"] >= 0
    assert limited["missingIds"] == [2] and limited["recall"] == .5 and not limited["exact"]
    assert limited["shortfall"] == 1 and limited["candidatesEvaluated"] == 1
    assert len(limited["centers"]) == 2 and limited["listSizes"] == [1,1]
    for probes in (0,3,-1,1.5,"2"):
        search(stamp,"ivfflat",400,nprobe=probes)
    search(stamp,"ivfflat",400,metric="manhattan")
    search(stamp,"kdtree",400,nprobe=1)
    for bad in (dict(nlist=0),dict(nlist=3),dict(nlist=1,metric="manhattan"),dict(nlist=2,M=4),dict(nprobe=1)):
        request = dict(stamp,metric="euclidean",type="ivfflat")
        request.update(bad)
        call("POST",base+"/indexes",request,400)
    assert search(stamp,"ivfflat",buildId=ivf)["buildId"] == ivf
    angular = build(stamp,"ivfflat",metric="cosine",nlist=1)
    failed = call("POST",base+"/indexes",dict(stamp,metric="cosine",type="ivfflat",nlist=2))
    assert failed["state"] == "Failed" and "distinct" in failed["message"]
    assert search(stamp,"ivfflat",metric="cosine",vector=[1,0])["buildId"] == angular
    search(stamp,"ivfflat",400,metric="cosine")
    print("PASS IVF-Flat build identity, partial recall, normalized duplicates and invalid probes")
    assert search(stamp)["results"][0]["id"] == 1
    assert search(stamp, "kdtree", 409)["code"] == "build_unavailable"
    assert compare(stamp)[1]["status"] == "error"
    tree = build(stamp)
    angular_tree = build(stamp, metric="cosine")
    angular_result = search(stamp,"kdtree",metric="cosine",vector=[1,0])
    assert angular_result["fullTraversal"] and angular_result["buildId"] == angular_tree
    assert not search(stamp,"kdtree")["fullTraversal"]
    graph = build(stamp, "hnsw", M=4, efConstruction=10)
    for result, algorithm in zip(compare(stamp), ["bruteforce","kdtree"]):
        assert version(result) == stamp and result["algorithm"] == algorithm
        assert result["recall"] == 1 and result["missingIds"] == [] and result["exact"]
        assert [(r["id"],r["distance"]) for r in result["results"]] == [(1,1),(2,3)]
        if algorithm == "kdtree":
            assert result["buildId"] == tree
    assert search(stamp, "hnsw", efSearch=1)["effectiveEfSearch"] == 2
    assert search(stamp, "hnsw", buildId=graph)["buildId"] == graph
    search(stamp, "hnsw", 400, buildId=tree)
    partial = call("POST", base+"/compare", dict(stamp, vector=[0,0], k=2, metric="euclidean",
                   methods=[dict(algorithm="bruteforce"), dict(algorithm="hnsw",buildId=tree),
                            dict(algorithm="ivfflat",nprobe=3), dict(algorithm="kdtree")]))["methods"]
    assert partial[0]["results"] == partial[3]["results"] and len(partial[0]["results"]) == 2
    assert [r["field"] for r in partial[1:3]] == ["buildId","nprobe"]
    assert all(r["status"] == "error" and "latencyUs" not in r for r in partial[1:3])
    search(stamp, "kdtree", 400, metric="manhattan", buildId=tree)
    search(stamp, "unknown", 400)
    search(stamp, "bruteforce", 400, sourceId=1)
    search(stamp, status=400, metric="cosine")
    for k in (0, 101, 1.1):
        search(stamp, status=400, k=k)
    for algorithm in ("bruteforce","kdtree","hnsw"):
        by_id = call("POST",base+"/search",dict(stamp,sourceId=1,excludeId=1,k=2,algorithm=algorithm))
        assert by_id["shortfall"] == 1 and [h["id"] for h in by_id["results"]] == [2]
        assert search(stamp,algorithm,filter=dict(category="math"))["results"][0]["id"] == 2
    call("POST", vectors, dict(stamp, records=[dict(vector=[7,8]),dict(vector=[2])]),400)
    assert search(stamp,"kdtree")["buildId"] == tree
    search(stamp, status=400, vector=[1e-90,1])
    assert search(stamp, vector=[2**-149,1])["results"]  # smallest float32 subnormal
    print("PASS page 40 search/compare, method identity, validation, exclusion and ready indexes")
    updated = dict(rows[0], vector=[4, 0])
    call("PUT", vectors+"/1", dict(start, record=updated), 409)
    call("PUT", vectors+"/1", dict(version(first), record=rows[1]), 400)
    call("PUT", vectors+"/1", dict(version(first), record=dict(updated,vector=[1,1e-80])), 400)
    call("PUT", vectors+"/1", dict(version(first), record=dict(vector=[1, 2])), 400)
    call("DELETE", vectors+"/1", dict(version(first), instanceId=ok["instanceId"]), 409)
    second = call("PUT", vectors+"/1", dict(version(first), record=updated))
    assert second["record"] == dict(updated, position=1) and second["revision"] == 2
    assert search(stamp,status=409)["code"] == "version_conflict"
    partial = compare(version(second))
    assert [r["id"] for r in partial[0]["results"]] == [2,1]
    assert partial[1]["code"] == "stale_build"
    builds = call("GET",base+"/indexes")["indexes"]
    assert {b["buildId"]: b["state"] for b in builds} == {
        tree:"Stale", angular_tree:"Stale", graph:"Stale", ivf:"Stale", angular:"Stale", failed["buildId"]:"Failed"}
    assert build(version(second)) != tree
    assert [r["id"] for r in compare(version(second))[1]["results"]] == [2,1]
    assert ivf_compare(version(second),[(2,3),(1,4)],2) is None
    rebuilt = build(version(second),"ivfflat",nlist=2)
    assert rebuilt != ivf and ivf_compare(version(second),[(2,3),(1,4)],2) == rebuilt
    third = call("DELETE", vectors+"/2", version(second))
    assert third["revision"] == 3 and third["highestId"] == 2
    call("DELETE", vectors+"/2", version(third), 404)
    call("POST", vectors, dict(version(third), records=[rows[1]]), 400)
    assert search(version(third),"kdtree",409)["code"] == "stale_build"
    assert build(version(third)) != tree
    assert [h["id"] for h in search(version(third),"kdtree")["results"]] == [1]
    assert ivf_compare(version(third),[(1,4)],2) is None
    assert build(version(third),"ivfflat",nlist=1) == ivf_compare(version(third),[(1,4)],1)
    print("PASS page 40 IVF-Flat [1,2], [2,1], stale deletion, [1]")
    zero = call("POST",vectors,dict(version(third),records=[dict(vector=[0,0])]))
    for kind in ("kdtree","hnsw"):
        call("POST",base+"/indexes",dict(version(zero),type=kind,metric="cosine"),400)
    assert search(version(zero))["results"][0]["id"] == 3
    assert zero["ids"] == [3] and zero["revision"] == 4
    print("PASS replacements, stale edits, repeated delete and allocation")
    groups, stamp = create("two groups")
    empty = call("POST",groups+"/compare",dict(stamp,vector=[0,0],k=3,
                 methods=[dict(algorithm="bruteforce")]))["methods"][0]
    assert empty["results"] == [] and empty["recall"] is None and empty["shortfall"] == 3
    data = call("POST",groups+"/vectors",dict(stamp,records=[dict(vector=[i//5,0]) for i in range(10)]))
    settings = dict(version(data),type="hnsw",metric="euclidean")
    good = call("POST",groups+"/indexes",settings)
    assert good["state"] == "Ready"
    for seed in range(1,33):
        attempt = call("POST",groups+"/indexes",dict(settings,M=2,efConstruction=20,seed=seed))
        if attempt["state"] == "Failed":
            break
    assert attempt["state"] == "Failed" and attempt["message"]
    result = call("POST",groups+"/search",dict(version(data),algorithm="hnsw",k=2,sourceId=1,
                  buildId=good["buildId"]))
    assert result["buildId"] == good["buildId"] and len(result["results"]) == 2
    call("POST",groups+"/search",dict(version(data),algorithm="hnsw",k=2,sourceId=1,
         buildId=attempt["buildId"]),409)
    print("PASS failed graph preserves ready build", good["buildId"], "failed seed",seed)
    paged, stamp = create("paged")
    records = [dict(id=i*2, vector=[i, 0], category="outside" if i==999 else "inside")
               for i in range(1,1001)]
    data = call("POST",paged+"/vectors",dict(stamp,records=records))
    endpoint = paged+"/vectors?startId="
    for bad in ("0","-1","3.2","10&startId=11","2147483648"):
        call("GET",endpoint+bad,status=400)
    first_page = call("GET",endpoint+"1")
    assert "previousId" not in first_page and "outside" in first_page["categories"]
    second_page = call("GET",endpoint+str(first_page["nextId"]))
    assert second_page["previousId"]==2
    assert [r["id"] for r in first_page["records"]+second_page["records"]]==data["ids"]
    assert call("GET",endpoint+"1997")["records"][0]["id"]==1998
    assert call("GET",endpoint+"2001")["records"][-1]["id"]==2000
    out=call("POST",paged+"/search",dict(version(data),vector=[999,0],algorithm="bruteforce",k=1,trace=True))
    assert out["results"][0]["id"]==1998 and out["resultVectors"]["1998"]==[999,0]
    print("PASS paged records, gaps, out-of-page categories and full-collection search")
    print("PASS collection HTTP", count, "requests")


if __name__ == "__main__":
    run(int(sys.argv[1]))
