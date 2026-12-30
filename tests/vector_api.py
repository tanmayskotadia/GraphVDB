"""Check a fresh, disposable local VectorDB server without contacting a model."""

import argparse
import json
import math
from http.client import HTTPConnection
from urllib.parse import urlsplit


ALGORITHMS = ("bruteforce", "kdtree", "hnsw")
# ID 1's three nearest demo records are 1, 5 and 2 under each metric.
DISTANCES = {
    "cosine": (0, 0.00395234, 0.00399083),
    "euclidean": (0, 0.14456832, 0.14798649),
    "manhattan": (0, 0.43, 0.51),
}


def run(base):
    url = urlsplit(base)
    if (url.scheme != "http" or url.hostname not in ("127.0.0.1", "localhost", "::1")
            or url.username is not None or url.path not in ("", "/") or url.query
            or url.fragment or not url.port):
        raise ValueError("Use a local origin such as http://127.0.0.1:18080")
    host = "::1" if url.hostname == "::1" else "127.0.0.1"
    checks = requests = 0

    def check(condition, message):
        nonlocal checks
        if not condition:
            raise AssertionError(message)
        checks += 1

    def api(path, data=None, method="GET", *, invalid=False, status=None, origin=None):
        nonlocal requests
        # A direct connection avoids proxy settings and never follows redirects.
        conn = HTTPConnection(host, url.port, timeout=5)
        try:
            body = data if isinstance(data, str) else json.dumps(data) if data is not None else None
            headers = {"Content-Type": "application/json"}
            if origin:
                headers["Origin"] = origin
            conn.request(method, path, body, headers)
            response = conn.getresponse()
            requests += 1
            accepted = (status,) if status else ((200, 400) if invalid else (200,))
            check(response.status in accepted,
                  f"{method} {path} returned HTTP {response.status}")
            result = json.load(response)
            error = isinstance(result, dict) and bool(result.get("error"))
            check(error == (invalid or response.status >= 400), f"{method} {path} unexpected response {result}")
            return result
        finally:
            conn.close()

    def check_graph(ids):
        graph = api("/hnsw-info")
        check(graph["nodeCount"] == graph["nodesPerLayer"][0] == len(ids),
              "Wrong graph size")
        check({node["id"] for node in graph["nodes"]} == ids, "Wrong graph IDs")
        check(graph["edges"] and len(graph["edges"]) == sum(graph["edgesPerLayer"])
              and all(e["src"] in ids and e["dst"] in ids for e in graph["edges"]),
              "Missing or stale HNSW edges")

    def timing(result, field):
        check(type(result[field]) is int and result[field] >= 0, f"Invalid {field}")

    check(api("/healthz")["ok"] is True, "Health check failed")
    stats = api("/stats")
    check((stats["count"], stats["dims"]) == (20, 16), stats)
    check(set(ALGORITHMS) <= set(stats["algorithms"]), stats)
    check(set(DISTANCES) <= set(stats["metrics"]), stats)
    rows = api("/items")
    items = {row["id"]: row for row in rows}
    check(len(rows) == 20 and set(items) == set(range(1, 21)), "Expected IDs 1 to 20")
    check(all(len(row["embedding"]) == 16 and all(map(math.isfinite, row["embedding"]))
              for row in rows), "Expected 16 finite coordinates per demo item")
    check_graph(set(items))
    print("Healthy demo, 20 x 16, IDs", sorted(items))

    query = ",".join(map(str, items[1]["embedding"]))
    search = f"/search?v={query}&k=3"
    default = api(search)
    check((default["algo"], default["metric"]) == ("hnsw", "cosine"), default)
    timing(default, "latencyUs")
    for metric, expected in DISTANCES.items():
        for algo in ALGORITHMS:
            result = api(f"{search}&algo={algo}&metric={metric}")
            check((result["algo"], result["metric"]) == (algo, metric), result)
            timing(result, "latencyUs")
            hits = result["results"]
            ids = [hit["id"] for hit in hits]
            scores = [hit["distance"] for hit in hits]
            print(algo, metric, ids, scores)
            check(len(ids) == len(set(ids)) == 3 and ids[0] == 1, result)
            check(abs(scores[0]) <= 1e-6 and scores == sorted(scores)
                  and all(map(math.isfinite, scores)), result)
            check(all(all(hit[key] == items[hit["id"]][key]
                          for key in ("metadata", "category", "embedding"))
                      for hit in hits), "Search hit differs from stored record")
            check(result["exact"] == (algo != "hnsw"), result)
            check(result["fullTraversal"] == (algo == "kdtree" and metric == "cosine"), result)
            if algo != "hnsw":
                check(ids == [1, 5, 2] and all(abs(a - b) <= 1e-6
                      for a, b in zip(scores, expected)), result)
            if algo == "hnsw" and metric == "cosine":
                check(hits == default["results"], "Default differs from explicit HNSW")

    bench = api(f"/benchmark?v={query}&k=3&metric=cosine")
    check(bench["itemCount"] == 20, bench)
    for field in ("bruteforceUs", "kdtreeUs", "hnswUs"):
        timing(bench, field)
    print("Benchmark", {key: bench[key] for key in ("bruteforceUs", "kdtreeUs", "hnswUs", "itemCount")})

    for route in ("/search", "/benchmark"):
        api(route + "?v=1,2", invalid=True)
        api(route + "?v=nan" + ",0" * 15, invalid=True)
    api("/insert", {"metadata": "wrong length", "embedding": [1]}, "POST", invalid=True)
    check(api("/stats")["count"] == 20, "Invalid insert changed the count")

    row = {"metadata": "Phase 00 marker", "category": "cs", "embedding": [-1] + [0] * 15}
    marker = api("/insert", row, "POST")["id"]
    check(type(marker) is int and marker > 20, f"Invalid new ID {marker}")
    try:
        check(api("/stats")["count"] == 21, "Insert did not increase the count")
        check_graph(set(items) | {marker})
        hit = api("/search?v=-1" + ",0" * 15 + "&k=1")["results"][0]
        check(hit["id"] == marker and hit["metadata"] == row["metadata"], hit)
    finally:
        check(api(f"/delete/{marker}", method="DELETE")["ok"] is True, "Delete failed")
    check_graph(set(items))
    check(sorted(api("/items"), key=lambda x: x["id"]) == [items[i] for i in sorted(items)],
          "Demo records changed after cleanup")
    view = api("/items?versioned=1")
    config = view["demo"]
    check(config["dimension"] == stats["dims"] and config["algorithms"] == stats["algorithms"]
          and config["metrics"] == stats["metrics"] and config["defaultK"] == 5, config)
    special = {"metadata": "Caf\u00e9 \U0001f7e6", "category":"music", "embedding":[1]*16}
    api("/insert",special,"POST",origin="https://unrelated.invalid",status=403)
    api("/stats",origin=f"http://127.0.0.1:{url.port}")
    for malformed in (json.dumps(special)+"bad", json.dumps(special)[:-1],
                      dict(special,embedding=[True]*16), dict(special,embedding=[1e11]*16),
                      dict(special,embedding=[1e-50]*16), dict(special,metadata=" \t ")):
        api("/insert",malformed,"POST",invalid=True)
    for coord in ("10000000001", "1e-50"):
        api("/search?v="+coord+",1"*15, status=400)
    stamp = f"instanceId={view['instanceId']}&revision={view['revision']}"
    for query in ("revisio=1", stamp+"&revision=0", stamp+"&"+stamp):
        api("/delete/1?"+query, method="DELETE", status=400)
    api("/delete/"+("9"*30),method="DELETE",status=400)
    check(api("/items?versioned=1")==view,"malformed insert modified demo")
    marker = api("/insert",special,"POST")["id"]
    try:
        check(next(x for x in api("/items") if x["id"]==marker)["metadata"] == special["metadata"],
              "Unicode did not round trip")
    finally:
        check(api(f"/delete/{marker}",method="DELETE")["ok"],"Unicode marker cleanup")
    print("PASS strict legacy inserts, unchanged snapshot, overflow and Unicode")
    query_contract(api, check)
    graph_contract(api, check)
    print(f"PASS vector API ({checks} checks, {requests} requests)")


def graph_contract(api, check):
    view = api("/items?versioned=1")
    defaults = view["hnswDefaults"]
    path = "/search?sourceId=1"
    first = api(path)
    graph = first["hnsw"]
    check(first["algo"] == "hnsw" and first["k"] == 5 and graph["metric"] == "cosine", first)
    check([graph[key] for key in ("M", "baseCapacity", "efConstruction", "efSearch", "seed")]
          == [16, 32, 200, 50, 42], graph)
    check(all(defaults[key] == graph[key] for key in ("M", "efConstruction", "efSearch")), defaults)
    check("diagnostics" not in graph and graph["buildUs"] >= 0, graph)
    builds = set()
    for metric in DISTANCES:
        info = api("/hnsw-info?metric=" + metric)
        check(info["buildId"] not in builds and info["metric"] == metric, info)
        builds.add(info["buildId"])
        for breadth in (1, 10, 25, 50, 100):
            suffix = f"metric={metric}&efSearch={breadth}&excludeId=1&diagnostics=1"
            result = api("/benchmark?sourceId=1&" + suffix)
            scan, tree, approx = result["methods"][:3]
            check(len(result["methods"]) == (3 if metric=="manhattan" else 4), result)
            g = approx["hnsw"]
            check("hnsw" not in scan and "hnsw" not in tree, "graph leaked to exact method")
            check(all(g[key] == info[key] for key in ("instanceId", "revision", "buildId",
                  "metric", "nodesPerLayer", "edgesPerLayer", "entryPoint", "buildUs")), g)
            check(g["effectiveEfSearch"] == max(breadth, 6) and g["efSearch"] == breadth, g)
            trace = g["diagnostics"]
            check(trace["visitedNodes"] == 20 and trace["distanceCount"] >= 20
                  and trace["stopReason"] in ("candidates exhausted", "distance bound"), trace)
            check([h["id"] for h in approx["results"]] == [h["id"] for h in scan["results"]], g)
            check(api(path + "&" + suffix)["results"] == approx["results"], "diagnostic drift")
    check(graph["buildId"] == api(path)["hnsw"]["buildId"], "old build lost")
    custom = api(path + "&M=6&efConstruction=20&seed=0")["hnsw"]
    check(custom["buildId"] not in builds and custom["seed"] == 0 and custom["baseCapacity"] == 12
          and custom["efConstruction"] == 20, custom)
    for arg in ("M=1", "M=65", "M=2.1", "M=4&M=4", "efConstruction=0", "efConstruction=4097",
                "M=10&efConstruction=9", "seed=-1", "seed=4294967296", "build=2"):
        api("/hnsw-info?" + arg, status=400)
        api(path + "&" + arg, status=400)
    for arg in ("efSearch=-1", "efSearch=0", "efSearch=4097", "efSearch=5x", "diagnostics=yes"):
        api("/benchmark?sourceId=1&" + arg, status=400)
    check(api(path)["hnsw"]["buildId"] == graph["buildId"], "invalid request changed graph")
    print("PASS graph defaults, settings, identity, diagnostic replay and invalid inputs")


def query_contract(api, check):
    """Q1, Q2, stale versions and malformed requests on the normal server."""
    view = api("/items?versioned=1")
    version = view["instanceId"]
    revision = view["revision"]
    check(bool(version) and revision == api("/stats")["revision"], "versioned demo snapshot")
    check(sorted(view["items"], key=lambda r: r["id"]) ==
          sorted(api("/items"), key=lambda r: r["id"]), "legacy /items differs")
    stamp = f"instanceId={version}&revision={revision}"
    coords = "0.88,0.88,0.8096,0.7656" + ",0.08" * 12
    params = f"v={coords}&k=3&metric=cosine&{stamp}"
    first = api("/search?" + params)
    second = api("/search?" + params)
    compared = api("/benchmark?" + params)
    for result in (first, second, compared):
        check(result["instanceId"] == version and result["revision"] == revision
              and result["metric"] == "cosine" and result["k"] == 3, result)
        check(result["vector"] == first["vector"], "query drift")
    check(first["results"] == second["results"], "repeat search changed")
    check(len(compared["methods"]) == 4, compared)
    for method in compared["methods"]:
        name = method["algo"]
        single = api(f"/search?{params}&algo={name}")
        check(method["results"] == single["results"] and len(single["results"]) == 3,
              f"{name} comparison differs")
        check(method["latencyUs"] == compared[name + "Us"], "inconsistent timings")
        check(method["exact"] == single["exact"] == (name not in ("hnsw", "ivfflat")), name)
        check(method["fullTraversal"] == single["fullTraversal"] == (name == "kdtree"), name)
        print("Q1", name, stamp, "IDs", [h["id"] for h in method["results"]])
    scan, tree, _, ivf = compared["methods"]
    check(ivf["ivfflat"]["nlist"] == 4 and ivf["ivfflat"]["nprobe"] == 1, ivf)
    for metric in ("euclidean", "cosine"):
        path = f"/search?algo=ivfflat&sourceId=1&metric={metric}&k=10&excludeId=1"
        first_ivf = api(path)
        complete = api(path+"&nprobe=4")
        reference = api(path.replace("ivfflat", "bruteforce"))
        check(complete["buildId"] == first_ivf["buildId"] and complete["exact"], complete)
        check(complete["results"] == reference["results"] and complete["recall"] == 1, complete)
        check(complete["ivfflat"]["candidatesEvaluated"] == 19, complete)
        meta = first_ivf["ivfflat"]
        check(sum(meta["listSizes"]) == 20 and len(meta["centers"]) == 4, meta)
        check(len(meta["listsScanned"]) == 1 and not first_ivf["exact"], first_ivf)
        missed = [h["id"] for h in reference["results"] if h not in first_ivf["results"]]
        check(missed == first_ivf["missingIds"] and first_ivf["recall"] == (10-len(missed))/10, first_ivf)
        for bad in ("nprobe=0", "nprobe=5", "nprobe=2.2", "nlist=0", "nlist=21", "nlist=2&nprobe=3"):
            api(path+"&"+bad, status=400)
        check(api(path)["buildId"] == complete["buildId"], "failed rebuild replaced ready index")
        check(api(path+"&nlist=2")["buildId"] != complete["buildId"], "nlist did not rebuild")
    api("/search?sourceId=1&algo=ivfflat&metric=manhattan", status=400)
    zeros = "0,"*15+"0"
    api("/search?algo=ivfflat&metric=cosine&v="+zeros, status=400)
    unavailable = api("/benchmark?metric=cosine&v="+zeros)
    check(unavailable["methods"][-1]["status"]=="error" and "ivfflatUs" not in unavailable, unavailable)
    check(all("latencyUs" in row for row in unavailable["methods"][:3]), "lost valid rows")
    check(scan["results"] == tree["results"], "exact demo methods differ after rebuild")
    check(api(f"/search?v={coords}&k=1")["vector"] == first["vector"], "k changed vector")

    for path in ("/search?", "/benchmark?"):
        for removed in ("vamana", "ivfrabitq", "fixture", "cpu-custom"):
            rejected = api(path + "sourceId=1&algo=" + removed, status=400)
            check(removed in rejected["error"], rejected)
        for invalid in ("", "sourceId=", "sourceId=0", "sourceId=-2", "sourceId=1.5",
                        "sourceId=1&sourceId=1", "sourceId=1&sourceId=2",
                        "sourceId=1&v=", "sourceId=1&v=" + coords, "v=" + coords + ",",
                        "v=" + coords + "junk", "v=" + coords + ",bad",
                        "v=inf" + ",0" * 15, "v=1e11" + ",0" * 15,
                        "v=1,,2" + ",0" * 14, "v=1,2", "v=" + coords + ",0"):
            api(path + invalid, status=400)
        for invalid in ("algo=unknown", "metric=bad", "k=0", "k=-1", "k=101", "k=2.5",
                        "k=3x", "k=2&k=3", "excludeId=0", "excludeId=x", "revision=-1",
                        "revision=2x", "instanceId=", "instanceId=bad%20id", "filter=cs"):
            api(path + "sourceId=1&" + invalid, status=400)
        for stale in ("instanceId=other", f"revision={revision-1}"):
            api(path + "sourceId=1&" + stale, status=409)
        api(path + "sourceId=1&excludeId=987654", status=404)
    check(not api("/delete/987654", method="DELETE")["ok"], "absent delete")
    api("/insert", {"metadata": "bad", "embedding": [1]}, "POST", invalid=True)
    check(api("/stats")["revision"] == revision, "rejected request advanced revision")

    ids = []
    try:
        for x in (1.00004, 1.00001):
            row = {"metadata": "S1", "category": "cs", "embedding": [x] + [0] * 15}
            ids.append(api("/insert", row, "POST")["id"])
        a, b = ids
        check(api("/stats")["revision"] == revision + 2, "missing insert revision")
        rounded = [r["embedding"][0] for r in api("/items") if r["id"] in ids]
        check(rounded == [1, 1], "expected the display coordinates to collide")
        plotted = {r["id"]: r["embedding"] for r in api("/items?versioned=1")["items"]}
        check(plotted[a] != plotted[b], "PCA inputs lost stored precision")
        for instance, rev in ((version, revision), ("expired", revision+2)):
            api("/insert", dict(row, instanceId=instance, revision=rev), "POST", status=409)
            api(f"/delete/{a}?instanceId={instance}&revision={rev}", method="DELETE", status=409)
        api("/insert", dict(row, revision=revision+2), "POST", status=400)
        api(f"/delete/{a}?instanceId={version}", method="DELETE", status=400)
        check(api("/stats")["revision"] == revision+2, "stale write modified the demo")
        for source in ids:
            traced = api(f"/search?sourceId={source}&algo=bruteforce&trace=1")
            check(plotted[source] == traced["vector"], "plotted record differs from resolved query")
        for path in ("/search?", "/benchmark?"):
            api(path + params, status=409)
        numeric = api("/search?metric=euclidean&k=2&algo=bruteforce&v=1" + ",0" * 15)
        check([r["id"] for r in numeric["results"]] == [b, a], numeric)
        check(all(r["embedding"] == plotted[r["id"]] for r in numeric["results"]), "lossy result coordinates")
        for excluded in (False, True):
            query = f"sourceId={a}&metric=euclidean&k=2&nprobe=4&instanceId={version}&revision={revision+2}"
            if excluded:
                query += f"&excludeId={a}"
            comparison = api("/benchmark?" + query)
            check(abs(comparison["vector"][0] - 1.00004) < 1e-7, "source rounded")
            check(comparison["sourceId"] == a and comparison.get("excludeId") ==
                  (a if excluded else None), query)
            for method in comparison["methods"]:
                result = api(f"/search?{query}&algo={method['algo']}")
                hits = result["results"]
                check(len(hits) == 2 and hits == method["results"], method)
                check(hits[0]["id"] == (b if excluded else a), method)
                check((a in [h["id"] for h in hits]) != excluded, method)
                print("Q2", method["algo"], query, [(h["id"], h["distance"]) for h in hits])
    finally:
        for marker in ids:
            check(api(f"/delete/{marker}", method="DELETE")["ok"], "fixture cleanup")
    check(api("/stats")["revision"] == revision + 4, "missing delete revision")
    for path in ("/search?", "/benchmark?"):
        missing = api(path + f"sourceId={a}", status=404)
        check("source" in missing["error"].lower(), missing)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", help="Local HTTP origin, e.g. http://127.0.0.1:18080")
    run(parser.parse_args().base)
