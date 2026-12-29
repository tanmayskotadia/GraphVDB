"""Check native Vamana through the same local HTTP contract as the dashboard."""
from pathlib import Path
import sys
import tempfile
import time

from collection_api import version
from phase00 import vector_server
from snapshot_api import request


def run(binary):
    with tempfile.TemporaryDirectory() as directory:
        def call(route, data=None, status=200, method=None):
            return request(port, route, data, status, method)

        with vector_server(binary, snapshot_dir=directory) as port:
            catalog = call("/collections")
            config = catalog["vamana"]
            assert "vamana" in catalog["indexTypes"] and "vamana" in catalog["algorithms"]
            assert config["metrics"] == ["euclidean"]
            assert "vamana" not in call("/items?versioned=1")["demo"]["algorithms"]
            created = call("/collections", dict(name="graph", dimension=2, source="test", metric="euclidean"))
            path = "/collections/"+created["collectionId"]
            stamp = version(created)
            recipe = dict(type="vamana", metric="euclidean", R=2, constructionList=8, seed=83, alpha=1.35)

            def build(status=200, **changes):
                return call(path+"/indexes", stamp | recipe | changes, status)

            def search(status=200, **changes):
                query = dict(stamp, algorithm="vamana", vector=[7,0], k=1, buildId=graph["buildId"])
                return call(path+"/search", query | changes, status)

            for bad in [dict(R=0),dict(R=config["maxDegree"]+1),dict(R=2.5),dict(alpha=.99),
                        dict(alpha="1.2"),dict(constructionList=0),dict(constructionList=config["maxList"]+1),
                        dict(seed=-1),dict(metric="cosine"),dict(metric="manhattan"),dict(type="hnsw"),
                        dict(searchList=10),dict(nlist=2),dict(M=4)]:
                build(400, **bad)
            graph = build()
            assert graph["state"]=="Ready" and graph["entryId"] is None and graph["effectiveR"]==0
            empty = search(trace=True)
            assert empty["results"]==[] and empty["recall"] is None and not empty["visitedIds"]
            assert empty["trace"]["events"][-1]["type"]=="stop"
            stamp = version(call(path+"/vectors", dict(stamp, records=[dict(id=10,vector=[1,0])])))
            search(409)
            graph = build()
            single = search(k=5)
            assert graph["entryId"]==10 and graph["effectiveR"]==0 and graph["effectiveConstructionList"]==1
            assert single["shortfall"]==4 and single["results"][0]["distance"]==6
            rows = [dict(id=10*i,vector=[i,0],category="end" if i==7 else "bridge") for i in range(2,8)]
            stamp = version(call(path+"/vectors", dict(stamp, records=rows)))
            graph = build()
            assert graph["state"]=="Ready" and graph["entryId"]==40
            assert [p["alpha"] for p in graph["passes"]]==[1,recipe["alpha"]]
            assert all(p["reached"]==7 and p["maxDegree"]<=2 for p in graph["passes"])
            for bad in [dict(searchList=0),dict(searchList=config["maxList"]+1),dict(searchList=1.5),
                        dict(metric="cosine"),dict(metric="manhattan"),dict(algorithm="kdtree",searchList=1),
                        dict(efSearch=1),dict(vector=[0]),dict(alpha=1)]:
                search(400, **bad)
            search(409,buildId="wrong")
            narrow = search(searchList=1)
            wide = search(searchList=7,trace=True)
            capped = search(searchList=7,trace=True,traceLimit=1)
            assert narrow["visitedIds"]==[40,50,60,70] and narrow["stopReason"]=="Search list exhausted"
            assert narrow["buildId"]==wide["buildId"]==graph["buildId"]
            assert wide["results"]==capped["results"]==narrow["results"]==search(searchList=7)["results"]
            assert capped["trace"]["truncated"] and len(capped["trace"]["events"])==1
            assert wide["results"][0]["id"]==70 and wide["recall"]==1 and not wide["exact"]
            assert wide["effectiveSearchList"]==7 and wide["distanceEvaluations"]==7
            events = wide["trace"]["events"]
            assert all(e["buildId"]==graph["buildId"] and e["method"]=="vamana" for e in events)
            assert events[0]["type"]=="entry" and events[-1]["reason"]==wide["stopReason"]
            assert [e["id"] for e in events if e["type"]=="expand"]==wide["visitedIds"]
            edges = [(e["id"],e["child"]) for e in events if e["type"]=="edge"]
            assert len(set(edges))==len(edges)==wide["edgesExamined"]==graph["passes"][-1]["edges"]
            assert search(k=5,searchList=1)["effectiveSearchList"]==5
            filtered = search(filter={"category":"end"},excludeId=40,searchList=7)
            assert filtered["results"]==wide["results"] and filtered["visitedIds"][0]==40
            assert search(filter={"category":"none"})["distanceEvaluations"]==0
            assert [item["id"] for item in search(vector=[4,0],excludeId=40,k=2)["results"]]==[30,50]
            failed = build(R=1)
            assert failed["state"]=="Failed" and "seed 83" in failed["message"] and "unreachable IDs" in failed["message"]
            assert search()["results"]==wide["results"]
            search(409,buildId=failed["buildId"])
            methods = [dict(algorithm="bruteforce"),dict(algorithm="vamana",buildId=graph["buildId"],searchList=7)]
            body = dict(stamp, sourceId=40, excludeId=40, k=3, methods=methods)
            ref, approximate = call(path+"/compare",body)["methods"]
            assert ref["results"]==approximate["results"] and approximate["recall"]==1 and "trace" not in approximate
            print("PASS empty, singleton, noncontiguous IDs, filters, traces, build settings and compare",graph)
            call(path+"/save",stamp)
            key = call("/snapshots")[0]
            updated = call(path+"/vectors/70",stamp,method="DELETE")
            search(409)
            stamp = version(updated)
            search(409)
            ref, stale = call(path+"/compare",body | stamp)["methods"]
            assert ref["status"]=="ok" and stale["status"]=="error"
            graph = build()
            assert 70 not in search()["visitedIds"] and search()["results"][0]["id"]==60
            stamp = version(call(path+"/vectors/60",dict(stamp,record=dict(vector=[9,0],category="new",metadata="edited")),method="PUT"))
            search(409)
            print("PASS deletion, rebuild, stale comparisons and replacement")
        with vector_server(binary, snapshot_dir=directory) as port:
            opened = call("/snapshots/open", dict(handle=key["handle"], checksum=key["checksum"], confirm=True))
            stamp = version(opened)
            deadline = time.monotonic()+10
            while True:
                builds = call(path+"/indexes")["indexes"]
                if not any(b["state"]=="Building" for b in builds):
                    break
                assert time.monotonic()<deadline
                time.sleep(.02)
            graph, = builds
            assert graph["state"]=="Ready" and graph["buildId"]!=wide["buildId"]
            assert all(graph[k]==v for k,v in recipe.items())
            again = search(searchList=7,trace=True)
            assert again["visitedIds"]==wide["visitedIds"] and again["results"]==wide["results"]
            print("PASS restart with fresh ID, preserved construction recipe and deterministic traversal")


if __name__=="__main__":
    run(Path(sys.argv[1]).resolve())
