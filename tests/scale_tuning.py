"""Sweep PQ shortlist sizes or HNSW search breadth on a saved scale_api collection.

Use the tuning split to select a budget. Recheck once with held-out
queries, matching the exact IDs to the independent scale.py reference.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scale_api import check, digest, request, stats, vector_server, version


def run(args):
    folder = args.workload
    manifest = json.loads((folder/"workload.json").read_text())
    cfg = json.loads((folder/"settings.json").read_text())
    dims = manifest["dimension"]
    check(cfg["metric"] == "euclidean", "Expected a Euclidean fixture")
    for name in ("queries", "tuning"):
        check(digest(folder/(name+".f32")) == manifest["splits"][name]["sha256"], name)
    expected = [r["ids"] for r in map(json.loads, (folder/"truth.jsonl").read_text().splitlines())
                if r["k"] == args.k]
    check(len(expected) == manifest["protocol"]["measured"], "Unexpected reference count")
    args.output.mkdir(parents=True)
    with vector_server(args.binary.resolve(), snapshot_dir=args.snapshots.resolve()) as port:
        saved, = request(port,"/snapshots")[0]
        data = request(port, "/snapshots/open",
                       dict(handle=saved["handle"],checksum=saved["checksum"],confirm=True))[0]
        check(data["count"] == manifest["count"] and data["dimension"] == dims, "Snapshot shape")
        base = "/collections/"+data["collectionId"]
        graph = args.algorithm=="hnsw"
        options = dict(M=cfg["M"],efConstruction=cfg["efConstruction"]) if graph else dict(
            nlist=cfg["nlist"],compact=args.compact)
        build = request(port,base+"/indexes",dict(version(data),type=args.algorithm,metric=cfg["metric"],
                        seed=cfg["graphSeed"],**options))[0]
        check(build["state"]=="Ready", build.get("message"))

        def sweep(split, budgets):
            values = np.fromfile(folder/(split+".f32"),dtype="<f4").reshape(-1,dims)
            methods = [dict(algorithm="bruteforce")]
            for b in budgets:
                settings = dict(efSearch=b) if graph else dict(nprobe=cfg["probes"][0],shortlist=b)
                methods.append(dict(algorithm=args.algorithm,buildId=build["buildId"],**settings))
            matched = dict.fromkeys(budgets,0)
            times = {b:[] for b in budgets}
            with (args.output/(split+".jsonl")).open("w") as out:
                for i, vector in enumerate(values):
                    result = request(port,base+"/compare",dict(version(data),k=args.k,
                                     vector=vector.tolist(),methods=methods))[0]
                    scan,*rows = result["methods"]
                    ids = [v["id"] for v in scan["results"]]
                    if split=="queries":
                        check(ids==expected[i],"Snapshot and reference disagree")
                    for b,row in zip(budgets,rows,strict=True):
                        actual = [v["id"] for v in row["results"]]
                        check(row["efSearch" if graph else "shortlist"]==b and len(actual)==len(set(actual)),
                              "Wrong budget or duplicate hit")
                        matched[b] += len(set(actual).intersection(ids))
                        times[b].append(row["latencyUs"]/1000)
                        print(json.dumps(dict(query=i+1,budget=b,ids=actual,truth=ids,
                                              us=row["latencyUs"],reads=row.get("reads",0))),file=out)
            return {b:dict(recall=matched[b]/(len(values)*args.k),**stats(times[b])) for b in budgets}

        defaults = [10,50,100,250,500,1000] if graph else [50,250,1000,5000,20000]
        tuned = sweep("tuning",sorted(set(args.budgets or defaults)))
        qualified = [b for b,row in tuned.items() if row["recall"]>=cfg["recallTarget"]]
        chosen = min(qualified) if qualified else max(tuned,key=lambda b:tuned[b]["recall"])
        print("Tuning",tuned,flush=True)
        validation = sweep("queries",[chosen])
        summary = dict(count=data["count"],dimension=dims,k=args.k,compact=args.compact,algorithm=args.algorithm,
                       training=build["buildId"],tuning=tuned,chosen=chosen,validation=validation)
        (args.output/"results.json").write_text(json.dumps(summary,indent=2))
        print("Held out",validation)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("binary","workload","snapshots","output"):
        parser.add_argument(name,type=Path)
    parser.add_argument("--compact",action="store_true")
    parser.add_argument("--algorithm",choices=["ivfpq","hnsw"],default="ivfpq")
    parser.add_argument("--budgets",type=int,nargs="+")
    parser.add_argument("--k",type=int,default=10)
    args=parser.parse_args()
    if args.compact and args.algorithm!="ivfpq":
        parser.error("--compact requires IVF-PQ")
    run(args)
