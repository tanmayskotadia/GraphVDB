"""Run and verify experimental IVF-PQ against a frozen run.py workload."""
import argparse
from collections import defaultdict
import json
import math
import os
from pathlib import Path
from statistics import mean
import subprocess

import workload

ROOT = Path(__file__).resolve().parents[1]


def verify(report, data, truth, config):
    expected = {(q, p, r) for q in range(1, data["protocol"]["measured"]+1)
                for p in config["probes"] for r in range(data["protocol"]["repeats"])}
    trials = defaultdict(dict)
    for sample in report["samples"]:
        key = sample["queryId"], sample["nprobe"], sample["repeat"]
        if key not in expected or sample["method"] in trials[key]:
            raise ValueError("Duplicate or unexpected sample")
        trials[key][sample["method"]] = sample
    if trials.keys() != expected or report["codeBytes"] != data["count"]*config["groups"]:
        raise ValueError("Incomplete schedule or wrong code size")

    groups = defaultdict(list)
    for (qid, probes, _), methods in trials.items():
        flat = methods["ivfflat"]
        full = methods["ivfpq-all-candidates"]
        if full["hits"] != flat["hits"] or full["rescored"] != flat["scored"]:
            raise ValueError("Exhaustive rescoring disagrees with the probed IVF lists")
        if probes == config["nlist"]:
            answer = truth[qid]
            if flat["hits"] != [list(pair) for pair in zip(answer["distances"], answer["ids"], strict=True)]:
                raise ValueError("All-list results differ from independent reference")
        if not truth[qid]["ids"] and any(row["lists"] or row["scored"] or row["hits"] for row in methods.values()):
            raise ValueError("An empty filter should skip routing and scoring")
        if methods["ivfpq"]["rescored"] != min(config["shortlist"], flat["scored"]):
            raise ValueError("Wrong shortlist size")
        for method, row in methods.items():
            if row["lists"] != flat["lists"] or row["scored"] != flat["scored"]:
                raise ValueError("Probes or eligibility changed")
            ids = [hit[1] for hit in row["hits"]]
            if len(set(ids)) != len(ids) or row["hits"] != sorted(row["hits"]):
                raise ValueError("Duplicate ID or unstable distance order")
            target = truth[qid]["ids"]
            row["recall"] = len(set(ids).intersection(target))/len(target) if target else None
            groups[method, probes].append(row)
    for (method, probes), rows in groups.items():
        times = sorted(row["us"] for row in rows)
        recalls = [row["recall"] for row in rows if row["recall"] is not None]
        yield dict(method=method, nprobe=probes, samples=len(rows), p95Us=times[math.ceil(.95*len(times))-1],
                   reads=sum(row["reads"] for row in rows), bytesRead=sum(row["bytesRead"] for row in rows),
                   meanRecall=mean(recalls) if recalls else None)


def assess(flat_memory, base, trial, ram, recall, latency):
    """Compare the requested shortlist with the same probes. Exhaustive runs are controls."""
    memory = trial["servingMemory"]
    baseline = flat_memory["residentBytes"]
    resident, peak = memory["residentBytes"], memory["peakBytes"]
    saved = None if baseline is None or resident is None else baseline-resident
    failures = []
    if saved is None or peak is None:
        failures.append("Process memory unavailable")
    if saved is not None and saved <= 0:
        failures.append("No resident memory saving against IVF-Flat")
    if ram is None:
        failures.append("No deployment RAM budget")
    elif any(value is not None and value > ram for value in (resident, peak)):
        failures.append("Resident or peak build memory exceeds budget")
    if latency is None:
        failures.append("No p95 ceiling")
    flat = {r["nprobe"]: r for r in base["summary"] if r["method"]=="ivfflat"}
    for row in trial["summary"]:
        if row["method"] != "ivfpq":
            continue
        reasons = failures.copy()
        if row["meanRecall"] is None:
            reasons.append("No eligible reference hits")
        elif row["meanRecall"] < recall:
            reasons.append("Mean recall below target")
        if latency is not None and row["p95Us"] > latency:
            reasons.append("p95 exceeds budget")
        yield dict(mode="compact" if trial["compact"] else "resident", nprobe=row["nprobe"],
                   residentBytesSaved=saved, memory=memory, ivfflat=flat[row["nprobe"]], ivfpq=row,
                   constraintsMet=not reasons, reasons=reasons)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workload", type=Path, help="Existing Euclidean workload directory")
    parser.add_argument("--output", type=Path, required=True, help="New evidence directory")
    parser.add_argument("--compact", action="store_true", help="Also run isolated disk-backed rescoring")
    parser.add_argument("--groups", type=int, help="Defaults to one group per eight coordinates")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--k", type=int, choices=workload.PROTOCOL["ks"], default=10)
    parser.add_argument("--shortlist", type=int, help="Defaults to five times k")
    parser.add_argument("--budget-mib", type=float, help="Deployment RAM ceiling including the build peak")
    parser.add_argument("--max-p95-us", type=float, help="Maximum p95 search latency in microseconds")
    parser.add_argument("--min-recall", type=float, help="Defaults to the workload recall target")
    args = parser.parse_args()
    folder, out = args.workload.resolve(), args.output.resolve()
    data = workload.validate(folder)
    if data["metric"] != "euclidean":
        parser.error("IVF-PQ supports Euclidean workloads only")
    dims = data["dimension"]
    groups = args.groups if args.groups is not None else dims//8
    budget = args.shortlist if args.shortlist is not None else args.k*5
    if groups < 1 or dims % groups or budget < args.k or budget > data["count"]:
        parser.error("Groups must divide the dimension and the shortlist must be between k and the row count")
    if args.seed is not None and not 0 <= args.seed < 2**32:
        parser.error("Expected a uint32 seed")
    profile = json.loads((folder/"ivfflat.json").read_text())
    flat = profile["methods"]["ivfflat"]
    settings = json.loads((folder/"settings.json").read_text())
    recall = settings["recallTarget"] if args.min_recall is None else args.min_recall
    if not 0 < recall <= 1 or any(v is not None and (not math.isfinite(v) or v <= 0)
                                  for v in (args.budget_mib, args.max_p95_us)):
        parser.error("Recall must be in (0, 1] and budgets must be positive finite numbers")
    ram = None if args.budget_mib is None else int(args.budget_mib * 2**20)
    truth = {row["queryId"]: row for row in map(json.loads, (folder/"truth.jsonl").read_text().splitlines())
             if row["k"] == args.k}
    config = dict(groups=groups, seed=flat["seed"] if args.seed is None else args.seed,
                  partitionSeed=flat["seed"], nlist=flat["nlist"], probes=sorted({1, flat["nlist"]}),
                  k=args.k, shortlist=budget, modelPath=str(out/"model.json"))
    out.mkdir(parents=True)
    binary = out/("ivfpq.exe" if os.name == "nt" else "ivfpq")
    libs = ["-lpsapi"] if os.name == "nt" else ["-pthread"]
    subprocess.run(["g++", "-std=c++17", "-O2", "-Wall", "-Wextra", "benchmark/ivfpq.cpp",
                    "-o", binary, *libs], cwd=ROOT, check=True)
    result = subprocess.run([binary], cwd=folder, input=json.dumps(config), text=True,
                            stdout=subprocess.PIPE, check=True)
    report = json.loads(result.stdout)
    model = json.loads((out/"model.json").read_text())
    if model["centers"] != flat["centers"] or model["trainingIds"] != flat["trainingIds"]:
        raise ValueError("IVF-Flat partition changed")
    if model["representatives"] != 256 or any(len(b) != dims//groups*256 for b in model["books"]):
        raise ValueError("Wrong product quantizer dimensions")
    summary = list(verify(report, data, truth, config))
    report.update(config=config, summary=summary, sha256=data["sha256"], experimental=True,
                  modelId=model["modelId"], partitionId=model["partitionId"])
    workload.save(out/"report.json", report)
    print(json.dumps(summary, indent=2))
    trials = [report]
    if args.compact:
        disk_config = dict(config, compact=True, modelPath=str(out/"compact-model.json"))
        result = subprocess.run([binary], cwd=folder, input=json.dumps(disk_config), text=True,
                                stdout=subprocess.PIPE, check=True)
        disk = json.loads(result.stdout)
        second = json.loads((out/"compact-model.json").read_text())
        if any(model[key] != second[key] for key in ("books", "centers", "trainingIds", "seed")):
            raise ValueError("Compact rebuild did not reproduce the trained partition")
        resident = [s for s in report["samples"] if s["method"] != "ivfflat"]
        for a, b in zip(resident, disk["samples"], strict=True):
            if any(a[key] != b[key] for key in ("method","nprobe","queryId","repeat","hits","lists","rescored","scored")):
                raise ValueError("Compact results differ from resident results")
            if b["reads"] != b["rescored"] or b["bytesRead"] < b["reads"]*dims*4:
                raise ValueError("Missing disk reads")
        if disk["readFailures"] or not disk["diskBytes"]:
            raise ValueError("Compact storage failure")
        flat_rows = [s for s in report["samples"] if s["method"] == "ivfflat"]
        disk["summary"] = [r for r in verify(dict(disk, samples=disk["samples"]+flat_rows), data, truth, config)
                           if r["method"] != "ivfflat"]
        disk.update(config=disk_config, sha256=data["sha256"], modelId=second["modelId"],
                    partitionId=second["partitionId"], experimental=True)
        workload.save(out/"compact.json", disk)
        trials.append(disk)
        print("PASS isolated compact mode", len(disk["samples"]), "samples", disk["servingMemory"])
    checks = [row for trial in trials for row in
              assess(profile["afterBuild"], report, trial, ram, recall, args.max_p95_us)]
    workload.save(out/"assessment.json", dict(experimental=True, recommendation=None,
                  baselineMemory=profile["afterBuild"], budgetBytes=ram, minRecall=recall,
                  maxP95Us=args.max_p95_us, k=args.k, shortlist=budget, sha256=data["sha256"], checks=checks))
    for row in checks:
        print(row["mode"], row["nprobe"], "probes", ", ".join(row["reasons"]) or "Recorded constraints met")
    print("PASS", len(report["samples"]), "samples,", report["codeBytes"], "code bytes.",
          "Experimental only. No recommendation.")


if __name__ == "__main__":
    main()
