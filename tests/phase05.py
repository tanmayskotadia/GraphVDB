"""Benchmark fixtures, replay and independent checks on raw results."""
import argparse
import json
import math
import struct
import os
import tempfile
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmark"))
import workload
import run as benchmark
import scale_tests
from ivfpq import assess


def pq_constraints():
    baseline = dict(residentBytes=100, peakBytes=150)
    flat = dict(summary=[dict(method="ivfflat", nprobe=2, p95Us=8, meanRecall=1)])
    def check(resident=80, peak=150, ram=150, recall=.95, latency=10):
        sample = dict(method="ivfpq", nprobe=2, p95Us=10, meanRecall=recall)
        trial = dict(compact=True, servingMemory=dict(residentBytes=resident, peakBytes=peak),
                     summary=[sample, dict(sample, method="ivfpq-all-candidates")])
        row, = assess(baseline, flat, trial, ram, .95, latency)
        assert row["ivfflat"]==flat["summary"][0] and row["ivfpq"]==sample
        return row
    assert check()["constraintsMet"] and check()["residentBytesSaved"]==20
    for failure in (dict(ram=None),dict(latency=None),dict(peak=None),dict(resident=None),
                    dict(resident=100),dict(peak=151),dict(recall=None),dict(recall=.94),dict(latency=9)):
        row=check(**failure)
        assert not row["constraintsMet"] and row["reasons"]
    print("PASS IVF-PQ RAM, recall and p95 gates, unavailable measurements and equal-probe baseline")


def fixtures(folder, binary):
    retired = folder / "retired"
    retired.mkdir()
    for method in ("ivfrabitq", "vamana", "fixture", "cpu-custom"):
        workload.save(retired / "settings.json", dict(manual=method))
        for flags in (["--manual",method], ["--replay",retired]):
            rejected = subprocess.run([sys.executable, ROOT / "benchmark/run.py", *flags],
                                      capture_output=True, text=True)
            assert rejected.returncode == 2 and method in rejected.stderr, rejected
    print("PASS retired manual and saved benchmark methods rejected by name")
    data = dict(count=1000, metric="euclidean")
    saved = dict(nlist=8, probes=[1, 4, 8])
    assert benchmark.index_settings(saved, data, replay=True) == saved
    for invalid in ([0], [1, 9], [4, 4], [], [1.5]):
        try:
            benchmark.index_settings(dict(saved, probes=invalid), data, replay=True)
        except ValueError:
            continue
        raise AssertionError(f"Invalid saved probes accepted: {invalid}")
    print("PASS saved IVF-Flat settings preserved and invalid sweeps rejected")
    m1 = workload.compare([1, 2, 3], [1, 3])
    assert m1 == {"recall": 2/3, "missedIds": [2]}
    empty = workload.compare([], [])
    assert empty["recall"] is None
    try:
        workload.compare([1, 2, 3], [1, 1])
    except ValueError:
        pass
    else:
        raise AssertionError("M1 accepted duplicate hits")
    measured = [dict(latencyUs=i, **(m1 if i % 2 else empty)) for i in range(100, 0, -1)]
    assert workload.metrics(measured) == dict(samples=100, emptyReferences=50, meanRecall=2/3,
                                              p50Us=50, p95Us=95)
    assert workload.metrics([dict(latencyUs=1, **empty)])["meanRecall"] is None
    print("PASS M1 unique hits, empty and duplicate handling. M2 p50=50, p95=95")

    for name in ("first", "second"):
        dest = folder / name
        dest.mkdir()
        data = workload.generate(dest, 1000, 16, 202605, "euclidean")
        assert workload.validate(dest) == data
        with (dest / "truth.jsonl").open("wb") as out:
            subprocess.run([binary, "truth"], cwd=dest, stdout=out, check=True)
        rows = read_rows(dest / "truth.jsonl")
        assert len(rows) == 200 and all(len(r["ids"]) == r["k"] for r in rows)
    for name in (*workload.FILES, "workload.json", "truth.jsonl"):
        assert (folder / "first" / name).read_bytes() == (folder / "second" / name).read_bytes()
    print("PASS two identical workloads and reference exports", data["sha256"])
    assert data["generator"] == "vectordb-v1"
    assert data["sha256"]["queries.f32"] == "489470eca1d4b8078b2456788d622b53f11ab1220f414c7869d48839137f19d2"
    workload.save(dest / "workload.json", dict(data, generator=workload.V1_SEED_NAMESPACE))
    assert workload.validate(dest)["sha256"] == data["sha256"]
    workload.save(dest / "workload.json", data)
    train = dest / "train.f32"
    train.write_bytes(train.read_bytes()[::-1])
    try:
        workload.validate(dest)
    except ValueError as e:
        assert "fingerprint" in str(e)
    else:
        raise AssertionError("Corrupt data accepted")
    print("PASS changed dataset rejected")
    train.write_bytes(train.read_bytes()[::-1])
    queries = dest / "queries.f32"
    width = 4 * data["dimension"]
    queries.write_bytes(train.read_bytes()[:width] + queries.read_bytes()[width:])
    data["sha256"][queries.name] = workload.digest(queries)
    workload.save(dest / "workload.json", data)
    try:
        workload.validate(dest)
    except ValueError as e:
        assert "Overlapping" in str(e)
    else:
        raise AssertionError("Training query accepted")
    print("PASS training data leak rejected")


def read_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def recommendations():
    settings = dict(recallTarget=0.95, budgetBytes=100, manual=None)
    scores = {m: dict(meanRecall=r, p95Us=t) for m, r, t in [
        ("bruteforce", 1, 3), ("kdtree", 1, 2), ("hnsw", .95, 1)]}
    profiles = {m: dict(afterBuild=dict(residentBytes=80, peakBytes=100)) for m in scores}

    def suggest():
        return benchmark.recommend(scores, profiles, settings)

    assert suggest()["suggested"] == "hnsw"
    scores["hnsw"]["meanRecall"] = .94999
    settings["manual"] = "hnsw"
    assert suggest()["suggested"] == "bruteforce" and suggest()["selected"] == "hnsw"
    scores["hnsw"]["meanRecall"] = 1
    settings["manual"] = None
    profiles["hnsw"]["afterBuild"]["peakBytes"] = None
    assert "unavailable" in suggest()["excluded"]["hnsw"]
    profiles["hnsw"]["afterBuild"]["peakBytes"] = 101
    assert suggest()["suggested"] == "bruteforce"
    settings["budgetBytes"] = 79
    assert suggest()["suggested"] is None and suggest()["reference"] == "bruteforce"
    settings["budgetBytes"] = 200
    scores["hnsw"]["p95Us"] = 4
    assert suggest()["suggested"] == "kdtree"
    print("PASS inclusive threshold, missing counters, memory, exact fallback and manual choice")


def verify_metrics(samples, stats):
    # Calculate directly from IDs and raw latencies, independently of workload.metrics.
    times = sorted(x["latencyUs"] for x in samples)
    values = [len(set(x["ids"]) & set(x["referenceIds"])) / len(x["referenceIds"])
              for x in samples if x["referenceIds"]]
    assert stats["samples"] == len(times) and stats["emptyReferences"] == len(times) - len(values)
    assert stats["p50Us"] == times[math.ceil(.50 * len(times))-1]
    assert stats["p95Us"] == times[math.ceil(.95 * len(times))-1]
    if values:
        assert math.isclose(stats["meanRecall"], math.fsum(values) / len(values))
    else:
        assert stats["meanRecall"] is None


def verify(folder):
    summary = json.loads((folder / "summary.json").read_text())
    data = workload.validate(folder)
    assert data == summary["workload"] and data["synthetic"]
    assert data["protocol"] == dict(ks=[5, 10], measured=100, warmups=10, repeats=3)
    assert data["queryKinds"].count("boundary") == 25
    assert summary["settings"] == json.loads(
        (folder / "settings.json").read_text())
    assert summary["demo"]["count"] == len(json.loads((folder.parent / "demo.json").read_text())["items"])
    assert summary["environment"]["binarySha256"] == workload.digest(
        folder.parent / ("runner.exe" if os.name == "nt" else "runner"))
    methods = ["bruteforce", "kdtree", "hnsw"]
    probes = summary["settings"].get("probes", [])
    if "probes" in summary["settings"]:
        nlist = summary["settings"]["nlist"]
        assert bool(probes) == (data["metric"] != "manhattan")
        assert len(set(probes)) == len(probes) and all(1 <= p <= nlist for p in probes)
        if folder.name == f"{data['count']}x{data['dimension']}" and probes:
            assert probes == ([1, 4, 16, 64] if data["count"] == 10000 else [1, 4])
            assert nlist == max(probes)
    if probes:
        methods.append("ivfflat")
    profiles = summary["profiles"]
    combined = profiles["combined"]
    assert len({p["instanceId"] for p in profiles.values()}) == len(methods)+1
    for name in [*methods, "combined"]:
        profile = profiles[name]
        assert set(profile["methods"]) == (set(methods) if name == "combined" else {name})
        assert profile["revision"] == 1 and profile["mode"] == name
        assert profile["vectorBytes"] == data["count"] * data["dimension"] * 4
        assert profile["idBytes"] == data["count"] * 4 and profile["recordOverheadBytes"] > 0
        assert profile["diskIndexBytes"] == 0 and profile["importUs"] >= 0
        mem = profile["afterBuild"]
        if os.name == "nt" or sys.platform == "linux":
            assert mem["peakBytes"] >= mem["residentBytes"] > 0
        for m, build in profile["methods"].items():
            if m == "bruteforce":
                assert build == dict(buildId=None, buildUs=None, indexBytes=0)
            else:
                assert build["buildUs"] >= 0 and build["indexBytes"] > 0
                assert build["buildId"].startswith(profile["instanceId"] + "-")
            assert build["indexBytes"] == combined["methods"][m]["indexBytes"]
    if probes:
        ivf = combined["methods"]["ivfflat"]
        for key in ("listSizes","centers","iterations","seed","trainingIds"):
            assert ivf[key] == profiles["ivfflat"]["methods"]["ivfflat"][key]
        assert len(ivf["centers"]) == len(ivf["listSizes"]) == ivf["nlist"] == nlist
        assert ivf["seed"] == summary["settings"]["graphSeed"]
        assert sum(ivf["listSizes"]) == data["count"] and min(ivf["listSizes"]) > 0
        assert ivf["iterations"] <= 50
        methods = methods[:-1] + [f"ivfflat@{n}" for n in probes]
    truth = {(r["k"], r["queryId"]): r for r in read_rows(folder / "truth.jsonl")}
    assert len(truth) == 200
    categories = data.get("categories", [""]*data["count"])
    eligible = {i for i,c in enumerate(categories,1) if i != data["excludeId"] and
                ("category" not in data["filters"] or c == data["filters"]["category"])}
    if data["filters"] and data["metric"]=="euclidean":
        fmt = "<"+str(data["dimension"])+"f"
        vectors = list(struct.iter_unpack(fmt,(folder/"train.f32").read_bytes()))
        queries = struct.iter_unpack(fmt,(folder/"queries.f32").read_bytes())
        for i,query in enumerate(queries,1):
            expected = sorted(eligible,key=lambda j:(math.dist(query,vectors[j-1]),j))
            for k in (5,10):
                assert truth[k,i]["ids"]==expected[:k]
    rows = read_rows(folder / "samples.jsonl")
    engine = read_rows(folder / "engine.jsonl")
    assert combined == engine[0] and len(rows) == len(engine)-2 == 600 * len(methods)
    order = [(k, r+1, m, q) for k in (5, 10) for r in range(3)
             for m in methods[r:] + methods[:r] for q in range(1, 101)]
    assert summary["schedule"] == engine[1] == [
        dict(k=k, run=r, method=m, warmups=10, measured=100) for k, r, m, q in order if q == 1]
    for sample, raw, (k, r, m, q) in zip(rows, engine[2:], order, strict=True):
        assert all(sample[key] == val for key, val in raw.items())
        assert (sample["k"], sample["run"], sample["method"], sample["queryId"]) == (k, r, m, q)
        assert sample["queryKind"] == data["queryKinds"][q-1] and sample["metric"] == data["metric"]
        assert sample["instanceId"] == combined["instanceId"] and sample["revision"] == combined["revision"]
        assert sample["buildId"] == combined["methods"][m.split("@")[0]]["buildId"]
        assert math.isfinite(sample["latencyUs"]) and sample["latencyUs"] >= 0
        ref, actual = truth[k, q], sample["ids"]
        assert sample["referenceIds"] == ref["ids"] and sample["referenceDistances"] == ref["distances"]
        assert ref["ids"] == truth[10, q]["ids"][:k]
        assert len(set(actual)) == len(actual) == len(sample["distances"]) <= k
        assert eligible.issuperset(actual+ref["ids"]) and len(ref["ids"])==min(len(eligible),k)
        assert sample["filters"]==data["filters"] and sample["excludeId"]==data["excludeId"]
        if "categories" in data:
            assert sample["eligibleCount"]==len(eligible)
            assert sample["eligibilityShortfall"]==k-len(ref["ids"])
            assert sample["budgetShortfall"]==len(ref["ids"])-len(actual)
            assert sample["shortfall"]==k-len(actual)
        assert sample["distances"] == sorted(sample["distances"])
        missing = [i for i in ref["ids"] if i not in set(actual)]
        assert missing == sample["missedIds"]
        if not eligible:
            assert sample["recall"] is None and sample["distanceEvaluations"]==0
            if m.startswith("ivfflat@"):
                assert sample["nprobe"]==sample["candidatesEvaluated"]==0 and not sample["listsScanned"]
            continue
        assert math.isclose(sample["recall"], 1 - len(missing)/len(ref["ids"]))
        assert sample["distanceEvaluations"] >= len(actual)
        if m.startswith("ivfflat@"):
            scanned = sample["listsScanned"]
            assert sample["nprobe"] == int(m.split("@")[1]) == len(scanned) == len(set(scanned))
            assert sample["nlist"] == ivf["nlist"] and all(0 <= i < ivf["nlist"] for i in scanned)
            scanned_size=sum(ivf["listSizes"][i] for i in scanned)
            if len(eligible)==data["count"]:
                assert scanned_size==sample["candidatesEvaluated"]
            else:
                assert len(actual)<=sample["candidatesEvaluated"]<=min(scanned_size,len(eligible))
                assert sample["allEligibleScored"]==(sample["candidatesEvaluated"]==len(eligible))
                if sample["exact"]:
                    assert sample["allEligibleScored"]
            assert sample["distanceEvaluations"] == ivf["nlist"] + sample["candidatesEvaluated"]
            assert sample["exact"] == (len(scanned)==ivf["nlist"])
            if not sample["exact"]:
                continue
        if m == "hnsw":
            initial=max(k,combined["methods"][m]["efSearch"])
            if data["filters"]:
                assert initial<=sample["efSearch"]<=sample["efSearchLimit"]
                assert sample["expanded"]<=sample["efSearch"]
            else:
                assert sample["efSearch"]==max(k+bool(data["excludeId"]),initial)
        else:
            assert actual == ref["ids"] and all(abs(x-y) <= 1e-5 for x, y in zip(
                sample["distances"], ref["distances"], strict=True))
            if m == "bruteforce" or (m == "kdtree" and data["metric"] == "cosine"):
                assert sample["distanceEvaluations"] == len(eligible)
    for k in (5, 10):
        for method in methods:
            group = [x for x in rows if x["k"] == k and x["method"] == method]
            stats = summary["results"][str(k)]["methods"][method]
            assert len(group) == 300 and len(stats["runs"]) == 3
            assert stats["misses"] == sum(len(r["missedIds"]) for r in group)
            verify_metrics(group, stats)
            for n, run in enumerate(stats["runs"], start=1):
                verify_metrics([x for x in group if x["run"] == n], run)
            for key in ("meanRecall", "p50Us", "p95Us"):
                values = [r[key] for r in stats["runs"]]
                expected = None if None in values else [min(values),max(values)]
                assert stats["rangeAcrossRuns"][key] == expected
    print("PASS", folder.name, len(rows), "raw samples, exact ranks, diagnostics, profiles, recall and percentiles")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", type=Path, help="Check all workload reports in a run directory")
    args = parser.parse_args()
    if args.verify:
        files = list(args.verify.glob("*/summary.json"))
        assert files, "No reports found"
        for report in files:
            verify(report.parent)
        return
    parent = ROOT / "build" / "evidence"
    parent.mkdir(parents=True, exist_ok=True)
    dest = Path(tempfile.mkdtemp(prefix="phase05-tests-", dir=parent))
    base = dest / "run"
    subprocess.run([sys.executable, ROOT / "benchmark/run.py", "--sizes", "1000", "--dims", "16",
                    "--output", base], check=True)
    binary = base / ("runner.exe" if os.name == "nt" else "runner")
    fixtures(dest, binary)
    scale_tests.check(dest, binary)
    pq_constraints()
    recommendations()
    original = base / "1000x16"
    verify(original)
    repeat = base / "replay"
    repeat.mkdir()
    settings = json.loads((original / "settings.json").read_text())
    benchmark.execute(binary, repeat, settings, workload.replay(original, repeat), original)
    verify(repeat)
    for metric in ("cosine", "manhattan"):
        folder = base / metric
        folder.mkdir()
        data = workload.generate(folder, 1000, 16, 123, metric)
        summary = benchmark.execute(binary, folder, dict(settings, manual="hnsw", efSearch=1, budgetBytes=1), data)
        verify(folder)
        for result in summary["results"].values():
            assert result["recommendation"]["selected"] == "hnsw"
            assert result["recommendation"]["suggested"] is None
    for name in ("filtered","unknown","sparse"):
        folder=base/name
        folder.mkdir()
        category="cluster-1" if name=="filtered" else name
        data=workload.generate(folder,1000,16,123,"euclidean",category,1)
        if name=="sparse":
            data["categories"][:3]=[category]*3
            workload.save(folder/"workload.json",data)
        summary=benchmark.execute(binary,folder,dict(settings,efSearch=1),data)
        verify(folder)
        if name=="filtered":
            assert summary["results"]["5"]["methods"]["ivfflat@1"]["budgetShortfalls"]>0
            copied=base/"filtered-replay"
            copied.mkdir()
            benchmark.execute(binary,copied,summary["settings"],workload.replay(folder,copied),folder)
            verify(copied)
            keys=("ids","distances","filters","excludeId","eligibleCount","missedIds","recall","distanceEvaluations")
            for a,b in zip(read_rows(folder/"samples.jsonl"),read_rows(copied/"samples.jsonl"),strict=True):
                assert all(a[key]==b[key] for key in keys)
        if name=="unknown":
            assert summary["results"]["5"]["recommendation"]["suggested"] is None
        if name=="sparse":
            assert summary["results"]["5"]["methods"]["bruteforce"]["eligibilityShortfall"]==3
    print("PASS Phase 05 fixtures, all three metrics, filtered, sparse, empty and same-build replay")


if __name__ == "__main__":
    main()
