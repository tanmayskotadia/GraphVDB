"""Benchmark fixtures, replay and independent checks on raw results."""
import argparse
import json
import math
import os
import tempfile
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmark"))
import workload
import run as benchmark


def fixtures(folder, binary):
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
    assert math.isclose(stats["meanRecall"], math.fsum(values) / len(values))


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
        assert all(0 < i <= data["count"] for i in actual)
        assert sample["distances"] == sorted(sample["distances"])
        missing = [i for i in ref["ids"] if i not in set(actual)]
        assert missing == sample["missedIds"] and math.isclose(sample["recall"], 1 - len(missing)/k)
        assert sample["distanceEvaluations"] >= len(actual)
        if m.startswith("ivfflat@"):
            scanned = sample["listsScanned"]
            assert sample["nprobe"] == int(m.split("@")[1]) == len(scanned) == len(set(scanned))
            assert sample["nlist"] == ivf["nlist"] and all(0 <= i < ivf["nlist"] for i in scanned)
            assert sum(ivf["listSizes"][i] for i in scanned) == sample["candidatesEvaluated"]
            assert sample["distanceEvaluations"] == ivf["nlist"] + sample["candidatesEvaluated"]
            assert sample["exact"] == (len(scanned)==ivf["nlist"])
            if not sample["exact"]:
                continue
        if m == "hnsw":
            assert sample["efSearch"] == max(k, combined["methods"][m]["efSearch"])
        else:
            assert actual == ref["ids"] and all(abs(x-y) <= 1e-5 for x, y in zip(
                sample["distances"], ref["distances"], strict=True))
            if m == "bruteforce" or (m == "kdtree" and data["metric"] == "cosine"):
                assert sample["distanceEvaluations"] == data["count"]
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
                values = sorted(r[key] for r in stats["runs"])
                assert stats["rangeAcrossRuns"][key] == [values[0], values[-1]]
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
    print("PASS Phase 05 fixtures, all three metrics and same-build replay")


if __name__ == "__main__":
    main()
