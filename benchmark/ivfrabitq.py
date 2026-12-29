"""Run and independently verify the synthetic 768D CPU comparison."""
import argparse
from collections import Counter, defaultdict
import json
import os
from pathlib import Path
import platform
import shutil
from statistics import mean
import subprocess
import sys

import workload

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "workers/ivfrabitq"))
from server import assignments, faiss, np, parts, psutil

METHODS = ("bruteforce", "ivfflat", "ivfpq", "ivfrabitq")
TRIAL = dict(k=10, nlist=64, probes=[1, 4, 16, 64], candidates=[10, 50, 100], recallTarget=.95,
             memoryBytes=1 << 30, scratchBytes=512 << 20, timeoutSeconds=600, threads=1)


def measure(folder, binary, method):
    config = dict(TRIAL, method=method)
    worker = None
    with (folder / "worker.log").open("a") as log:
        try:
            if method == "ivfrabitq":
                worker = subprocess.Popen([sys.executable, "-I", ROOT / "workers/ivfrabitq/server.py",
                                           "--port", "0", "--root", folder / "worker"],
                                          stdout=subprocess.PIPE, stderr=log, text=True)
                runtime = json.loads(worker.stdout.readline())
                config["port"] = str(runtime["port"])
            result = subprocess.run([binary], input=json.dumps(config), cwd=folder, text=True,
                                    stdout=subprocess.PIPE, check=True, timeout=config["timeoutSeconds"])
            report = json.loads(result.stdout)
            total = report["servingMemory"]["residentBytes"]
            if worker:
                # A Windows venv starts a small launcher which owns the actual interpreter.
                launcher = psutil.Process(worker.pid)
                processes = [launcher, *launcher.children(recursive=True)]
                memory = [process.memory_info() for process in processes]
                report.update(workerRuntime=runtime, workerRSS=sum(m.rss for m in memory),
                              workerProcesses=[dict(rss=m.rss, peak=getattr(m, "peak_wset", None))
                                               for m in memory])
                total += report["workerRSS"]
                directory = folder / "worker" / report["buildId"]
                assert report["diskBytes"] == sum(p.stat().st_size for p in directory.iterdir())
                index = faiss.read_index(str(directory / "index.faiss"))
                _, ivf = parts(index, report["dimension"], config["nlist"])
                report["partition"] = assignments(ivf).tolist()
            report["totalResidentBytes"] = total
            workload.save(folder / f"{method}.json", report)
            print(method, "resident bytes", total, "samples", len(report["samples"]), flush=True)
        finally:
            if worker:
                worker.terminate()
                worker.wait(timeout=10)


def verify(folder):
    data = workload.validate(folder)
    config = json.loads((folder / "settings.json").read_text())
    k = config["k"]
    rows, queries = [np.fromfile(folder / f, dtype="<f4").reshape(-1, data["dimension"]).astype("float64")
                     for f in ("train.f32", "queries.f32")]
    truth = []
    for query in queries:
        distances = np.linalg.norm(rows - query, axis=1)
        truth.append((np.argsort(distances, kind="stable")[:k] + 1).tolist())
    workload.save(folder / "truth.json", truth)
    summary, partitions = {}, {}
    for method in METHODS:
        report = json.loads((folder / f"{method}.json").read_text())
        scan = method == "bruteforce"
        probes = [0] if scan else config["probes"]
        budgets = config["candidates"] if method in ("ivfpq", "ivfrabitq") else [0]
        expected = {(p, b, q, r) for p in probes for b in budgets for q in range(len(queries))
                    for r in range(data["protocol"]["repeats"])}
        groups = defaultdict(list)
        for sample in report["samples"]:
            p, b, q, r = [sample[key] for key in ("nprobe", "budget", "queryId", "repeat")]
            expected.remove((p, b, q, r))
            hits = sample["hits"]
            ids = [i for _, i in hits]
            assert hits == sorted(hits) and len(ids) <= k and all(1 <= i <= len(rows) for i in ids)
            for distance, i in hits:
                assert abs(distance - np.linalg.norm(queries[q] - rows[i-1])) < 1e-5
            if scan or (method == "ivfflat" and p == config["nlist"]):
                assert ids == truth[q]
            sample.update(workload.compare(truth[q], ids))
            if method == "ivfrabitq":
                raw = sample["rawIds"]
                assert len(raw) == len(set(raw)) == sample["rescored"] <= b
                assert all(1 <= i <= len(rows) for i in raw)
                assert len(raw) == len(sample["rawScores"]) and np.isfinite(sample["rawScores"]).all()
                assert sample["backendUs"] <= sample["roundTripUs"] <= sample["latencyUs"]
                reranked = sorted(raw, key=lambda i: (np.linalg.norm(queries[q] - rows[i-1]), i))
                assert ids == reranked[:k]
                coverage = workload.compare(truth[q], raw)["recall"]
                assert coverage == sample["candidateRecall"] == sample["recall"]
                sample["rawRecallAtK"] = workload.compare(truth[q], raw[:k])["recall"]
            groups[p, b].append(sample)
        assert not expected
        if not scan:
            parts_for_method = report["partition"]
            assert len(parts_for_method) == len(rows) and all(0 <= p < config["nlist"] for p in parts_for_method)
            partitions[method] = parts_for_method
        workload.save(folder / f"{method}.json", report)
        summary[method] = {key: value for key, value in report.items()
                           if key not in ("samples", "partition", "trainingIds")}
        trials = summary[method]["trials"] = []
        for (p, b), samples in groups.items():
            stats = dict(nprobe=p, budget=b, **workload.metrics(samples))
            if method == "ivfrabitq":
                stats.update(candidateRecall=mean(s["candidateRecall"] for s in samples),
                             rawRecallAtK=mean(s["rawRecallAtK"] for s in samples),
                             backendP95Us=workload.metrics([dict(latencyUs=s["backendUs"], recall=s["recall"])
                                                          for s in samples])["p95Us"])
            trials.append(stats)
            print(method, p, b, stats)
    flat, rabit = partitions["ivfflat"], partitions["ivfrabitq"]
    assert flat == partitions["ivfpq"]
    # Compare co-membership, independent of arbitrary centroid numbering.
    def pairs(labels):
        return sum(n*(n-1)//2 for n in Counter(labels).values())
    summary["pairsGroupedDifferently"] = pairs(flat) + pairs(rabit) - 2*pairs(zip(flat, rabit))
    workload.save(folder / "summary.json", summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    folder = args.output.resolve()
    if not args.verify:
        folder.mkdir(parents=True)
        if (psutil.virtual_memory().available < TRIAL["memoryBytes"]
                or shutil.disk_usage(folder).free < TRIAL["scratchBytes"]):
            raise RuntimeError("Insufficient memory or scratch space")
        binary = folder / ("trial.exe" if os.name == "nt" else "trial")
        flags = ["-std=c++17", "-O2"]
        libs = ["-pthread"]
        if os.name == "nt":
            flags += ["-D_WIN32_WINNT=0x0A00", "-static"]
            libs = ["-lws2_32", "-lcrypt32", "-lpsapi"]
        workload.save(folder / "settings.json", dict(TRIAL, platform=platform.platform(), cpu=platform.processor(),
                      compiler=subprocess.check_output(["g++", "--version"], text=True).splitlines()[0],
                      flags=flags+libs, order=METHODS, revision=subprocess.check_output(
                          ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()))
        subprocess.run(["g++", *flags, ROOT / "benchmark/ivfrabitq.cpp", "-o", binary, *libs], check=True)
        workload.generate(folder, 10000, 768, 202605, "euclidean")
        workload.validate(folder)
        for method in METHODS:
            measure(folder, binary, method)
    verify(folder)


if __name__ == "__main__":
    main()
