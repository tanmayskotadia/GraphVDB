"""Run VectorDB's CPU benchmark locally, without starting a server."""
import argparse
import json
import os
import platform
import shutil
import subprocess
import tempfile
from pathlib import Path

import workload

ROOT = Path(__file__).resolve().parents[1]
METHODS = ("bruteforce", "kdtree", "hnsw")
PROBE_SWEEP = (1, 4, 16, 64)


def output(*args):
    return subprocess.check_output(args, cwd=ROOT, text=True).strip()


def build(folder):
    flags = ["-std=c++17", "-O2", "-Wall", "-Wextra"]
    libs = ["-lpsapi"] if os.name == "nt" else ["-pthread"]
    binary = folder / ("runner.exe" if os.name == "nt" else "runner")
    subprocess.run(["g++", *flags, "benchmark/runner.cpp", "-o", binary, *libs], cwd=ROOT, check=True)
    sources = ["backend/collections.h", "backend/collection_data.h", "backend/compact.h", "backend/ivfpq.h", "backend/vector_engine.h", "third_party/json.hpp", "config/demo.json",
               "benchmark/runner.cpp", "benchmark/points.h", "benchmark/reference.h", "benchmark/memory.h",
               "benchmark/run.py", "benchmark/workload.py", "benchmark/scale.py", "benchmark/scale_report.py"]
    try:
        revision = output("git", "rev-parse", "HEAD")
    except (OSError, subprocess.CalledProcessError):
        revision = None
    info = dict(os=platform.platform(), machine=platform.machine(), cpu=platform.processor() or None,
                logicalCpus=os.cpu_count(), threads=1, compiler=output("g++", "--version").splitlines()[0],
                flags=flags + libs, python=platform.python_version(), revision=revision,
                binarySha256=workload.digest(binary),
                sourceSha256={name: workload.digest(ROOT / name) for name in sources})
    workload.save(folder / "build.json", info)
    return binary


def variants(settings):
    return METHODS + tuple(f"ivfflat@{p}" for p in settings["probes"])


def recommend(results, profiles, settings):
    target, budget = settings["recallTarget"], settings["budgetBytes"]
    reasons = {}
    approximate = {"hnsw"} | {f"ivfflat@{p}" for p in settings.get("probes", []) if p < settings["nlist"]}
    for name, row in results.items():
        memory = profiles[name.split("@")[0]]["afterBuild"]
        recall = row["meanRecall"]
        if recall is None or recall < (target if name in approximate else 1):
            reasons[name] = "Mean recall below target or unavailable"
        elif None in memory.values():
            reasons[name] = "Process memory unavailable"
        elif max(memory.values()) > budget:
            reasons[name] = "Resident or peak build memory exceeds budget"
    eligible = [name for name in results if name not in reasons]
    if approximate.isdisjoint(eligible):
        best = "bruteforce" if "bruteforce" in eligible else None
        why = ("No approximate method qualified. Use the exact scan for full recall." if best else
               "No method qualified. Check recall availability and the memory budget.")
    else:
        best = min(eligible, key=lambda name: results[name]["p95Us"])
        why = f"Lowest pooled p95 among qualifying methods ({results[best]['p95Us']} us)."
    why += f" Target {target:.2%} mean recall, memory ceiling {budget / 2**20:g} MiB."
    return dict(suggested=best, reason=why, excluded=reasons, manual=settings["manual"],
                selected=settings["manual"] or best, reference="bruteforce")


def summarize(rows, profiles, settings):
    results = {}
    for k in workload.PROTOCOL["ks"]:
        by_method = {}
        for name in variants(settings):
            samples = [r for r in rows if r["k"] == k and r["method"] == name]
            runs = [workload.metrics([r for r in samples if r["run"] == n])
                    for n in range(1, workload.PROTOCOL["repeats"] + 1)]
            ranges = {}
            for key in ("meanRecall", "p50Us", "p95Us"):
                values = [run[key] for run in runs]
                ranges[key] = [min(values), max(values)] if None not in values else None
            by_method[name] = dict(**workload.metrics(samples), runs=runs, rangeAcrossRuns=ranges,
                                   budgetShortfalls=sum(r["budgetShortfall"] > 0 for r in samples),
                                   eligibilityShortfall=samples[0]["eligibilityShortfall"],
                                   misses=sum(len(r["missedIds"]) for r in samples))
        results[str(k)] = dict(methods=by_method, recommendation=recommend(by_method, profiles, settings))
    return results


def export(folder, profiles, data, config):
    raw = (folder / "engine.jsonl").read_text(encoding="utf8").splitlines()
    combined = profiles["combined"] = json.loads(raw[0])
    truth = {(r["k"], r["queryId"]): r for r in map(json.loads, (folder / "truth.jsonl").read_text().splitlines())}
    schedule = json.loads(raw[1])
    rows = []
    failures = []
    eligible = {i for i, label in enumerate(data.get("categories", [""]*data["count"]), 1)
                if i != data["excludeId"] and (not data["filters"] or label == data["filters"]["category"])}
    with (folder / "samples.jsonl").open("w", encoding="utf8") as out:
        for line in raw[2:]:
            row = json.loads(line)
            name = row["method"]
            q = row["queryId"]
            ref = truth[row["k"], q]
            target = min(row["k"], len(eligible))
            if (row["eligibleCount"] != len(eligible) or len(ref["ids"]) != target
                    or len(row["ids"]) > target or not eligible.issuperset(ref["ids"] + row["ids"])):
                raise ValueError("Export contains ineligible IDs or inconsistent counts")
            row.update(eligibilityShortfall=row["k"]-target, budgetShortfall=target-len(row["ids"]),
                       shortfall=row["k"]-len(row["ids"]))
            settings = combined["methods"][name.split("@")[0]]
            if row["buildId"] != settings["buildId"]:
                raise ValueError("Build changed during measurement")
            row.update(referenceIds=ref["ids"], referenceDistances=ref["distances"],
                       queryKind=data["queryKinds"][q-1], metric=data["metric"],
                       instanceId=combined["instanceId"], revision=combined["revision"],
                       filters=data["filters"], excludeId=data["excludeId"],
                       **workload.compare(ref["ids"], row["ids"]))
            if row.get("exact", name != "hnsw") and (ref["ids"] != row["ids"] or any(
                    abs(a-b) > 1e-5 for a, b in zip(ref["distances"], row["distances"], strict=True))):
                failures.append((name, q, row["k"]))
            out.write(json.dumps(row, allow_nan=False) + "\n")
            rows.append(row)
    if failures:
        raise ValueError(f"Exact search mismatch {failures[0]}. See samples.jsonl")
    p = data["protocol"]
    names = variants(config)
    expected = [(k, n+1, name, q+1) for k in p["ks"] for n in range(p["repeats"])
                for name in names[n:] + names[:n] for q in range(p["measured"])]
    if [(r["k"], r["run"], r["method"], r["queryId"]) for r in rows] != expected:
        raise ValueError("Unexpected measurement sequence")
    if schedule != [dict(k=k, run=n, method=name, warmups=p["warmups"], measured=p["measured"])
                    for k, n, name, q in expected if q == 1]:
        raise ValueError("Unexpected warm-up or sample count")
    return rows, schedule


def index_settings(settings, data, replay=False):
    if replay and "probes" in settings:
        nlist, probes = settings["nlist"], settings["probes"]
        if (type(nlist) is not int or not 1 <= nlist <= data["count"]
                or not isinstance(probes, list)
                or any(type(p) is not int or not 1 <= p <= nlist for p in probes)
                or len(set(probes)) != len(probes)
                or bool(probes) != (data["metric"] != "manhattan")):
            raise ValueError("Invalid saved IVF-Flat settings")
        return settings
    nlist = 64 if data["count"] == 10000 else 4
    probes = [p for p in PROBE_SWEEP if p <= nlist] if data["metric"] != "manhattan" else []
    return dict(settings, nlist=nlist, probes=probes)


def execute(binary, folder, settings, data, replay=None):
    settings = index_settings(settings, data, replay is not None)
    if settings["manual"] and settings["manual"] not in variants(settings):
        raise ValueError(f"Method {settings['manual']} unavailable for this workload")
    workload.save(folder / "settings.json", settings)
    if workload.validate(folder) != data:
        raise ValueError("Workload differs from the saved manifest")
    print("Synthetic", data["count"], "x", data["dimension"], data["metric"], folder, flush=True)

    def worker(mode, file):
        with (folder / file).open("wb") as out, (folder / "worker.log").open("ab") as log:
            subprocess.run([binary, mode], cwd=folder, stdout=out, stderr=log, check=True)

    worker("truth", "truth.jsonl")
    if replay and workload.digest(folder / "truth.jsonl") != workload.digest(replay / "truth.jsonl"):
        raise ValueError("Replay changed reference answers")
    profiles = {}
    for name in METHODS + (("ivfflat",) if settings["probes"] else ()):
        worker(name, name + ".json")
        profiles[name] = json.loads((folder / (name + ".json")).read_text())
    worker("combined", "engine.jsonl")
    rows, schedule = export(folder, profiles, data, settings)
    summary = dict(workload=data, settings=settings, profiles=profiles, schedule=schedule,
                   environment=json.loads((folder.parent / "build.json").read_text()),
                   demo=json.loads((folder.parent / "demo-profile.json").read_text()),
                   results=summarize(rows, profiles, settings))
    workload.save(folder / "summary.json", summary)
    for k, block in summary["results"].items():
        for name, row in block["methods"].items():
            recall = "unavailable" if row["meanRecall"] is None else f"{row['meanRecall']:.4f}"
            print(f"k={k} {name:10} recall={recall} misses={row['misses']} "
                  f"p50={row['p50Us']} us p95={row['p95Us']} us")
        rec = block["recommendation"]
        print("Suggested", rec["suggested"], rec["reason"], "Selected", rec["selected"])
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="New results directory")
    parser.add_argument("--replay", type=Path, help="Previous workload directory with saved inputs and truth")
    parser.add_argument("--sizes", nargs="+", type=int, choices=(1000, 10000))
    parser.add_argument("--dims", nargs="+", type=int, choices=(16, 768))
    parser.add_argument("--metric", choices=("euclidean", "cosine", "manhattan"))
    parser.add_argument("--seed", type=int)
    parser.add_argument("--ef-search", type=int)
    parser.add_argument("--category", help="Exact synthetic label, e.g. cluster-0. Unknown labels match nothing.")
    parser.add_argument("--exclude-id", type=int, help="Omit this training ID from every ranking")
    parser.add_argument("--budget-mib", type=int, help="Per-method memory ceiling for suggestions")
    parser.add_argument("--recall", type=float)
    choices = METHODS + tuple(f"ivfflat@{p}" for p in PROBE_SWEEP)
    parser.add_argument("--manual", choices=choices)
    args = parser.parse_args()
    if args.replay and any(x is not None for x in (args.seed, args.sizes, args.dims, args.metric,
                                                 args.ef_search, args.category, args.exclude_id)):
        parser.error("Replay uses the saved inputs and index settings")
    if args.exclude_id is not None and not 1 <= args.exclude_id <= min(args.sizes or [1000,10000]):
        parser.error("Excluded ID must exist in every workload")
    settings = dict(graphSeed=42, efSearch=args.ef_search, budgetBytes=256 * 2**20,
                    recallTarget=0.95, manual=None)
    if args.replay:
        settings = json.loads((args.replay / "settings.json").read_text())
    if args.budget_mib is not None:
        settings["budgetBytes"] = args.budget_mib * 2**20
    if args.recall is not None:
        settings["recallTarget"] = args.recall
    if args.manual:
        settings["manual"] = args.manual
    if settings["manual"] not in (*choices, None):
        parser.error(f"Unsupported benchmark method: {settings['manual']}")
    if (not 0 < settings["recallTarget"] <= 1 or settings["budgetBytes"] <= 0
            or (settings["efSearch"] is not None and not 1 <= settings["efSearch"] <= 4096)):
        parser.error("Invalid memory budget, recall or efSearch")
    if not args.replay and settings["manual"]:
        for size in args.sizes or [1000, 10000]:
            data = dict(count=size, metric=args.metric or "euclidean")
            if settings["manual"] not in variants(index_settings(settings, data)):
                parser.error(f"{settings['manual']} is unavailable for {size} rows with {data['metric']}. "
                             "Choose compatible --sizes and --metric.")
    if args.output:
        base = args.output.resolve()
        base.mkdir(parents=True)
    else:
        parent = ROOT / "build" / "evidence"
        parent.mkdir(parents=True, exist_ok=True)
        base = Path(tempfile.mkdtemp(prefix="phase05-", dir=parent))
    print("Evidence in", base, settings, flush=True)
    binary = build(base)
    shutil.copyfile(ROOT / "config/demo.json", base / "demo.json")
    with (base / "demo-profile.json").open("wb") as out:
        subprocess.run([binary, "demo"], cwd=base, stdout=out, check=True)
    if args.replay:
        folder = base / "replay"
        folder.mkdir()
        execute(binary, folder, settings, workload.replay(args.replay, folder), args.replay)
        return
    for dims in dict.fromkeys(args.dims or [16, 768]):
        for size in dict.fromkeys(args.sizes or [1000, 10000]):
            folder = base / f"{size}x{dims}"
            folder.mkdir()
            data = workload.generate(folder, size, dims, 202605 if args.seed is None else args.seed,
                                     args.metric or "euclidean", args.category, args.exclude_id)
            execute(binary, folder, settings, data)


if __name__ == "__main__":
    main()
