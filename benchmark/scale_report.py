"""Export the scale results and independently audit raw IDs and timing samples."""
import argparse
import json
import math
from pathlib import Path
from statistics import mean

from workload import PROTOCOL, compare, digest, metrics, save


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def lines(path):
    with path.open(encoding="utf8") as stream:
        yield from map(json.loads, stream)


def summarize(rows):
    stats = metrics(rows)
    stats["misses"] = sum(len(row["missedIds"]) for row in rows)
    stats["runs"] = [metrics([row for row in rows if row["run"] == r])
                     for r in range(1, PROTOCOL["repeats"]+1)]
    return stats


def export(folder, data, cfg, schedule, skipped):
    truth = {(r["k"],r["queryId"]): r for r in lines(folder/"truth.jsonl")}
    methods = {}
    with (folder/"samples.jsonl").open("w", encoding="utf8") as output:
        for entry in schedule:
            name, run = entry["method"], entry["run"]
            records = list(lines(folder/entry["file"]))
            profile, warmups, *samples, usage = records
            build = profile["methods"][name]
            label = name if name != "ivfflat" else f"ivfflat@{cfg['probes'][0]}"
            expected = [dict(method=label, run=run, k=k, warmups=PROTOCOL["warmups"],
                             measured=PROTOCOL["measured"]) for k in PROTOCOL["ks"]]
            if warmups != expected or profile["mode"] != name or profile["metric"] != data["metric"]:
                raise ValueError("Worker schedule or configuration changed")
            if name in skipped:
                continue  # A partial repeat remains in the raw files, never in a comparison.
            profile.update(usage, run=run)
            methods.setdefault(name, {"profiles": []})["profiles"].append(profile)
            for row in samples:
                if (row["buildId"] != build["buildId"] or row["run"] != run or row["method"] != label
                        or row["eligibleCount"] != data["count"]):
                    raise ValueError("Worker build, eligibility or method changed")
                ref = truth[row["k"],row["queryId"]]
                row.update(method=name, referenceIds=ref["ids"], referenceDistances=ref["distances"],
                           revision=profile["revision"], instanceId=profile["instanceId"],
                           metric=data["metric"], **compare(ref["ids"],row["ids"]))
                output.write(json.dumps(row, allow_nan=False)+"\n")
    samples = list(lines(folder/"samples.jsonl"))
    for name, block in methods.items():
        profiles = block["profiles"]
        builds = [p["methods"][name] for p in profiles]
        block.update(residentBytes=max(p["afterBuild"]["residentBytes"] for p in profiles),
                     buildPeakBytes=max(p["afterBuild"]["peakBytes"] for p in profiles),
                     peakBytes=max(p["afterQueries"]["peakBytes"] for p in profiles),
                     indexBytes=max(b["indexBytes"] for b in builds),
                     diskBytes=max(p["diskIndexBytes"] for p in profiles),
                     buildUs=mean(b["buildUs"] or 0 for b in builds),
                     importUs=mean(p["importUs"] for p in profiles),
                     cpuPercent=100*sum(p["cpuSeconds"] for p in profiles)/sum(p["wallSeconds"] for p in profiles))
        for k in PROTOCOL["ks"]:
            block[str(k)] = summarize([r for r in samples if r["method"] == name and r["k"] == k])
    excluded, ranking, suggestion = rank(methods, skipped, cfg)
    summary = dict(synthetic=True, count=data["count"], dimension=data["dimension"], methods=methods,
                   excluded=excluded, ranking=ranking, suggested=suggestion, settings=cfg,
                   truthSha256=digest(folder/"truth.jsonl"), samplesSha256=digest(folder/"samples.jsonl"))
    save(folder/"summary.json", summary)
    return summary


def rank(methods, skipped, cfg):
    excluded = skipped.copy()
    for name, block in methods.items():
        reasons = []
        if block["10"]["meanRecall"] < cfg["recallTarget"]:
            reasons.append("Recall below target")
        if block["peakBytes"] > cfg["budgetBytes"]:
            reasons.append("Memory above budget")
        if name == "ivfpq":
            reasons.append("Experimental, no deployment latency budget")
            if "ivfflat" not in methods or block["residentBytes"] >= methods["ivfflat"]["residentBytes"]:
                reasons.append("No demonstrated RAM savings")
        if reasons:
            excluded[name] = ", ".join(reasons)
    ranking = sorted(methods.keys()-excluded.keys(), key=lambda m:(methods[m]["10"]["p95Us"],m))
    suggestion = ranking[0] if {"hnsw","ivfflat"}.intersection(ranking) else (
        "bruteforce" if "bruteforce" in ranking else None)
    return excluded, ranking, suggestion


def verify(folder):
    """Re-read persisted data without calling the exporter, compare() or metrics()."""
    info = read(folder/"summary.json")
    cfg = read(folder/"settings.json")
    data = read(folder/"workload.json")
    refs = read(folder/"truth.json")
    if (info["settings"] != cfg or info["truthSha256"] != refs["sha256"]
            or info["count"] != data["count"] or info["dimension"] != data["dimension"]
            or data["seed"] != cfg["seed"] or data["metric"] != refs["metric"]
            or digest(folder/"truth.jsonl") != refs["sha256"] or refs["splits"] != data["splits"]
            or info["samplesSha256"] != digest(folder/"samples.jsonl")):
        raise ValueError("Changed settings, truth or sample fingerprint")
    if refs["fullSortAndReplayChecked"] and digest(folder/"full.jsonl") != refs["sha256"]:
        raise ValueError("Full scan differs from blocked truth")
    train, test = read(folder/"train.json"), read(folder/"test.json")
    splits = data["splits"]
    if (train["train"] != splits["train"] or test["evaluation"] != splits["queries"]
            or test["tuning"] != splits["tuning"] or test["warmup"] != splits["warmup"]
            or train["insertionOrder"] != "1..count in file order"
            or data["protocol"] != PROTOCOL or data["metric"] != cfg["metric"]
            or data["filters"] or data["excludeId"] is not None
            or any(s[key] != data[key] for s in (train,test)
                   for key in ("dimension","generator","layout","synthetic","seed"))):
        raise ValueError("Changed train or evaluation manifest")
    for name, split in splits.items():
        path = folder/(name+".f32")
        if (split["file"] != path.name or path.stat().st_size != 4*data["dimension"]*split["rows"]
                or digest(path) != split["sha256"]):
            raise ValueError("Input fingerprint changed")
    truth = list(lines(folder/"truth.jsonl"))
    measured = PROTOCOL["measured"]
    repeats = range(1, PROTOCOL["repeats"]+1)
    if [(r["queryId"],r["k"]) for r in truth] != [
            (i,k) for i in range(1,measured+1) for k in PROTOCOL["ks"]]:
        raise ValueError("Incomplete truth")
    for row in truth:
        pairs = list(zip(row["distances"], row["ids"], strict=True))
        if (len(pairs) != row["k"] or len(set(row["ids"])) != row["k"] or pairs != sorted(pairs)
                or any(not math.isfinite(d) or not 1 <= i <= data["count"] for d,i in pairs)):
            raise ValueError("Invalid reference ranking")
    refs = {(r["queryId"],r["k"]): r for r in truth}
    training = None
    for name, method in info["methods"].items():
        profiles = method["profiles"]
        if [p["run"] for p in profiles] != list(repeats):
            raise ValueError("Incomplete worker profiles")
        cpu = math.fsum(p["cpuSeconds"] for p in profiles)
        elapsed = math.fsum(p["wallSeconds"] for p in profiles)
        if (method["peakBytes"] != max(p["afterQueries"]["peakBytes"] for p in profiles)
                or method["buildPeakBytes"] != max(p["afterBuild"]["peakBytes"] for p in profiles)
                or method["residentBytes"] != max(p["afterBuild"]["residentBytes"] for p in profiles)
                or elapsed <= 0 or not math.isclose(method["cpuPercent"], 100*cpu/elapsed)
                or method["buildUs"] != sum(p["methods"][name]["buildUs"] or 0 for p in profiles)/len(profiles)):
            raise ValueError("Independent profile mismatch")
        for profile in profiles:
            index = profile["methods"][name]
            if (profile["mode"] != name or profile["metric"] != cfg["metric"] or profile["revision"] != 1
                    or profile["vectorBytes"] != 4*data["count"]*data["dimension"]):
                raise ValueError("Incorrect worker input")
            if name in ("ivfflat","ivfpq"):
                if training is None:
                    training = index["trainingIds"]
                if (index["trainingIds"] != training or index["nlist"] != cfg["nlist"]
                        or index["seed"] != cfg["graphSeed"]):
                    raise ValueError("IVF training or configuration changed")
            if name == "hnsw" and (index["seed"] != cfg["graphSeed"]
                    or any(index[field] != cfg[field] for field in ("M","efConstruction","efSearch"))):
                raise ValueError("HNSW configuration changed")
    expected = {(m,r,k,q) for m in info["methods"] for r in repeats
                for k in PROTOCOL["ks"] for q in range(1,measured+1)}
    results = {}
    probes = {}
    for row in lines(folder/"samples.jsonl"):
        name, run, k, q = key = tuple(row[field] for field in ("method","run","k","queryId"))
        if key not in expected:
            raise ValueError("Unexpected or repeated sample")
        expected.remove(key)
        profile = info["methods"][name]["profiles"][run-1]
        ref = refs[q,k]
        ids, distances = row["ids"], row["distances"]
        hits = list(zip(distances,ids,strict=True))
        missed = [i for i in ref["ids"] if i not in ids]
        recall = len(set(ids).intersection(ref["ids"]))/len(ref["ids"])
        if (len(ref["ids"]) != k or len(ids)>k or len(set(ids)) != len(ids)
                or any(not 1 <= i <= data["count"] for i in ids) or hits != sorted(hits)
                or any(not math.isfinite(d) for d in distances)
                or row["referenceIds"] != ref["ids"] or row["referenceDistances"] != ref["distances"]
                or row["missedIds"] != missed or row["recall"] != recall
                or row["instanceId"] != profile["instanceId"] or row["revision"] != profile["revision"]
                or row["eligibleCount"] != data["count"] or row["metric"] != cfg["metric"]
                or row["buildId"] != profile["methods"][name]["buildId"]
                or not 0 <= row["latencyUs"] < math.inf):
            raise ValueError(f"Invalid ranking or provenance {key}")
        if name in ("bruteforce","kdtree") or row.get("exact"):
            if ids != ref["ids"] or any(abs(a-b)>1e-5 for a,b in zip(distances,ref["distances"],strict=True)):
                raise ValueError(f"Exact mismatch {key}")
        if name in ("ivfflat","ivfpq"):
            observed = row["listsScanned"], row["candidatesEvaluated"]
            if (row["nprobe"] != cfg["probes"][0] or len(observed[0]) != row["nprobe"]
                    or probes.setdefault(q, observed) != observed):
                raise ValueError("Inconsistent IVF probes or candidates")
        if name == "ivfpq" and row["reads"] != min(row["shortlist"], row["candidatesEvaluated"]):
            raise ValueError("Missing compact reads")
        results.setdefault((name,k),[]).append((run,recall,row["latencyUs"],len(missed)))
    if expected:
        raise ValueError("Missing samples")
    for (name,k), values in results.items():
        block = info["methods"][name][str(k)]
        if block["misses"] != sum(v[3] for v in values):
            raise ValueError("Miss count mismatch")
        for r in (0,*repeats):
            selected = [v for v in values if not r or v[0] == r]
            times = sorted(v[2] for v in selected)
            stats = block["runs"][r-1] if r else block
            if (stats["samples"] != len(times)
                    or not math.isclose(stats["meanRecall"],math.fsum(v[1] for v in selected)/len(times))
                    or stats["p50Us"] != times[math.ceil(.50*len(times))-1]
                    or stats["p95Us"] != times[math.ceil(.95*len(times))-1]):
                raise ValueError(f"Independent metrics mismatch for {name}, k={k}")
    schedule = read(folder/"schedule.json")
    completed = {entry["method"] for entry in schedule["schedule"]} - schedule["skipped"].keys()
    expected_runs = [(name,r) for name in completed for r in repeats]
    recorded_runs = [(entry["method"],entry["run"]) for entry in schedule["schedule"]
                     if entry["method"] in completed]
    if sorted(expected_runs) != sorted(recorded_runs):
        raise ValueError("Missing or duplicate worker rotation")
    if (completed != info["methods"].keys() or rank(info["methods"], schedule["skipped"], cfg)
            != (info["excluded"], info["ranking"], info["suggested"])):
        raise ValueError("Inconsistent method coverage or recommendation")
    return info


def report(base):
    cfg = read(base/"config.json")
    build = read(base/"build.json")
    folders = [p.parent for p in base.glob("*x*/preflight.json")]
    cases = [tuple(map(int, folder.name.split("x"))) for folder in folders]
    dimensions = " ".join(map(str,sorted({d for _, d in cases})))
    coverage = ["# Synthetic CPU vector search results", "",
                "The table separates verified references from timed engine runs. Each suggestion applies only "
                "to that synthetic workload and machine.", "",
                "| Dimensions | Rows | Exact references | Timed methods | Suggested method | Recall@10 | p95 at k = 10 |",
                "| ---: | ---: | --- | ---: | --- | ---: | ---: |"]
    text = ["", "## Reproduce the comparison", "",
            "Run from the repository root with a fresh output directory. The second command audits the saved data.",
            "", "```sh",
            f"python benchmark/scale.py --output build/evidence/reproduction --through {max(n for n,_ in cases)} "
            f"--dims {dimensions} --metric {cfg['metric']} --seed {cfg['seed']} --recall {cfg['recallTarget']} "
            f"--nlist {cfg['nlist']} --nprobe {cfg['probes'][0]} --ef-search {cfg['efSearch']} "
            f"--block-rows {cfg['blockRows']} --budget-mib {cfg['budgetBytes']//2**20} "
            f"--scratch-mib {cfg['scratchBytes']//2**20} --timeout {cfg['timeoutSeconds']}",
            "python benchmark/scale_report.py build/evidence/reproduction", "```", "",
            f"{build['os']} ({build['machine']}) on {build['cpu']} with {build['logicalCpus']} logical CPUs. "
            f"Python {build['python']}. Single-threaded workers compiled with {build['compiler']} and {' '.join(build['flags'])}.",
            "", f"Source baseline `{build['revision']}`. Worker SHA-256 `{build['binarySha256']}`.",
            "", f"VectorDB v1 synthetic clusters and boundaries, seed {cfg['seed']}, {cfg['metric']} distance. "
            f"All rows eligible. IDs follow insertion order. HNSW uses M {cfg['M']}, construction breadth "
            f"{cfg['efConstruction']} and search breadth {cfg['efSearch']}. IVF uses {cfg['nlist']} lists and "
            f"{cfg['probes'][0]} probes. Index seed {cfg['graphSeed']}. IVF-PQ rescores up to five times k originals from disk.",
            "", f"Each worker has a {cfg['budgetBytes']//2**20} MiB limit and {cfg['timeoutSeconds']} seconds. "
            f"Each workload has {cfg['scratchBytes']//2**20} MiB of scratch. Truth uses blocks of {cfg['blockRows']} rows.",
            "", "For each k, three rotations use 10 warm-ups then the same 100 held-out queries. "
            "Tuning queries are held separately. At 10,000 rows the blocked answers must match a full sort "
            "and a same-seed replay. Larger fixtures retain the training prefix and query sets. "
            "Times in microseconds cover engine search and ordered results, including disk reads. "
            "Import, building, diagnostics and serialization are separate. No HTTP or service calls were timed.",
            "", f"Rankings use pooled p95 at k = 10 after a {cfg['recallTarget']:.1%} mean recall and memory check. "
            "Exact methods must match every reference. The fallback is the exact scan when no approximate method qualifies.",
            "", "Build and import times are means in milliseconds. Memory columns show maximum process RSS after build, "
            "peak through build and peak overall in MiB. Index bytes are calculated payloads. CPU is process time "
            "over worker wall time, relative to one logical CPU, including setup and diagnostics. "
            "OS accounting granularity can produce readings above 100% for short runs."]
    for folder in sorted(folders, key=lambda f: tuple(map(int, reversed(f.name.split("x"))))):
        n, dims = map(int, folder.name.split("x"))
        limits = read(folder/"preflight.json")
        text += ["", f"## {n:,} rows in {dims} dimensions", "",
                 f"Available memory {limits['availableBytes']:,} bytes, free space {limits['freeDiskBytes']:,} bytes. "
                 f"Raw float32 payload {limits['rawBytes']:,} bytes, PQ codes alone {limits['codeBytes']:,} bytes."]
        if (folder/"failure.json").exists():
            text += ["", "Stopped. "+read(folder/"failure.json")["reason"]]
            coverage.append(f"| {dims} | {n:,} | Incomplete | — | — | — | — |")
            continue
        info = read(folder/"summary.json")
        splits = read(folder/"workload.json")["splits"]
        selection = "— | — | —"
        if info["suggested"]:
            name = info["suggested"]
            stats = info["methods"][name]["10"]
            selection = f"{name} | {stats['meanRecall']:.2%} | {stats['p95Us']:,.1f} µs"
        coverage.append(f"| {dims} | {n:,} | Verified | {len(info['methods'])} | {selection} |")
        text += ["", "<details><summary>SHA-256 fingerprints</summary>", ""]
        for split in ("train", "tuning", "warmup", "queries"):
            text.append(f"- {split} `{splits[split]['sha256']}`")
        text += [f"- Blocked truth `{info['truthSha256']}`", "", "</details>"]
        if info["methods"]:
            if "ivfpq" in info["methods"]:
                pq = info["methods"]["ivfpq"]["profiles"][0]["methods"]["ivfpq"]
                text += ["", f"IVF-PQ used {pq['groups']} groups, {pq['representatives']} representatives "
                         f"per group and codebook version {pq['codebookVersion']}."]
            text += ["", "| Method | k | Recall | Misses | p50 µs | p95 µs | Run p95 range µs |",
                     "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
            for m, b in info["methods"].items():
                for k in PROTOCOL["ks"]:
                    stats = b[str(k)]
                    times = [r["p95Us"] for r in stats["runs"]]
                    text.append(f"| {m} | {k} | {stats['meanRecall']:.2%} | {stats['misses']} | "
                                f"{stats['p50Us']:.1f} | {stats['p95Us']:.1f} | {min(times):.1f}–{max(times):.1f} |")
            text += ["", "| Method | Import ms | Build ms | Index B | Disk B | Resident | Build peak | Peak | CPU |",
                     "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
            for m,b in info["methods"].items():
                build_time = "—" if m == "bruteforce" else f"{b['buildUs']/1000:.2f}"
                text.append(f"| {m} | {b['importUs']/1000:.2f} | {build_time} | {b['indexBytes']:,} | "
                            f"{b['diskBytes']:,} | {b['residentBytes']/2**20:.1f} | {b['buildPeakBytes']/2**20:.1f} | "
                            f"{b['peakBytes']/2**20:.1f} | {b['cpuPercent']:.1f}% |")
            if info["ranking"]:
                text += ["", "The qualifying methods in order of increasing p95 are " + ", ".join(info["ranking"]) + ".",
                         "", "The suggested method for this workload is **" + (info["suggested"] or "unavailable") + "**."]
            else:
                text += ["", "No method qualified for a recommendation."]
        else:
            text += ["", "Only inputs and reference answers were verified. No engine timings are available."]
        if info["excluded"]:
            text += ["", "Excluded from recommendations", ""]
            text += [f"- **{m}** — {reason}" for m,reason in info["excluded"].items()]
    (base/"report.md").write_text("\n".join(coverage+text).rstrip()+"\n", encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    base = parser.parse_args().directory
    files = sorted(base.glob("*x*/preflight.json"))
    if not files:
        parser.error("No scale preflights found")
    incomplete = False
    for file in files:
        folder = file.parent
        if (folder/"failure.json").exists():
            print("Stopped", folder.name, read(folder/"failure.json")["reason"])
            incomplete = True
        else:
            methods = verify(folder)["methods"]
            print("Verified", folder.name, list(methods))
            if "bruteforce" not in methods:
                print("Incomplete benchmark: no timed Brute Force baseline",folder.name)
                incomplete = True
    report(base)
    if incomplete:
        raise SystemExit(1)
