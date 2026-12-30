"""Budgeted, local-only CPU comparisons on synthetic float32 data."""
import argparse
import ctypes
import hashlib
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import run
import workload
from workload import PROTOCOL, digest, save

MIB = 1 << 20
SIZES = (10_000, 100_000, 1_000_000)
METHODS = (*run.METHODS, "ivfflat", "ivfpq")


class BudgetError(RuntimeError):
    pass


def available_memory():
    if os.name == "nt":
        # MEMORYSTATUSEX starts with two DWORDs followed by seven DWORDLONGs.
        status = (ctypes.c_uint64 * 8)()
        status[0] = ctypes.sizeof(status)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            raise ctypes.WinError()
        return status[2]
    if sys.platform.startswith("linux"):
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) * 1024
    raise BudgetError("Available physical memory unknown")


def preflight(folder, n, dims, cfg):
    raw = n * dims * 4
    codes = n * (dims // 8)
    free = shutil.disk_usage(folder).free
    available = available_memory()
    # Conservative allowances, separate from OS measurements. Include allocator
    # slack, input staging, map/set nodes, build scratch and the training sample.
    block = min(n, cfg["blockRows"])
    overhead = 32*MIB
    preparation = overhead + block*(4*dims+96)
    if n <= SIZES[0]:
        preparation = max(preparation, overhead + raw + n*128)
    base = overhead + raw + n*768
    ivf = 32*dims*min(n, 1024)
    estimates = dict(bruteforce=base, kdtree=base+128*n,
                     hnsw=base+n*(512+32*cfg["M"]),
                     ivfflat=base+ivf+64*n, ivfpq=base+ivf+codes+160*n)
    memory = min(cfg["budgetBytes"], available*3//4)
    scratch = min(cfg["scratchBytes"], free*3//4)
    files = raw + 32*MIB  # query sets, truth, manifests, profiles and raw samples
    reason = None
    if preparation > memory:
        reason = f"Preparation needs an estimated {preparation} bytes of RAM, limit {memory}"
    elif files > scratch:
        reason = f"Input and export need {files} scratch bytes, limit {scratch}"
    skipped = {}
    for method, need in estimates.items():
        if method == "ivfpq" and cfg["metric"] != "euclidean":
            skipped[method] = "IVF-PQ requires Euclidean distance"
        elif method == "ivfflat" and cfg["metric"] == "manhattan":
            skipped[method] = "IVF-Flat does not support Manhattan distance"
        elif need > memory:
            skipped[method] = f"Estimated build memory {need} bytes exceeds {memory}"
        elif method == "ivfpq" and files+raw+8*n+1024 > scratch:
            skipped[method] = "Compact originals exceed the scratch budget"
    return dict(availableBytes=available, freeDiskBytes=free, rawBytes=raw, codeBytes=codes,
                memoryLimit=memory, scratchLimit=scratch, timeoutSeconds=cfg["timeoutSeconds"],
                preparationBytes=preparation, estimatedBuildBytes=estimates, skipped=skipped, blocker=reason)


def generate(folder, n, dims, cfg):
    deadline = time.monotonic() + cfg["timeoutSeconds"]
    width = dims*4
    # Retain only the small holdout sets. No per-training-row Python metadata.
    held = set()
    splits = {}
    kinds = []
    for name, size in (("tuning", PROTOCOL["measured"]), ("warmup", PROTOCOL["warmups"]),
                       ("queries", PROTOCOL["measured"]), ("train", n)):
        path = folder / (name+".f32")
        with path.open("wb") as out:
            for i, (row, _, kind) in enumerate(workload.vectors(path.name, size, dims, cfg["seed"])):
                if i % min(cfg["blockRows"],4096) == 0:
                    if time.monotonic() >= deadline:
                        raise BudgetError("Generation timed out")
                    if shutil.disk_usage(folder).free < (size-i)*width + 32*MIB:
                        raise BudgetError("Insufficient remaining scratch space")
                if row in held:
                    raise ValueError(f"Overlapping split at {name} row {i+1}")
                if name != "train":
                    held.add(row)
                if name == "queries":
                    kinds.append(kind)
                out.write(row)
        splits[name] = dict(file=path.name, rows=size, sha256=digest(path))
        if time.monotonic() >= deadline:
            raise BudgetError("Generation timed out")
    common = dict(generator=workload.GENERATOR, synthetic=True, dimension=dims, seed=cfg["seed"],
                  layout="little-endian float32, row-major")
    save(folder/"train.json", dict(common, train=splits["train"], insertionOrder="1..count in file order"))
    save(folder/"test.json", dict(common, tuning=splits["tuning"], warmup=splits["warmup"],
                                   evaluation=splits["queries"], queryKinds=kinds))
    data = dict(common, count=n, metric=cfg["metric"], blockRows=cfg["blockRows"],
                filters={}, excludeId=None, protocol=PROTOCOL, splits=splits)
    save(folder/"workload.json", data)
    return data


def worker(binary, folder, target, args, limits):
    env = dict(os.environ, TMPDIR=str(folder), TMP=str(folder), TEMP=str(folder),
               VECTORDB_BENCH_LIMIT=str(limits["memoryLimit"]))
    with (folder/target).open("wb") as out:
        try:
            result = subprocess.run([binary, *args], cwd=folder, env=env, stdout=out,
                                    stderr=subprocess.PIPE, timeout=limits["timeoutSeconds"])
        except subprocess.TimeoutExpired:
            raise BudgetError(f"{args[0]} exceeded {limits['timeoutSeconds']} seconds") from None
    if result.returncode:
        raise RuntimeError(f"{args[0]} exit {result.returncode}: {result.stderr.decode(errors='replace').strip()}")


def prepare(binary, folder, n, dims, cfg, limits):
    data = generate(folder, n, dims, cfg)
    worker(binary, folder, "truth.jsonl", ["blocked"], limits)
    fingerprint = digest(folder/"truth.jsonl")
    if n <= SIZES[0]:
        worker(binary, folder, "full.jsonl", ["truth"], limits)
        if digest(folder/"full.jsonl") != fingerprint:
            raise ValueError("Blocked truth differs from full sort")
        with tempfile.TemporaryDirectory(dir=folder) as temp:
            replay = Path(temp)
            if generate(replay, n, dims, cfg) != data:
                raise ValueError("Same seed changed ordered training or query fingerprints")
            worker(binary, replay, "truth.jsonl", ["blocked"], limits)
            if digest(replay/"truth.jsonl") != fingerprint:
                raise ValueError("Same seed changed exact references")
    save(folder/"truth.json", dict(sha256=fingerprint, metric=data["metric"],
                                   splits=data["splits"], fullSortAndReplayChecked=n <= SIZES[0]))
    return data


def execute(binary, folder, n, dims, cfg, previous=None):
    import scale_report
    folder.mkdir()
    limits = preflight(folder, n, dims, cfg)
    save(folder/"preflight.json", limits)
    save(folder/"settings.json", cfg)
    print("Synthetic", folder.name, "preflight", limits, flush=True)
    if limits["blocker"]:
        raise BudgetError(limits["blocker"])
    data = prepare(binary, folder, n, dims, cfg, limits)
    if previous:
        if any(data["splits"][s] != previous["splits"][s] for s in ("queries","warmup","tuning")):
            raise ValueError("Held-out splits changed across sizes")
        prefix = hashlib.sha256()
        with (folder/"train.f32").open("rb") as source:
            left = previous["count"] * dims * 4
            while left:
                part = source.read(min(left, MIB))
                if not part:
                    raise ValueError("Short training file")
                left -= len(part)
                prefix.update(part)
        if prefix.hexdigest() != previous["splits"]["train"]["sha256"]:
            raise ValueError("Training prefix or insertion order changed")
    print("Verified input and blocked truth", folder.name, flush=True)
    skipped = limits["skipped"].copy()
    order = [m for m in METHODS if m not in skipped]
    schedule = []
    for repeat in range(1, PROTOCOL["repeats"]+1):
        for name in order:
            if name in skipped:
                continue
            file = f"{name}-{repeat}.jsonl"
            print(folder.name, file, flush=True)
            try:
                if limits["estimatedBuildBytes"][name] > available_memory()*3//4:
                    raise BudgetError("Available memory declined before build")
                disk = limits["rawBytes"]+8*n if name == "ivfpq" else 0
                if shutil.disk_usage(folder).free < disk+32*MIB:
                    raise BudgetError("Insufficient free disk before build")
                worker(binary, folder, file, [name,str(repeat)], limits)
                schedule.append(dict(method=name, run=repeat, file=file))
            except (BudgetError, RuntimeError) as error:
                skipped[name] = str(error)
                print("Stopped", name, error, flush=True)
            save(folder/"schedule.json", dict(schedule=schedule, skipped=skipped))
        order = order[1:] + order[:1]
    save(folder/"schedule.json", dict(schedule=schedule, skipped=skipped))
    result = scale_report.export(folder, data, cfg, schedule, skipped)
    scale_report.verify(folder)
    print("Verified metrics", folder.name, list(result["methods"]), flush=True)
    return data, result


def main():
    import scale_report
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--through", type=int, choices=SIZES, default=SIZES[-1])
    parser.add_argument("--dims", type=int, choices=(16, 768), nargs="+", default=[16, 768])
    parser.add_argument("--metric", choices=("euclidean","manhattan","cosine"), default="euclidean")
    parser.add_argument("--seed", type=int, default=202605)
    parser.add_argument("--budget-mib", type=int, default=768)
    parser.add_argument("--scratch-mib", type=int, default=4096)
    parser.add_argument("--timeout", type=int, default=240)
    parser.add_argument("--block-rows", type=int, default=4096)
    parser.add_argument("--recall", type=float, default=.95)
    parser.add_argument("--nlist", type=int, default=64)
    parser.add_argument("--nprobe", type=int, default=16)
    parser.add_argument("--ef-search", type=int, default=100)
    args = parser.parse_args()
    if (min(args.budget_mib,args.scratch_mib,args.timeout,args.block_rows) <= 0 or args.block_rows > SIZES[-1]
            or not 0 < args.recall <= 1 or not 1 <= args.nprobe <= args.nlist <= 1024
            or not 1 <= args.ef_search <= 4096):
        parser.error("Invalid budget, block size, recall or index configuration")
    cfg = dict(metric=args.metric, seed=args.seed, graphSeed=42, M=16, efConstruction=100,
               efSearch=args.ef_search, nlist=args.nlist, probes=[args.nprobe],
               budgetBytes=args.budget_mib*MIB, scratchBytes=args.scratch_mib*MIB,
               timeoutSeconds=args.timeout, blockRows=args.block_rows, recallTarget=args.recall)
    base = args.output.resolve()
    base.mkdir(parents=True)
    save(base/"config.json", cfg)
    binary = run.build(base)
    failed = False
    for dims in dict.fromkeys(args.dims):
        previous = None
        for n in SIZES:
            if n > args.through:
                break
            folder = base/f"{n}x{dims}"
            try:
                previous, result = execute(binary, folder, n, dims, cfg, previous)
                if n < args.through and "bruteforce" not in result["methods"]:
                    print(folder.name, "Cannot advance without verified baseline measurements", flush=True)
                    failed = True
                    break
            except (RuntimeError, ValueError, OSError) as error:
                save(folder/"failure.json", dict(reason=str(error)))
                print(folder.name, error, flush=True)
                failed = True
                break
            finally:
                scale_report.report(base)
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
