"""Exercise the scale path with the production benchmark binary and bounded inputs."""
import copy
import struct
import sys
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"benchmark"))
import scale
import scale_report
import workload


def rejects(error, text, call):
    try:
        call()
    except error as exc:
        assert text.lower() in str(exc).lower(), exc
    else:
        raise AssertionError(f"Expected {text}")


def check_limits(root, binary, cfg):
    def plan(n=1_000_000, **overrides):
        return scale.preflight(root, n, 768, dict(cfg, **overrides))

    for n in scale.SIZES:
        info = plan(n)
        assert info["rawBytes"] == n*3072 and info["codeBytes"] == n*96
    assert set(plan()["skipped"]) == set(scale.METHODS)
    assert "scratch" in plan(scratchBytes=1024)["blocker"]
    assert "RAM" in plan(budgetBytes=1)["blocker"]
    with patch.object(scale, "available_memory", return_value=100):
        assert "RAM" in plan()["blocker"]
    with patch.object(scale.shutil, "disk_usage", return_value=type("Disk", (), {"free": 0})):
        assert "scratch" in plan()["blocker"]
    for metric, unavailable in (("cosine", {"ivfpq"}), ("manhattan", {"ivfflat","ivfpq"})):
        assert set(plan(1000, metric=metric)["skipped"]) == unavailable
    stopped = root/"no-space"
    rejects(scale.BudgetError, "scratch", lambda: scale.execute(
        binary, stopped, 10_000, 16, dict(cfg, scratchBytes=512)))
    assert (stopped/"preflight.json").exists() and not (stopped/"train.f32").exists()
    rejects(scale.BudgetError, "exceeded", lambda: scale.worker(
        sys.executable, root, "timeout.log", ["-c","import time;time.sleep(5)"],
        dict(timeoutSeconds=.05, memoryLimit=cfg["budgetBytes"])))
    with patch.object(scale.time, "monotonic", side_effect=[0, cfg["timeoutSeconds"]]):
        rejects(scale.BudgetError, "timed out", lambda: scale.generate(stopped,1000,16,cfg))
    assert not (stopped/"train.f32").exists()
    print("PASS scale payloads, RAM and disk refusal before allocation, incompatible metrics and timeout")


def check_blocks(root, binary, cfg):
    folder = root/"ties"
    folder.mkdir()
    # The k cutoff crosses a tie spanning three blocks. The last block is short.
    points = [1,-1,4,2,1,3,-1,1,-1,1,1,1,1,1,1,1,1]
    (folder/"train.f32").write_bytes(b"".join(struct.pack("<ff",x,1) for x in points))
    (folder/"queries.f32").write_bytes(struct.pack("<ff",0,1))
    limits = scale.preflight(folder,len(points),16,cfg)
    for metric in ("euclidean", "cosine", "manhattan"):
        data = dict(dimension=2,count=len(points),protocol=dict(measured=1,ks=[1,5,10]),
                    filters={},excludeId=None,metric=metric)
        for size in (1,6,32):
            workload.save(folder/"workload.json",dict(data,blockRows=size))
            for mode in ("blocked","truth"):
                scale.worker(binary,folder,mode+".jsonl",[mode],limits)
            actual = list(scale_report.lines(folder/"blocked.jsonl"))
            assert actual == list(scale_report.lines(folder/"truth.jsonl"))
            assert actual[-1]["ids"] == [1,2,5,7,8,9,10,11,12,13]
    path = folder/"train.f32"
    path.write_bytes(path.read_bytes()[:-1])
    rejects(RuntimeError, "truncated", lambda: scale.worker(binary,folder,"bad.jsonl",["blocked"],limits))
    print("PASS full and blocked truth for three metrics, k=1/5/10, cross-block ties, tail and truncated input")


def check_failure_report(root, binary, cfg):
    # Simulate a failed rebuild after one complete rotation. A single successful
    # repeat must not qualify a method or hide the raw measurements.
    original = scale.worker

    def interrupted(binary, folder, target, args, limits):
        if args == ["hnsw","2"]:
            raise scale.BudgetError("test timeout")
        return original(binary, folder, target, args, limits)

    base = root/"interrupted"
    base.mkdir()
    cfg = dict(cfg, metric="manhattan")
    workload.save(base/"config.json",cfg)
    (base/"build.json").write_bytes((binary.parent/"build.json").read_bytes())
    folder = base/"1000x16"
    with patch.object(scale,"worker",interrupted):
        _, summary = scale.execute(binary,folder,1000,16,cfg)
    assert (folder/"hnsw-1.jsonl").exists()
    assert set(summary["methods"]) == {"kdtree","bruteforce"}
    assert "timeout" in summary["excluded"]["hnsw"]
    assert summary["suggested"] == "bruteforce"
    scale_report.report(base)
    report = (base/"report.md").read_text(encoding="utf8")
    assert "test timeout" in report and "1,000 rows" in report
    assert "IVF-PQ requires Euclidean" in report and "IVF-Flat does not support Manhattan" in report
    print("PASS incomplete repeats preserved, incompatible methods excluded and exact fallback reported")


def check(root, binary):
    cfg = dict(metric="euclidean", seed=202605, graphSeed=42, M=16, efConstruction=100,
               efSearch=100, nlist=64, probes=[16], budgetBytes=768*scale.MIB,
               scratchBytes=4096*scale.MIB, timeoutSeconds=60, blockRows=97, recallTarget=.95)
    check_limits(root,binary,cfg)
    check_blocks(root,binary,cfg)
    check_failure_report(root,binary,cfg)
    folder = root/"1000x16"
    data, summary = scale.execute(binary,folder,1000,16,cfg)
    train = scale_report.read(folder/"train.json")
    test = scale_report.read(folder/"test.json")
    assert train["train"] == data["splits"]["train"]
    assert test["evaluation"] == data["splits"]["queries"]
    assert train["insertionOrder"] == "1..count in file order"
    assert scale_report.read(folder/"truth.json")["fullSortAndReplayChecked"]
    assert test["queryKinds"].count("boundary") == 25
    known = set()
    for name in ("train","tuning","warmup","queries"):
        rows = set(struct.iter_unpack("<16f",(folder/(name+".f32")).read_bytes()))
        assert known.isdisjoint(rows)
        known.update(rows)
    assert list(summary["methods"]) == list(scale.METHODS)
    assert len(list(scale_report.lines(folder/"samples.jsonl"))) == 3000
    schedule = scale_report.read(folder/"schedule.json")["schedule"]
    for i in range(3):
        order = [e["method"] for e in schedule if e["run"] == i+1]
        assert order == list(scale.METHODS[i:]+scale.METHODS[:i])
    for name, block in summary["methods"].items():
        assert len(block["profiles"]) == 3
        assert block["peakBytes"] >= block["buildPeakBytes"] >= block["residentBytes"] > 0
        assert block["cpuPercent"] >= 0 and (block["diskBytes"]>0) == (name=="ivfpq")
        assert all(p["wallSeconds"]>0 and list(p["methods"]) == [name] for p in block["profiles"])
        for k in ("5","10"):
            assert block[k]["samples"] == 300
            assert [r["samples"] for r in block[k]["runs"]] == [100]*3
    assert "ivfpq" in summary["excluded"]
    assert all(summary["methods"][m]["10"]["meanRecall"] >= cfg["recallTarget"] for m in summary["ranking"])
    assert summary["methods"]["ivfpq"]["profiles"][0]["methods"]["ivfpq"]["codeBytes"] == 2000
    print("PASS scale split isolation, same-seed replay, rotation, 3000 samples and five isolated profiles")

    path = folder/"summary.json"
    for reason in ("independent metrics", "profile mismatch", "recommendation"):
        bad = copy.deepcopy(summary)
        if reason == "independent metrics":
            bad["methods"]["kdtree"]["5"]["p95Us"] += 1
        elif reason == "profile mismatch":
            bad["methods"]["bruteforce"]["peakBytes"] += 1
        else:
            bad["suggested"] = "ivfpq"
        workload.save(path,bad)
        rejects(ValueError,reason,lambda: scale_report.verify(folder))
    workload.save(path,summary)
    schedule_path = folder/"schedule.json"
    original = scale_report.read(schedule_path)
    for modified in (original["schedule"][:-1], original["schedule"]+original["schedule"][:1]):
        workload.save(schedule_path,dict(original,schedule=modified))
        rejects(ValueError,"rotation",lambda: scale_report.verify(folder))
    workload.save(schedule_path,original)
    with (folder/"queries.f32").open("ab") as output:
        output.write(b"changed")
    rejects(ValueError,"fingerprint",lambda: scale_report.verify(folder))
    with patch.object(workload, "vectors", return_value=[(bytes(64),0,"cluster")]):
        rejects(ValueError,"overlapping",lambda: scale.generate(root,1000,16,cfg))
    print("PASS scale tamper detection for latency, memory, query bytes and overlapping splits")
