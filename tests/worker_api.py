"""Exercise the actual loopback process, binary files and local collection routes."""
import json
import socket
import struct
import subprocess
import sys
import tempfile
import time
import zlib
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from http.client import HTTPConnection
from pathlib import Path

from phase00 import ROOT, vector_server
from collection_api import version


class Lab:
    def __init__(self, root):
        self.root = root
        self.child = None
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            self.port = sock.getsockname()[1]

    def start(self):
        self.fault("")
        self.child = subprocess.Popen(
            [sys.executable, "-I", "-S", ROOT/"tests/worker_process.py", self.root, str(self.port)],
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
        info = json.loads(self.child.stdout.readline())
        assert info["device"] == "cpu" and info["port"] == self.port
        print(info)

    def stop(self):
        if self.child:
            self.child.terminate()
            self.child.wait(timeout=5)
            self.child.stdout.close()
            self.child = None

    def fault(self, mode):
        for flag in ("paused", "resume"):
            (self.root/flag).unlink(missing_ok=True)
        (self.root/"fault").write_text(mode)

    def wait(self):
        deadline = time.monotonic()+5
        while not (self.root/"paused").exists():
            assert time.monotonic() < deadline, "worker did not reach barrier"
            time.sleep(.01)

    def resume(self):
        (self.root/"resume").touch()

    def calls(self, op):
        return [r for line in (self.root/"calls").read_text().splitlines()
                if (r := json.loads(line))["op"] == op]

    def call(self, path, data=None, status=200):
        conn = HTTPConnection("127.0.0.1", self.host, timeout=10)
        try:
            conn.request("GET" if data is None else "POST", path,
                         None if data is None else json.dumps(data), {"Content-Type":"application/json"})
            reply = conn.getresponse()
            result = json.loads(reply.read())
            assert reply.status == status, (path, status, reply.status, result)
            if status >= 400:
                assert result["message"] and "results" not in result
            return result
        finally:
            conn.close()

    def seed(self):
        c = self.call("/collections", dict(name="worker", dimension=2, metric="euclidean", source="test"))
        self.path = "/collections/"+c["collectionId"]
        rows = [dict(id=i, vector=[x, 0], category="private", metadata="not exported")
                for i,x in [(42, 3), (7, 8), (101, 1)]]
        self.stamp = version(self.call(self.path+"/vectors", dict(version(c), records=rows)))

    def write(self):
        self.stamp = version(self.call(self.path+"/vectors", dict(self.stamp, records=[dict(vector=[0, 0])])))


@contextmanager
def lab(binary, timeout=2000):
    with tempfile.TemporaryDirectory() as directory:
        env = Lab(Path(directory))
        with vector_server(binary, worker=dict(PORT=env.port, DIR=directory, TIMEOUT_MS=timeout)) as port:
            env.host = port
            try:
                yield env
            finally:
                env.stop()


def run(binary):
    with vector_server(binary) as port:
        bare = Lab(binary.parent)
        bare.host = port
        assert bare.call("/healthz")["ok"]
        catalog = bare.call("/collections")
        assert catalog["worker"]["state"] == "Unavailable" and "fixture" not in catalog["algorithms"]
        assert bare.call("/items?versioned=1")["localCollections"]
        print("PASS server with no worker")
    with lab(binary, 650) as w, ThreadPoolExecutor(1) as pool:
        call = w.call
        w.seed()
        indexes = w.path+"/indexes"
        assert call(indexes)["worker"]["state"] == "Unavailable"

        def build(status=200, **overrides):
            body = dict(w.stamp, type="fixture", metric="euclidean", seed=42)
            return call(indexes, body | overrides, status)

        build(503)
        w.start()
        catalog = call("/collections")
        assert "fixture" in catalog["algorithms"] and catalog["fixture"]["filters"] is False
        w.fault("device")
        assert call(indexes)["worker"]["state"] == "Unavailable"
        w.fault("space")
        assert "space" in build(503)["message"]
        w.fault("limits")
        build(400)
        w.fault("")
        build(400, metric="cosine")
        build(400, nlist=1)
        assert not w.calls("build")
        artifact = build()
        assert artifact["state"] == "Ready" and artifact["seed"] == 42
        key = artifact["buildId"]
        folder = w.root/key
        manifest = json.loads((folder/"manifest.json").read_bytes())
        assert manifest["v"] == 1 and version(manifest) == w.stamp and manifest["count"] == 3
        assert manifest["collectionId"] == w.path.split("/")[-1]
        for name, payload in [("ids", struct.pack("<3I",42,7,101)), ("vectors", struct.pack("<6f",3,0,8,0,1,0))]:
            assert (folder/(name+".bin")).read_bytes() == payload
            assert manifest[name+"Crc32"] == zlib.crc32(payload)
        assert artifact["indexBytes"] == sum(p.stat().st_size for p in folder.iterdir())
        assert "private" not in str(w.calls("build")) and "not exported" not in str(manifest)
        print("PASS negotiated CPU limits, actual binary export and checksums", manifest)

        def manage(op, status=200, handle=None):
            return call(indexes, dict(w.stamp, type="fixture", op=op, buildId=handle or key), status)

        def search(status=200, **override):
            body = dict(w.stamp, algorithm="fixture", metric="euclidean", vector=[0,0], k=2, buildId=key)
            return call(w.path+"/search", body | override, status)

        def compare(**options):
            methods = [dict(algorithm="bruteforce"), dict(algorithm="fixture", buildId=key, **options),
                       dict(algorithm="kdtree")]
            rows = call(w.path+"/compare", dict(w.stamp, vector=[0,0], k=2, methods=methods))["methods"]
            assert rows[0]["results"] == rows[2]["results"] and rows[0]["recall"] == rows[2]["recall"] == 1
            assert [row["algorithm"] for row in rows] == ["bruteforce", "fixture", "kdtree"]
            return rows[1]

        def check(row):
            assert [(hit["id"],hit["distance"]) for hit in row["results"]] == [(101,1),(42,3)]
            assert row["recall"] == 1 and row["buildId"] == key
            assert row["latencyUs"] >= row["roundTripUs"] >= row["backendUs"] >= 0
            assert row["overheadUs"] == row["latencyUs"] - row["backendUs"]

        build(type="kdtree")
        first = search()
        check(first)
        assert first["rawIds"] == [101,42] and first["rawScores"] == [1,9]
        assert first["scoreKind"] == "squared_l2"
        check(compare(candidateCount=3))
        w.fault("space")
        assert "space" in build(503)["message"]
        assert call(indexes)["worker"]["buildRestriction"]
        check(search())
        w.fault("pause-search")
        running = pool.submit(search)
        w.wait()
        try:
            busy = call(indexes)
            assert busy["worker"]["state"] == "Busy"
            assert busy["indexes"][-1]["buildId"] == key and busy["indexes"][-1]["loaded"]
        finally:
            w.resume()
        check(running.result())
        print("PASS disk refusal preserves the ready build and busy status retains its identity")
        w.fault("order")
        reversed_row = search()
        assert reversed_row["rawIds"] == [42,101]
        check(reversed_row)
        w.fault("")
        before = len(w.calls("search"))
        for bad in [dict(metric="cosine"),dict(filter={"category":"private"}),dict(excludeId=42),
                    dict(vector=[0]),dict(trace=True),dict(candidateCount=1),dict(candidateCount=99999)]:
            search(400, **bad)
        search(409, buildId="other")
        assert compare(candidateCount=1)["status"] == "error"
        assert compare(nprobe=1)["status"] == "error"
        assert compare(trace=True)["status"] == "error"
        assert compare(filter={"category":"private"})["status"] == "error"
        assert len(w.calls("search")) == before
        print("PASS original IDs, raw order, exact rescoring, measured timing and pre-dispatch rejection")
        assert manage("close")["state"] == "Closed"
        search(409)
        for mode in ("limits","memory","scratch"):
            w.fault(mode)
            assert call(indexes)["worker"]["restriction"]
            assert manage("open",400)["field"]=="dimension"
        w.fault("")
        for name, wrong in [("ids.bin",struct.pack("<3I",42,42,101)), ("vectors.bin",b""),
                            ("vectors.bin",bytes(24)), ("manifest.json",json.dumps(dict(manifest,v=2),
                             sort_keys=True,separators=(",",":")).encode())]:
            file = folder/name
            old = file.read_bytes()
            file.write_bytes(wrong)
            manage("open",503)
            file.write_bytes(old)
        assert not w.calls("open")
        manage("open")
        check(search())
        print("PASS explicit close/open, invalid mapping, size, checksum and format refused before dispatch")

        for mode, state in (("bad-handle","Unavailable"), ("changed-exact","Available")):
            w.fault(mode)
            status = call(indexes)
            assert status["worker"]["state"] == state
            assert status["indexes"][-1]["state"] == "Closed"
            search(409)
            w.fault("")
            manage("open")
            check(search())
        print("PASS invalid handle and changed exactness require explicit reopen")

        for mode in ("extra","wrong-set","unknown","duplicate","nonfinite","negative","dimension","buildId","metric","revision",
                     "instanceId","settings","units","request","late","crash"):
            print("Reject", mode)
            w.fault(mode)
            row = compare()
            assert row["status"]=="error" and "results" not in row and "latencyUs" not in row, row
            if mode=="late":
                time.sleep(.6)
            if mode=="crash":
                assert w.child.wait(timeout=5)==9
                w.stop()
                assert call(indexes)["worker"]["state"] == "Unavailable"
                w.start()
            w.fault("")
            search(409)
            assert call(indexes)["worker"]["lastError"]
            manage("open")
            check(search())
        print("PASS malformed replies, wrong identity, timeout, process crash, partial comparison and restart")
        w.fault("pause-build")
        pending = pool.submit(build,409)
        w.wait()
        job = call(indexes)["indexes"][-1]
        assert job["state"] == "Building"
        assert build(503)["code"]=="worker_busy" and search(503)["code"]=="worker_busy"
        manage("cancel",handle=job["buildId"])
        w.resume()
        assert pending.result()["code"]=="cancelled"
        assert not (w.root/job["buildId"]).exists()
        w.fault("")
        manage("open")
        check(search())
        w.fault("pause-build")
        pending = pool.submit(build,409)
        w.wait()
        job = call(indexes)["indexes"][-1]
        w.write()
        w.resume()
        assert pending.result()["code"]=="version_conflict"
        assert not (w.root/job["buildId"]).exists()
        assert all(b["state"]=="Stale" for b in call(indexes)["indexes"])
        manage("open",409)
        search(409)
        w.fault("")
        key = build()["buildId"]
        assert search()["results"][0]["distance"]==0
        w.fault("pause-search")
        pending = pool.submit(search,409)
        w.wait()
        w.write()
        w.resume()
        assert pending.result()["code"]=="version_conflict"
        w.fault("")
        stale = call(indexes)["indexes"][-1]
        assert stale["state"]=="Stale" and stale["loaded"]
        assert not manage("close")["loaded"]
        manage("open",409)
        w.stop()
        w.start()
        manage("open",409)
        key = build()["buildId"]
        assert [hit["id"] for hit in search()["results"]]==[102,103]
        wide = call("/collections", dict(name="wide",dimension=768,source="test",metric="euclidean"))
        path = "/collections/"+wide["collectionId"]
        records = [dict(id=i,vector=[1]*768) for i in (8,2,13)]
        stamp = version(call(path+"/vectors",dict(version(wide),records=records)))
        other = call(path+"/indexes",dict(stamp,type="fixture",metric="euclidean"))
        assert call(indexes)["indexes"][-1]["state"]=="Closed"
        query = dict(stamp,sourceId=8,k=5,algorithm="fixture",buildId=other["buildId"])
        tied = call(path+"/search",query)
        assert [hit["id"] for hit in tied["results"]]==[2,8,13] and tied["shortfall"]==2
        call(path+"/search",dict(query,buildId=key),409)
        manage("open")
        call(path+"/search",query,409)
        print("PASS 768D ties, k above count, cross-collection rejection and one loaded handle")
        near = call("/collections",dict(name="near",dimension=2,source="test",metric="euclidean"))
        path = "/collections/"+near["collectionId"]
        records = [dict(vector=[1,1e-8]),dict(vector=[1,0]),
                   dict(vector=[11,1e-12]),dict(vector=[11,0])]
        stamp = version(call(path+"/vectors",dict(version(near),records=records)))
        index = call(path+"/indexes",dict(stamp,type="fixture",metric="euclidean"))
        methods = [dict(algorithm="bruteforce"),dict(algorithm="fixture",buildId=index["buildId"])]
        for x in (0, 10):
            scan, worker = call(path+"/compare",dict(stamp,methods=methods,vector=[x,0],k=1))["methods"]
            assert worker["status"]=="ok" and scan["results"]==worker["results"], worker
            assert worker["rawIds"]==[scan["results"][0]["id"]] and worker["recall"]==1
        print("PASS near ties and rounded ties at the candidate cutoff")
        calls = [json.loads(line)["requestId"] for line in (w.root/"calls").read_text().splitlines()]
        assert len(set(calls))==len(calls)
        print("PASS bounded admission, cancellation, concurrent writes, stale handles and unique IDs", len(calls))


if __name__=="__main__":
    run(Path(sys.argv[1]).resolve())
