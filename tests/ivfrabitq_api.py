"""Real CPU worker acceptance on an empty, disposable local host."""
from contextlib import contextmanager
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from worker_api import Lab, ROOT, vector_server, version

WORKER = ROOT / "workers/ivfrabitq/server.py"
ENGINE = "ivfrabitq"


class RealWorker(Lab):
    def start(self):
        self.child = subprocess.Popen(
            [self.python, "-I", WORKER, "--root", self.root, "--port", str(self.port)],
            stdout=subprocess.PIPE, text=True)
        self.info = json.loads(self.child.stdout.readline())
        assert self.info["device"] == "cpu" and self.info["port"] == self.port
        print(self.info)


@contextmanager
def real_lab(binary, python=sys.executable):
    with tempfile.TemporaryDirectory() as folder:
        w = RealWorker(Path(folder))
        w.python = python
        with vector_server(binary, worker=dict(ENGINE=ENGINE, PORT=w.port, DIR=folder, TIMEOUT_MS=10000)) as port:
            w.host = port
            try:
                yield w
            finally:
                w.stop()


def run(binary):
    # Match the worker's BLAS reduction order before initializing either library.
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[key] = "1"
    import numpy as np
    import faiss
    missing = subprocess.run([sys.executable, "-I", "-S", WORKER, "--port", "0"],
                             text=True, capture_output=True, timeout=10)
    assert missing.returncode and "unavailable" in missing.stderr and "faiss" in missing.stderr
    with real_lab(binary) as w:
        w.seed()
        assert w.call("/collections")[ENGINE]["state"] == "Unavailable"
        scan = dict(w.stamp, algorithm="bruteforce", k=2, vector=[0,0])
        assert [x["id"] for x in w.call(w.path+"/search", scan)["results"]] == [101,42]
        w.start()
        caps = w.call("/collections")[ENGINE]
        assert caps["version"] == faiss.__version__ and caps["settings"]["implementation"] == "IndexIVFRaBitQ"
        assert caps["ivf"] and not caps["exact"] and not caps["filters"]
        tiny = w.call(w.path+"/indexes", dict(w.stamp, type=ENGINE, nlist=2, metric="euclidean"))
        query = dict(scan, algorithm=ENGINE, buildId=tiny["buildId"], candidateCount=3)
        partial = w.call(w.path+"/search", dict(query, nprobe=1))
        assert 0 < partial["rescored"] < 3 and not partial["exact"]
        full = w.call(w.path+"/search", dict(query, nprobe=2))
        assert [x["id"] for x in full["results"]] == [101,42]
        assert [x["distance"] for x in full["results"]] == [1,3]
        print("PASS missing library isolation, mapped IDs, short lists and public units")

        d, n = 768, 320
        rng = np.random.default_rng(1701)
        matrix = rng.standard_normal((n,d), dtype=np.float32)
        ids = rng.permutation(np.arange(1,n+1)).tolist()
        collection = w.call("/collections", dict(name="rabit", dimension=d, metric="euclidean", source="test"))
        base = "/collections/"+collection["collectionId"]
        records = [dict(id=i, vector=row.tolist()) for i,row in zip(ids, matrix)]
        stamp = version(w.call(base+"/vectors", dict(version(collection), records=records)))
        recipe = dict(stamp, type=ENGINE, seed=17, nlist=4, metric="euclidean")
        for change in [dict(nlist=0), dict(nlist=n+1), dict(seed=caps["limits"]["maxSeed"]+1),
                       dict(metric="cosine"), dict(metric="manhattan")]:
            w.call(base+"/indexes", recipe | change, 400)
        built = w.call(base+"/indexes", recipe)
        key, artifact = built["buildId"], built["artifact"]
        folder = w.root/key
        path = folder/"index.faiss"
        assert built["indexBytes"] == sum(p.stat().st_size for p in folder.iterdir())
        assert artifact["signBytes"] == n*d//8 and artifact["auxiliaryBytes"] > 0
        assert built["originalBytes"] == matrix.nbytes
        index = faiss.read_index(str(path))
        ivf = faiss.downcast_index(index.index)
        rotation = faiss.downcast_VectorTransform(index.chain.at(0))
        assert isinstance(ivf,faiss.IndexIVFRaBitQ) and ivf.by_residual and ivf.rabitq.nb_bits == 1
        assert isinstance(rotation,faiss.RandomRotationMatrix) and rotation.is_trained
        assert ivf.code_size*n == artifact["signBytes"]+artifact["auxiliaryBytes"]
        assert ivf.quantizer.ntotal == recipe["nlist"]
        ivf.nprobe = recipe["nlist"]
        rotated = rotation.apply_py(matrix[:1])
        expected_rotation = faiss.RandomRotationMatrix(d, d)
        expected_rotation.init(recipe["seed"])
        assert np.array_equal(faiss.vector_to_array(rotation.A), faiss.vector_to_array(expected_rotation.A))
        assert np.array_equal(rotated, expected_rotation.apply_py(matrix[:1]))
        assert not np.allclose(rotated, matrix[:1])
        expected_scores, expected_rows = ivf.search(rotated, 50)
        request = dict(stamp, sourceId=ids[0], metric="euclidean", k=10)
        method = dict(algorithm=ENGINE, buildId=key, nprobe=4, candidateCount=50)

        def search(status=200, **change):
            return w.call(base+"/search", request | method | change, status)

        def manage(op, status=200):
            return w.call(base+"/indexes", dict(stamp, type=ENGINE, op=op, buildId=key), status)

        hit = search()
        assert hit["buildId"] == key and hit["rawIds"] == [ids[r] for r in expected_rows[0]]
        assert np.allclose(hit["rawScores"], expected_scores[0]) and hit["results"][0]["id"] == ids[0]
        assert hit["results"][0]["distance"] == 0 and np.isclose(hit["candidateRecall"], hit["recall"])
        for change in [dict(nprobe=0), dict(nprobe=5), dict(nprobe=1.5), dict(candidateCount=9),
                       dict(candidateCount=0), dict(filter={"category":"a"}), dict(excludeId=ids[0]),
                       dict(metric="cosine"), dict(trace=True)]:
            search(400, **change)
        w.call(base+"/search", dict(stamp, **method, vector=[0], k=10), 400)
        search(409, buildId=tiny["buildId"])
        exact = search(candidateCount=n)
        assert exact["exact"] and exact["recall"] == 1
        limited = search(candidateCount=10)
        assert not limited["exact"] and limited["recall"] < 1
        assert len(set(hit["rawIds"])) == hit["rescored"] == 50
        assert hit["backendUs"] <= hit["roundTripUs"] <= hit["latencyUs"]
        print("PASS transformed saved query, seed 17, build", key, artifact, "limited recall", limited["recall"])

        def compare(options):
            methods = [dict(algorithm="bruteforce"), options]
            native, row = w.call(base+"/compare", dict(request, methods=methods))["methods"]
            assert native["results"] == exact["results"]
            return row

        assert compare(dict(method,nprobe=5))["status"] == "error"
        assert compare(method)["results"] == hit["results"]
        w.stop()
        assert compare(method)["status"] == "error"
        w.start()
        search(409)
        reopened = manage("open")
        assert reopened["artifact"] == artifact and reopened["reloadUs"] >= 0
        again = search()
        for field in ("buildId","results","rawIds","rawScores","nprobe","recall"):
            assert again[field] == hit[field]
        manage("close")
        original = path.read_bytes()
        rotation.init(18)
        path.write_bytes(faiss.serialize_index(index).tobytes())
        assert path.read_bytes() != original
        manage("open", 503)
        path.write_bytes(original[:-1])
        manage("open", 503)
        path.write_bytes(original)
        manifest = folder/"manifest.json"
        saved = manifest.read_bytes()
        for change in [dict(seed=18), dict(dimension=d-1), dict(vectorsCrc32=0)]:
            manifest.write_text(json.dumps(json.loads(saved) | change))
            manage("open", 503)
        manifest.write_bytes(saved)
        manage("open")
        assert search()["results"] == hit["results"]
        updated = version(w.call(base+"/vectors", dict(stamp, records=[dict(vector=matrix[0].tolist())])))
        search(409)
        w.call(base+"/search", request | method | updated, 409)
        assert w.call(base+"/indexes")["indexes"][-1]["state"] == "Stale"
        print("PASS manual restart, reload", reopened["reloadUs"], "us, rotation, corruption, stale revision and outage")


if __name__ == "__main__":
    run(Path(sys.argv[1]).resolve())
