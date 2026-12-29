"""Optional Faiss CPU worker for one-bit IVF-RaBitQ."""
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from protocol import Engine, check, main, read_export

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"

VERSION = "1.16.1"
try:
    import faiss
    import numpy as np
    import psutil
    if faiss.__version__ != VERSION or not hasattr(faiss, "IndexIVFRaBitQ"):
        raise ImportError(f"loaded Faiss {faiss.__version__}, need faiss-cpu {VERSION} with IndexIVFRaBitQ")
except (ImportError, OSError) as error:
    raise SystemExit(f"IVF-RaBitQ unavailable: {error}")

faiss.omp_set_num_threads(1)


def parts(index, d, lists):
    check(isinstance(index, faiss.IndexPreTransform) and index.chain.size() == 1)
    rotation = faiss.downcast_VectorTransform(index.chain.at(0))
    ivf = faiss.downcast_index(index.index)
    check(isinstance(rotation, faiss.RandomRotationMatrix) and rotation.d_in == rotation.d_out == d)
    check(isinstance(ivf, faiss.IndexIVFRaBitQ) and ivf.d == d and ivf.nlist == lists
          and ivf.by_residual and ivf.rabitq.nb_bits == 1 and ivf.metric_type == faiss.METRIC_L2
          and isinstance(faiss.downcast_index(ivf.quantizer), faiss.IndexFlat)
          and ivf.quantizer.metric_type == faiss.METRIC_L2)
    return rotation, ivf


def train(matrix, lists, seed):
    n, d = matrix.shape
    index = faiss.index_factory(d, f"RR{d},IVF{lists},RaBitQ", faiss.METRIC_L2)
    rotation, ivf = parts(index, d, lists)
    rotation.init(seed)
    ivf.cp.seed = seed
    # Use the entire frozen training set, including at small list counts.
    ivf.cp.max_points_per_centroid = max(ivf.cp.max_points_per_centroid, (n + lists - 1) // lists)
    index.train(matrix)
    index.add(matrix)
    return index


def assignments(ivf):
    labels = np.full(ivf.ntotal, -1, dtype=np.int32)
    for group in range(ivf.nlist):
        size = ivf.invlists.list_size(group)
        if size:
            ids = faiss.rev_swig_ptr(ivf.invlists.get_ids(group), size)
            check(np.all((ids >= 0) & (ids < len(labels))))
            labels[ids] = group
    check(np.all(labels >= 0))
    return labels


class RaBitQ(Engine):
    name = "ivfrabitq"
    limits = dict(threads=1, maxRows=100_000, maxDimension=1024, maxCandidates=1000,
                  maxLists=1024, maxSeed=2**31-1, memoryBytes=512 << 20,
                  scratchBytes=128 << 20, runtimeMs=60000)

    def capabilities(self):
        check(faiss.omp_get_max_threads() == 1)
        return dict(label="IVF-RaBitQ", version=faiss.__version__, device="cpu",
                    architecture=platform.machine(), features=faiss.get_compile_options().strip() or "CPU",
                    runtime=f"Python {platform.python_version()} / NumPy {np.__version__}",
                    metrics=["euclidean"], exact=False, filters=False, scoreKind="squared_l2",
                    settings=dict(implementation=faiss.IndexIVFRaBitQ.__name__,
                                  rotation=faiss.RandomRotationMatrix.__name__, bits=1, threads=1),
                    limits=self.limits, freeBytes=shutil.disk_usage(self.root).free)

    def load(self, request):
        m = request["manifest"]
        matrix, ids = read_export(self.root, m, self.name, self.capabilities())
        n, d, lists, seed = len(ids), m["dimension"], m["nlist"], m["seed"]
        check(type(lists) is int and 1 <= lists <= min(n, self.limits["maxLists"]))
        check(type(seed) is int and 0 <= seed <= self.limits["maxSeed"])
        matrix = np.frombuffer(matrix, dtype=np.float32).reshape(n, d)
        path = self.root / m["buildId"] / "index.faiss"
        available = self.limits["scratchBytes"] - matrix.nbytes - n*4 - 16384
        # Bind the serialized transform and codes to the exact host export.
        digest = hashlib.sha256(json.dumps(m, sort_keys=True).encode())
        if request["op"] == "build":
            check(min(available, shutil.disk_usage(self.root).free) >=
                  4*d*(d+lists) + n*((d+7)//8 + 16) + lists*8 + 16384)
            index = train(matrix, lists, seed)
            blob = faiss.serialize_index(index)
            check(blob.size <= available)
            digest.update(blob)
            with path.open("xb") as output:
                output.write(blob)
        else:
            check(not path.is_symlink() and 0 < path.stat().st_size <= available)
            blob = np.fromfile(path, dtype=np.uint8)
            digest.update(blob)
            # The expected digest is retained by the host, outside the worker directory.
            check(digest.hexdigest() == request["artifact"]["digest"])
            index = faiss.deserialize_index(blob)
        rotation, ivf = parts(index, d, lists)
        check(index.is_trained and rotation.is_trained and ivf.quantizer.ntotal == lists
              and index.ntotal == ivf.ntotal == n)
        signs = n * ((d+7)//8)
        artifact = dict(digest=digest.hexdigest(), serializedBytes=int(blob.size),
                        rotationHash=hashlib.sha256(faiss.vector_to_array(rotation.A)).hexdigest(),
                        partitionHash=hashlib.sha256(assignments(ivf)).hexdigest(),
                        signBytes=signs, auxiliaryBytes=n*ivf.code_size-signs,
                        idBytes=n*np.dtype("int64").itemsize, queryBits=ivf.qb)
        if request["op"] == "open":
            check(artifact == request["artifact"])
        check(psutil.Process().memory_info().rss <= self.limits["memoryBytes"])
        return index, dict(artifact=artifact)

    def search(self, request, index):
        count, probes = request["candidateCount"], request["nprobe"]
        check(type(count) is int and 1 <= request["k"] <= count <= self.limits["maxCandidates"])
        check(type(probes) is int and 1 <= probes <= request["manifest"]["nlist"])
        query = np.asarray(request["vector"], dtype=np.float32)
        check(query.shape == (index.d,) and np.isfinite(query).all())
        ivf = faiss.downcast_index(index.index)
        ivf.nprobe = probes
        start = time.perf_counter_ns()
        scores, rows = index.search(query[None, :], count)
        elapsed = (time.perf_counter_ns() - start) // 1000
        # Faiss pads short lists with -1. Do not substitute rows from other lists.
        mask = rows[0] != -1
        return dict(backendUs=elapsed, nprobe=ivf.nprobe, scoreKind="squared_l2",
                    rows=rows[0, mask].tolist(), scores=scores[0, mask].tolist())


if __name__ == "__main__":
    main(RaBitQ, __doc__)
