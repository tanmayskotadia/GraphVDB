"""Reproducible float32 workloads and metrics. No server or model needed."""
import hashlib
import json
import random
import shutil
import struct
from pathlib import Path
from statistics import mean


PROTOCOL = {"warmups": 10, "measured": 100, "ks": [5, 10], "repeats": 3}
FILES = ("train.f32", "warmup.f32", "queries.f32")
GENERATOR = "vectordb-v1"
# Part of the v1 random stream. Changing this invalidates published fingerprints.
V1_SEED_NAMESPACE = "graphvdb-v1"


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def save(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf8")


def vectors(split, size, dims, seed):
    # Four clusters along the first two axes. Include bridges along their
    # edges, repeated training rows, and held-out points close to bisectors.
    centers = [(4, 4), (-4, 4), (-4, -4), (4, -4)]
    pack = struct.Struct(f"<{dims}f").pack
    rng = random.Random(f"{V1_SEED_NAMESPACE}/{seed}/{dims}/{split}")
    for i in range(size):
        if split == "train.f32" and i % 97 == 96:
            yield previous, group, "duplicate"
            continue
        group = rng.randrange(len(centers))
        point = [rng.uniform(-1, 1) for _ in range(dims)]
        boundary = i % 4 == 0
        weight = rng.random() if split == "train.f32" else 0.5
        for axis, x in enumerate(centers[group]):
            y = centers[(group + 1) % len(centers)][axis]
            if boundary:
                point[axis] = point[axis] * 0.1 + x + weight * (y - x)
            else:
                point[axis] += x
        previous = pack(*point)
        yield previous, group, "boundary" if boundary else "cluster"


def generate(folder, count, dims, seed, metric, category=None, exclude_id=None):
    kinds = []
    categories = []
    for split, size in zip(FILES, [count, PROTOCOL["warmups"], PROTOCOL["measured"]]):
        with (folder / split).open("wb") as output:
            for row, group, kind in vectors(split, size, dims, seed):
                output.write(row)
                if split == "train.f32":
                    categories.append(f"cluster-{group}")
                if split == "queries.f32":
                    kinds.append(kind)
    manifest = dict(generator=GENERATOR, synthetic=True, count=count, dimension=dims,
                    seed=seed, metric=metric, categories=categories,
                    filters={} if category is None else {"category":category},
                    excludeId=exclude_id, protocol=PROTOCOL,
                    layout="little-endian float32, row-major, IDs and insertion order 1..count",
                    queryKinds=kinds, sha256={name: digest(folder / name) for name in FILES})
    save(folder / "workload.json", manifest)
    return manifest


def validate(folder):
    data = json.loads((folder / "workload.json").read_text())
    filters, excluded = data["filters"], data["excludeId"]
    categories = data.get("categories")
    if (data["protocol"] != PROTOCOL or not isinstance(filters, dict)
            or (filters and (set(filters) != {"category"} or not isinstance(filters["category"],str)))
            or (excluded is not None and (type(excluded) is not int or not 1 <= excluded <= data["count"]))
            or (categories is None and (filters or "categories" in data))
            or (categories is not None and (not isinstance(categories,list) or len(categories)!=data["count"]
                or not all(isinstance(label,str) for label in categories)))
            or data["generator"] not in (GENERATOR, V1_SEED_NAMESPACE) or data["synthetic"] is not True
            or data["metric"] not in ("euclidean", "cosine", "manhattan")
            or data["count"] not in (1000, 10000) or data["dimension"] not in (16, 768)
            or len(data["queryKinds"]) != PROTOCOL["measured"]):
        raise ValueError("Unsupported workload")
    seen = set()
    width = data["dimension"] * 4
    for name, rows in zip(FILES, [data["count"], PROTOCOL["warmups"], PROTOCOL["measured"]]):
        path = folder / name
        if path.stat().st_size != width * rows or digest(path) != data["sha256"][name]:
            raise ValueError(f"Wrong size or fingerprint for {name}")
        with path.open("rb") as source:
            for _ in range(rows):
                key = hashlib.sha256(source.read(width)).digest()
                if name != FILES[0] and key in seen:
                    raise ValueError(f"Overlapping query in {name}")
                seen.add(key)
    return data


def replay(source, folder):
    for name in (*FILES, "workload.json"):
        shutil.copyfile(Path(source) / name, folder / name)
    return validate(folder)


def compare(expected, actual):
    if len(set(actual)) != len(actual) or len(set(expected)) != len(expected):
        raise ValueError("Duplicate hits")
    missed = [x for x in expected if x not in actual]
    return dict(missedIds=missed, recall=(len(expected) - len(missed)) / len(expected) if expected else None)


def metrics(measured):
    times = sorted(row["latencyUs"] for row in measured)
    recalls = [row["recall"] for row in measured if row["recall"] is not None]

    def percentile(p):
        return times[(p * len(times) - 1) // 100] if times else None

    return dict(samples=len(times), emptyReferences=len(times) - len(recalls),
                meanRecall=mean(recalls) if recalls else None, p50Us=percentile(50), p95Us=percentile(95))
