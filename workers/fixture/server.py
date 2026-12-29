"""Opt-in, standard-library CPU scan for testing the local engine protocol."""
import array
import heapq
import math
import os
import platform
import shutil
import struct
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from protocol import Engine, check, main, read_export, serve

LIMITS = dict(maxRows=100_000, maxDimension=4096, maxCandidates=1000,
              threads=1, memoryBytes=64 << 20, scratchBytes=16 << 20, runtimeMs=5000)
ENGINE = "fixture"
VERSION = "1.1"
SETTINGS = {"implementation": "scalar scan", "threads": 1}


def capabilities(root):
    # Scalar math needs IEEE binary32 and no optional SIMD extensions.
    check(array.array("f").itemsize == 4 and struct.pack("<f", 1.) == b"\0\0\x80?")
    check(sys.float_info.mant_dig >= 53 and (os.cpu_count() or 0) >= LIMITS["threads"])
    return dict(label="CPU scan (fixture)", version=VERSION, device="cpu",
                architecture=platform.machine(), features="scalar IEEE 754",
                runtime=platform.python_implementation() + " " + platform.python_version(),
                metrics=["euclidean"], exact=True, filters=False, scoreKind="squared_l2",
                settings=SETTINGS, limits=LIMITS, freeBytes=shutil.disk_usage(root).free)


def cutoff_distance(query, vector, bits):
    """Reproduce the host's rounded Euclidean distance for ambiguous cutoffs."""
    # Float32 coordinates are multiples of 2^-149. Extra low bits let us
    # round the square root with integer arithmetic even for subnormals.
    def units(x):
        return int(math.ldexp(x, 149 + bits))

    def rounded(n):
        shift = n.bit_length() - bits
        if shift <= 0:
            return n
        top, rest = divmod(n, 1 << shift)
        half = 1 << (shift - 1)
        return (top + (rest > half or (rest == half and top & 1))) << shift

    total = 0
    for x, y in zip(query, vector):
        delta = rounded(abs(units(x) - units(y)))
        total = rounded(total + rounded(delta * delta))
    if not total:
        return 0
    root = math.isqrt(total)
    shift = root.bit_length() - bits
    top = root >> shift
    midpoint = ((2 * top + 1) << (shift - 1)) ** 2
    return (top + (total > midpoint or (total == midpoint and top & 1))) << shift


class Fixture(Engine):
    name = ENGINE
    limits = LIMITS

    def capabilities(self):
        return capabilities(self.root)

    def load(self, request):
        return read_export(self.root, request["manifest"], self.name, self.capabilities()), {}

    def search(self, request, handle):
        manifest = request["manifest"]
        matrix, ids = handle
        query, d = array.array("f", request["vector"]), manifest["dimension"]
        count = request["candidateCount"]
        bits = request.get("scoreBits", 64)
        check(type(bits) is int and bits in (53, 64, 113))
        check(len(query) == d and all(map(math.isfinite, query)))
        check(1 <= request["k"] <= count <= LIMITS["maxCandidates"])
        started = time.perf_counter_ns()

        def check_time():
            check(time.perf_counter_ns() - started < LIMITS["runtimeMs"] * 1_000_000)

        scores = array.array("d")
        for row in range(len(ids)):
            if row % 256 == 0:
                check_time()
            offset = row * d
            scores.append(math.fsum((matrix[offset+i] - x)**2 for i, x in enumerate(query)))

        # Only a tie across the shortlist boundary can drop a true
        # neighbor before host rescoring. Include accumulation error.
        hits = heapq.nsmallest(count + 1, range(len(ids)), key=lambda r: (scores[r], ids[r]))
        if len(hits) > count:
            boundary = hits[count-1]
            cutoff = scores[boundary]
            next_score = scores[hits.pop()]
            tolerance = (d + 8) * sys.float_info.epsilon
            if cutoff and math.isclose(next_score, cutoff, rel_tol=tolerance):
                # Duplicated vectors have identical host distances.
                # Round the boundary vector only once, even on large ties.
                pivot = matrix[boundary*d:(boundary+1)*d]
                distance = cutoff_distance(query, pivot, bits)

                def rank(row):
                    if not math.isclose(scores[row], cutoff, rel_tol=tolerance):
                        return (0 if scores[row] < cutoff else 2, scores[row], ids[row])
                    check_time()
                    vector = matrix[row*d:(row+1)*d]
                    value = distance if vector == pivot else cutoff_distance(query, vector, bits)
                    return (1, value, ids[row])

                hits = heapq.nsmallest(count, range(len(ids)), key=rank)
        check_time()
        return dict(backendUs=(time.perf_counter_ns()-started)//1000,
                     scoreKind="squared_l2", rows=hits, scores=[scores[r] for r in hits])


if __name__ == "__main__":
    main(Fixture, __doc__)
