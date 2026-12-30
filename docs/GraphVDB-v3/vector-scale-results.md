# Synthetic CPU vector search results

The table separates verified references from timed engine runs. Each suggestion applies only to that synthetic workload and machine.

| Dimensions | Rows | Exact references | Timed methods | Suggested method | Recall@10 | p95 at k = 10 |
| ---: | ---: | --- | ---: | --- | ---: | ---: |
| 16 | 10,000 | Verified | 5 | ivfflat | 100.00% | 153.1 µs |
| 16 | 100,000 | Verified | 5 | hnsw | 99.90% | 1,055.3 µs |
| 16 | 1,000,000 | Verified | 0 | — | — | — |
| 768 | 10,000 | Verified | 5 | ivfflat | 99.50% | 6,134.5 µs |
| 768 | 100,000 | Verified | 4 | ivfflat | 99.90% | 51,685.2 µs |
| 768 | 1,000,000 | Verified | 0 | — | — | — |

## Reproduce the comparison

Run from the repository root with a fresh output directory. The second command audits the saved data.

```sh
python benchmark/scale.py --output build/evidence/reproduction --through 1000000 --dims 16 768 --metric euclidean --seed 202605 --recall 0.95 --nlist 64 --nprobe 16 --ef-search 100 --block-rows 4096 --budget-mib 768 --scratch-mib 4096 --timeout 240
python benchmark/scale_report.py build/evidence/reproduction
```

Windows-11-10.0.26300-SP0 (AMD64) on Intel64 Family 6 Model 154 Stepping 3, GenuineIntel with 16 logical CPUs. Python 3.12.5. Single-threaded workers compiled with g++ (Rev5, Built by MSYS2 project) 16.1.0 and -std=c++17 -O2 -Wall -Wextra -lpsapi.

Source baseline `2288fa55fb9f1bbf46c83f9356183db39fbdf34e`. Worker SHA-256 `5d83a39a9267998ba1347064b19e6495fef57d91daeee4f341c10cf22e449c61`.

GraphVDB v1 synthetic clusters and boundaries, seed 202605, euclidean distance. All rows eligible. IDs follow insertion order. HNSW uses M 16, construction breadth 100 and search breadth 100. IVF uses 64 lists and 16 probes. Index seed 42. IVF-PQ rescores up to five times k originals from disk.

Each worker has a 768 MiB limit and 240 seconds. Each workload has 4096 MiB of scratch. Truth uses blocks of 4096 rows.

For each k, three rotations use 10 warm-ups then the same 100 held-out queries. Tuning queries are held separately. At 10,000 rows the blocked answers must match a full sort and a same-seed replay. Larger fixtures retain the training prefix and query sets. Times in microseconds cover engine search and ordered results, including disk reads. Import, building, diagnostics and serialization are separate. No HTTP or service calls were timed.

Rankings use pooled p95 at k = 10 after a 95.0% mean recall and memory check. Exact methods must match every reference. The fallback is the exact scan when no approximate method qualifies.

Build and import times are means in milliseconds. Memory columns show maximum process RSS after build, peak through build and peak overall in MiB. Index bytes are calculated payloads. CPU is process time over worker wall time, relative to one logical CPU, including setup and diagnostics. OS accounting granularity can produce readings above 100% for short runs.

## 10,000 rows in 16 dimensions

Available memory 4,997,664,768 bytes, free space 113,000,685,568 bytes. Raw float32 payload 640,000 bytes, PQ codes alone 20,000 bytes.

<details><summary>SHA-256 fingerprints</summary>

- train `1ee0d0a03aac8a0530d01d4db57e95e6c029fb0fa0fc203dc6c0e27557a549a2`
- tuning `d81b67243bc0047f41d9d164a3011d11469de7091a5dec9c57f0cbf6c64fac50`
- warmup `b085b1f1695694823cd81bc5809cdb81622ffe2b5fdedcbafcb6c71fc4ec92f6`
- queries `489470eca1d4b8078b2456788d622b53f11ab1220f414c7869d48839137f19d2`
- Blocked truth `248aac6b51a252174b453a0f058b6d507882f68bbbea4d741b908b9a8b73950c`

</details>

IVF-PQ used 2 groups, 256 representatives per group and codebook version 1.

| Method | k | Recall | Misses | p50 µs | p95 µs | Run p95 range µs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| bruteforce | 5 | 100.00% | 0 | 257.7 | 825.3 | 612.9–947.2 |
| bruteforce | 10 | 100.00% | 0 | 257.1 | 586.6 | 327.4–761.7 |
| kdtree | 5 | 100.00% | 0 | 99.8 | 396.0 | 297.5–425.9 |
| kdtree | 10 | 100.00% | 0 | 96.0 | 233.3 | 189.0–248.5 |
| hnsw | 5 | 100.00% | 0 | 197.6 | 402.4 | 335.3–409.8 |
| hnsw | 10 | 100.00% | 0 | 187.6 | 406.5 | 325.4–656.7 |
| ivfflat | 5 | 100.00% | 0 | 75.8 | 227.5 | 84.1–339.0 |
| ivfflat | 10 | 100.00% | 0 | 72.4 | 153.1 | 82.1–217.6 |
| ivfpq | 5 | 72.00% | 420 | 116.8 | 267.8 | 150.1–319.4 |
| ivfpq | 10 | 79.20% | 624 | 167.6 | 262.1 | 250.1–279.6 |

| Method | Import ms | Build ms | Index B | Disk B | Resident | Build peak | Peak | CPU |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| bruteforce | 3.49 | — | 0 | 0 | 8.6 | 9.9 | 9.9 | 93.3% |
| kdtree | 3.18 | 2.58 | 320,056 | 0 | 9.2 | 9.9 | 9.9 | 105.5% |
| hnsw | 4.73 | 2348.64 | 3,410,216 | 0 | 13.2 | 18.9 | 18.9 | 95.8% |
| ivfflat | 3.98 | 13.55 | 240,352 | 0 | 9.3 | 9.9 | 9.9 | 101.3% |
| ivfpq | 4.07 | 51.15 | 105,056 | 720,061 | 8.1 | 11.1 | 11.1 | 102.7% |

The qualifying methods in order of increasing p95 are ivfflat, kdtree, hnsw, bruteforce.

The suggested method for this workload is **ivfflat**.

Excluded from recommendations

- **ivfpq** — Recall below target, Experimental, no deployment latency budget

## 100,000 rows in 16 dimensions

Available memory 5,272,236,032 bytes, free space 112,995,794,944 bytes. Raw float32 payload 6,400,000 bytes, PQ codes alone 200,000 bytes.

<details><summary>SHA-256 fingerprints</summary>

- train `33f49fbcbb735b53840264d08d6857d1e74ab45f2bf3ae90c39175ba759f15eb`
- tuning `d81b67243bc0047f41d9d164a3011d11469de7091a5dec9c57f0cbf6c64fac50`
- warmup `b085b1f1695694823cd81bc5809cdb81622ffe2b5fdedcbafcb6c71fc4ec92f6`
- queries `489470eca1d4b8078b2456788d622b53f11ab1220f414c7869d48839137f19d2`
- Blocked truth `6d215a663d20148796b4828d7354f3f99f1a1097407d72d5d475cf91186fc8fa`

</details>

IVF-PQ used 2 groups, 256 representatives per group and codebook version 1.

| Method | k | Recall | Misses | p50 µs | p95 µs | Run p95 range µs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| bruteforce | 5 | 100.00% | 0 | 5001.2 | 6822.1 | 5513.3–7374.8 |
| bruteforce | 10 | 100.00% | 0 | 4832.0 | 6278.3 | 5322.3–7479.9 |
| kdtree | 5 | 100.00% | 0 | 4192.5 | 10020.8 | 7874.3–11520.8 |
| kdtree | 10 | 100.00% | 0 | 4287.8 | 9741.7 | 7638.0–11939.8 |
| hnsw | 5 | 99.80% | 3 | 863.0 | 1342.9 | 939.7–1433.2 |
| hnsw | 10 | 99.90% | 3 | 764.6 | 1055.3 | 876.1–1309.2 |
| ivfflat | 5 | 100.00% | 0 | 2349.9 | 3568.0 | 3437.0–3713.4 |
| ivfflat | 10 | 100.00% | 0 | 2582.9 | 4507.2 | 3603.2–4883.8 |
| ivfpq | 5 | 47.20% | 792 | 228.7 | 323.1 | 283.5–381.9 |
| ivfpq | 10 | 56.80% | 1296 | 345.0 | 498.4 | 460.6–559.5 |

| Method | Import ms | Build ms | Index B | Disk B | Resident | Build peak | Peak | CPU |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| bruteforce | 41.77 | — | 0 | 0 | 39.9 | 54.1 | 54.1 | 96.3% |
| kdtree | 38.95 | 47.84 | 3,200,056 | 0 | 43.9 | 54.1 | 54.1 | 96.4% |
| hnsw | 41.87 | 62037.24 | 34,021,496 | 0 | 80.0 | 133.8 | 133.8 | 97.5% |
| ivfflat | 38.69 | 69.28 | 2,326,240 | 0 | 42.5 | 54.0 | 54.0 | 98.6% |
| ivfpq | 42.05 | 269.76 | 645,056 | 7,200,061 | 27.6 | 59.5 | 59.5 | 101.0% |

The qualifying methods in order of increasing p95 are hnsw, ivfflat, bruteforce, kdtree.

The suggested method for this workload is **hnsw**.

Excluded from recommendations

- **ivfpq** — Recall below target, Experimental, no deployment latency budget

## 1,000,000 rows in 16 dimensions

Available memory 5,628,903,424 bytes, free space 112,980,369,408 bytes. Raw float32 payload 64,000,000 bytes, PQ codes alone 2,000,000 bytes.

<details><summary>SHA-256 fingerprints</summary>

- train `dc4d6bf562c2946d3403b0a670d50e0fefe2802b5ad158a830319094ec39ac07`
- tuning `d81b67243bc0047f41d9d164a3011d11469de7091a5dec9c57f0cbf6c64fac50`
- warmup `b085b1f1695694823cd81bc5809cdb81622ffe2b5fdedcbafcb6c71fc4ec92f6`
- queries `489470eca1d4b8078b2456788d622b53f11ab1220f414c7869d48839137f19d2`
- Blocked truth `6abf6320fe163aa49dcff415b8f3bcccfab54c97a4115e05982b5941074c31ec`

</details>

Only inputs and reference answers were verified. No engine timings are available.

Excluded from recommendations

- **bruteforce** — Estimated build memory 865554432 bytes exceeds 805306368
- **kdtree** — Estimated build memory 993554432 bytes exceeds 805306368
- **hnsw** — Estimated build memory 1889554432 bytes exceeds 805306368
- **ivfflat** — Estimated build memory 930078720 bytes exceeds 805306368
- **ivfpq** — Estimated build memory 1028078720 bytes exceeds 805306368

## 10,000 rows in 768 dimensions

Available memory 5,450,412,032 bytes, free space 112,916,209,664 bytes. Raw float32 payload 30,720,000 bytes, PQ codes alone 960,000 bytes.

<details><summary>SHA-256 fingerprints</summary>

- train `0565d221e76306d4cdc2dc7f311ac1f9f23a74263b207fe9101d584f92c94ef8`
- tuning `4f1f737c696b4693a0ce96a0e9d2de6c2fa1ecaae7d103ceab4684b61327ed42`
- warmup `9fed9dfac541bbeea1a218a3085b30c35bbb4ffde0c28740b4c0d6a930c76f6f`
- queries `35cf758fa10497c61523fc4a0381c363849f863f33b42a123ab49707b17746eb`
- Blocked truth `027d8f29923eff69d6cf8e5380a7ce97b7260c7c8e7e8c1b70c46c886e3c0956`

</details>

IVF-PQ used 96 groups, 256 representatives per group and codebook version 1.

| Method | k | Recall | Misses | p50 µs | p95 µs | Run p95 range µs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| bruteforce | 5 | 100.00% | 0 | 7499.8 | 8814.1 | 8022.8–9394.7 |
| bruteforce | 10 | 100.00% | 0 | 7696.5 | 9628.0 | 9066.9–10283.7 |
| kdtree | 5 | 100.00% | 0 | 9210.2 | 12515.1 | 9688.1–13379.0 |
| kdtree | 10 | 100.00% | 0 | 9040.3 | 11937.9 | 9161.1–12703.9 |
| hnsw | 5 | 92.00% | 120 | 2059.7 | 3557.4 | 3016.6–3729.2 |
| hnsw | 10 | 88.30% | 351 | 2183.3 | 4247.1 | 2887.5–4462.5 |
| ivfflat | 5 | 99.40% | 9 | 4052.3 | 5750.4 | 5357.3–6247.0 |
| ivfflat | 10 | 99.50% | 15 | 4194.6 | 6134.5 | 5476.7–6838.5 |
| ivfpq | 5 | 55.00% | 675 | 1630.9 | 2724.6 | 2477.9–2860.0 |
| ivfpq | 10 | 59.40% | 1218 | 1811.8 | 3032.1 | 2698.0–3309.6 |

| Method | Import ms | Build ms | Index B | Disk B | Resident | Build peak | Peak | CPU |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| bruteforce | 7.63 | — | 0 | 0 | 38.9 | 38.9 | 39.1 | 96.1% |
| kdtree | 7.12 | 3.11 | 320,056 | 0 | 38.9 | 39.0 | 39.1 | 97.1% |
| hnsw | 8.10 | 25950.29 | 3,279,784 | 0 | 43.7 | 49.3 | 49.3 | 96.3% |
| ivfflat | 8.30 | 412.08 | 657,584 | 0 | 40.2 | 51.4 | 51.4 | 93.9% |
| ivfpq | 7.42 | 1879.37 | 2,970,176 | 30,800,062 | 11.8 | 51.4 | 51.4 | 94.8% |

The qualifying methods in order of increasing p95 are ivfflat, bruteforce, kdtree.

The suggested method for this workload is **ivfflat**.

Excluded from recommendations

- **hnsw** — Recall below target
- **ivfpq** — Recall below target, Experimental, no deployment latency budget

## 100,000 rows in 768 dimensions

Available memory 5,374,373,888 bytes, free space 112,876,507,136 bytes. Raw float32 payload 307,200,000 bytes, PQ codes alone 9,600,000 bytes.

<details><summary>SHA-256 fingerprints</summary>

- train `f18e648131bc908dc7b8b287c5a59f937bae042cf38f1e36de354071f07fa810`
- tuning `4f1f737c696b4693a0ce96a0e9d2de6c2fa1ecaae7d103ceab4684b61327ed42`
- warmup `9fed9dfac541bbeea1a218a3085b30c35bbb4ffde0c28740b4c0d6a930c76f6f`
- queries `35cf758fa10497c61523fc4a0381c363849f863f33b42a123ab49707b17746eb`
- Blocked truth `2a16f5e74453b46b42da102e9b23fa52c7806105407cd808e65d43e04447e8ba`

</details>

IVF-PQ used 96 groups, 256 representatives per group and codebook version 1.

| Method | k | Recall | Misses | p50 µs | p95 µs | Run p95 range µs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| bruteforce | 5 | 100.00% | 0 | 86290.9 | 113800.0 | 75178.5–126175.6 |
| bruteforce | 10 | 100.00% | 0 | 87758.0 | 118321.4 | 74511.9–127039.2 |
| kdtree | 5 | 100.00% | 0 | 113314.9 | 169533.7 | 100752.4–174511.7 |
| kdtree | 10 | 100.00% | 0 | 101344.8 | 190871.9 | 100611.6–204566.6 |
| ivfflat | 5 | 99.80% | 3 | 38842.3 | 51879.9 | 51142.4–52250.6 |
| ivfflat | 10 | 99.90% | 3 | 38708.7 | 51685.2 | 50663.7–51981.4 |
| ivfpq | 5 | 37.40% | 939 | 3312.2 | 4268.3 | 4195.4–4385.0 |
| ivfpq | 10 | 42.30% | 1731 | 3549.0 | 5083.8 | 4202.6–5497.6 |

| Method | Import ms | Build ms | Index B | Disk B | Resident | Build peak | Peak | CPU |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| bruteforce | 87.11 | — | 0 | 0 | 332.0 | 341.9 | 341.9 | 95.3% |
| kdtree | 79.77 | 52.72 | 3,200,056 | 0 | 332.9 | 341.9 | 341.9 | 96.8% |
| ivfflat | 72.77 | 2496.24 | 2,828,896 | 0 | 343.3 | 346.3 | 346.3 | 96.6% |
| ivfpq | 72.05 | 11065.48 | 11,970,176 | 308,000,063 | 39.1 | 363.7 | 363.7 | 97.0% |

The qualifying methods in order of increasing p95 are ivfflat, bruteforce, kdtree.

The suggested method for this workload is **ivfflat**.

Excluded from recommendations

- **hnsw** — hnsw exceeded 240 seconds
- **ivfpq** — Recall below target, Experimental, no deployment latency budget

## 1,000,000 rows in 768 dimensions

Available memory 6,459,887,616 bytes, free space 112,525,934,592 bytes. Raw float32 payload 3,072,000,000 bytes, PQ codes alone 96,000,000 bytes.

<details><summary>SHA-256 fingerprints</summary>

- train `3fe194b5f7a2cc3d7ea931c1fc66c3e54c1ed5145ee3637f6260168719f498e4`
- tuning `4f1f737c696b4693a0ce96a0e9d2de6c2fa1ecaae7d103ceab4684b61327ed42`
- warmup `9fed9dfac541bbeea1a218a3085b30c35bbb4ffde0c28740b4c0d6a930c76f6f`
- queries `35cf758fa10497c61523fc4a0381c363849f863f33b42a123ab49707b17746eb`
- Blocked truth `a176042960effc041f3c027c77e65c8ac62c731b17a71ef92e2fe6708dc58d17`

</details>

Only inputs and reference answers were verified. No engine timings are available.

Excluded from recommendations

- **bruteforce** — Estimated build memory 3873554432 bytes exceeds 805306368
- **kdtree** — Estimated build memory 4001554432 bytes exceeds 805306368
- **hnsw** — Estimated build memory 4897554432 bytes exceeds 805306368
- **ivfflat** — Estimated build memory 3962720256 bytes exceeds 805306368
- **ivfpq** — Estimated build memory 4154720256 bytes exceeds 805306368
