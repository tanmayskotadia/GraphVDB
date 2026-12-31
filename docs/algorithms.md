# Vector search algorithms

[VectorDB](../README.md) · [Distance and recall](#distance-and-recall) · [Exact search](#brute-force-and-kd-tree) · [HNSW](#hnsw) · [IVF](#ivf-flat-and-ivf-pq)

Start with Brute Force to establish the correct answer. Then choose a method based on how much work it can skip on **your** data.

| Method | Search strategy | Exactness | Supported distances |
| --- | --- | --- | --- |
| Brute Force | Score every eligible vector | Exact | All three |
| KD-Tree | Skip branches outside the current distance bound | Exact | All three, full traversal for cosine |
| HNSW | Follow links through a layered graph | Approximate | All three |
| IVF-Flat | Search selected clusters using original vectors | Exact when all lists are probed | Euclidean, cosine |
| IVF-PQ | Rank compressed codes and rescore a shortlist | Approximate, experimental, local collections only | Euclidean |

## Distance and recall

Lower distances are closer. The engine resolves equal distances by smaller record ID.

| Metric | Calculation | What it measures |
| --- | --- | --- |
| Euclidean (L2) | Square each coordinate difference, sum, take the square root | Straight-line separation |
| Manhattan (L1) | Sum the absolute coordinate differences | Total change across coordinates |
| Cosine | One minus the dot product of the unit vectors | Difference in direction |

For a query `[1, 0]`, vector `[10, 0]` has cosine distance **0** but Euclidean distance **9**. Vector `[1, 1]` is closer by Euclidean distance **1** but points in a different direction. Cosine collections reject zero vectors. The legacy demo uses distance 1 for near-zero norms.

**Recall@k** is the number of returned IDs also in the exact top k, divided by the number of exact hits. With no eligible IDs it is undefined (`null`). If you requested five neighbors, only two qualified and one was found, three slots were lost to filtering and one to the search budget. The API reports these separately as `eligibilityShortfall` and `budgetShortfall`.

## Brute Force and KD-Tree

**Brute Force** keeps a max-heap of the best k matches. Once full, the worst retained match sits at the top. A better candidate replaces it. Scanning N eligible d-dimensional vectors costs `O(N × (d + log k))` for scoring and heap updates with `O(k)` result storage.

**KD-Tree** splits points along one coordinate at a time. Bulk builds choose medians and cycle through dimensions. Search visits the nearer side first, then tests whether the other side can improve the answer.

```mermaid
flowchart TD
    A["Score the node if eligible and search the near side"] --> B{"Cosine distance or fewer than k hits?"}
    B -->|Yes| C["Visit the far side"]
    B -->|No| D{"Split gap greater than worst retained distance?"}
    D -->|Yes| E["Skip the far side"]
    D -->|No| C
```

A gap equal to the current limit can still hide a winning ID on a tie. Cosine compares directions, so this coordinate bound cannot safely prune. In high dimensions even L1 and L2 may require visiting most nodes.

## HNSW

**Hierarchical Navigable Small World** builds a graph in layers. Every point belongs to the base layer. A seeded random process places fewer points on each higher layer. Insertion searches for neighbors, adds links in both directions and prunes crowded neighborhoods. Pruning can leave one-way links.

Search starts at an entry point high in the graph. It moves to closer neighbors, descends and repeats. At the base it explores a queue of promising candidates until it exhausts them or reaches the stopping bound. A filtered search may travel through nonmatching nodes to reach eligible ones.

Consider this small example with `k = 1`. Each number is a distance to the query. The arrows show possible search steps.

```mermaid
flowchart TB
    A["Upper layer · A at 9"] --> B["B at 5"]
    B -->|Descend at B| C["Base layer · B at 5"]
    C --> D["D at 2 · dead end"]
    C --> E["E at 3 · another route"]
    E --> F["F at 1 · nearest"]
    classDef best fill:#dcfce7,stroke:#15803d,color:#14532d
    class F best
```

With `efSearch = 1`, the search keeps D and can miss the path through E. With `efSearch = 2`, it can keep both candidates, expand E and discover F. This is why the number of candidates worth exploring can exceed the number of results you want.

| Setting | Default | Effect |
| --- | ---: | --- |
| `M` | 16 | Upper-layer link capacity. The base allows twice as many. Rebuild to change. |
| `efConstruction` | 200 | Candidates considered during construction. Rebuild to change. |
| `seed` | 42 | Controls layer assignment. Rebuild to change. |
| `efSearch` | 50 | Search breadth. Try 10, 25, 50 and 100 on the same graph. |

Higher breadth can recover missed neighbors at a cost in latency. Graph shape and data distribution determine the work. Use **Compare** to measure it. [HNSW limits and diagnostics](api.md#hnsw-parameters)

## IVF-Flat and IVF-PQ

An **inverted file index** (IVF) assigns every vector to one list. Seeded k-means++ initializes the centers. Training alternates assignments and center updates until assignments stabilize or 50 iterations finish. Cosine routing uses normalized vectors.

```mermaid
flowchart TD
    Q["Rank centers by distance to query"] --> P["Visit the nearest nprobe lists"]
    P --> F["IVF-Flat"]
    P --> PQ["IVF-PQ"]
    F --> A["Score every eligible original in those lists"]
    PQ --> B["Estimate distances from compact codes"]
    B --> C["Keep a shortlist and fetch originals"]
    C --> D["Recompute exact Euclidean distances"]
    A --> R["Return the best k by distance and ID"]
    D --> R
```

- **IVF-Flat** uses `nlist` to set the number of clusters at build time. `nprobe` controls how many lists to search without retraining. The starter demo defaults to four lists and one probe.
- **IVF-PQ** adds product quantization. Subtract the list center, split the residual into equal groups and learn 256 representative patterns per group. Each group stores a one-byte pattern ID. A 768D vector with 96 groups uses 96 bytes of codes versus 3,072 bytes of raw float32 coordinates, before indexes, codebooks and originals.
- **Two ways to miss.** A true neighbor can sit in an unvisited list or fall outside the compressed shortlist. Even probing every list cannot recover a point dropped by the shortlist. The default shortlist is `5 × k`.

IVF-PQ requires at least 256 distinct training vectors and a group count that divides the dimension. **Rescore from disk** uses a temporary file for shortlisted originals while the editable collection remains in memory. Use the [isolated benchmark](benchmarks.md#experimental-ivf-pq-benchmark) to measure memory savings.

## Why a probe can miss a neighbor

In the [starter experiment](../README.md#find-a-missed-neighbor), the query `chess algorithm` activates both the sports and computer science groups. IVF-Flat puts similar vectors into lists and searches the lists whose centers are closest to the query.

```mermaid
flowchart TD
    Q["chess algorithm · 16 coordinates"] --> A["Brute Force scores all 20 vectors"]
    Q --> B["IVF-Flat ranks 4 list centers"]
    A --> T["Exact top 3 · IDs 19, 5, 16"]
    B --> C["1 probe · search the sports list"]
    B --> D["2 probes · include the CS list"]
    C --> M["IDs 19, 16, 17 · misses ID 5"]
    D --> H["IDs 19, 5, 16 · all 3 found"]
    classDef match fill:#dcfce7,stroke:#15803d,color:#14532d
    classDef miss fill:#ffedd5,stroke:#c2410c,color:#7c2d12
    class T,H match
    class M miss
```

One probe returned three results, yet only two belonged in the exact top three. The missing Hash Table vector was in a skipped list. Two probes recovered it for this query. Probing every list guarantees exact results for IVF-Flat.

To see the decisions, set probes back to one, enable **Record search for replay** and click **Search**. Use **Step** and **Finish** to see the centers, skipped lists and scores. [Replay controls and screenshot](guide.md#replay-a-search)
