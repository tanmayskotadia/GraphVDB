# VectorDB local review

The Windows build passed the engine, HTTP, browser, benchmark and local model checks. Use **Brute Force** when every result must be exact. For questions that need a source, choose **Ask with citations** on a stored passage.

## What changed

| Area | Change and check |
| --- | --- |
| Numeric search | Search and Compare return the stored float32 values. Two coordinates that both display as 1.0000 now round-trip separately. The original unversioned item list keeps its display format. |
| KD-Tree | Long insertion paths trigger median rebuilding. Tests cover 4,096 ordered records, 1,024 duplicates, stable ID ties and filtered results. |
| HNSW | Document deletion and reindexing reconstruct the graph in stable ID order so removing a bridge does not leave dangling paths. This adds write cost for large libraries. An empty demo still returns graph diagnostics. |
| IVF-Flat | An empty demo returns zero matches without training an index. Full probing, list selection, filtering, deletion and replay were tested. |
| IVF-PQ | Validated shortlists, exact rescoring, resident and disk-backed agreement, read failures, snapshot recovery and comparison against the same IVF partition. |
| Writes | Browser inserts and deletes carry dataset versions. Server-side checks reject stale edits. Older clients that omit version fields still need to supply them to get this protection. |
| Documents | The UI uses server-provided chunk and size limits. It can scope a question to a single document, open the cited sentence and restore the prior vector highlights. |
| Configuration | The static build accepts a public HTTPS origin. The gateway and image workflow accept a region setting. JavaScript tests build in a temporary directory so they leave the configured website intact. |

## Follow a query through the current build

1. **Resolve the input.** Demo keywords use the groups in `demo.json`. An unknown phrase triggers a warning because every such phrase maps to the same baseline. Numeric entry rejects values that overflow or underflow float32. A stored-vector query excludes its source ID.
2. **Rank eligible records.** Compare uses the same query, filter and data revision for every method. Brute Force gives the reference order by distance then ID. The tests cover nearly parallel cosine vectors and equal directions of different magnitudes. KD-Tree visits both branches for cosine and checks equality on the split bound for Manhattan and Euclidean distance.
3. **Inspect approximate results.** HNSW can restart at an unvisited node when its directed frontier empties before reaching the requested breadth. A rejected insertion leaves the random sequence unchanged. IVF-Flat routes to the nearest lists. IVF-PQ ranks compressed candidates and rescores the shortlist against originals. Invalid routing centers and codebooks are rejected. Check missed IDs in Compare before relying on a narrow search.
4. **Inspect the projection.** The starter records retained 99.2% of their variance in three principal components. Rotation, zoom, category focus and switching to 2D affect only the display. Query coordinates use the records’ fitted center and axes. Replay in a collection has an independent camera.
5. **Save numeric work.** Snapshot writes compare the previous file checksum under a lock. Two server instances can hold different data at the same revision. A stale writer gets a conflict and keeps its in-memory records. Save covers local numeric collections only.
6. **Ask about a source.** After insertion, the Ask shortcut selects the new document and citation mode when available. Keyword search supports BM25 and TF-IDF. Hybrid search combines lexical and dense ranks and can rerank candidates. Tests exercise tied scores, signed decimal evidence, failed or incomplete generation, missing models, and exact source offsets. Pink chart markers use keyword previews. They do not represent the document embedding space.

## Earlier five-method comparison

Each row below uses 10,000 synthetic Euclidean vectors. Recall@10 measures how many of the ten reference neighbors were returned, averaged over the queries. The acceptance threshold was 95%. The workers ran three repetitions with seed 202605, 64 IVF lists, 16 probes, HNSW search breadth 100 and a disk-backed PQ shortlist of up to 50 originals.

| Method | 16 dimensions | 768 dimensions |
| --- | ---: | ---: |
| Brute Force | 100.0% | 100.0% |
| KD-Tree | 100.0% | 100.0% |
| HNSW | 100.0% | 88.3% |
| IVF-Flat | 100.0% | 99.5% |
| IVF-PQ | 79.2% | 59.4% |

IVF-Flat had the lowest measured p95 among methods meeting the threshold in both workloads. HNSW missed the target in 768 dimensions. IVF-PQ missed it in both. Rescoring only corrects the ordering of shortlisted records. It cannot recover a neighbor that never reached the shortlist. The educational demo keeps HNSW as its default. Compare against a scan on your own vectors before choosing an approximate index.

## Verification

- The C++ suite ran 14,748 exact comparisons per exact method. The rebuilt Windows server passed 832 vector API checks across 259 requests. Snapshot and collection cases include failed builds, simultaneous writes, stale handles and corrupted files.
- The document API passed 450 checks in simulated hosted mode and 210 in local mode. Tests exercised chunk boundaries, Unicode offsets, atomic insertion, stale deletion, isolation, keyword scoring, hybrid fusion, contextual indexing, reranker failures and citation validation.
- All 25 JavaScript tests passed. Chrome exercised the local page and a static build against temporary servers, including mobile navigation, 3D rotation and point selection, comparisons, snapshots, replay and source links. Touch emulation verified that a vertical drag rotates the chart without scrolling the page and that a pinch doubles the zoom.
- Installed Ollama models and the CPU cross-encoder passed the retrieval and grounding tests. A separate Chrome run inserted a synthetic note, used the new Ask shortcut, checked the selected document and answer mode, opened the citation with the keyboard and verified the highlighted sentence. A follow-up question without supporting evidence produced no citation.
- Run `npm test`, `python tests/phase00.py`, `python tests/phase05.py` and `python tests/phase01.py --channel chrome` from the project root to repeat the JavaScript, offline, benchmark and browser suites. The [README](../../README.md) covers prerequisites and the optional CPU tests. Local review logs are under `build/vdb-audit`. The earlier scale reports are under `build/final-scale`.

## Remaining limits

General answers may use outside knowledge or follow misleading text inside a document. The [earlier document evaluation](document-results.md) also found that grounded mode can miss paraphrases. Verify important answers against their highlighted passages. The legacy prompt and its default remain available for compatibility.

This pass used local services and simulated hosted requests. It did not publish any changes, run the Linux Docker image, invoke paid cloud inference or repeat the 100,000 and one-million-vector workloads. Existing [larger-scale measurements](vector-scale-results.md) describe their own build and resource limits.
