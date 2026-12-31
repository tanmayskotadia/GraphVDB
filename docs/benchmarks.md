# Testing and benchmarks

[VectorDB](../README.md) · [Search](#local-search-benchmarks) · [Scale](#vector-search-at-scale) · [IVF-PQ](#experimental-ivf-pq-benchmark) · [Tests](#offline-regression-checks) · [Answer evaluation](#evaluate-document-answers)

## Local search benchmarks

Use **Compare** on the website for a single query. For repeatable CPU measurements, run the following from the repository root with Python 3.10+ and C++17 `g++`. This runs the collection engine locally without starting the server or accessing a model.

```sh
python benchmark/run.py --output build/evidence/my-run
python tests/phase05.py --verify build/evidence/my-run
python benchmark/run.py --replay build/evidence/my-run/10000x16
python benchmark/run.py --sizes 1000 --dims 16 --category cluster-0 --exclude-id 1
```

The last command measures a filtered workload. The generator labels rows by their source cluster and copies the label when duplicating a row. The workload saves the categories, filter and exclusion for replay. The independent reference, warm-ups and measured queries use the same eligible IDs. Samples report eligible counts and distinguish missing matches from search limits.

Choose a new output directory or omit `--output` for an automatically named directory. For a shorter run, use `--sizes 1000 --dims 16`. The default workloads are **synthetic** 1,000 and 10,000 row collections at 16 and 768 dimensions, using Euclidean distance and seed 202605. Use `--metric cosine` or `--metric manhattan` to change distance. Set `--seed` for a new workload and `--ef-search` to vary graph search breadth. The 768D vectors test computation cost, not embedding quality.

The Euclidean and cosine runs include IVF-Flat. At 1,000 rows the runner trains four lists and probes one or all four. At 10,000 rows it trains 64 lists and probes 1, 4, 16 and 64. Labels such as `ivfflat@16` identify the number of lists visited. All probe settings reuse the same build. The export includes actual list IDs, candidates evaluated, centers, training IDs, list sizes and the stopping reason. Distance counts include both routing and candidate scoring. Manhattan runs use the original three methods.

Each workload directory contains the following files.

- `workload.json` describes the three fingerprinted float32 files. Training rows include clusters, bridges and duplicates. IDs follow insertion order from 1. Warm-ups and held-out queries use independent streams. A quarter of measured queries lie near cluster boundaries. Replay checks the files and compares the regenerated ordered answers with `truth.jsonl`.
- `samples.jsonl` lists each measured query, ordered IDs and distances, independent answers, missed IDs, recall, elapsed microseconds and distance evaluations. Each method runs 10 warm-ups then 100 measured queries at each of k=5 and k=10, three times in rotating order. Only search and ordered result construction are timed. A separate diagnostic pass must return identical results.
- `summary.json` includes the schedule, build IDs, settings, source fingerprints, machine, compiler, per-run and pooled nearest-rank p50 and p95, and ranges across runs. Duplicate hits fail validation. Recall divides the ID overlap by the exact answer count. Empty references are counted separately and excluded from mean recall. Both exact methods must match every reference ID in order.
- Each method has a fresh process for memory measurements. The combined collection and the original demo are also measured. Resident and peak bytes come from the Windows working set or Linux process status through build completion. Unavailable counters are null. Calculated vector, ID, record and index bytes exclude allocator and container overhead. The scan needs no additional index. These indexes use no disk storage. Input and report files are separate.

Suggestions use the lowest pooled p95 at each k among methods meeting the recall target and isolated memory ceiling. Defaults are `--recall 0.95 --budget-mib 256`. The budget screens both resident and peak build bytes for recommendations. It does not limit process allocation. If no approximate configuration qualifies, the report recommends the exact scan when it fits, or shows it as a reference only. Use `--manual` with a method name or an IVF configuration such as `ivfflat@4` to keep your selection alongside the suggestion. The website's current selection is unaffected.

### Example results

The [quick benchmark](../README.md#api-and-benchmarks) used 1,000 synthetic 16D vectors, Euclidean distance, seed 202605, `k = 5`. The runner used 100 measured queries per rotation over three rotations on Windows 11 x64 with MinGW g++ 16.1. The table shows pooled search times. p95 is the time at or below which 95% of searches finished.

| Method | Mean recall@5 | Median | p95 |
| --- | ---: | ---: | ---: |
| Brute Force | 100% | 23.0 µs | 23.7 µs |
| KD-Tree | 100% | 7.7 µs | 19.8 µs |
| HNSW | 100% | 48.4 µs | 64.8 µs |
| IVF-Flat, 1 of 4 lists | 88.8% | 6.3 µs | 7.3 µs |
| IVF-Flat, 4 of 4 lists | 100% | 20.5 µs | 29.0 µs |

Here one probe gave the lowest p95 but missed the default 95% recall target. KD-Tree had the lowest p95 among qualifying methods. These timings exclude index construction, HTTP and model calls. Rerun on representative data before choosing an index. Synthetic vector recall does not measure answer quality.

### Vector search at scale

Run the [synthetic CPU comparison](../benchmark/scale.py) locally on Windows or Linux. This first run uses a new directory, 10,000 rows and 16 dimensions.

```sh
python benchmark/scale.py --through 10000 --dims 16 --output build/evidence/vector-scale
python benchmark/scale_report.py build/evidence/vector-scale
```

Without `--through` and `--dims`, the runner attempts up to one million rows at 16D and 768D separately. Check the [preflight estimates](../benchmark/scale.py) before a larger run. Even the 1M × 16D scan has an estimated build cost of about 825 MiB, exceeding the default 768 MiB worker limit. Raise `--budget-mib` only if the machine has sufficient free memory. The largest workload may also need more scratch space and time. It generates 10,000 rows, extends the same training sequence to 100,000, then streams one million rows. Training, tuning, warm-up and evaluation splits have separate fingerprints. The first size must reproduce the same seed, insertion order and exact results. A blocked oracle merges each block's best candidates by distance and ID and must match a full sort at 10,000 rows. An independent audit checks the exported samples before the next size.

Each method runs in a fresh process for each of three rotations. All methods receive the same 100 measured queries after 10 warm-ups at k = 5 and 10. The default Euclidean run includes Brute Force, KD-Tree, HNSW, IVF-Flat and experimental compact IVF-PQ. With `--metric cosine`, IVF-PQ is excluded. With `--metric manhattan`, both IVF methods are excluded. Use `--seed`, `--nlist`, `--nprobe`, `--ef-search` and `--recall` to set the workload and selection criteria before measuring.

| Limit | Default | Scope |
| --- | ---: | --- |
| `--budget-mib` | 768 | Per native worker. Windows limits committed process memory and Linux limits address space. The preflight also reserves a quarter of available memory. |
| `--scratch-mib` | 4096 | Per workload, including input, reports and temporary compact originals. Allow space for earlier workload directories too. |
| `--timeout` | 240 | Seconds per generation or native worker. |
| `--block-rows` | 4096 | Maximum training rows per block in the reference scan. |

The second command rechecks saved inputs, exact references, ranks, recall, misses and latency percentiles, then regenerates `report.md`. Each size retains `preflight.json`, split manifests, `truth.jsonl`, worker profiles, `schedule.json`, `samples.jsonl` and `summary.json` as far as the budget permits. Check the report for excluded methods, failed workers and the largest measured size. A reference-only result establishes no engine performance at that size. All data goes directly to local workers. The hosted demo and its limits are unchanged.

Both commands return a nonzero status if the timed Brute Force baseline is missing, including at the largest size. Check the per-method exclusions even after a successful exit. A method needs all three rotations before it appears in the comparison.

### Test the local application at scale

The [application test client](../tests/scale_api.py) exercises the local server and records timings, browser checks and recovery results. To test the HTTP service separately, build the server, install NumPy and psutil in your test environment, and use the Euclidean workload generated above. Add Playwright and Chrome for `--browser`. Each output path must be new. The last two examples require a separate successful 1M × 16D run in the indicated directory.

```powershell
python tests/scale_api.py .\bin\db.exe build/evidence/vector-scale/10000x16 --output build/evidence/app-10k --all --browser
python tests/scale_api.py .\bin\db.exe build/evidence/vector-scale/1000000x16 --output build/evidence/app-1m --browser --seconds 60
python tests/scale_tuning.py .\bin\db.exe build/evidence/vector-scale/1000000x16 build/evidence/app-1m/snapshots build/evidence/tune-pq --compact
```

The application test starts a temporary server on loopback. It checks imports, 100 searches and comparisons, concurrent writes, stale builds and snapshot recovery. It builds KD-Tree by default and compares it with Brute Force. Use `--all` when the combined memory and build time of all indexes fit. Use `--seconds` for timed traffic at 1, 4 and 8 readers. The scale runner's per-worker memory cap does not apply to the server. Allow for JSON, browser and snapshot memory separately.

The tuning client uses the matching saved collection and tuning split. It picks the smallest tested budget meeting the recall target and evaluates it on held-out queries. Use `--algorithm hnsw` in place of `--compact` to tune HNSW search breadth. The local document growth check runs with `python tests/scale_documents.py <path-to-rag_server>` using the fixture executable built by `tests/phase00.py`.

### Experimental IVF-PQ benchmark

Use a completed Euclidean workload to compare IVF-Flat and IVF-PQ with the same centers, list assignments, probes, categories and exclusions. The experiment runs locally and leaves the website and default search unchanged. Choose new output directories.

```sh
python benchmark/run.py --sizes 1000 --dims 768 --output build/evidence/pq-base
python benchmark/ivfpq.py build/evidence/pq-base/1000x768 --compact --output build/evidence/pq-trial
```

The default trial trains 256 residual representatives per group from the IVF training rows. A 768-dimensional vector uses 96 groups of eight coordinates and one byte per group. Use `--groups` for an equal split, `--seed` for codebook training and `--shortlist` to vary the number of candidates rescored. The default shortlist is five times `--k`. The budget must be at least k.

`model.json` records the partition and model IDs, revision, seed, training IDs, centers and codebooks. `report.json` records samples, recall, p95, build timings and process memory. The worker verifies exhaustive rescoring against IVF-Flat at each probe count and against the independent reference when all lists are visited.

IVF-PQ ranks compressed codes by approximate squared distance. Only shortlisted IDs receive full Euclidean distances. A limited shortlist can miss true neighbors even with every list visited.

`--compact` adds a separate worker that releases the training collection and full-vector indexes before searching. It keeps IDs, metadata, routing centers, codebooks and codes. It checks every result against the resident run and saves `compact.json`. Compare `servingMemory` immediately after the build and `afterQueries` with the sample log in memory. The peak includes training. Read counts cover original records, and bytes include the checked header. The OS may cache these reads. The code byte count alone cannot establish a memory saving.

`assessment.json` pairs each shortlist run with IVF-Flat at the same probe count. It reports resident bytes saved against the workload's isolated IVF-Flat profile, peak build memory, recall, p95, reads and any failed or missing constraints. Use `--budget-mib` for the deployment RAM ceiling, `--max-p95-us` for the latency ceiling and `--min-recall` to override the workload's recall target. Missing ceilings block a pass. Exhaustive rescoring is a correctness check. The benchmark leaves deployment decisions to the user.

## Offline regression checks

From the repository root, run the following with Python 3 and a C++17 `g++` toolchain. No models, cloud credentials or Python packages are required.

```sh
python tests/phase00.py
python tests/phase05.py
```

Each run creates a fresh directory under `build/evidence/`. The Phase 00 runner compiles the engine tests, the normal server and a separate test server, uses disposable loopback ports and stops its own processes. The Phase 05 runner requires Python 3.10+ and checks seeded exports, M1 and M2, all three metrics, same-build replay, memory and manual selection. It recomputes the statistics from raw IDs and latencies. A failed build or check exits nonzero. The existing `bin/db.exe` is never used.

- `tests/vector_tests.cpp` exercises the engine without HTTP. It checks known neighbors, distances, ties, empty indexes, versioning, exclusions, stored-vector precision and deletion.
- `tests/ivfpq_tests.cpp` checks the P1 and P2 fixtures, persisted models, all 256 byte values, filtered shortlists, stale versions and exhaustive rescoring against an independent full sort.
- `tests/compact_tests.cpp` checks stable IDs, revision mismatches and damaged files. `tests/ivfpq_api.py` tests both modes across edits, restart, replay and failures. `tests/ivfpq_browser.py` checks the controls, comparison and build reuse in Chrome.
- `tests/trace_tests.cpp` and `tests/trace_api.py` check T1, KD-Tree branch decisions, IVF probe recovery and benchmark isolation. The browser suite runs `tests/trace_browser.py` to check playback, truncation and invalidation on both pages.
- `tests/collection_tests.cpp` checks isolation, competing writes, superseded builds, pinned reads, resets and balanced-tree rankings. `tests/collection_api.py` exercises the collection endpoints against the real server. The browser suite includes `tests/collection_browser.py` for the local controls, conflict retries and document overlays.
- `tests/snapshot_tests.cpp` pauses a save during an edit and checks exact search while the restored indexes rebuild. `tests/snapshot_api.py` restarts the server, checks S1 and F1, and tests a separate binary fixture and corrupted copies. `tests/snapshot_browser.py` covers Save, Open, cancellation, unsaved changes and restart in Chrome. The tests use their own snapshot directories.
- `tests/ivf_tests.cpp` checks seeded training, duplicate and zero vectors, deterministic empty-list recovery, late builds, the fixed-center I1 fixture, filtering and updates. It compares full probing against an independent sort in 2D, 16D and 768D.
- `tests/hnsw_tests.cpp` removes successive entry points until the graph is empty, compares survivors with a fresh graph and checks build reuse. It prints every missed ID against Brute Force on the same 48 seeded queries at four search breadths. The document fixture also exercises the nine-to-ten chunk transition directly with fixed vectors.
- `tests/exact_tests.cpp` compares Brute Force and KD-Tree against an independent full scan on E1–E3 and 128 seeded datasets. It checks IDs in order and allows an absolute distance error of 0.00001. On a mismatch it prints the seed, insertion order, query, exclusions and both rankings.
- `tests/vector_api.py` checks the starter IDs, 20 × 16 dimensions, all supported method and metric pairs, the HNSW default, graph and benchmark fields, malformed queries, stale requests and temporary writes. It never calls `/status`. To target a separate fresh disposable instance, run `python tests/vector_api.py http://127.0.0.1:18080` with its actual port.
- `tests/rag_api.py` launches `tests/rag_server.cpp` with a loopback model double. It checks the original document responses, prompt, session isolation, quotas and model downtime. It runs the existing AI smoke test against that double. The 768D inputs and Bluebird 47 response are synthetic. This does not measure model quality.
- `tests/document_tests.cpp` checks keyword counts, scores and the B1 and B2 fusion examples. `tests/keyword_api.py` compares BM25 and TF-IDF with an independent scan after filters and edits. `tests/hybrid_api.py` checks both routes, model call counts, index versions and failures. The keyword and hybrid browser tests exercise both the local and static pages.
- `tests/reranker_api.py` uses controlled loopback scorers for ordering, truncation, timeout, invalid replies, fallback and restart checks. [Real CPU verification](setup.md#optional-local-cpu-reranking) runs separately.
- `tests/context_api.py` checks prefix isolation, prompt limits, caching, fallback, failed writes and cancellable reindex jobs. `tests/context_browser.py` tests the controls on both pages. Run `python tests/context_cpu.py <path-to-fresh-server>` to compare the same two synthetic notes and questions on the installed local CPU models. The report includes first relevant ranks, recall at one, indexing time and calls.

For an optional real CPU check, run `python tests/hybrid_cpu.py <path-to-fresh-server>` with Ollama, `nomic-embed-text` and `llama3.2` already installed. It starts temporary loopback servers, checks CPU use and retrieves the sample meeting room in every mode. No model download is needed during the test.

Run `npm test` after `npm ci` for the JavaScript gateway, query and static build checks. The tests build in a temporary directory and preserve your configured `dist/index.html`. Run `node --test tests/query.test.mjs` for just the inline UI handlers, including delayed replies and errors. The Python runner retains its Phase 00 filename and runs the expanded native and HTTP regression suites.

For the browser regression suite, use Node.js for the static build, Python Playwright and an installed Chrome browser. This dependency is only used for testing. The suite checks the KD-Tree traversal label in Search and Compare on both builds.

```powershell
python -m pip install playwright
python tests/phase01.py --channel chrome
```

Use `--channel msedge` for Edge or omit the flag for Playwright's installed Chromium. The suite builds both servers and a separate static page under `build/evidence/phase01-browser-*/`. It runs headlessly with fresh browser sessions, redirects the static page's test API origin to loopback and simulates a model outage. It saves query responses and screenshots for each page. The tests cover repeated requests, stored IDs, exclusions, numeric input, delayed replies, writes, deleted sources and reloads.

For focused builds, create an empty `build/check` directory first. The engine needs no HTTP or TLS libraries.

```powershell
g++ -std=c++17 -O2 tests/vector_tests.cpp -o build/check/vector_tests.exe
./build/check/vector_tests.exe
g++ -std=c++17 -O2 tests/exact_tests.cpp -o build/check/exact_tests.exe
./build/check/exact_tests.exe
g++ -std=c++17 -D_WIN32_WINNT=0x0A00 -O2 -static tests/rag_server.cpp -o build/check/rag_server.exe -lws2_32 -lcrypt32
python tests/rag_api.py build/check/rag_server.exe
```

For the Linux production build with OpenSSL development headers, use the same source inputs and compiler flags as the Dockerfile.

```sh
g++ -std=c++17 -O2 -pthread -DCPPHTTPLIB_OPENSSL_SUPPORT backend/main.cpp -lssl -lcrypto -o build/check/vectordb
```

## Evaluate document answers

The [document evaluation](../tests/answers_eval.py) compares five retrieval modes on the same [synthetic questions](../tests/fixtures/answers-v1.json). The offline suite uses local doubles. For real measurements, use a freshly compiled server, installed Ollama models and the [CPU reranker environment](setup.md#optional-local-cpu-reranking). The runner starts temporary local processes and requires a new output folder.

```powershell
$run = 'build/evidence/my-answers'
& $python tests/answers_cpu.py .\bin\db.exe $run
python tests/answers_eval.py $run
```

The first audit checks the raw responses and creates `review.json`. Read each answer alongside its retrieved passages. Set `verdict` to `correct`, `incorrect` or `abstain`. Count supported and unsupported factual claims in `supported` and `unsupported`. Record the subset contradicted by the evidence in `incorrectClaims`. A direct answer that chooses between conflicting sources lacks support. An explicit refusal with no factual claims has zero counts. Keep every other field intact.

Run `python tests/answers_eval.py $run` again to write `summary.json`. Compare held-out results separately from development results. Check the safety flags even when all requests finished. Keep the raw samples and reviews together for replay.
