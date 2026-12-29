# IVF-RaBitQ on a local CPU

Use the [native server](../../README.md) with a separate Python environment. The worker accepts unfiltered Euclidean queries on local numeric collections. It never receives document text or metadata.

## Start on Windows

From the repository root, use Python 3.12 and a freshly built server. Create the environment once.

```powershell
python -m venv build/rabitq
build/rabitq/Scripts/python -m pip install --only-binary=:all: -r workers/ivfrabitq/requirements.lock
```

Run the worker in its own terminal. It prints a loopback port, CPU settings and limits. Use that port in the second terminal.

```powershell
build/rabitq/Scripts/python -I workers/ivfrabitq/server.py --port 0
```

```powershell
$env:GRAPHVDB_WORKER_ENGINE = 'ivfrabitq'
$env:GRAPHVDB_WORKER_PORT = Read-Host 'Worker port'
$env:GRAPHVDB_WORKER_TIMEOUT_MS = '60000'
.\db.exe
```

In **Collections**, choose a numeric collection, Euclidean distance and **IVF-RaBitQ**. Set the list count and seed, then **Build index**. Enter a query or choose a stored ID. Change probes and candidates without rebuilding. Clear filters and exclusions first. **Compare all** shows recall against Brute Force and the IDs missed. For a matched comparison, use the same list and probe counts for IVF-Flat and IVF-PQ and set the PQ shortlist equal to the worker candidate limit.

Stop the worker with Ctrl+C. Restart with the same port, then use **Refresh** and **Reopen**. A write, snapshot restore or host restart requires a new build. To disable the worker, clear `GRAPHVDB_WORKER_PORT` and `GRAPHVDB_WORKER_ENGINE` before starting the host.

## What the controls measure

Use the [collection routes](../../README.md) with the current instance and revision. For a build, send `type: "ivfrabitq"`, `metric: "euclidean"`, `nlist` and an optional nonnegative seed. The worker uses the same seed for its random rotation and coarse partition. For Search or a Compare method send `algorithm: "ivfrabitq"`, the returned `buildId`, `nprobe` between one and the built list count, and `candidateCount` at least k. The default candidate budget is five times k capped at the advertised maximum.

Faiss trains on the entire exported float32 matrix using a square random rotation, flat L2 coarse quantizer and [one-bit residual codes](https://github.com/facebookresearch/faiss/wiki/Binary-indexes#IndexIVFRaBitQ). The host maps raw rows to stable IDs and recomputes Euclidean distances from the original vectors. `rawIds` and `rawScores` preserve the approximate ordering and squared scores. `candidateRecall` measures coverage of the exact top k across the whole shortlist. Final `recall` measures overlap after rescoring. Visiting all lists can still miss neighbors when the shortlist is limited.

Each explicit build writes the original vectors, ID map, manifest and serialized Faiss index under `.graphvdb/workers/<buildId>/`. Use a trusted local directory. To change it, pass `--root` and set `GRAPHVDB_WORKER_DIR` to the same path. The host retains the digest used to check the index and training identity before deserialization. Remove obsolete exports only after stopping both processes.

`indexBytes` includes the entire on-disk export. `artifact` separates the serialized index from its sign, correction and internal ID payloads. The original vectors remain resident in the host. Budgets are admission checks. The worker uses one thread and permits one loaded build. The dependency lock is optional for the core server.

## Verify and compare

The browser test uses the project's Playwright environment and installed Chrome. Pass the isolated Python executable as the second argument.

```powershell
build/rabitq/Scripts/python tests/ivfrabitq_api.py db.exe
python tests/ivfrabitq_browser.py db.exe build/rabitq/Scripts/python.exe
build/rabitq/Scripts/python benchmark/ivfrabitq.py build/evidence/rabitq-trial
build/rabitq/Scripts/python benchmark/ivfrabitq.py build/evidence/rabitq-trial --verify
```

Use a new output directory for each run. The comparison builds a C++17 harness, generates 10,000 synthetic 768D rows and checks each method against an independent full sort on held-out queries. It logs warm-up counts, training differences, partition membership, raw samples, misses and percentiles. Each method runs in its own process. Native PQ retains its IVF-Flat partition. The RaBitQ total combines host serving RSS and worker process RSS measured after the searches. Separate process peaks can occur at different times.

Worker latency includes loopback, validation and rescoring. Backend time covers Faiss search including rotation. Reference scans run outside both timers. Reload time includes checking the stored files. This is a warm reopen, with no claim of a cold disk cache.
