# Local CPU scan fixture

This process tests the GraphVDB worker protocol on numeric collections. It scans scalar float32 coordinates on the CPU. It makes no claim about the performance of an ANN library. It needs no model, GPU, subscription or external service.

## Start and stop

Build the [C++ server](../../README.md) as usual. Use two terminals in the repository root. The tested interpreter is pinned in [.python-version](.python-version). The [dependency lock](requirements.lock) has zero packages. Python's isolated mode and disabled site imports keep the worker separate from model environments.

1. In the first terminal run `python -I -S workers/fixture/server.py --port 0`. Copy the loopback port from the startup JSON. It also reports the interpreter, CPU architecture, scalar arithmetic support, limits and available disk space.
2. In PowerShell run `$env:GRAPHVDB_WORKER_PORT = Read-Host "Worker port"` and then `.\db.exe`. On Linux use `read -r GRAPHVDB_WORKER_PORT`, enter the number, then run `GRAPHVDB_WORKER_PORT="$GRAPHVDB_WORKER_PORT" ./graphvdb`.
3. Open **Collections**, choose a nonempty collection and Euclidean distance, then choose **CPU scan (fixture)**. Select **Build index**. Search with a stored vector or coordinates. **Candidates** defaults to k. Use **Compare all** to see the exact reference, recall and measured costs. Clear filters and exclusions first.
4. Use **Close index** to release the loaded matrix. Stop the worker with Ctrl+C. To reconnect, start it with the same port, click **Refresh** and explicitly **Reopen** a compatible build. A write requires a new build. Restarting the C++ host or opening a snapshot creates a new collection instance and requires rebuilding.
5. To return to core-only startup, stop the server, clear the port with `Remove-Item Env:GRAPHVDB_WORKER_PORT` or `unset GRAPHVDB_WORKER_PORT`, then start the server normally.

Use a trusted local machine. The worker binds to IPv4 loopback and shares a local directory with the server. Change the directory by setting `GRAPHVDB_WORKER_DIR` on the server and passing the same path via `--root` to the worker. Only explicit builds export vectors and IDs. They contain no metadata, categories or documents. Successful builds stay under `.graphvdb/workers/<buildId>/` by default. The host tracks the latest successful build per live collection. After stopping both processes you can remove obsolete export directories. Keep snapshots separately.

## Contract and limits

The server allows one loaded index and one operation at a time. It rejects concurrent work immediately. Each HTTP POST to `/engine` carries one length-framed JSON message with version, operation, engine and unique request ID. The worker returns a process token on capabilities and status. Build, open, search and close must echo the token and complete manifest. Version 1 accepts unfiltered Euclidean search with squared L2 candidate scores. The fixture checks scalar IEEE 754 arithmetic without requiring optional SIMD instructions.

The fixture advertises one thread, 64 MiB memory budget, 16 MiB scratch budget, 100,000 records, 4,096 dimensions, 1,000 candidates and five seconds per operation. The host checks the combined matrix, mapping and manifest allowance against both budgets and checks free space. These are admission limits, not an operating system memory quota. `GRAPHVDB_WORKER_TIMEOUT_MS` can lower the host deadline. Health probes allow at most 500 ms.

Use `GET /collections` for capabilities and `GET /collections/{id}/indexes` for build IDs and state. Send `type` from the catalog with the live instance and revision to `POST /collections/{id}/indexes`. For a build provide the metric and optional seed. The scalar scan has no training step. For `op` equal to `open`, `close` or `cancel`, provide the exact build ID instead. A second client can cancel a pending build while the first waits. Cancellation interrupts the host request and discards staged output. A worker already computing may finish its bounded operation.

The manifest pins collection and build identity, settings, normalization, runtime, layout and CRC-32 checksums. Files are little-endian float32 rows and uint32 IDs in insertion order. The host validates files before dispatch and again before publication. A worker restart never selects a directory by recency.

Fixture 1.1 uses the host's `scoreBits` value to resolve near ties at the candidate cutoff. It rounds distances at the host's precision and breaks ties by stable ID. This keeps the shortlist within the requested candidate count. Rebuild any fixture 1.0 index after upgrading.

Search and Compare require the algorithm and build ID. The host maps raw row offsets back to live IDs and recomputes distances from originals. `backendUs` measures candidate selection, `roundTripUs` includes the local request and response, and `latencyUs` includes validation and rescoring. `overheadUs` is total method time minus candidate selection. Exact reference generation is outside that interval. Client time covers the entire browser request and response parsing, including all methods in Compare.

Run `python tests/worker_api.py path/to/server` and `python tests/worker_browser.py path/to/server --channel chrome` for disposable checks. The fault controls exist only in the test subclass.
