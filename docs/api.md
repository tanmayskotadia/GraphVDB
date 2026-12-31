# HTTP API reference

[VectorDB](../README.md) · [Demo vectors](#demo-vectors) · [Collections](#local-collections) · [Snapshots](#snapshot-format-v1) · [Documents](#document-retrieval-and-answers)

All examples use the local server at `http://127.0.0.1:8080`. Send JSON bodies with `Content-Type: application/json`. For hosted session headers and limits, see [deployment](setup.md#hosted-deployment). Check both the HTTP status and the JSON body. Some legacy routes such as `/insert` and `/doc/ask` can return an `error` field with HTTP 200.

| Readiness check | What it tells you |
| --- | --- |
| `GET /healthz` | The HTTP server is running. This does not contact a model. |
| `GET /status` | Model provider, availability, model names, demo size and document chunk count. |
| `GET /items?versioned=1` | Demo data, version, supported methods, limits and document capabilities. |

Use `algo` with demo query strings, `algorithm` in collection search bodies, and `denseAlgorithm` in enhanced document requests.

## Demo vectors

Search defaults to HNSW, cosine distance and five results. Lower distances are closer. The legacy demo returns a cosine distance of 1 if either vector has zero or near-zero norm.

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/search?v=f1,f2,...&k=5&metric=cosine&algo=hnsw` | K-NN search |
| `POST` | `/insert` | JSON with nonblank `metadata`, a numeric `embedding` array and optional string `category` |
| `DELETE` | `/delete/:id` | Delete by ID |
| `GET` | `/items` | List all demo vectors |
| `GET` | `/benchmark?v=...&k=5&metric=cosine` | Compare compatible algorithms |
| `GET` | `/hnsw-info` | HNSW graph structure and layer stats |
| `GET` | `/stats` | Database statistics |

For version-checked demo writes, read `instanceId` and `revision` from `/items?versioned=1`. Send both in the JSON insert body or as query parameters on deletion. The browser does this automatically. A stale write returns HTTP 409 without changing the data. Document deletes use the separate version from `/doc/list?details=1`. Legacy unversioned calls remain supported. For full float32 coordinates use the versioned list or search results. The original `/items` display still rounds to four decimal places.

### Category filters and missing results

Add a URL-encoded `category` to `/search` or `/benchmark`. Collection search and comparison use a JSON field such as `"filter":{"category":"cs"}`. Both accept `excludeId`. Equality is case-sensitive. Omit the category for all records. An empty string selects only records with an empty category. A missing category value in the data yields zero hits and zero distance evaluations. Recall is unavailable for an empty reference.

`eligibleCount` counts matching records after exclusion. `eligibilityShortfall` counts slots that no method could fill. `budgetShortfall` counts additional slots left by a limited search. They sum to `shortfall`. For example, requesting five neighbors when two qualify and one is found leaves three slots due to eligibility and one due to the search limit. Increase probes or graph breadth, or run an exact scan with the same filter. IVF reports the lists visited, eligible candidates scored and `allEligibleScored`.

### IVF-Flat parameters

Select **IVF-Flat** for Euclidean or cosine distance. The starter demo defaults to four lists and one probe. Use `/items?versioned=1` for the actual defaults and supported metrics. For example, `/search?algo=ivfflat&metric=euclidean&sourceId=1&k=3&nlist=4&nprobe=2` scores all eligible vectors in the two nearest lists. Use the same settings on `/benchmark` to compare methods. The original three methods still support Manhattan.

- `nlist` sets the number of lists. Each live ID belongs to one list. A new list count, metric, seed or data revision requires a new build. The demo builds automatically through its configured limit and otherwise requires `build=1`. Local collections always require an explicit build.
- `nprobe` selects how many lists to visit, from 1 through `nlist`. Changing it reuses the build. Fewer probes can miss neighbors or return fewer than k. Probing every list is exact. Open the center details to see coordinates and the number of vectors in each list. List IDs start at zero.
- Cosine uses unit vectors for training and routing, rejects zero vectors and scores original coordinates with cosine distance. Euclidean search returns ordinary distances. Ranking breaks ties by record ID. Recall and missed IDs come from a separate exact scan outside the search timer. A failed IVF comparison row has an error message and no timing.
- Seeded K-Means++ initialization spreads out the starting centers. Training samples up to 1,024 distinct routing points, or more if needed to initialize every center. It stops on stable assignments or after 50 iterations. Empty centers take the farthest eligible point from a cluster with spare members. An unresolved empty list or too few distinct points fails the build. A previous valid build remains available.

### HNSW parameters

`/items?versioned=1` returns `hnswDefaults` with the starting values, limits and automatic build cutoff. Use `/hnsw-info`, `/search` or `/benchmark` with optional construction settings.

| Parameter | Default | Meaning |
| --- | --- | --- |
| `metric` | cosine | Use cosine, euclidean or manhattan for both links and queries |
| `M` | 16 | 2–64 connections per upper layer, twice as many at the base |
| `efConstruction` | 200 | Build breadth from M through 4096 |
| `seed` | 42 | Unsigned 32-bit level generator seed |
| `build` | 0 | Set to 1 to allow a missing build above the automatic cutoff |

On the two query routes, `efSearch` accepts 1–4096 and defaults to 50. Without a category, effective breadth is at least k plus one when excluding an ID, or at least k otherwise. With a category, the graph can navigate through any ID. Only eligible IDs enter the results. The base layer starts with `max(k, efSearch)` expansions and doubles the budget if matches are scarce, up to four times the initial breadth or 4096, whichever is smaller. Results report `expanded`, `effectiveEfSearch` and `efSearchLimit` for these searches.

Use `diagnostics=1` to replay the search after timing. For example, `/benchmark?sourceId=1&metric=euclidean&efSearch=25&diagnostics=1` returns graph details under the HNSW method's `hnsw` field. A single search returns the same field at the top level.

Each build reports its ID, workspace, revision, settings, construction time, entry point and layers. `payloadBytes` counts vector coordinates and stored links only. `components` counts weakly connected base-layer groups. `unreachable` counts nodes that directed base links cannot reach from the entry. A disconnected candidate is discarded without evicting a working graph. HTTP 422 with `buildRequired: true` means a current build needs explicit permission. An invalid graph returns HTTP 422 with the reason.

### Search events

Add `trace=1` to a demo search or `"trace": true` to a local collection search. The optional integer `traceLimit` ranges from 1 to the server's `maxTraceEvents`, which is also the default cap. Both settings are specific to Search. The existing HNSW `diagnostics` option still returns aggregate counts.

The server first measures the ordinary search. It then records the same search against the same pinned records and checks that both rankings agree. The response contains the resolved vector, instance, revision, final results and `trace` with `events`, `limit` and `truncated`. Each event identifies the method and build. A null build ID denotes a scan or the demo's revision-bound tree. Axes and lists start at zero. Ranks and event ordinals start at one. Reaching the cap leaves the final results intact.

### Repeat a search against the same data

Get `/items?versioned=1` for the item list, `instanceId` and `revision` under one lock. Plain `/items` still returns the original array with coordinates rounded to four decimals. `/stats` also reports the version. The instance changes with the workspace lifetime. Each successful demo insert or delete increments its revision, including the starter inserts.

The versioned response includes a `demo` object with the dimension, encoder, algorithms, metrics, defaults, limits and document model settings. Both `/search` and `/benchmark` take exactly one of `v` (one comma-separated number per dimension, 16 by default) or `sourceId` (a positive ID resolved at full precision). Optional fields include `excludeId`, `k` (1–100, default 5), `metric`, `instanceId` and `revision`. Send both version fields to detect a reset even when counts and revisions coincide. Search selects one `algo`, while the benchmark runs every compatible method.

```powershell
$base = 'http://127.0.0.1:8080'
$view = Invoke-RestMethod "$base/items?versioned=1"
$query = "sourceId=1&excludeId=1&metric=euclidean&k=3&instanceId=$($view.instanceId)&revision=$($view.revision)"
Invoke-RestMethod "$base/search?$query&algo=hnsw"
Invoke-RestMethod "$base/benchmark?$query"
```

Both responses include `vector`, `metric`, `k`, the version and any supplied IDs. Search returns `algo`, `exact`, `fullTraversal`, `latencyUs` and ordered `results`. Compare includes those fields in each entry of `methods` and retains the legacy timing and count fields. The server sets `fullTraversal` when KD-Tree visits both branches for cosine distance.

The demo rejects malformed requests with HTTP 400, missing IDs with 404 and stale versions with 409. Errors include an `error` message. Refresh the item list before retrying a changed dataset.

## Local collections

Use JSON bodies. `GET /collections` returns the catalog, supported algorithms, labels, metrics, `defaultAlgorithm` and `hnswDefaults`. Create with `POST /collections` and a body such as `{"name":"demo2","dimension":2,"source":"fixture","metric":"euclidean"}`. Use the returned `collectionId` for the base path `/collections/{collectionId}`. Names must be unique in a workspace.

Include the last returned `instanceId` and `revision` at the top level of every request body below, including DELETE. The GET routes need no body. Retrieve fresh state on a conflict. A new instance invalidates older handles even at an equal revision.

| Route under the base path | Additional fields and behavior |
| --- | --- |
| `GET /vectors` | Full export. Prefer `GET /vectors?startId=1` to load a page starting at the first ID at or above the supplied value. Use returned `nextId` and `previousId` for navigation. Check the instance and revision across pages. |
| `POST /vectors` | `records` is a nonempty array of objects containing `vector` and optional `id`, `category` and `metadata`. Returns `ids` in batch order. |
| `PUT /vectors/{id}` | `record` contains the full replacement vector, category and metadata. The ID and insertion position stay fixed. |
| `DELETE /vectors/{id}` | Retires the ID. A second delete at the new revision returns 404 without a write. |
| `POST /indexes` | Supply `type`, `metric` and optionally `seed`. Choose `kdtree`, `hnsw` (optional `M` and `efConstruction`), `ivfflat` or experimental `ivfpq`. Both IVF types require `nlist`. Euclidean IVF-PQ also accepts `groups` and boolean `compact`. |
| `GET /indexes` | Lists build IDs, source versions, settings and states. Building, Ready, Stale and Failed are distinct. |
| `POST /save` | Save the specified instance and revision. Returns current collection details including `savedRevision` and `unsaved`. |
| `POST /search` | Provide `algorithm`, `k` from 1 through 100, and exactly one of `vector` or `sourceId`. A specific `buildId` is optional. HNSW accepts `efSearch`. Both IVF methods accept `nprobe`. IVF-PQ accepts `shortlist` of at least `k`. |
| `POST /compare` | Replace the algorithm fields with an ordered `methods` array, for example `[{"algorithm":"bruteforce"},{"algorithm":"kdtree"}]`. Each method can include its search settings. |

The browser loads up to 500 rows or 65,536 coordinates per page, with a minimum of one row. The ID field jumps to a record without fetching the entire collection. Search considers all eligible records. Replay fits PCA to the current page plus any matches outside it. The full event list remains available up to the trace limit. A true `snapshotTooLarge` means the records alone exceed a snapshot limit. A false value still requires a successful save because metadata and recipes take space too.

Use `GET /snapshots` to list saved handles, names, revisions and checksums. Send the selected `handle`, `checksum` and `"confirm":true` to `POST /snapshots/open`. When replacing a live collection, include its current `instanceId` and `revision`. Refresh on a conflict. The returned collection keeps its opaque collection ID and receives a fresh instance and new build IDs. The server accepts no filesystem paths from the page.

Both query operations accept `metric` (defaults to the collection metric), `excludeId` and an optional exact category `filter` such as `{"category":"cs"}`. Results report the executed algorithm, version, exactness, actual result count as `effectiveK`, shortfall, distances and build ID when applicable. HNSW can return fewer matches within its breadth. Compare computes recall against the eligible Brute Force IDs and returns `missingIds`. An empty reference has null recall.

Read the experimental settings from `GET /collections` and `defaultGroups` from the selected collection. IVF-PQ returns `exact: false`, model and partition IDs, byte counts, probes, candidates, `rescored`, `reads`, `bytesRead` and cumulative `readFailures`. Trace replays report their additional bytes separately. A missing, stale or damaged original aborts the method without partial hits.

When a comparison includes one IVF-Flat and one IVF-PQ request, omit the flat `buildId` to use the compressed build's matching partition. For this pair, specifying `nprobe` on just one method applies it to both. Explicit build IDs, separate probe counts and multi-configuration sweeps keep their requested settings.

### Collection example

Run this Python 3 example against your local server. It creates a fresh 2D collection, inserts a batch, builds a KD-Tree and compares the two exact methods. The random name lets you run it again without replacing previous work. It leaves the new collection in memory.

```python
import json
from urllib.request import Request, urlopen
from uuid import uuid4

def post(path, data):
    request = Request("http://127.0.0.1:8080" + path,
                      data=json.dumps(data).encode(),
                      headers={"Content-Type": "application/json"})
    with urlopen(request, timeout=30) as response:
        return json.load(response)

def version(view):
    return {key: view[key] for key in ("instanceId", "revision")}

collection = post("/collections", {
    "name": "points-" + uuid4().hex[:8], "dimension": 2,
    "source": "numeric", "metric": "euclidean"
})
base = "/collections/" + collection["collectionId"]
current = post(base + "/vectors", {
    **version(collection),
    "records": [{"vector": v} for v in [[1, 0], [3, 0], [1, 1]]]
})
tree = post(base + "/indexes", {
    **version(current), "type": "kdtree", "metric": "euclidean"
})
assert tree["state"] == "Ready", tree
comparison = post(base + "/compare", {
    **version(current), "vector": [1, 0], "k": 3,
    "methods": [{"algorithm": "bruteforce"},
                {"algorithm": "kdtree", "buildId": tree["buildId"]}]
})
for row in comparison["methods"]:
    assert row["status"] == "ok", row
    ids = [hit["id"] for hit in row["results"]]
    print(row["algorithm"], ids, row["recall"])
    assert ids == [1, 3, 2] and row["recall"] == 1
```

The insert advances the revision. Building an index leaves that revision unchanged. To query from the first record and omit the self-match, replace `"vector": [1, 0], "k": 3` with `"sourceId": 1, "excludeId": 1, "k": 2` and expect IDs `[3, 2]`.

### Snapshot format v1

The [independent fixture](../tests/snapshot_api.py) encodes little-endian unsigned integers and IEEE 754 float32 coordinates. Strings have a uint32 byte length followed by UTF-8 bytes. The file starts with `GVDB`, then three uint32 values for the format version, payload byte count and CRC-32 of the payload.

| Payload section | Fields in order |
| --- | --- |
| Collection | uint64 revision, ID, name, source, metric, uint32 dimension and highest issued ID, uint64 last insertion position, uint32 active count |
| Each active record | uint32 ID, uint64 insertion position, metadata, category, one float32 per dimension |
| Index recipes | uint32 count, then each type and metric followed by six uint32 fields for M, construction breadth, seed, list count, IVF sampling limit and iteration limit |
| Extra fields per `ivfpq` recipe | Three uint32 values immediately after the common fields for model format, group count and disk flag (0 or 1). Reopening retrains the codebooks and recreates any temporary files. |

The snapshot includes ready and building recipes for the saved revision. Training uses the saved vectors and seed. Limits are 256 MiB per file, 1 MiB per text field, 1,000,000 records, 65,536 dimensions and 64 recipes. Exceeding a limit fails the operation and preserves the previous save.

### Opening older snapshots

Keep an untouched backup. Open a copy in a separate snapshot directory. The reader validates the fixed 16-byte extension of an older Vamana recipe and skips those settings. The page shows the skipped names returned by `POST /snapshots/open` in `skippedIndexes`. Supported indexes rebuild from the original vectors. Opening leaves the file unchanged. Saving again writes only supported settings.

Version 1 has no length field for an entire index recipe. If the reader encounters an unknown layout it rejects the file before replacing the active collection. To recover a valid older file, use the [record exporter](../tools/export_records.cpp) with headers from the version that created it. For example, run these commands from the project root in PowerShell, using a separate checkout for the compatible version.

```powershell
$reader = Read-Host 'Folder containing snapshots.h from the compatible version'
$copy = Read-Host 'Full path to the copy with its original .gvdb filename'
$output = Read-Host 'New recovery directory'
New-Item -ItemType Directory -Path bin -Force | Out-Null
g++ -std=c++17 -I "$reader" tools/export_records.cpp -o bin/export_records.exe
if ($LASTEXITCODE -eq 0) { .\bin\export_records.exe "$copy" "$output" }
```

The exporter creates a new snapshot without index settings and refuses to overwrite existing files. If the compatible reader also rejects the file, use a known good backup. After a successful export, start a fresh local server with `VECTORDB_SNAPSHOT_DIR` set to the recovery directory. Open the new snapshot and compare `GET /collections/{id}/vectors` against the compatible server's response. Verify IDs, positions, full coordinates, metadata, categories and `highestId`, including any deleted IDs above the largest live ID. Rebuild the indexes you need.

### Collection writes and index state

Each successful batch, replacement or delete advances the revision once. Explicit positive IDs must exceed the previous high-water mark. Automatic IDs follow any explicit IDs reserved in that batch. Inputs must fit finite float32 coordinates at the declared dimension. Cosine rejects zero vectors, including during builds on data originally stored with another metric.

Build requests wait for completion while other clients can read status and publish changes. Only a validated build matching the current instance and revision can become Ready. A failed build reports a message. An earlier compatible build stays usable. Queries without a build ID select the latest ready match for the algorithm and metric. In Collections, Search and Compare send the HNSW build ID matching the displayed metric, M, construction breadth and seed. If the settings need a new build, select **Build index**. Changing only `efSearch` reuses the graph.

Invalid input returns 400, missing resources 404 and stale versions, duplicate names or unavailable builds 409. Errors include `code`, `field` and `message`. Compare keeps successful rows and reports missing builds per method. See [the executable API examples](../tests/collection_api.py).

## Document retrieval and answers

| Method | Endpoint | Body | Description |
|---|---|---|---|
| `POST` | `/doc/insert` | `{"title":"...","text":"..."}` | Embed and store document |
| `POST` | `/doc/reindex` | `instanceId`, `revision`, `documentId`, `contextMode` | Rebuild one local document (local job routes only) |
| `GET` or `DELETE` | `/doc/reindex/{jobId}` | Same session header as the job | Check progress or request cancellation |
| `GET` | `/doc/list` | — | List stored chunks, or use `?details=1` for versions, parent IDs and offsets |
| `GET` | `/doc/source/{id}?instanceId=...&revision=...` | — | Read the original passage by chunk ID |
| `DELETE` | `/doc/delete/:id` | — | Delete document chunk |
| `POST` | `/doc/indexes` | `instanceId`, `revision`, `type: "ivfflat"`, `nlist` | Build a cosine index on the current document embeddings |
| `POST` | `/doc/search` | `{"question":"...","k":3}` | Retrieve chunk IDs, titles and distances without generating an answer |
| `POST` | `/doc/ask` | `{"question":"...","k":3}` | RAG: retrieve + generate |
| `GET` | `/status` | — | Provider availability and model info |

For document metadata, send a string `category` with an insert or use `GET /doc/list?details=1`. The detailed insert returns the parent `documentId` and ordered `passages`. The first chunk ID identifies the parent for its lifetime. Ordinals start at zero. The half-open range `[startByte, endByte)` addresses the original UTF-8 text. The legacy indexing and generation inputs use normalized whitespace for multi-chunk documents.

### Search context

In **Documents**, choose **Search context** before inserting. To change an existing local document, select its title and ID and click **Reindex**. Choosing a different template alone leaves the stored index unchanged. Expand a stored chunk to see its search prefix separately from the source preview.

- `contextMode: "none"` is the default. Existing requests keep their inputs and responses.
- `contextMode: "metadata"` adds the title and the Markdown heading active at the chunk start. An optional `heading` supplies a section when the text has none.
- `contextMode: "generated"` asks the configured local CPU generator for one description per uncached chunk. Set `$env:VECTORDB_CONTEXT_WINDOW = '4096'` before starting the server to opt in with a 4,096-token window. Leave it unset to disable generation for indexing. The hosted demo supports original text and metadata only.

Generated indexing uses the existing loopback Ollama endpoint. It requires a local byte-level BPE model with a verifiable digest, tokenizer, CPU placement and context limit. The raw prompt reserves 64 output tokens and uses a conservative UTF-8 byte bound for input. This can select a shorter excerpt than an exact token count would allow. A labeled excerpt always contains the entire target or indexing fails. The response reports the actual token counts and source coverage. A published description can be reused only on its original live span with the same source revision, template, window and model revision.

Read `demo.documents` from `GET /items?versioned=1` for available `contextModes`, `contextTemplates` and `canReindex`. Pass an advertised `templateVersion` for generated mode. Generation errors leave the previous view intact unless you explicitly request `contextFallback: "metadata"`. That option uses a title prefix for failed chunks and reports their `fallbackIds`. Detailed writes include `indexingMs`, `generationCalls`, `embeddingCalls` and per-passage details. Only retrieval uses the prefix. Source links and Ask AI use the original passage.

Reindex with the current list's instance and revision. The default response waits for the commit. For background work, send `"async":true` and a random 32-character lowercase hex `X-VectorDB-Session` header. Poll the returned job ID with that header. HTTP 202 means work is pending. DELETE requests cancellation between calls. The local worker keeps the latest job only. A conflict returns 409. Failed and cancelled batches leave both indexes intact. A successful commit invalidates the prior IVF-Flat build.

Reindex preserves live chunk IDs and skips deleted chunks. API clients can also supply an edited `title`, `heading` or `text`. Replacing the text assigns new chunk IDs under the same parent.

### Retrieval and answers

Send `filter` with `/doc/search` or `/doc/ask` to get detailed results. For example, `{"category":"ops","documentIds":[7]}` limits ranking to document 7 in that category. An empty ID array selects zero documents. Use `filter: {}` for all documents. All modes apply filters before ranking. Include the list's `instanceId` and `revision` to require that view. To read a passage, use `GET /doc/source/{id}?instanceId=...&revision=...` with the chunk ID and both version fields. A stale view returns 409 and a missing chunk returns 404.

Both routes accept the same search options. Questions are limited to 2,000 UTF-8 bytes.

```json
{"question":"Where are planning meetings held?","retrieval":"hybrid","lexicalMethod":"tfidf","denseAlgorithm":"bruteforce","k":3}
```

- Set `retrieval` to `dense`, `bm25`, `tfidf` or `hybrid`. Specifying only `denseAlgorithm` selects enhanced dense search. Omitting the new options keeps the classic routing, cutoff and response format. Enhanced requests require an integer `k` from 1 to 5 and default to 3.
- For dense and hybrid requests, set `denseAlgorithm` to `bruteforce`, `hnsw` or `ivfflat`. Automatic routing uses Brute Force below ten live chunks and HNSW otherwise. Classic requests with a category or document ID filter always scan. Classic retrieval drops distances above 0.7. Enhanced retrieval has no such cutoff. BM25 and TF-IDF reject `denseAlgorithm`, `buildId` and `nprobe`. The detailed list reports IVF-Flat readiness, list count, default probes and `buildId`. Pass the returned build ID to pin a build and choose `nprobe` from 1 through `nlist`. Invalid combinations return 400, unavailable or stale builds return 409, and provider failures return 503.
- Both keyword methods tokenize runs of ASCII letters and digits, lowercase letters and count each query term once. Only eligible live chunks contribute to the statistics. Equal scores favor the lower chunk ID. Unmatched queries return no keyword hits.
- BM25 uses `k1 = 1.2` and `b = 0.75`. For each matching query term, multiply `ln(1 + (N - df + 0.5) / (df + 0.5))` by `2.2 × tf / (tf + 1.2 × (0.25 + 0.75 × length / averageLength))` and sum the contributions. Here `tf` counts occurrences in this passage, `df` counts eligible passages containing the term and `N` counts all eligible passages. Lengths count tokens.
- TF-IDF uses `1 + ln((N + 1) / (df + 1))` for each known query term, where N counts eligible chunks and df counts those containing the term. Passage weights multiply this value by the term count. Cosine normalization includes every term in the passage.
- Only hybrid requests accept `lexicalMethod`. Use `bm25` (default) or `tfidf` on either route. Other values and combinations return 400. The hybrid entry in `demo.documents.retrievalModes` advertises `lexicalMethods` in default-first order.
- Hybrid embeds the question once and takes up to `min(eligibleCount, max(20, 3*k))` candidates per branch from the same filtered revision. It sums `1/(60+rank)` once per branch per chunk and breaks ties by ascending chunk ID. The response echoes `lexicalMethod`, uses it alongside `dense` in `comparison` and keeps each passage's `fusedRank` even when reranking is off. An empty keyword list preserves dense order.
- Enhanced contexts include `rank`, `denseRank`, `denseScore` (unrounded distance), `bm25Rank`, `bm25Score`, `tfidfRank`, `tfidfScore`, `matchedTerms` and `rrfScore`. Missing ranks and scores are null, as is `distance` on a keyword-only hit. Hybrid returns each branch's top IDs in `comparison`. A successful branch can have zero matches. A failed branch fails the request.

### Answers from documents

Send `answerMode` only to `POST /doc/ask`. Omitting it keeps the general prompt. The website reads the available modes from `demo.documents.answerModes`. Grounded requests use enhanced dense retrieval by default and also accept the filters, indexing and reranking options above.

```json
{"question":"Which room hosts the planning meetings?","answerMode":"grounded","retrieval":"hybrid","k":3}
```

On `status: "ok"`, `answer` is one original sentence. Its entry in `citations` carries the numeric `label`, `documentId`, `chunkId`, exact `quote` and half-open UTF-8 byte range in the parent document. Match the label to a returned context and use the response's instance and revision to open that chunk. Subtract the chunk's `startByte` before slicing its bytes locally.

Only the top k results can supply the answer. The server also checks competing sentences in the filtered retrieval shortlist, including those outside the displayed results. It screens for qualifications and embedded instructions, then asks the same CPU model to extract the requested value from each candidate without seeing its initial choice. The selected sentence must contain the value. Disagreement or an invalid review blocks the answer. This adds model calls and does not verify facts outside the retrieved text.

- `insufficient_evidence` returns an empty answer and no citations. The model cannot fill gaps from general knowledge.
- `source_only` returns passages when the model budget or output cannot be verified. Every selection and review measures the templated prompt with a discarded one-token request and reserves 96 of 2,048 tokens for output. The selection prompt can drop whole lower-overlap sentences while keeping the original labels. Review inputs together have a 2,048-token budget. The response reports token counts for selection and each entry in `reviews`. The hosted gateway separately limits prompts to 32,000 characters.
- HTTP 409 means the sources changed. HTTP 503 means a required service failed.

The hosted path needs the updated gateway and CPU model image to report token counts. For local verification with installed Ollama models and the [reranker environment](setup.md#optional-local-cpu-reranking), run `& $python tests/grounded_cpu.py .\bin\db.exe`. With Playwright and Chrome installed, run `python tests/grounded_browser.py .\bin\db.exe --channel chrome --scorer-python $python` to exercise the real UI and models. The regular API and browser suites use loopback doubles.
