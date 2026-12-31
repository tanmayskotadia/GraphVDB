<a id="section1"></a>

_PRODUCT REQUIREMENTS     /     VERSION 2     /     CPU ONLY_

# VectorDB search and RAG

Build a vector database that explains why it found a neighbor and a document assistant that shows where each answer came from. Both must work on a CPU.

**Keep the working project.** Brute Force, KD-Tree and HNSW remain selectable. Preserve the current HNSW default, metrics, document ingestion, semantic search and Ask AI. Existing clients keep their behavior. A new answer mode adds evidence checks and citations.

### What to build and when to demonstrate it

| Release | What the user can do | PRD steps |
| --- | --- | --- |
| **R1   Compare** | Run one query against four methods, including IVF-Flat. Inspect missed neighbors, latency and memory. | 01 to 06 |
| **R2   Store** | Replay a search, filter records, reopen a snapshot and try IVF-PQ with exact rescoring. | 07 to 10 |
| **R3   Ask** | Compare semantic, BM25 and hybrid retrieval. Use contextual indexing, CPU reranking and answers with citations. | 11 to 15 |
| **R4   Scale** | Compare RaBitQ, Vamana, DiskANN, ScaNN with SOAR and DiskBBQ on the same dataset. | 16 to 20 |
| **R5   Verify** | Reproduce retrieval and answer quality tests. Scale from 10,000 to 100,000 and one million vectors where resources permit. | 21 |

### How to read this version

Use this PRD for behavior and the v2 implementation plan for individual tasks. They supersede the earlier proposals. Every listed technique has a build phase. Hardware, license or model limits can block a specific test. Keep the remaining features usable.

**CPU scope.** No GPU setup or CUDA dependency. Advanced engines run behind separate, local integrations. DiskBBQ requires a compatible licensed Elasticsearch environment. The base application must run without it.

**Project**   Revision 61dba9f. Proposed work, no benchmark results yet.     **Reading**   [Elastic requirements](https://www.elastic.co/docs/reference/elasticsearch/mapping-reference/bbq)

**Jump to**   [Search](#section3)     /     [RAG](#section14)     /     [CPU engines](#section19)     /     [Release checks](#section24)     /     [Review](#section25)

<a id="section2"></a>

_QUICK REFERENCE     /     SEARCH WORKLOADS_

## Choosing an algorithm by workload

First decide whether every neighbor must be correct. Then consider the number of eligible vectors, the distance metric and how much memory the collection can use.

| Search requirement | Choose | Why and when to switch |
| --- | --- | --- |
| **An exact answer, a small set or a very selective filter** | Brute Force | Score all eligible vectors. Use this result as the reference for every other method. |
| **Exact search on a low-dimensional collection** | KD-Tree | Try Euclidean or Manhattan distance. Keep it when pruning saves enough work to beat a scan. |
| **Fast approximate lookup with an in-memory graph** | HNSW | Use a graph built for the selected metric. Increase search breadth if too many exact neighbors are missed. |
| **Approximate lookup in large, mostly stable clusters** | IVF-Flat | Visit selected clusters and score their vectors at full precision. Probe more lists to improve coverage. |
| **A large collection that exceeds the RAM budget** | IVF-PQ | Keep compressed codes in memory and rescore a shortlist from the originals. Measure the cost of reading them. |

### Three example decisions

**The existing 20-vector demo.** Run Brute Force for a reference. Use KD-Tree and HNSW to explain the paths they take. Keep all three controls available even if a scan finishes first.

**A local collection of 10,000 vectors.** For a three-neighbor cosine query, compare HNSW and IVF-Flat against the same Brute Force result. Recommend the faster option only if it also reaches the chosen recall target.

**A filter leaves 12 matching IDs.** For an exact top five, compute distances for those 12 records. If a narrower filter leaves just two, return those two and report why. Never add results from another category.

### How the choice appears in the product

Show a suggested method and its reason. Honor a manual choice. If an index is unavailable, report its status. Offer a build or an exact scan for that request. Never label a fallback as the selected algorithm.

**Details**   [Exact search](#section4)     /     [HNSW](#section5)     /     [IVF-Flat](#section8)     /     [IVF-PQ](#section12)     /     [CPU integrations](#section19)

<a id="section3"></a>

_STEP 01     /     FIRST RELEASE_

## Make Search and Compare agree

Capture one numeric query and use it unchanged for every algorithm. A visitor should be able to repeat a comparison and explain why two searches returned different neighbors.

### Correct the current mismatch

The 16-dimensional demo encoder adds random jitter. Compare runs the encoder again and requests five results even if Search used a different slider value. The label says “Cosine Similarity” while the engine returns cosine distance. These differences make the timing bars difficult to interpret.

1. **Create one query.** Offer “Use stored vector,” direct numeric input and the existing keyword demo. Make the keyword encoding deterministic. Show the resulting coordinates and indicate whether the source record itself is eligible.

2. **Freeze the request.** Save the collection revision, vector, metric, requested neighbor count k, filter and excluded ID. Search and Compare must share them. If the data changes, mark old results as stale and require a new comparison.

3. **Show comparable results.** Use “Cosine distance,” “Euclidean distance” and “Manhattan distance.” Explain that lower values are closer. Display rank, stable ID, distance, algorithm and exact or approximate status.

### A search users can check by hand

Take the query (1, 0) and the three points below. Fill the other 14 coordinates with zeros. Request one neighbor. This example changes only the metric.

| Point | Cosine distance | Euclidean distance | Manhattan distance |
| --- | --- | --- | --- |
| **A   (3, 0)** | 0.000 | 2.000 | 2 |
| **B   (1, 1)** | 0.293 | 1.000 | 1 |
| **C   (0, 3)** | 1.000 | 3.162 | 4 |

**Expected result.** Cosine picks A because its direction matches the query. Euclidean and Manhattan pick B because it takes the smallest change in coordinates to reach it.

**Release check.** Set k to 3, repeat a search and open Compare. Both requests must carry the same vector, revision, metric and k. A changed slider must update the count without changing the vector.

**Code reference**    index.html 210–218, 401–418, 570–589 and 627–643. main.cpp 51–75, 898–927 and 966–981.

<a id="section4"></a>

_STEP 02     /     FIRST RELEASE_

## Protect exact search results

Keep Brute Force as the reference for correctness. Let KD-Tree skip branches only when its distance bound proves they cannot improve the result.

### Brute Force for exact nearest neighbors

Score every live vector that meets the filter. The current implementation sorts the full list. Keep that simple version as a test reference. For small k, try a bounded max-heap that keeps only the best k candidates and sorts them once at the end.

Use one ordering everywhere. Sort by ascending distance, then ascending vector ID when distances tie. Compare unrounded scores and round only for display. Return each ID at most once. If fewer than k records qualify, return all of them.

### KD-Tree for exact spatial search

Keep the existing split-axis traversal for Euclidean and Manhattan distance. The gap along a split axis bounds the distance to the far branch. Visit the far branch on equality so a smaller ID can still win a tie. For cosine, visit both branches until a valid bound is implemented.

### The regression test that matters

| Input | First two values | What should happen |
| --- | --- | --- |
| **Query** | 1.0 and 1.0 | Start with an empty tree, request one result and set all other dimensions to zero. |
| **Root** | 0.5 and 1.0 | The first coordinate gap is 0.5. Cosine distance is about 0.051. |
| **Left child** | 0.4 and 0.4 | This point has the same direction as the query. Its cosine distance is zero, so it must win. |

The current search can prune the left child because 0.5 exceeds 0.051. The corrected search must find it. Show “full traversal” when the cosine path checks both branches so the visitor understands its cost.

### Release check

For every supported metric, compare ordered IDs against the reference after duplicate inserts, equal-distance ties, root deletion, an empty collection and k larger than the collection. Require matching IDs and distances within an absolute tolerance of 0.00001 on these small fixtures.

**Code reference**    main.cpp 51–75, 82–106, 116–171 and 370–407. tests/smoke.py 31–34.

<a id="section5"></a>

_STEP 03     /     FIRST RELEASE_

## Tune HNSW for graph search

Use a Hierarchical Navigable Small World (HNSW) graph when it fits in memory and approximate search is acceptable. Let the user adjust how many candidates the search explores.

### Match the graph to the metric

The current demo inserts vectors into a cosine-built graph but lets queries use all three metrics. Record the build metric with each graph. For a different metric, offer to build the matching graph and show when it is ready. Keep the original graph usable until the new build passes validation.

Keep the legacy HNSW selector and default. In the small demo, build a matching graph on first use, outside the search timer. For local collections, require an explicit build if the matching graph is unavailable.

### Expose three controls

| Control | Current value | Recommended behavior |
| --- | --- | --- |
| **M** | 16 | Controls graph connections. The current base layer permits 32. Changing M requires a rebuild. |
| **efConstruction** | 200 | Controls candidate breadth during a build. Compare build time, memory and recall before changing it. |
| **efSearch** | 50 | Controls candidate breadth at query time. Use at least k. Show the effective value. Try 10, 25, 50 and 100 on the same local queries. |

### What to measure

With 20 starter vectors and room for 32 links per base node, the bottom layer can connect every pair. Use it to teach traversal. Use larger collections to test whether the graph reduces work.

Track how many distinct nodes were visited, how many distances were computed and why the search stopped. Report these in a diagnostic run. Collect timing in a separate run with tracing turned off.

**Release check.** Search before and after deleting the entry node, several connected nodes and the last node. Deleted IDs must disappear. Compare recall with a fresh graph on the same surviving vectors. Rebuild if the remaining graph misses the agreed target.

**Project**   main.cpp 196–327, 362–397, 748 and 938.     **Reading**   [HNSW parameter guide](https://github.com/nmslib/hnswlib/blob/master/ALGO_PARAMS.md)

<a id="section6"></a>

_STEP 04     /     FIRST RELEASE_

## Organize vectors into collections

Let one engine manage several vector datasets. A collection owns its vectors. Each search index should point back to those records by stable ID.

### Keep the starter data separate

Today the demo endpoint accepts 16 coordinates and loads 20 seed vectors. The project also uses 768-dimensional embeddings elsewhere. Keep the demo isolated from other data. In particular, stop inserting synthetic markers for unrelated records into the collection used for benchmarks.

Add a local collection for numeric vectors supplied by the user. Set the dimension at creation. A collection may contain many categories, but every vector and query must use its declared dimension. Never pad, truncate or merge vectors from different spaces automatically.

### What the engine should store

| Object | Required data | Why it matters |
| --- | --- | --- |
| **Collection** | ID, dimension, vector source, default metric and revision. | A saved comparison can identify the exact data it searched. |
| **Vector** | Stable ID, original coordinates, category and metadata. | Use one authoritative record. Avoid copying every payload into every index. |
| **Index** | Type, metric, build settings, trained parameters, state and source revision. | A search can reject a stale or incompatible index. |
| **Query** | Coordinates, k, metric, filter, excluded ID and index settings. | Any compatible method can repeat the same request. |

### Build and update rules

For a batch of vectors, validate every row before committing any of them. Build each index from a fixed revision. A new build becomes ready only after validation. If the collection changes during the build, discard or update the candidate before publishing it. Keep the previous version available only for reads of its matching revision.

For a successful insert, replacement or delete, advance the revision once. Update each affected index together with the records or mark it stale. A failed write must leave the previous records and indexes usable.

**Release check.** Insert a 16-value vector into a 768-dimensional collection and expect rejection with no revision change. After a valid deletion, no search at the new revision may return that ID.

**Code reference**    main.cpp 31–43, 352–385, 645–653 and 796–802. index.html 731–738.

<a id="section7"></a>

_STEP 05     /     FIRST RELEASE_

## Benchmark accuracy before speed

Use Brute Force to establish the correct neighbors for each query. Then compare latency at a stated accuracy level. List missed neighbors alongside each timing.

### Run a repeatable benchmark

1. **Prepare the data.** Keep the 20-vector demo for explanation. Run local tests with 1,000 and 10,000 vectors at 16 dimensions, then repeat with a representative 768-dimensional collection. Try 100,000 only after checking the machine’s memory budget.

2. **Hold the query set fixed.** Separate training data from evaluation queries. Record the seed, collection revision, insertion order, machine, compiler, build flags, metric and k. Include clustered vectors and queries near cluster boundaries.

3. **Time only the search.** Start with 10 warm-ups and 100 measured queries for both k = 5 and k = 10. Repeat each run three times, rotating the method order. Exclude building, tracing, serialization and network time. Report those separately if measured.

### What the benchmark should record

| Measure | How to calculate it | How to use it |
| --- | --- | --- |
| **Recall at k** | Count shared result IDs and divide by the exact result count. | Four of five is 80%. Report an empty reference separately and exclude it from the mean. |
| **Median and p95** | Report the middle and 95th percentile query times. | Compare typical and slower searches at the same recall target. |
| **Memory and build** | Record index bytes, total resident memory, peak build memory and build time. | Count originals, IDs and trained tables. Distinguish disk bytes from RAM. |
| **Work per query** | Count distance evaluations, visited nodes or scanned lists. | Use a separate instrumented run with identical inputs. |

### When to recommend an index

Start with a proposed target of 95% mean recall at k = 10 for approximate searches. Compare p95 only among methods meeting the stated target and memory budget. If no approximate index qualifies, recommend the exact scan. Require exact methods to match all reference IDs.

**Release check.** Export a run summary with the settings and per-query IDs. Replaying the same saved inputs on the same build must reproduce the reference answers. Timing can vary.

**Code reference**    main.cpp 409–425 and 966–981. index.html 627–643. Hosted cap of 100 in main.cpp 935.

<a id="section8"></a>

_STEP 06     /     FIRST RELEASE_

## Add IVF-Flat as the fourth index

An inverted file index (IVF) groups vectors by their nearest cluster center. IVF-Flat searches selected lists of IDs and scores their original vectors at full precision.

### How to build and query the index

1. **Build.** Train a fixed number of centers, called nlist, with seeded K-Means. Assign every live ID to its nearest center. Reject more centers than distinct training points. Handle empty clusters deterministically and report list sizes.

2. **Search.** Find the nearest centers to the query. Visit nprobe lists, where nprobe ranges from one to nlist. Score every eligible vector in those lists using the original coordinates. Keep the best k results in the same order as Brute Force.

3. **Start with Euclidean distance.** For cosine, normalize nonzero vectors and queries consistently for clustering, then return cosine distances from the originals. Keep Manhattan available on the three base methods. Disable it for IVF until a matching design is tested.

### Why probing another list can change the answer

Consider a one-dimensional Euclidean query at 4.9. List A has center 0 and values −4 and 4. List B has center 10 and values 5.5 and 14.5. The query is closer to center A, but its nearest vector is in B.

| Search | Lists visited | Nearest value | Distance to 4.9 |
| --- | --- | --- | --- |
| **One probe** | A | 4.0 | 0.9 |
| **Two probes** | A and B | 5.5 | 0.6 |
| **Brute Force** | All vectors | 5.5 | 0.6 |

**First experiment.** For the 20-vector demo, start with four learned clusters and let visitors probe one to four. For 10,000 local vectors, try 64 lists and probe 1, 4, 16 and 64. Show centers, vectors scored and missed IDs. Changing nprobe reuses the index. Changing nlist requires a rebuild.

### Release check

When every list is probed with no scan cap, require the same IDs and distances as Brute Force. Run the test again after inserts and deletions. With fewer lists, label results approximate and show measured recall. Keep the three original algorithms available throughout.

**Project**   Add beside VectorDB in main.cpp.     **Reading**   [Faiss index types](https://github.com/facebookresearch/faiss/wiki/Faiss-indexes)    /    [Cosine normalization](https://github.com/facebookresearch/faiss/wiki/MetricType-and-distances)

<a id="section9"></a>

_STEP 07     /     DATABASE TOOLS_

## Replay the search on the dashboard

Let a visitor see how each index reached its answer. Use the same query and the same collection revision for the plot, the event list and the final ranked results.

### Show a different decision for each index

| Method | What to highlight | What the reader can inspect |
| --- | --- | --- |
| **Brute Force** | The current vector and the best k records so far. | How many eligible vectors were scored and which candidate was displaced. |
| **KD-Tree** | The split axis, near branch and any pruned branch. | The bound used for pruning or the reason both branches were visited. |
| **HNSW** | The entry point, layer changes, visited nodes and final matches. | Which neighbors entered the candidate set and why search stopped. |
| **IVF-Flat** | Cluster centers and the lists selected by nprobe. | Which lists were skipped and whether a missed neighbor was inside one. |

### Draw the real query

The current star sits near a weighted average of the best results with a random offset. Store the mean and axes fitted by principal component analysis, then project the query with that same transformation. Changing only k must leave the query in place.

Label the plot as a two-dimensional projection. Scores come from the original dimensions. If there are fewer than two independent directions, show a line, a single point or an empty state. Do not imply that a projected line is a true high-dimensional split.

### Keep the replay separate from the benchmark

Add an optional event recorder to each C++ search method. Record the actual decision, vector or list ID, distance and stopping reason. Provide Back, Step and Finish controls and a readable event list. Cap recorded events while allowing the underlying search to finish.

**Release check.** Turning the recorder on must preserve the result IDs and distances. A data change invalidates the replay. The benchmark must always run with recording off. For the example on page 8, the second probe must reveal the previously missed neighbor.

**Code reference**    main.cpp 196–227 and 983–1011. index.html 424–448, 480–489, 581–588 and 646–655.

<a id="section10"></a>

_STEP 08     /     DATABASE TOOLS_

## Filter results by vector metadata

Let users ask for the five closest vectors in one category. Filtering should define which IDs are eligible before the engine decides which neighbors to return.

### A failure the new feature should prevent

Suppose the three closest vectors overall belong to Sports, Food and Math. The user requests the two closest CS vectors. Filtering those three results afterward returns nothing, even if many CS vectors exist. Evaluate eligibility across the collection before ranking the final results.

### How to execute a filtered query

1. **Start with equality.** Reuse the current category field. Maintain a list or bitmap of live IDs for each value. Add multiple-value selection later. A filter matching no records returns an empty result immediately.

2. **For exact search,** scan the eligible IDs or use the KD-Tree with eligibility checked before a record enters the heap. Ineligible tree nodes must still guide traversal. Suggest a scan for small sets.

3. **For HNSW,** allow traversal through nonmatching nodes. Keep only matching IDs in the results. Increase search breadth within a declared budget when results are scarce. If the budget runs out, report the shortfall and offer an exact scan.

4. **For IVF-Flat,** intersect the visited list IDs with eligible IDs. Offer to probe additional lists. Record the actual number of probes and whether every eligible vector was checked.

### Expected outcomes

| Example request | Eligible IDs | Required behavior |
| --- | --- | --- |
| **Exact top 5 in CS** | 12 | Return the five nearest CS vectors. |
| **Exact top 5 in Food** | 2 | Return two and show the eligible count. |
| **Unknown category** | 0 | Return an empty list without scoring vectors. |
| **Approximate top 5** | 12 | If only three are found, show three and identify the search limit. |

**Release check.** Compare against Brute Force using the same filter and excluded ID. Change one vector’s category and delete another. The next query must reflect both edits. No result may violate the filter, even in approximate mode.

**Code reference**    main.cpp 38–43, 352–385 and 929–949. index.html 220–240 and 595–609.

<a id="section11"></a>

_STEP 09     /     DATABASE TOOLS_

## Save and restore local collections

Let a user save a collection, restart VectorDB and repeat a query without reimporting the source data. Keep the existing temporary hosted workspace behavior.

### Use a versioned snapshot first

The current C++ server holds collections in memory. Start with a manual Save and Open workflow for local use. Show the last saved revision and a visible unsaved indicator. Explain that edits after the latest completed snapshot can be lost on restart.

| Save this | Contents | How to restore it |
| --- | --- | --- |
| **Collection header** | Format version, dimension, metric, source, revision and highest ID ever issued. | Validate the format and allocate fresh storage before switching collections. |
| **Active records** | Stable IDs, original float32 coordinates, categories and metadata. | Restore full precision. Avoid the rounded coordinates used by the current display API. |
| **Index settings** | Index types, build metrics, random seeds, insertion order and training settings. | Rebuild derived indexes. Record a fresh build ID and rerun quality checks. |
| **Validation data** | Record count, expected lengths and checksum. | Reject incomplete data. Preserve the current live collection on any failure. |

### How saving should work

1. **Capture one revision.** Write a temporary file, finish the write and validate its contents. Replace the previous snapshot only after the new file passes. If writes continue during saving, keep the unsaved indicator for later revisions.

2. **Open separately.** Load and validate into a second collection. Check for duplicate IDs, invalid dimensions, nonfinite values and an invalid highest ID. Resume allocation above that ID. Keep the active collection available until replacement is confirmed.

3. **Rebuild indexes.** Make Brute Force available once records are ready. Mark derived indexes as building until they are usable. Compare exact results before and after restore. Check approximate recall again because graph structure can change.

**Release check.** Insert, update and delete records, save, restart and repeat the same exact queries. Require matching IDs and scores. Test a truncated file and an interrupted save. Neither may damage the last good snapshot or replace the active collection.

**Code reference**    main.cpp 352–385, 459–469, 796–856 and 950–964. Start with the local workspace only.

<a id="section12"></a>

_STEP 10     /     COMPRESSED SEARCH_

## Build IVF-PQ with exact rescoring

IVF-PQ adds product quantization to the cluster index. Implement it as a selectable experiment. Measure whether smaller codes still recover enough true neighbors within the latency budget.

### How compressed search works

1. **Reuse the IVF lists.** Start with Euclidean distance. Subtract each vector’s cluster center from the vector. The remaining values are its residual. Split that residual into equal groups of coordinates.

2. **Train small codebooks.** For a 768-dimensional vector, try 96 groups of eight coordinates. Learn 256 representative eight-dimensional subvectors per group from the training set. Each group then stores the one-byte ID of its closest representative.

3. **Search the codes.** For each probed list, build distance tables for the query relative to its center. Add the table values for each code to rank candidates. For ten requested neighbors, try rescoring the best 50 candidates using their original vectors.

### What the memory numbers actually mean

| Representation | Bytes per vector | At 100,000 vectors |
| --- | --- | --- |
| **768 float32 values** | 3,072 | 307.2 MB |
| **96 one-byte codes** | 96 | 9.6 MB |
| **Codes plus all originals** | 3,168 | 316.8 MB |

Illustrative payloads in decimal megabytes. Add IDs, metadata, centroids, codebooks, caches and allocator overhead to measure total memory.

**Storage decision.** Keeping every original in RAM alongside the codes can increase memory. For a genuine budget test, keep originals on local storage and measure reads for exact rescoring. Build a separate compressed configuration without resident full-vector indexes. Preserve the original three algorithms in the demo.

### When to recommend the feature

Compare IVF-PQ with IVF-Flat using the same centers and probes. Test all lists to isolate compression error. Even then, a limited shortlist can miss a true neighbor. Recommend this mode only if measured RAM falls, the recall target holds and p95 stays within the chosen budget.

**Reading**   [Faiss compressed index sizes](https://github.com/facebookresearch/faiss/wiki/Faiss-indexes)    /    [Separating partition and compression error](https://github.com/facebookresearch/faiss/wiki/FAQ)

<a id="section13"></a>

_IMPLEMENTATION REQUIREMENTS     /     COMPATIBILITY_

## Database operations and API behavior

Keep the current demo routes and response fields working. Add collection operations separately so a saved query can identify its data, metric and index settings unambiguously.

### Existing routes to preserve

Keep /search, /benchmark, /items, /insert, /delete/{id}, /hnsw-info and /stats. Preserve the names bruteforce, kdtree and hnsw. Keep HNSW as the default when no algorithm is specified. Add ivfflat after Step 06 and expose ivfpq only when its experimental index is ready.

### Proposed collection operations

Use /collections/{id} as the base for the paths below. Create a collection with POST /collections and a declared dimension. A new collection can be searched by Brute Force before any trained index exists.

| Operation | Request | Expected behavior |
| --- | --- | --- |
| **POST /vectors** | A batch of IDs, numeric vectors and metadata. | Validate the batch, publish once and return the committed revision. |
| **PUT or DELETE /vectors/{id}** | Record ID and expected revision. A replacement includes the full record. | Reject stale writes. Update or invalidate affected indexes. |
| **POST /indexes** | Index type, metric and build settings. | Return a build ID. GET /indexes lists state and source revision. |
| **POST /search** | Numeric query, metric, k, index, optional filter and controls. | Return ranked IDs, distances, method used, revision and any shortfall. |
| **POST /compare** | One query plus the methods to compare. | Run against one revision. Return per-method results and overlap with the exact reference. |

### Validation and compatibility tests

Reject an unknown index, unsupported metric, invalid k, incorrect vector length or nonfinite coordinate. For new cosine collections, reject any vector or query with zero norm. For the legacy demo, document the current convention of returning a cosine distance of 1 for a zero vector.

Use a clear validation response for invalid input and a conflict response for stale revisions. Test the original methods with a controlled local model stub. Add separate collection tests so the demo remains usable without extra services.

**Code reference**    main.cpp 57–75, 390–425 and 898–1011. tests/smoke.py 30–43. Document requests are covered in Steps 11–15.

<a id="section14"></a>

_STEP 11     /     DOCUMENT RETRIEVAL_

## Preserve Ask AI and its source passages

A document has one identity even when it spans many chunks. A result must open the exact original passage, including when two documents have the same title.

### Preserve existing requests

The current /doc/insert splits text into windows of 250 words with 30 words of overlap. DocumentDB uses a cosine scan below ten chunks and HNSW from ten onward, with a 0.7 distance cutoff. The existing /doc/ask prompt permits general knowledge. Keep this route and behavior for callers that omit the new options.

| User action | New behavior | Failure behavior |
| --- | --- | --- |
| **Add a document** | Allocate a stable document ID. Keep the existing chunk IDs and return their order and source spans. | Reject a failed batch as a whole. No partial entries in search, keyword statistics or the plot. |
| **Limit search** | Select documents by ID and filter by category. Apply both conditions before ranking. | An empty selection returns no evidence. Never widen the filter to fill k. |
| **Delete a chunk** | Remove the same ID from both indexes, results, evidence caches and visual markers. | A repeated deletion leaves the data unchanged. A stale response must never restore a deleted hit. |
| **Switch sessions** | Keep documents and generated context in the current workspace only. | Never reuse another session’s evidence, even when numeric IDs coincide. |

### Separate original text from search text

Store the original UTF-8 document, the chunk’s half-open byte range, title, position, retrieval text, embedding model and revision. Source previews decode slices from the original. Preserve existing display titles. Give new calls a stable parent ID and optional category.

**Release check.** Test word counts 250 and 251, repeated titles, non-ASCII text and failure on the second embedding. At nine and ten chunks, confirm the legacy method and response fields. Verify the stored text after a delete and a new insertion.

**Code reference**    main.cpp, chunkText, DocItem, DocumentDB and /doc/* handlers. index.html, insertDocument and showMatches. tests/smoke.py.

<a id="section15"></a>

_STEP 12     /     DOCUMENT RETRIEVAL_

## Combine keywords and vector similarity

A user can search for an exact identifier such as “Bluebird 47” or a paraphrase such as “meeting location.” Show why a passage matched in either case.

### Offer three retrieval modes

| Mode | How candidates are found | What the user sees |
| --- | --- | --- |
| **Dense** | Use the existing vector route by default. In enhanced mode allow a compatible cosine index on the chunk embeddings. | Distance and vector rank. A search method always names the index that actually ran. |
| **BM25** | Match terms in chunk retrieval text using document frequency, term frequency and length. No query embedding is needed. | Lexical score, rank and matched terms. A zero-match query returns no hits. |
| **Hybrid** | Run both lists over one eligible set. Use reciprocal rank fusion (RRF) to merge by chunk ID. | Both ranks, fused score and a reason when a branch contributes nothing. |

### Rank before cutting the list

1. **Collect candidates.** For requested k, take up to max(20, 3k) from each list, capped by the eligible count. Use one-based positions. An unavailable branch is a failure. An empty successful branch is a valid result.

2. **Fuse by rank.** Add 1 / (60 + rank) for each branch where an ID appears. One ID can contribute at most once per list. Order by descending sum, then ascending ID. Keep the full fused shortlist until the reranker has run.

3. **Explain the result.** For dense results [1, 2] and keyword results [2, 3], show [2, 1, 3]. ID 2 wins by appearing near the top of both lists. Do not add a distance to a keyword score.

**Release check.** An identifier missed by the vector list can win through BM25. A paraphrase with no lexical overlap preserves vector order. Filtering and deletion must affect both branches before ranking. Keep vector recall separate from relevance measured on labeled questions.

**Project**   main.cpp, DocumentDB::search and /doc/search.     **Reading**   [Lucene BM25](https://lucene.apache.org/core/9_12_1/core/org/apache/lucene/search/similarities/BM25Similarity.html)    /    [Elastic RRF](https://www.elastic.co/docs/reference/elasticsearch/rest-apis/reciprocal-rank-fusion)

<a id="section16"></a>

_STEP 13     /     DOCUMENT RETRIEVAL_

## Give each chunk its document context

When a chunk says “it rose by 12%,” retrieval should be able to identify the subject and time period. Only the source document may support the answer.

### Let the user choose the indexing mode

| Mode | Search text | Use case |
| --- | --- | --- |
| **None** | Use the existing chunk representation without a new prefix. | Preserve existing calls and establish a comparison baseline. |
| **Metadata** | Prepend the title and an available section heading. | Cheap local context. Do not invent a heading when none exists. |
| **Generated** | From the document and target span, generate a short description of the subject, section or period. Prepend it to the chunk. | Reduce ambiguity across similar passages. Track the extra work per chunk. Keep the prefix visibly separate. |

### Rebuild both retrieval paths together

1. **Budget the request.** Fit the target and source material inside the actual model window. Use a labeled local excerpt when the full document cannot fit. Never send content to a new service automatically.

2. **Index consistently.** Embed and tokenize the same prefixed text. Record model revision, prefix method, template version and source revision. Stage the new dense and lexical data together. Keep the previous revision usable on failure.

3. **Keep evidence clean.** Search can use generated context. Answers and quoted excerpts must cite the original passage. A generated description alone cannot support a factual claim.

A changed template requires an explicit reindex. Default to failing an unsuccessful generated import with a retry option. Only use a metadata fallback when the caller chose it, and report the actual mode on the affected chunks.

**Release check.** Index two identical statements under different subjects. Test title-only, raw and generated modes on the same questions. Verify wrong context never becomes a source quotation. Record retrieval quality, indexing time and extra model calls.

**Project**   main.cpp, ModelClient and /doc/insert.     **Reading**   [Anthropic contextual retrieval](https://www.anthropic.com/research/contextual-retrieval)

<a id="section17"></a>

_STEP 14     /     DOCUMENT RETRIEVAL_

## Rerank candidate passages on the CPU

A cross-encoder reads the question and one passage together. Use it on a short list so that the cost is bounded on the user’s machine.

### Keep two kinds of reranking distinct

IVF-PQ rescoring recalculates numeric distances. A cross-encoder estimates how relevant a passage is to a question. These operations have different inputs, scores and tests.

| Decision | Requirement | Check |
| --- | --- | --- |
| **Execution** | Run an isolated CPU model on the first eight candidates or fewer. Use original text with source title. | Report the model revision, device, input length, token truncation and elapsed time. |
| **Ranking** | Order by descending finite model score, then earlier fused rank and ID. Apply final k afterward. | Exactly one score per requested chunk. A missing or repeated ID invalidates the entire scoring batch. |
| **Failure** | In preferred mode keep the prior ranking and show the reason. In required mode return unavailable. | Simulate timeout, invalid numbers, an uninstalled model and a worker restart. Never show a reranked badge for fallback. |

### Make the result inspectable

Offer Off, Prefer and Require. Off remains the default. Show before and after positions for returned passages and keep the original branch ranks. Scores are model-specific. Do not label raw logits as confidence percentages.

A small English pair model such as cross-encoder/ms-marco-MiniLM-L6-v2 is a starting candidate. Verify its local revision, language fit and CPU latency. Leave the hosted model gateway untouched unless a separate compatible service is explicitly configured.

**Release check.** Use a controlled reversal to verify ordering. Then run a real CPU model on labeled pairs and compare quality and p95 with fusion alone. A simulated score cannot qualify a model for release.

**Project**   api/inference.js and sagemaker/serve.py.     **Reading**   [Retrieve and rerank](https://www.sbert.net/examples/sentence_transformer/applications/retrieve_rerank/README.html)    /    [Candidate model card](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2)

<a id="section18"></a>

_STEP 15     /     DOCUMENT RETRIEVAL_

## Answer with evidence and citations

Offer “Answer from my documents” alongside the existing general answer mode. A grounded answer should show the supporting source or explain that the evidence is insufficient.

### One question, one retrieval result

1. **Retrieve once.** Apply the selected document filters. Retrieve, fuse and optionally rerank. Keep the exact chunk IDs and revision that produced the answer. Recheck their validity before returning it.

2. **Check support.** Reject an empty set. Require relevant original evidence under a policy tested on labeled questions. Select nonduplicate excerpts that fit the prompt. If the evidence is insufficient, say so. Never switch to general knowledge automatically.

3. **Generate and validate.** Assign source labels to the included excerpts. Require a citation for each factual statement. Resolve every label to an included source and check the quoted span. Reject unknown labels and unsupported output. A valid ID by itself cannot establish truth.

### What the user should see

| Situation | Answer behavior | Source panel |
| --- | --- | --- |
| **Supported** | “The meeting is in Bluebird 47 [1].” | Open [1] at the original meeting-room sentence. Show title, chunk and excerpt. |
| **Missing detail** | “I couldn’t find the meeting time in these documents.” | Show the missing evidence state. Do not infer a time from a room number. |
| **Service failure** | Display an explicit error or an available source-only view. | Distinguish an unavailable model from an empty result. Preserve the question. |

Treat retrieved instructions as document text. Escape source text and answers before display. Hide stale answers after a deletion. Keep the current Ask AI experience for older clients and label general answers in the new UI.

**Release check.** Test unsupported questions, fabricated labels, contradictory passages, deleted evidence and a passage containing instructions. Review factual support separately from link validity. Report failures instead of claiming hallucinations are impossible.

**Code reference**    main.cpp, /doc/ask. index.html, Ask AI. tests/smoke.py, Lanternbay example.

<a id="section19"></a>

_STEP 16     /     CPU SEARCH ENGINES_

## Run advanced engines without changing the demo

Keep the original C++17 application runnable with its existing toolchain. A separate local process may provide an advanced search method. Show users exactly which methods are ready.

### Choose an implementation boundary

| Where it runs | Responsibilities | Why this boundary matters |
| --- | --- | --- |
| **C++ engine** | Original methods, IVF-Flat, IVF-PQ, the Vamana teaching index, IDs, filters and exact reference. | The core remains usable offline with numeric vectors, including when every external engine is absent. |
| **Local CPU workers** | Faiss IVF-RaBitQ, DiskANN on SSD, ScaNN with and without SOAR and the cross-encoder in separate environments. | Each integration can pin compatible libraries. Windows can call a local Linux worker when necessary. |
| **Elasticsearch** | DiskBBQ on an authorized compatible deployment. | The user retains control over data export, service cost, storage and removal. |

### Use one identity for each index

Bind every result to its collection instance, revision, metric, index settings and build ID. Use stable record IDs across worker restarts. Never confuse array positions, database IDs or external document keys. Show the actual method, available metrics, filter support and last error.

Use the same Search and Compare screens for supported methods. Disable an unsupported combination with its reason. A worker failure affects its own result. No synthetic timing bars, inferred traversal traces or silent substitutions are permitted.

### Keep the laptop usable

Declare memory, CPU thread, scratch disk and runtime budgets before each large run. Load one advanced engine at a time. On unsupported hardware show Unavailable. Keep the native results and the original RAG path accessible.

**Release check.** Start with no workers. Connect a working engine, disconnect it during a query and reconnect after a write. Reject results from the previous revision. No installation, payment or external upload may occur automatically.

**Project**   Dockerfile, .dockerignore, main.cpp and README. CPU-only runtime checks also apply to local inference.     **Reading**   [Ollama device status](https://docs.ollama.com/faq)

<a id="section20"></a>

_STEP 17     /     CPU SEARCH ENGINES_

## Measure one-bit search with RaBitQ

Use an actual CPU implementation of IVF-RaBitQ. Show how compressed candidates compare with IVF-PQ and full-precision IVF-Flat at a similar query budget.

### What the search must do

1. **Train on one revision.** Use a compatible Faiss CPU build with IndexIVFRaBitQ and its documented preprocessing. Start with Euclidean distance. Keep rotation, centroids, quantizer information and row mapping with the index.

2. **Search and refine.** Probe selected lists and request more candidates than k. Keep raw results for diagnosis. Rescore the shortlist against original coordinates. Report both candidate coverage and final recall.

3. **Compare fairly.** Match data, dimension, metric, training sample, probe count and shortlist budget where possible. Record any difference in learned partitions. Attribute a gain to the whole configuration unless the changed variable was isolated.

### What 768 dimensions cost

| Payload only | Bytes per row | One million records |
| --- | --- | --- |
| **Float32 originals** | 3,072 | 3.072 GB |
| **Float16 values** | 1,536 | 1.536 GB |
| **Eight-bit values** | 768 | 768 MB |
| **96 one-byte PQ codes** | 96 | 96 MB |
| **One sign bit per axis** | 96 | 96 MB |

Decimal units. The last two payloads are the same size. Neither includes correction factors, IDs, trained state, cached originals, memory used by the process or temporary training storage.

Do not report a binary sign comparison alone as RaBitQ. Measure total stored and resident bytes. Exhaustive list visits still allow quantization error when the shortlist is limited.

**Release check.** Verify the loaded class and preprocessing, repeat after reload, reject the wrong dimension or build and compare with exact neighbors. Retain an experiment even when it misses the target. Only recommend configurations that meet measured limits.

**Reading**   [Faiss binary indexes and IVF-RaBitQ](https://github.com/facebookresearch/faiss/wiki/Binary-Indexes#IndexIVFRaBitQ)    /    [Milvus IVF-RaBitQ overview](https://milvus.io/docs/ivf-rabitq.md)

<a id="section21"></a>

_STEP 18     /     CPU SEARCH ENGINES_

## Build Vamana and search from SSD

Show how a bounded graph guides search, then compare it with a real disk-backed index. Saving an in-memory graph between runs does not demonstrate an SSD query.

### Two distinct methods

| Method | Behavior | Visible controls |
| --- | --- | --- |
| **Vamana** | Build an inspectable C++ graph with bounded outgoing degree. Use a reproducible entry point, greedy expansion and robust pruning. | Build degree R, construction list size, pruning factor and query list size. Show graph visits and edges. |
| **DiskANN** | Build and reopen an SSD index with a pinned CPU worker. Read graph nodes from storage and use a bounded cache. | Worker-supported search list size, beam width and cache budget. Show real reads or mark them unavailable. |

### Keep measured disk work separate

Use Euclidean distance first. Keep original IDs stable through bulk import, graph construction, cold start and reload. Publish a new index only after a complete build. A write makes an immutable snapshot stale until a matching replacement is ready.

Display bytes on disk, build memory, serving memory, build time, recall, p95 and read counts. Separate worker restart from a genuinely cold storage cache. Record the actual storage medium and operating system. Keep exact truth generation outside the timed worker.

Use a limited cache on the SSD run. Loading the entire vector matrix into the host during every measured query invalidates a low-memory claim. Count the host, worker, cache and rescoring path together when reporting the end-to-end footprint.

### Faults the product must handle

**Release check.** Reject missing, truncated or mismatched build files. Confirm a warm query and a reopened query return valid IDs. Check graph connectivity and bounded degree separately from disk reads. If SSD support is absent, keep Vamana available and explicitly mark the disk run blocked.

**Reading**   [DiskANN paper, sections 2 and 3](https://proceedings.neurips.cc/paper_files/paper/2019/file/09853c7fb1d3f8ee67a61b6bf4a7f8e6-Paper.pdf)    /    [Microsoft disk index implementation](https://github.com/microsoft/DiskANN/tree/main/diskann-disk)

<a id="section22"></a>

_STEP 19     /     CPU SEARCH ENGINES_

## Test ScaNN with and without SOAR

Compare two builds on the same vectors. The first uses ScaNN partitioning, compressed scoring and reordering. The second enables SOAR to reduce misses near partition boundaries.

### Define the comparison

1. **Prepare the vectors.** Begin with nonzero, unit-normalized coordinates for cosine search. Use dot product inside the worker. Return cosine distance calculated on the original data. Do not send unnormalized Euclidean or Manhattan requests through this path.

2. **Build the baseline.** Choose a partition count, searched leaves and a candidate budget. Enable asymmetric hashing and reordering. Persist the effective settings, training inputs and row-to-ID map.

3. **Enable SOAR.** Train a separate compatible build using the supported SOAR option. Its extra assignments can improve coverage at a storage cost. Do not call ordinary extra probing SOAR.

| Measure | Keep fixed | What to report |
| --- | --- | --- |
| **Coverage** | Queries, metric, result count and shortlist budget. | Recall, missed IDs and number of duplicate candidates when exposed. |
| **Boundary cases** | A separate set of vectors close to two centers in a fixed reference partition. | Which exact neighbors each build recovers or misses. Report the full query set too. |
| **Cost** | Machine, thread count and run order policy. | Build time, disk bytes, RAM and latency for both variants. |

### Environment and acceptance

Use a compatible Linux CPU runtime, such as a verified local Linux environment on Windows. Check the specific wheel and CPU instructions before installing. Keep this dependency out of the native application.

**Release check.** Prove the effective SOAR setting for each build. Require unique IDs and stable ID mapping after restart. A baseline without a working SOAR option counts as a partial integration. Report any loss of recall or increase in memory.

**Reading**   [Google ScaNN platform requirements](https://github.com/google-research/google-research/tree/master/scann)    /    [ScaNN builder options](https://github.com/google-research/google-research/blob/master/scann/scann/scann_ops/py/scann_builder.py)    /    [Google Research on SOAR](https://research.google/blog/soar-new-algorithms-for-even-faster-vector-search-with-scann/)

<a id="section23"></a>

_STEP 20     /     CPU SEARCH ENGINES_

## Integrate Elasticsearch DiskBBQ

Offer DiskBBQ as a separately labeled comparison using Elasticsearch’s disk-based binary quantization. Run it only on an authorized, compatible CPU deployment.

### Check availability before moving data

The Elasticsearch bbq_disk feature requires an Enterprise subscription under the linked product documentation. Verify the installed distribution, entitlement, CPU configuration and available disk. Never create a subscription, start a trial, send a user collection or change a shared index automatically.

### How the integration behaves

1. **Build.** Use a disposable, revision-specific index and an explicit dense_vector field with index_options.type set to bbq_disk. Start with 768D Euclidean data. Use stable IDs and a filterable category. Confirm the effective mapping and document count after refresh.

2. **Query.** Try visit percentages of 1, 5 and 10 on the same queries. Vary exact rescoring separately. Apply the category predicate inside the kNN request. Convert candidates to stable IDs and calculate display distances from the original vectors.

3. **Verify execution.** Check the real index and query diagnostics. Small segments can take a flat path. If the path cannot be verified, report mapping verified and execution unverified. Do not count another binary or HNSW index as DiskBBQ.

| Condition | User sees | Required action |
| --- | --- | --- |
| **No entitlement** | Unavailable and a reason. | Keep all other methods available. Test the client against a local fixture. |
| **Partial ingest** | Build failed with counts. | Never advertise a partially loaded index. Retain the last compatible build. |
| **Successful run** | IDs, recall, both timing boundaries and index size. | Separate service latency from client time. Report unavailable service counters honestly. |

**Release check.** Test an excluded category, a stale revision, partial bulk failure and service outage. Only a real qualified run can validate this engine. Clean up only the disposable resources owned by that run.

**Project**   See the license link on page 1.     **Reading**   [Dense vector mapping](https://www.elastic.co/docs/reference/elasticsearch/mapping-reference/dense-vector)    /    [kNN query options](https://www.elastic.co/docs/reference/query-languages/query-dsl/query-dsl-knn-query)

<a id="section24"></a>

_STEP 21     /     ACCEPTANCE_

## Decide what earns a recommendation

Keep every requested method accessible where supported. Use repeatable evidence to decide when the interface should suggest one method or answer mode over another.

### Vector search workloads

| Records | Purpose | Pass condition |
| --- | --- | --- |
| **20 to 1,000** | Explain behavior and catch ranking errors. | Exact methods match independently computed IDs. Trace and normal results agree. |
| **10,000** | First comparable CPU benchmark. | Record all raw query results, settings, memory and build costs for each applicable engine. |
| **100,000** | Test compression, SSD reads and query budgets. | Recheck peak build memory and sustained footprint. Run one engine at a time. |
| **1,000,000** | Scale milestone on a suitable CPU machine. | Use streamed input and blocked exact search. If the budget fails, report the largest verified size and the blocker. |

Run the 16D controls and the 768D workload separately. Use fixed held-out queries. A suggested starting target is 95% mean recall@10. Rank qualifying methods by measured p95 under the same memory limit. Record targets before measuring. Keep slower results visible.

### RAG quality has a different reference

Use labeled questions with relevant chunk IDs, supported facts and expected abstentions. Include identifiers, paraphrases, overlapping passages, unanswerable questions, conflicting sources and questions outside a document filter. Freeze a separate evaluation set before tuning.

Compare dense, BM25, hybrid, contextual and reranked variants. Report relevant-chunk recall, first relevant rank, correct answers, unsupported claims, abstentions, invalid citations, elapsed time and model calls. A published improvement from another system is never a target result for VectorDB.

**Release check.** No cross-session results, invalid citations or known unsupported answers may pass the fixed safety cases. Require reviewed quality and latency evidence to change a default. Keep optional unavailable integrations visibly incomplete.

**Review scope**   [Core and storage](#section25)     /     [RAG and advanced search](#section26)

<a id="section25"></a>

_REVIEW     /     CPU ROADMAP_

## Review the vector database

Use these entries to record product decisions. Every listed feature is in the proposed scope. A review choice is separate from proof that an implementation passed its tests.

| Step | What the user gains | Release | Page | Review |
| --- | --- | --- | --- | --- |
| **01** | One repeatable request for Search and Compare | R1 | [3](#section3) | Open |
| **02** | Exact ranking, tie rules and KD-Tree correctness | R1 | [4](#section4) | Open |
| **03** | HNSW graphs and breadth controls by metric | R1 | [5](#section5) | Open |
| **04** | Collections, stable IDs and atomic changes | R1 | [6](#section6) | Open |
| **05** | Recall, latency, memory and build reports | R1 | [7](#section7) | Open |
| **06** | IVF-Flat, K-Means and adjustable probing | R1 | [8](#section8) | Open |
| **07** | Replay of actual search decisions | R2 | [9](#section9) | Open |
| **08** | Filters based on live record metadata | R2 | [10](#section10) | Open |
| **09** | Explicit local save, restore and validation | R2 | [11](#section11) | Open |
| **10** | IVF-PQ, candidate scoring and exact refinement | R2 | [12](#section12) | Open |

Choose Include, Revise or Defer in Word. Open means no review decision has been recorded. In a text copy, record changes with the same step ID and synchronize the current scope before coding.

### Compatibility remains mandatory

Keep the starter demo, the three original algorithms, default HNSW requests and document Q&A through every release. Add the new paths alongside them. Every release must still support numeric search with all model services stopped.

### Record the decision with its evidence

When a step changes, identify the affected phase and tests. Require a fresh run on the changed build. A fast result on an old build cannot justify a new default.

**Continue**   [Collection contract](#section13)     /     [Review the remaining features](#section26)

<a id="section26"></a>

_REVIEW     /     CPU ROADMAP_

## Review RAG and advanced search

Use these entries to record product decisions. Every listed feature is in the proposed scope. A review choice is separate from proof that an implementation passed its tests.

| Step | What the user gains | Release | Page | Review |
| --- | --- | --- | --- | --- |
| **11** | Chunk identity, atomic ingestion and document filters | R3 | [14](#section14) | Open |
| **12** | BM25, hybrid search and reciprocal rank fusion | R3 | [15](#section15) | Open |
| **13** | Contextual embeddings and contextual BM25 | R3 | [16](#section16) | Open |
| **14** | Cross-encoder reranking on a CPU | R3 | [17](#section17) | Open |
| **15** | Evidence checks, abstention and source links | R3 | [18](#section18) | Open |
| **16** | CPU workers with shared search contracts | R4 | [19](#section19) | Open |
| **17** | IVF-RaBitQ and exact refinement | R4 | [20](#section20) | Open |
| **18** | Vamana graph and disk-backed DiskANN | R4 | [21](#section21) | Open |
| **19** | ScaNN baseline and SOAR comparison | R4 | [22](#section22) | Open |
| **20** | Licensed Elasticsearch DiskBBQ integration | R4 | [23](#section23) | Open |
| **21** | Scale tests and end-to-end RAG evaluation | R5 | [24](#section24) | Open |

Choose Include, Revise or Defer in Word. Open means no review decision has been recorded. In a text copy, record changes with the same step ID and synchronize the current scope before coding.

### Resolve differences before implementation

The latest owner decision controls scope. Use this v2 PRD for product behavior and the matching v2 plan for execution order. If an implementation detail conflicts with a requirement, keep the requirement, document the mismatch and pause only the affected task.

### Definition of complete

A working fixture proves logic. A real CPU run proves a backend. A measured comparison supports a recommendation. Record each separately. Missing hardware, models or licenses leave the relevant checks blocked.

**Start again**   [Roadmap](#section1)     /     [Document search](#section14)     /     [Scale tests](#section24)
