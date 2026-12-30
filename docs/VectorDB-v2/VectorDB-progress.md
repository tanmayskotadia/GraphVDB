# VectorDB implementation tracker

## Version 3 document evaluation

**v3/19e–19h evaluated on Windows on 30 December 2026.** R3 and R4 prerequisites passed. [Results by method and reproduction steps](../VectorDB-v3/document-results.md) · [Questions and labels](../../tests/fixtures/answers-v1.json) · [CPU runner](../../tests/answers_cpu.py) · [Review and scoring](../../tests/answers_eval.py) · [Offline tests](../../tests/answers_tests.py)

| Task | Status and evidence |
| --- | --- |
| v3/19e | Pass. Reviewed 25 synthetic parents, 20 questions, three examples per core group and two additional safety cases. Six development and 14 held-out questions use disjoint parents. The audit maps each full UTF-8 span to the actual workspace, parent and chunk IDs. |
| v3/19f | Pass. At k = 3, 340 searches covered five retrieval modes, three context modes and separate CPU reranking for both hybrids. Held-out raw recall was 1.000 for dense and both hybrids and 0.750 for each keyword method. Reranking improved reciprocal rank on this set at higher p95. |
| v3/19g | Evaluation complete. Reviewed all 50 nonempty responses from 120 Ask calls. All 30 grounded citations resolved correctly. Each grounded mode answered 4/6 held-out answerable questions and correctly abstained on 8/8 unanswerable ones. Legacy failed safety with three unsupported held-out claims, including a document instruction. No isolation leaks, timeouts, provider errors or fallbacks were observed. |
| v3/19h | Windows release checks passed. The legacy safety result blocks a recommendation. No defaults, production code, website data, dependencies or saved collections changed. Linux and Docker are checked by the separate push workflow. |

Base `9b21e51083c057d7cb52549593947c5a734c9480`. Tested Git tree before this tracker edit `771b29b617ec7902d1ad782291078da8ecd27815`. Windows 11, MinGW GCC 16.1.0 C++17 `-O2`, Python 3.12.5, Node 24.14.1, Chrome 159.0.8154.113. Logs below are relative to `build/evidence/answers/`. The measured server `$server` and test fixture `$fixture` are `vectordb.exe` and `rag_server.exe` in `build/evidence/phase01-browser-kdpaawyl/`. The server SHA-256 starts with `c79dbe4ccd1538f8`. The isolated interpreter `$cpu` is `build/reranker/venv/Scripts/python.exe`.

| Command | Verification |
| --- | --- |
| `& $cpu tests/answers_cpu.py $server build/evidence/answers/local` | Exit 0. Real Ollama and ONNX CPU run in `local.log`. The samples in `local/samples.jsonl` have SHA-256 prefix `1fb77c1bcede270e`. |
| `python tests/answers_eval.py build/evidence/answers/local` before and after review | Exit 0. `local/review.json` and `local/summary.json`. A separate calculation reproduced all 46 groups in `independent.log`. |
| `python tests/phase00.py` and `python tests/answers_tests.py $fixture` | Both exited 0. Fresh build in `build/evidence/phase00-20ziqr8x/`. See `offline-local.log` for 104 vector checks, 14,748 comparisons per exact method, 798 vector API checks, 170 collection requests, storage recovery, R3/R4, quotas and expiry. The full run started before the new test entry was added. The final seven offline tests ran separately in `focus-final.log` and are now part of that suite. |
| `npm.cmd test` and `python tests/phase05.py` | Both exited 0. `npm.log` has 22 passes. `metrics.log` covers 22,800 benchmark samples plus 3,000 scale samples, replay and tamper checks. |
| `python tests/phase01.py --channel chrome` | Exit 0. `chrome-local.log` and `build/evidence/phase01-browser-g7bcyuhw/` cover the compiled local page and static build, numeric methods, provider downtime, edits, retry, source links and both hybrid choices. |
| `& $cpu tests/reranker_cpu.py $server`, `& $cpu tests/grounded_cpu.py $server`, `python tests/grounded_browser.py $server --channel chrome --scorer-python $cpu` | All exited 0. Real model checks in `rerank.log`, `grounded.log` and `real-browser.log`. |
| `python tests/context_cpu.py $server` and `python tests/hybrid_cpu.py $server` | Both exited 0. `context.log` verifies generated prefixes, excerpts, cache reuse and source spans. `hybrid.log` verifies legacy, both hybrids and all three dense indexes on CPU. |

Initial sandbox runs blocked loopback and stalled at Chrome startup. The isolated local reruns used loopback access. The build inputs match the retained headers. No local Docker engine was available. To repeat, use a fresh evidence folder and preserve the raw measurements. Next, investigate missed paraphrases and the legacy instruction and conflict failures. Repeat with more held-out parents and a declared CPU latency limit before proposing a default change.

## Version 3 vector search at scale

**v3/19a–19d passed on Windows on 30 December 2026 with the measurement limits below.** The 05b and v3/16f prerequisites passed. The largest timed size was 100,000 rows. Both million-row fixtures have verified exact answers only. [Comparison and reproduction commands](../VectorDB-v3/vector-scale-results.md) · [Local runner](../../benchmark/scale.py) · [Independent audit](../../benchmark/scale_report.py) · [Regression cases](../../tests/scale_tests.py)

The starting commit was `2288fa55fb9f1bbf46c83f9356183db39fbdf34e`. Windows 11, GCC 16.1.0, Python 3.12.5, one CPU worker at a time. The native build, source hashes, machine details and per-run build IDs are in `build/evidence/vector-scale/build.json` and each workload's `summary.json`. This is a local synthetic benchmark. It adds no service, provider, dependency, website setting or data migration. To repeat a run, use a fresh output directory so earlier evidence stays intact.

| Task | Depends on | Verified behavior |
| --- | --- | --- |
| v3/19a | 05b, v3/16f | Seed 202605 with the v1 generator. The 10,000-row replays in 16D and 768D reproduced the training order, 100 tuning, 10 warm-up and 100 evaluation queries and every reference ID and distance. The generator rejects overlaps with the holdouts. Each preflight recorded available RAM, free disk, payload sizes and limits before allocating. |
| v3/19b | v3/19a | Each size kept the training prefix and the same held-out queries. Three rotations measured 100 queries per k after 10 warm-ups at k = 5 and 10. Raw exports include ordered hits, distances, references, misses, diagnostics, revision and build identity. A separate calculation checked rankings, recall and nearest-rank p50 and p95 before advancing. |
| v3/19c | v3/19b | The 4,096-row block merge matched a full sort at 10,000 in both dimensions. Tests covered boundary ties at k = 1, 5 and 10 on all three metrics, a short last block, truncated inputs, low RAM and disk, timeouts and interrupted repeats. |
| v3/19d | v3/19c | Profiles isolate each method and record import, build, CPU, resident and peak bytes, compact disk use and effective settings. Suggestions use the 95% mean recall@10 target, the memory limit and pooled p95. Compact IVF-PQ remains experimental. |

### Measurement conditions

The initial 1,000-row 16D HNSW pilot failed with a disconnected graph at M = 8 and construction breadth 40. The comparison fixed M = 16, construction and search breadth 100, index seed 42, 64 IVF lists and 16 probes before measuring. Both IVF variants used the same training IDs and scanned the same lists. No timings include transport or generation.

The limits were 768 MiB per worker, 4,096 MiB of scratch per workload and 240 seconds per worker or generation. The preflight estimates include staging, metadata and build scratch. They are separate from measured memory. No million-row latency or recall is inferred from smaller runs.

At 10,000 rows all five engines completed both dimensions. At 100,000 rows all five completed 16D. The 768D HNSW worker timed out on its first run. It had no completed profile and was excluded. Of the four completed 768D methods, IVF-Flat had the lowest qualifying p95 at k = 10 with 99.9% mean recall and 51.7 ms p95. Compact IVF-PQ used 39.1 MiB resident after build versus 343.3 MiB for IVF-Flat, but peaked at 363.7 MiB and reached only 42.3% recall.

### Verification

The tested source, tests and report before this tracker edit have Git tree `2218bcdf6be74c574e4a07f23314f9033aa0e944`. Logs are under `build/evidence/`. The large comparison used the native binary and generator identified in `vector-scale/build.json`. Subsequent changes tightened the Python time checks and temporary directory handling, preserved results on a missing baseline and expanded the audit and report. The C++ worker, input sequence, limits and timing method stayed the same.

| Command or fixture | Result and evidence |
| --- | --- |
| HNSW pilot replay | Reproduced worker exit 1 in `scale/pilot.log`. The input and settings are in `scale/failed-pilot-mvejpa7q/`. |
| `python -X utf8 -u benchmark/scale.py --output build/evidence/vector-scale` | Exit 0 in `vector-scale.log`. The run retained the HNSW timeout and all exclusions. Both million-row inputs and exact answers completed. Every million-row engine estimate exceeded 805,306,368 bytes, so no worker was launched for those timings. |
| `python -X utf8 -u benchmark/scale_report.py build/evidence/vector-scale` | Exit 0 in `scale/audit.log`. Verified 1,200 reference answers across six workloads and 11,400 measured searches from 57 successful workers. The published Markdown matches the regenerated report. |
| `python -X utf8 -u tests/phase05.py` | Exit 0 in `scale/metrics.log`. Fresh build in `phase05-tests-2x7rxw1p/run/`. The 22,800 existing samples passed alongside 3,000 scale samples and the interrupted-run fixture. The audit rejected changes to latency, memory, suggested method and query bytes. |
| `python benchmark/scale.py --output build/evidence/scale/refusal --through 10000 --budget-mib 1` | Expected exit 1 in `scale/refusal.log`. Both dimensions recorded the preflight and stopped before any float32 files were created. |
| `python benchmark/scale.py --output build/evidence/scale/cosine --through 10000 --dims 16 --metric cosine` | Exit 0 in `scale/cosine.log`. Four methods passed the export audit. IVF-PQ was excluded for cosine. The Manhattan fixture also excluded IVF-Flat. |
| `npm.cmd test` | Exit 0 with 21 passing tests in `scale/npm.log`. |

## Version 3 hybrid search

**v3/18a–18e and R4 passed on Windows on 30 December 2026.** The [Linux regression and Docker build](https://github.com/tanmayskotadia/VectorDB/actions/runs/52757705842) also passed.

The starting commit was `0fdd92b6444e00296a41728a1a89d0bb71f6b946`. The tested source and test tree before this tracker edit was `f28dce4ea0d5ff2d9fcd9522da001ec52bccaff6`. Local evidence is in `build/evidence/hybrid-methods/`. The planning and interview files remain untracked.

| Task | Depends on | Verified behavior |
| --- | --- | --- |
| v3/18a | v3/17e, 12a–12e | The [shared handler](../../main.cpp) returns identical hybrid results for omitted and explicit BM25. Both routes reject unknown, empty and non-string methods and any `lexicalMethod` outside hybrid with HTTP 400 before inference. Classic requests retain their response shape. |
| v3/18b | v3/18a | Both lists use one live, filtered revision and up to `min(N, max(20, 3k))` candidates. Search and Ask each embedded once per nonempty hybrid request. Keyword search made zero model calls. A stale IVF build returned 409 before embedding. |
| v3/18c | v3/18b | [Native checks](../../tests/document_tests.cpp) and [HTTP checks](../../tests/hybrid_api.py) verified the two K2 orders below. B2 combined [1, 2] and [2, 3] into [2, 1, 3] with both methods. Excluding ID 2 gave [1, 3]. Duplicate IDs received one contribution per list. Missing branch ranks and scores were null. |
| v3/18d | v3/18c | Search and Ask agreed on source IDs, ranks, terms, scores and revision. With TF-IDF, reranking moved the fifth fused hit to first at k = 1. Missing scores preserved the full prior order in prefer mode. [Grounded answers](../../tests/grounded_api.py) returned 409 on deletion during review, with no stale citation. |
| v3/18e | v3/18d | The [page](../../index.html) uses server choices in default-first order. [Chrome](../../tests/keyword_browser.py) verified both routes and both methods on local and static pages. Switching methods cleared old results. Ranks, matched terms, RRF, missing contributions and the original source were checked. |

### Ranking evidence

K1 and K2 used “Bluebird room” against “bluebird room”, “room” and “room room”. The loopback fixture supplied dense order 3, 2, 1 with reranking off. Both routes matched the expected results. Scores agreed with the [independent scan](../../tests/keyword_api.py) within 0.000001.

| Method | Scores in ID order | Keyword order | Hybrid k = 3 | Hybrid k = 1 |
| --- | --- | --- | --- | --- |
| BM25 | 1.030081, 0.159657, 0.173828 | 1, 3, 2 | 3, 1, 2 | 3 |
| TF-IDF | 1.000000, 0.508542, 0.508542 | 1, 2, 3 | 1, 3, 2 | 1 |

K3 kept dense order 3, 2 for “bluebird” after filtering out ID 1 and again after deleting it. Neither keyword branch matched and no citations were returned. K4 found no cross-session hits and equal keyword scores for “room” and “room room”. In K5 both keyword searches stayed available during an embedding outage. Both hybrid routes returned 503 without partial results.

### Verification and recovery

Windows, GCC 16.1.0, Python 3.12.5, Chrome 159.0.8154.113 and Node 24.14.1. The fresh server and fixture are in `build/evidence/phase00-y6z7afap/`. No new dependencies or data migration. Linux and Docker were unavailable locally. Hosted-style checks used loopback doubles.

| Run | Result and evidence |
| --- | --- |
| Previous native and hybrid API suites | Exit 0 in `baseline.log`. Windows initially blocked loopback in the sandbox. |
| `python -X utf8 -u tests/phase00.py` | `offline.log` covers the fresh C++ build, 104 vector checks, 798 vector API checks, snapshots, filters, reranking and 444 hosted-style plus 201 local legacy document checks. The run stopped with exit 1 when the new B2 fixture requested a legacy insert response without a revision. The fixture now requests details. |
| `python -X utf8 -u tests/<suite>.py <rag_server.exe>` | Resumed with the same binaries. All remaining suites exited 0 in `documents.log` for hybrid, keyword, context and grounded APIs plus `grounded_hosted.py` without a binary argument. Final hybrid and grounded reruns exited 0 in `final-api.log`. The hybrid suite recorded 911 checks over 362 requests. |
| `python -X utf8 -u tests/phase01.py --channel chrome` | Exit 0 in `browser.log`, screenshots in `../phase01-browser-k1uw3m9w/`. The expanded selector tests passed separately on both builds in `selector.log` with `hybrid-*-local.png` and `hybrid-*-static.png`. |
| `npm.cmd test`, `npm.cmd run build`, `python -X utf8 -u tests/phase05.py` | All exited 0. See `npm.log` for 21 passes, `static.log` for the build and `metrics.log` for 22,800 numeric samples. Only the API origin differed in the static page. |
| Real CPU runs against `vectordb.exe` | `hybrid_cpu.py`, `context_cpu.py`, `reranker_cpu.py`, `reranker_eval.py`, `grounded_cpu.py` and `grounded_browser.py` exited 0. See the corresponding logs. Both hybrid choices found Bluebird 47 on all three dense indexes. Chrome verified the original citation with local Ollama and the CPU cross-encoder. |

The refreshed `db.exe` matches the tested server with SHA-256 prefix `B88E1C1D2CDE6895`. The launcher smoke test and 71 focused API requests passed in `launcher-final.log` after accounting for Windows text-mode line endings. To restore the prior local launcher, stop the server and copy back `previous-db.exe` from the evidence directory. Restarting clears in-memory documents.

## Version 3 keyword search

**v3/17a–17e passed on Windows.** The existing hybrid regression checks passed before the method selector was added.

The version 3 implementation started from `d0c94a1091a3be10c8938f077b6c4094c15d05d2` after v3/16f passed. The tracked tree was clean. Planning and interview files stayed untracked. The source and test tree before this tracker update is `e5d5bca02cdac050e295f549e489adf4ab564f93`. Local logs are under `build/evidence/keywords/`.

| Task | Depends on | Verification |
| --- | --- | --- |
| v3/17a | v3/16f | The fresh baseline reproduced B1 scores 0.953077 and 0.693147. Fusion chose ID 2, then ID 1 after deleting 2. B2 returned 2, 1, 3 even with duplicate entries. The [native tests](../../tests/document_tests.cpp) check ASCII case folding, punctuation, digits, repeated query terms, blanks, empty corpora and ties. See `baseline.log` and `native.log`. |
| v3/17b | v3/17a | [KeywordIndex](../../document_search.h) stores each chunk's length and counts alongside term postings in the [immutable document view](../../main.cpp). The old BM25 search entry point still works. Native tests compared stored counts and lengths against fresh tokens and passed 102 scan comparisons. Failed second embeddings during insert and reindex preserved the prior revision and both rankings. Metadata reindex kept IDs and source replacement issued a new chunk ID. |
| v3/17c | v3/17b | [Independent Python scan](../../tests/keyword_api.py) rebuilt frequencies and norms from eligible text. Both methods matched ordered IDs, terms and scores through category and document filters, edits and deletion to empty. TF-IDF used the full passage vocabulary and ignored unknown query terms. A hidden edit left both rankings unchanged. A second hosted-style workspace saw no hits. |
| v3/17d | v3/17c | Search and Ask returned the same passage IDs, scores, terms and one-based ranks with null distance. Neither keyword mode embedded the query. Both rejected dense controls with HTTP 400. Keyword search stayed available during provider failure while hybrid returned 503. [Context](../../tests/context_api.py) and [grounding](../../tests/grounded_api.py) tests used original passages for evidence. |
| v3/17e | v3/17d | [The page](../../index.html) gets method choices and labels from the server. Classic semantic search remains the default. [Chrome checks](../../tests/keyword_browser.py) covered Search, Ask AI, switching modes, offline search, filters, deletion and empty results on both builds. A search for bluebird alone had no matches when ID 1 was filtered out or deleted. |

### Measured keyword scores

K1 used “Bluebird room” against ID 1 “bluebird room”, ID 2 “room” and ID 3 “room room”. The baseline rejected TF-IDF with HTTP 400. The new server returned the expected scores within 0.000001. BM25 scores were unchanged. See `before-api.log`, `api.log` and `browser.log`.

| Method | ID 1 | ID 2 | ID 3 | Full order | Filter to 2 and 3 | Delete 1 and clear filter |
| --- | ---: | ---: | ---: | --- | --- | --- |
| BM25 | 1.030081 | 0.159657 | 0.173828 | 1, 3, 2 | 3, 2 | 3, 2 |
| TF-IDF | 1.000000 | 0.508542 | 0.508542 | 1, 2, 3 | 2, 3 | 2, 3 |

### Verification on 30 December 2026

Windows, GCC 16.1.0, Python 3.12.5, Node 24.14.1 and Chrome 159.0.8154.113. The following commands exited 0 on their final runs. The server path was `build/evidence/phase00-ntw0d1t_/vectordb.exe`. No new dependencies, data migration or hosted inference were needed. Linux and Docker were not run locally.

| Command | Evidence |
| --- | --- |
| `python -X utf8 -u tests/phase00.py` | `offline.log` includes 104 vector checks, 798 vector API checks, snapshots, filters and the document suites with loopback doubles. [Keyword API tests](../../tests/keyword_api.py) passed 151 requests across both configurations, including HTTP 409 after deletion during TF-IDF generation. The legacy document suite passed 444 hosted-style and 201 local checks. |
| `g++ -std=c++17 -O2 tests/document_tests.cpp -o build/evidence/keywords/document.exe` then run the binary | `native.log` includes the final native checks. Injecting dense order 3, 2, 1 into the ranker with each K1 list also reproduced the K2 orders 3, 1, 2 and 1, 3, 2. This tests the ranker only. |
| `python -X utf8 -u tests/phase01.py --channel chrome` | `browser.log` and screenshots in `../phase01-browser-sgifta9p/`. Local and static builds passed with loopback doubles. |
| `npm.cmd test` and `npm.cmd run build` | `npm.log` has 21 passes and zero skipped. The production build replaced the test origin. Only the API origin differed from the local page. See `static.log`. |
| `python -X utf8 -u tests/phase05.py` | `metrics.log` and `../phase05-tests-wq7ui6e2/` cover 22,800 numeric samples including replay, filters and all three metrics. |
| `python tests/hybrid_cpu.py <server>` and `python tests/context_cpu.py <server>` | Local Nomic embeddings and Llama 3.2 on CPU. Both keyword modes returned Bluebird 47. Raw, metadata and generated indexing ran with the same documents. See `hybrid_cpu.log` and `context_cpu.log`. |
| `build/reranker/venv/Scripts/python.exe tests/<test>.py <server>` for `reranker_cpu`, `reranker_eval` and `grounded_cpu` | Real CPU cross-encoder, paired retrieval, citations, abstention and outage checks. See the individual logs. Windows aborted the initial oversized-request check with error 10053. The unchanged reranker test passed on retry in `reranker-recheck.log`. |
| `python tests/grounded_browser.py <server> --channel chrome --scorer-python build/reranker/venv/Scripts/python.exe` | `cpu-browser.log` verifies filtered hybrid, BM25 and TF-IDF with the real local models. Both keyword answers cited chunk 1, bytes [0, 84). |

The initial sandbox blocked loopback with error 10013. The baseline passed with local network access. The refreshed `db.exe` matches the tested server (SHA-256 prefix `A684C9AA61C24B50`). The extra launcher check initially lacked the test provider's pause events. With those events initialized, the page, smoke test and all 96 local keyword requests passed in `launcher-final.log`. The old executable is in `previous-db.exe`. To restore it, stop the local server and use that backup. Restarting discards in-memory documents.

## Version 3 search cleanup

**v3/16a–16f passed on Windows.** The v2 entries below are historical. Their task numbers and next steps belong to the earlier plan.

The version 3 proposal and implementation plan start this change at `a256ed9`. The tracked tree was clean. Local planning and interview files remained untracked. The Git tree for the tested changes before this tracker update is `48e064edc6d6c3ac55256a69c63fa5710a4c394f`. Evidence is local under `build/evidence/cleanup/` unless a different directory is shown.

| Task | Depends on | Verified result |
| --- | --- | --- |
| v3/16a | Existing numeric and document paths | Replayed the native and HTTP fixtures with the archived build matching `db.exe` (SHA-256 prefix `F31A6BF94F1263E6`). Saved the synthetic snapshot, full records and responses before editing. See `baseline.log`, `baseline-http.log`, `original/`, `records.json` and `before.json`. |
| v3/16b | 16a | [API](../../tests/collection_api.py) and [browser](../../tests/collection_browser.py) checks agree on all five collection methods. Retired builds, searches, recordings and comparisons return HTTP 400 naming the method. Refresh discards an obsolete choice. The demo still defaults to HNSW. |
| v3/16c | 16b | [Snapshot checks](../../tests/snapshot_api.py) passed for mixed recipes, truncated and unknown extensions, invalid values, failed replacement and clean resave. The browser reported skipped settings. Failed opens preserved the active instance, ready builds and file bytes. See the recovery results below. |
| v3/16d | 16c | Removed the graph implementation, numeric worker host and adapters, Python entry points, locks and related controls. The server ignored stale worker environment variables during the local smoke test. Shared JSON validation, document services and the separate CPU reranker remain. |
| v3/16e | 16d | Built the server from the Docker COPY list in an empty directory, checked it against `.dockerignore` and verified the static page. Retired names remain only in migration, rejection tests and documentation. The benchmark rejects obsolete manual and saved choices. [Linux CI](../../.github/workflows/regression.yml) includes the Docker build. |
| v3/16f | 16e | Native, HTTP, Chrome, JavaScript, benchmark and real CPU model runs passed. No external numeric engine was started. Commands and results follow. |

### Method inventory and recovery

- [Collection builds and reads](../../collections.h) use `kdtree`, `hnsw`, `ivfflat` and `ivfpq`. The exact `bruteforce` scan needs no index. [The API](../../collection_api.h) serves the catalog and handles build, search, trace and comparison requests. [The page](../../index.html) reads options, labels and defaults from the server. The demo retains its original four methods. IVF-PQ is a local collection experiment.
- The old `vamana` build, replay and comparison paths and the `fixture`, `ivfrabitq` and `cpu-*` numeric worker paths are retired. Only the native graph had a saved v1 extension. [The reader](../../snapshots.h) checks that fixed layout and returns `skippedIndexes`. Unknown lengths fail before publication. The page never stored method keys in browser storage, so refreshing the server catalog clears old selections without clearing session identity.
- The same 300 × 8 synthetic collection was opened from separate copies before and after cleanup. Seed 17, Euclidean, source and exclusion ID 16, k 10, HNSW M 8, construction breadth 48 and search breadth 32, four IVF lists, two probes, two PQ groups and shortlist 40. With and without the odd-category filter, Search with replay matched Compare for all five methods. Ordered IDs, distances and recall were unchanged. Each run had recall@10 of 1 on these queries. `before.json` and `after.json` have SHA-256 prefix `79121A30A2696FF7`. Both copies and the original retain prefix `0A7CBA5628C99302`.
- [Recovery procedure](../../README.md#opening-older-snapshots). Compiled [the exporter](../../tools/export_records.cpp) against the headers from `a256ed9` and exported the copy to a new directory. The current server reopened all 300 records with identical coordinates, metadata, categories and insertion positions. Deleted ID 301 remained retired. The next insertion received ID 302. See `capture.py`, `capture.log`, `recovery.log` and `recovered/`.

### Verification commands

Windows, GCC 16.1.0, Python 3.12.5, Node 24.14.1 and Chrome 159. Each command below exited 0. The first sandboxed baseline HTTP attempt hit WinError 10013. The repeat with loopback access passed. Docker and WSL were unavailable locally. No hosted inference or deployment was used.

| Run | Evidence |
| --- | --- |
| `python -u tests/phase00.py` | `offline.log` and `../phase00-fc9hvgjg/`. 104 vector engine checks, 798 vector API checks, 170 collection requests and 131 filter requests. Document API doubles passed 444 hosted-style and 201 local checks, plus BM25, hybrid, deletion, context, reranking and citation suites. |
| `python -u tests/phase01.py --channel chrome` | `browser.log` and `../phase01-browser-9_eh0xg9/`. Local and static Search, Compare, filters, traces, errors, retries and document UI. Local snapshot restart and disk and resident IVF-PQ passed. |
| `npm.cmd test` | `npm.log`. 21 passed with zero skipped. The generated page matched the standalone static build and contained no retired controls. |
| `python -u tests/phase05.py` | `metrics-final.log` and `../phase05-tests-9et0y543/`. Three metrics, filtered, sparse and empty sets, saved choices and same-build replay passed. |
| `python -u benchmark/ivfpq.py build/evidence/phase05-tests-9et0y543/run/1000x16 --compact --output build/evidence/cleanup/pq` | `pq.log`. Passed 1,800 resident and 1,200 compact samples. One probe fell below the recall target and neither mode saved resident memory in this run. IVF-PQ stays experimental. |
| `python -u tests/hybrid_cpu.py <server>` and `python -u tests/context_cpu.py <server>` | Real local Ollama, CPU-only Nomic embeddings and Llama 3.2. See `hybrid_cpu.log` and `context_cpu.log`. |
| `build/reranker/venv/Scripts/python.exe -u tests/<test>.py <server>` for `reranker_cpu`, `reranker_eval` and `grounded_cpu` | Separate logs by test name and `integration.log`. Real CPU cross-encoder, paired retrieval, cited Bluebird 47 answer, abstentions and scorer outage. |

The CPU runs used `build/evidence/cleanup/docker-inputs/vectordb.exe` (SHA-256 prefix `2292BB74E8DD2097`). The refreshed local `db.exe` came from the full offline build (`7CC0A12D11FCF99D`). The local launcher page matches the repository page. The prior binary and page remain in `cleanup/vectordb.exe` and `cleanup/previous-page.html`. See `local.log` for the smoke test.

## Version 2 archive


Use this file to resume work. Links to the [PRD](VectorDB-PRD-v2.md) and [implementation plan](VectorDB-Implementation-Plan-v2.md) refer to the local planning copies alongside this tracker. The PRD defines behavior and the plan defines the changes and acceptance tests. Git ignores local evidence under `build/evidence/`. See `phase00-61dba9f/` for the baseline and `phase01/` for the query changes.

**18a–18e passed on Windows.** The [in-memory Vamana tests](#vamana-verification) measured 91.9% recall@10 at query list size 10 and 100% at size 64 on 10,000 synthetic vectors. Next is **18f**. R4 and Linux container verification remain open.

[Grounded answers and R3](#grounded-answer-review) passed on Windows. General Ask AI remains the default. IVF-PQ remains experimental.

Earlier retrieval checks cover [14c](#phase-14c-verification), [14b](#phase-14b-verification), [14a](#phase-14a-verification), [Phase 13](#phase-13-verification), [Phase 12](#phase-12-verification), the [Phase 11 review](#phase-11-review) and the [R2 review](#phases-07-to-10-review).

Earlier verification covers the [Phases 00–04 audit](#phases-00-to-04-audit), [Phase 05 benchmark](#05b-attempt-1), [Phase 06 and R1](#06c-attempt-1) and [Phases 05–06 audit](#phases-05-and-06-audit).

## Resume a coding session

1. Read the [operating rules](VectorDB-Implementation-Plan-v2.md#operating-rules-for-the-coding-ai) and [coding brief](VectorDB-Implementation-Plan-v2.md#instructions-for-each-ai-coding-session). Find the earliest authorized row with verified prerequisites. On a new checkout without prior evidence, start at **00a**.
2. Open the task link and its PRD link. Read the exact row, the phase details and any linked fixtures. Recheck the current files, last build and handoff before editing. Keep a single task in progress.
3. Update the row to **In progress**. Run the focused test and applicable regressions after the final edit. Append a handoff below. Replace the evidence dash with its link. Use **Pass** only for verified results. Use **Fail** or **Blocked** and give the reason when appropriate.
4. If a dependency fails, continue another authorized row with satisfied prerequisites. Reopen a pass if its inputs, contracts or code change. A missing real model, SSD, license or scale run remains visible even if the local client passes.
5. Keep benchmark reports and actual release decisions separate. A report may list blocked measurements. A report alone never completes the missing measurements. Run all applicable rows on each available configuration.

## Release checks

| Release | Verify after | Evidence | Status |
| --- | --- | --- | --- |
| R1 | 06c | [Four-method release](VectorDB-Implementation-Plan-v2.md#r1-accept-the-four-method-release) | [Pass on Windows](#phases-05-and-06-audit) · Linux unverified |
| R2 | 07b, 08c, 09c, 10f | [Local database](VectorDB-Implementation-Plan-v2.md#tasks-10-validate-compressed-search) | [Pass on Windows in both modes](#phases-07-to-10-review) · Linux unverified |
| R3 | 11e, 12e, 13e, 14e, 15e | [End-to-end RAG](VectorDB-Implementation-Plan-v2.md#r3-test-the-retrieval-pipeline-end-to-end) | [Pass on Windows with local CPU models and controlled failures](#grounded-answer-review) · Linux and live cloud unverified |
| R4 | 16f, 17e, 18e, 18j, 19e, 20e | [Real CPU backends](VectorDB-Implementation-Plan-v2.md#phase-20-connect-a-real-diskbbq-index) | In progress |
| R5 | 21a through 21h, R1 through R4 | [Reviewed evaluation](VectorDB-Implementation-Plan-v2.md#phase-21b-evaluate-the-answers-people-read) and [release checks](VectorDB-Implementation-Plan-v2.md#release-verification-and-recovery) | Not run |

## 00 Baseline and regression harness

PRD [Scope](VectorDB-PRD-v2.md#section1) and plan [page 3](VectorDB-Implementation-Plan-v2.md#phase-00-establish-the-baseline), [page 4](VectorDB-Implementation-Plan-v2.md#build-and-verification-commands).

| Task | Deliverable | Requires | Status | Evidence |
| --- | --- | --- | --- | --- |
| [00a](VectorDB-Implementation-Plan-v2.md#tasks-00-to-03-protect-the-baseline) | Capture a clean baseline | Start | Pass | [00a](#00a-attempt-1) |
| [00b](VectorDB-Implementation-Plan-v2.md#tasks-00-to-03-protect-the-baseline) | Add engine and HTTP tests | 00a | Pass | [00b](#00b-attempt-1) |
| [00c](VectorDB-Implementation-Plan-v2.md#tasks-00-to-03-protect-the-baseline) | Freeze the original RAG contract | 00b | Pass | [00c](#00c-attempt-1) |

## 01 Repeatable requests

PRD [01](VectorDB-PRD-v2.md#section3) and plan [page 5](VectorDB-Implementation-Plan-v2.md#phase-01-reuse-one-search-request).

| Task | Deliverable | Requires | Status | Evidence |
| --- | --- | --- | --- | --- |
| [01a](VectorDB-Implementation-Plan-v2.md#tasks-00-to-03-protect-the-baseline) | Reuse one numeric query | 00c | Pass | [01a](#01a-attempt-1) |
| [01b](VectorDB-Implementation-Plan-v2.md#tasks-00-to-03-protect-the-baseline) | Bind requests to revisions | 01a | Pass | [01b](#01b-attempt-1) |

## 02 Exact search

PRD [02](VectorDB-PRD-v2.md#section4) and plan [page 6](VectorDB-Implementation-Plan-v2.md#phase-02-make-exact-search-dependable).

| Task | Deliverable | Requires | Status | Evidence |
| --- | --- | --- | --- | --- |
| [02a](VectorDB-Implementation-Plan-v2.md#tasks-00-to-03-protect-the-baseline) | Check scans against the reference | 01b | Pass | [02a](#02a-attempt-1) |
| [02b](VectorDB-Implementation-Plan-v2.md#tasks-00-to-03-protect-the-baseline) | Correct tree pruning and ties | 02a | Pass | [02b](#02b-attempt-1) |

## 03 Metric-specific HNSW

PRD [03](VectorDB-PRD-v2.md#section5) and plan [page 7](VectorDB-Implementation-Plan-v2.md#phase-03-bind-hnsw-to-its-metric).

| Task | Deliverable | Requires | Status | Evidence |
| --- | --- | --- | --- | --- |
| [03a](VectorDB-Implementation-Plan-v2.md#tasks-00-to-03-protect-the-baseline) | Bind graphs to their build settings | 02b | Pass | [Results](#03a-attempt-1) |
| [03b](VectorDB-Implementation-Plan-v2.md#tasks-00-to-03-protect-the-baseline) | Expose query breadth | 03a | Pass | [Results](#03b-attempt-1) |

## 04 Collections and API

PRD [04](VectorDB-PRD-v2.md#section6) and plan [page 8](VectorDB-Implementation-Plan-v2.md#phase-04a-introduce-collection-ownership), [page 9](VectorDB-Implementation-Plan-v2.md#phase-04b-define-the-api-contract), [page 10](VectorDB-Implementation-Plan-v2.md#phase-04c-publish-consistent-updates).

| Task | Deliverable | Requires | Status | Evidence |
| --- | --- | --- | --- | --- |
| [04a](VectorDB-Implementation-Plan-v2.md#tasks-04-to-06-deliver-four-search-methods) | Own records by collection | 03b | Pass | [Results](#04a-attempt-1) |
| [04b](VectorDB-Implementation-Plan-v2.md#tasks-04-to-06-deliver-four-search-methods) | Create and insert atomically | 04a | Pass | [Results](#04b-attempt-1) |
| [04c](VectorDB-Implementation-Plan-v2.md#tasks-04-to-06-deliver-four-search-methods) | Replace and delete by revision | 04b | Pass | [Results](#04c-attempt-1) |
| [04d](VectorDB-Implementation-Plan-v2.md#tasks-04-to-06-deliver-four-search-methods) | Publish builds and compare views | 04c | Pass | [Results](#04d-attempt-1) |
| [04e](VectorDB-Implementation-Plan-v2.md#tasks-04-to-06-deliver-four-search-methods) | Connect collection controls | 04d | Pass | [Results](#04e-attempt-1) |

## 05 Benchmark runner

PRD [05](VectorDB-PRD-v2.md#section7) and plan [page 11](VectorDB-Implementation-Plan-v2.md#phase-05-measure-recall-and-cost).

| Task | Deliverable | Requires | Status | Evidence |
| --- | --- | --- | --- | --- |
| [05a](VectorDB-Implementation-Plan-v2.md#tasks-04-to-06-deliver-four-search-methods) | Export reproducible query sets | 04e | Pass | [Results](#05a-attempt-1) / [Audit](#phases-05-and-06-audit) |
| [05b](VectorDB-Implementation-Plan-v2.md#tasks-04-to-06-deliver-four-search-methods) | Verify timing and memory reports | 05a | Pass | [Results](#05b-attempt-1) / [Audit](#phases-05-and-06-audit) |

## 06 IVF-Flat

PRD [06](VectorDB-PRD-v2.md#section8) and plan [page 12](VectorDB-Implementation-Plan-v2.md#phase-06-build-the-ivf-flat-index).

| Task | Deliverable | Requires | Status | Evidence |
| --- | --- | --- | --- | --- |
| [06a](VectorDB-Implementation-Plan-v2.md#tasks-04-to-06-deliver-four-search-methods) | Train and assign lists | 05b | Pass | [Results](#06a-attempt-1) / [Audit](#phases-05-and-06-audit) |
| [06b](VectorDB-Implementation-Plan-v2.md#tasks-04-to-06-deliver-four-search-methods) | Probe and rescore | 06a | Pass | [Results](#06b-attempt-1) / [Audit](#phases-05-and-06-audit) |
| [06c](VectorDB-Implementation-Plan-v2.md#tasks-04-to-06-deliver-four-search-methods) | Expose IVF-Flat and run R1 | 06b | Pass | [Results](#06c-attempt-1) / [Audit](#phases-05-and-06-audit) |

## 07 Trace and replay

PRD [07](VectorDB-PRD-v2.md#section9) and plan [page 14](VectorDB-Implementation-Plan-v2.md#phase-07-replay-real-search-decisions).

| Task | Deliverable | Requires | Status | Evidence |
| --- | --- | --- | --- | --- |
| [07a](VectorDB-Implementation-Plan-v2.md#tasks-07-to-09-explain-and-protect-stored-data) | Record real search events | 06c | Pass | [Evidence](#07a-attempt-1) · [Recheck](#tasks-07-to-09-joint-check) · [Review](#phases-07-to-10-review) |
| [07b](VectorDB-Implementation-Plan-v2.md#tasks-07-to-09-explain-and-protect-stored-data) | Replay the projected query | 07a | Pass | [Evidence](#07b-attempt-1) · [Recheck](#tasks-07-to-09-joint-check) · [Review](#phases-07-to-10-review) |

## 08 Metadata filters

PRD [08](VectorDB-PRD-v2.md#section10) and plan [page 15](VectorDB-Implementation-Plan-v2.md#phase-08-apply-metadata-filters-correctly).

| Task | Deliverable | Requires | Status | Evidence |
| --- | --- | --- | --- | --- |
| [08a](VectorDB-Implementation-Plan-v2.md#tasks-07-to-09-explain-and-protect-stored-data) | Maintain eligibility | 06c | Pass | [Evidence](#08a-attempt-1) · [Recheck](#tasks-07-to-09-joint-check) · [Review](#phases-07-to-10-review) |
| [08b](VectorDB-Implementation-Plan-v2.md#tasks-07-to-09-explain-and-protect-stored-data) | Filter approximate search | 08a | Pass | [Evidence](#08b-attempt-1) · [Recheck](#tasks-07-to-09-joint-check) · [Review](#phases-07-to-10-review) |
| [08c](VectorDB-Implementation-Plan-v2.md#tasks-07-to-09-explain-and-protect-stored-data) | Verify filters across all views | 08b | Pass | [Evidence](#08c-attempt-1) · [Recheck](#tasks-07-to-09-joint-check) · [Review](#phases-07-to-10-review) |

## 09 Local snapshots

PRD [09](VectorDB-PRD-v2.md#section11) and plan [page 16](VectorDB-Implementation-Plan-v2.md#phase-09-restore-a-local-collection).

| Task | Deliverable | Requires | Status | Evidence |
| --- | --- | --- | --- | --- |
| [09a](VectorDB-Implementation-Plan-v2.md#tasks-07-to-09-explain-and-protect-stored-data) | Write a validated snapshot | 06c | Pass | [Evidence](#09a-attempt-1) · [Recheck](#tasks-07-to-09-joint-check) · [Review](#phases-07-to-10-review) |
| [09b](VectorDB-Implementation-Plan-v2.md#tasks-07-to-09-explain-and-protect-stored-data) | Open a separate store | 09a | Pass | [Evidence](#09b-attempt-1) · [Recheck](#tasks-07-to-09-joint-check) · [Review](#phases-07-to-10-review) |
| [09c](VectorDB-Implementation-Plan-v2.md#tasks-07-to-09-explain-and-protect-stored-data) | Add local Save and Open | 09b | Pass | [Evidence](#09c-attempt-1) · [Recheck](#tasks-07-to-09-joint-check) · [Review](#phases-07-to-10-review) |

## 10 IVF-PQ and rescoring

PRD [10](VectorDB-PRD-v2.md#section12) and plan [page 17](VectorDB-Implementation-Plan-v2.md#phase-10-build-ivf-pq-with-exact-rescoring).

| Task | Deliverable | Requires | Status | Evidence |
| --- | --- | --- | --- | --- |
| [10a](VectorDB-Implementation-Plan-v2.md#tasks-10-validate-compressed-search) | Train residual codebooks | 06c | Pass | [Evidence](#10a-attempt-1) · [Recheck](#tasks-10-verification) · [Review](#phases-07-to-10-review) |
| [10b](VectorDB-Implementation-Plan-v2.md#tasks-10-validate-compressed-search) | Score codes within each list | 10a | Pass | [Evidence](#10b-attempt-1) · [Recheck](#tasks-10-verification) · [Review](#phases-07-to-10-review) |
| [10c](VectorDB-Implementation-Plan-v2.md#tasks-10-validate-compressed-search) | Rerank a global shortlist | 10b | Pass | [Evidence](#10c-attempt-1) · [Recheck](#tasks-10-verification) · [Review](#phases-07-to-10-review) |
| [10d](VectorDB-Implementation-Plan-v2.md#tasks-10-validate-compressed-search) | Read originals by ID | 10c, 08c, 09b | Pass | [Evidence](#10d-attempt-1) · [Recheck](#tasks-10-verification) · [Review](#phases-07-to-10-review) |
| [10e](VectorDB-Implementation-Plan-v2.md#tasks-10-validate-compressed-search) | Connect compressed search | 10d | Pass | [Evidence](#10e-attempt-1) · [Recheck](#tasks-10-verification) · [Review](#phases-07-to-10-review) |
| [10f](VectorDB-Implementation-Plan-v2.md#tasks-10-validate-compressed-search) | Recheck local storage and R2 | 10e, 07b, 09c | Pass | [Evidence](#10f-attempt-1) · [Recheck](#tasks-10-verification) · [Review](#phases-07-to-10-review) |

## 11 Original passages and RAG compatibility

PRD [11](VectorDB-PRD-v2.md#section14) and plan [page 22](VectorDB-Implementation-Plan-v2.md#phase-11-preserve-the-original-rag-path), [page 27](VectorDB-Implementation-Plan-v2.md#document-api-contract-for-enhanced-requests), [page 28](VectorDB-Implementation-Plan-v2.md#r3-test-the-retrieval-pipeline-end-to-end).

| Task | Deliverable | Requires | Status | Evidence |
| --- | --- | --- | --- | --- |
| [11a](VectorDB-Implementation-Plan-v2.md#phase-11-preserve-the-original-rag-path) | Share retrieval across document routes | 00c, 04d, 08c | Pass | [Results](#phase-11-verification) · [Review](#phase-11-review) |
| [11b](VectorDB-Implementation-Plan-v2.md#phase-11-preserve-the-original-rag-path) | Track chunk source spans | 11a | Pass | [Results](#phase-11-verification) · [Review](#phase-11-review) |
| [11c](VectorDB-Implementation-Plan-v2.md#phase-11-preserve-the-original-rag-path) | Publish a whole document atomically | 11b | Pass | [Results](#phase-11-verification) · [Review](#phase-11-review) |
| [11d](VectorDB-Implementation-Plan-v2.md#phase-11-preserve-the-original-rag-path) | Scope deletion and filters | 11c | Pass | [Results](#phase-11-verification) · [Review](#phase-11-review) |
| [11e](VectorDB-Implementation-Plan-v2.md#phase-11-preserve-the-original-rag-path) | Open evidence by stable ID | 11d | Pass | [Results](#phase-11-verification) · [Review](#phase-11-review) |

## 12 BM25, hybrid search and RRF

PRD [12](VectorDB-PRD-v2.md#section15) and plan [page 27](VectorDB-Implementation-Plan-v2.md#document-api-contract-for-enhanced-requests), [page 28](VectorDB-Implementation-Plan-v2.md#r3-test-the-retrieval-pipeline-end-to-end).

| Task | Deliverable | Requires | Status | Evidence |
| --- | --- | --- | --- | --- |
| [12a](VectorDB-Implementation-Plan-v2.md#phase-12-implement-bm25-and-hybrid-search) | Tokenize and score a reference corpus | 11d | Pass | [Checks](#phase-12-verification) |
| [12b](VectorDB-Implementation-Plan-v2.md#phase-12-implement-bm25-and-hybrid-search) | Maintain BM25 postings | 12a | Pass | [Checks](#phase-12-verification) |
| [12c](VectorDB-Implementation-Plan-v2.md#phase-12-implement-bm25-and-hybrid-search) | Retrieve dense candidates | 12b, 06c | Pass | [Checks](#phase-12-verification) |
| [12d](VectorDB-Implementation-Plan-v2.md#phase-12-implement-bm25-and-hybrid-search) | Merge ranks with RRF | 12c | Pass | [Checks](#phase-12-verification) |
| [12e](VectorDB-Implementation-Plan-v2.md#phase-12-implement-bm25-and-hybrid-search) | Wire both document routes | 12d | Pass | [Checks](#phase-12-verification) |

## 13 Contextual retrieval

PRD [13](VectorDB-PRD-v2.md#section16) and plan [page 27](VectorDB-Implementation-Plan-v2.md#document-api-contract-for-enhanced-requests).

| Task | Deliverable | Requires | Status | Evidence |
| --- | --- | --- | --- | --- |
| [13a](VectorDB-Implementation-Plan-v2.md#phase-13-build-contextual-retrieval) | Separate source and prefix | 11c, 12b | Pass | [Checks](#phase-13-verification) |
| [13b](VectorDB-Implementation-Plan-v2.md#phase-13-build-contextual-retrieval) | Fit prompts to context limits | 13a | Pass | [Checks](#phase-13-verification) |
| [13c](VectorDB-Implementation-Plan-v2.md#phase-13-build-contextual-retrieval) | Generate scoped descriptions | 13b | Pass | [Checks](#phase-13-verification) |
| [13d](VectorDB-Implementation-Plan-v2.md#phase-13-build-contextual-retrieval) | Reindex both branches together | 13c | Pass | [Checks](#phase-13-verification) |
| [13e](VectorDB-Implementation-Plan-v2.md#phase-13-build-contextual-retrieval) | Show the real indexing mode | 13d | Pass | [Checks](#phase-13-verification) |

## 14 CPU cross-encoder

PRD [14](VectorDB-PRD-v2.md#section17) and [Phase 14 plan](VectorDB-Implementation-Plan-v2.md#phase-14-score-question-and-passage-pairs).

| Task | Deliverable | Requires | Status | Evidence |
| --- | --- | --- | --- | --- |
| [14a](VectorDB-Implementation-Plan-v2.md#phase-14-score-question-and-passage-pairs) | Validate pair scoring | 12d | Pass | [Checks](#phase-14a-verification) |
| [14b](VectorDB-Implementation-Plan-v2.md#phase-14-score-question-and-passage-pairs) | Run a real CPU model | 14a | Pass | [Checks](#phase-14b-verification) |
| [14c](VectorDB-Implementation-Plan-v2.md#phase-14-score-question-and-passage-pairs) | Batch and bound inputs | 14a | Pass | [Checks](#phase-14c-verification) |
| [14d](VectorDB-Implementation-Plan-v2.md#phase-14-score-question-and-passage-pairs) | Handle timeout and fallback | 14c | Pass | [Checks](#phase-14d-verification) |
| [14e](VectorDB-Implementation-Plan-v2.md#phase-14-score-question-and-passage-pairs) | Compare relevance and latency | 14b, 14d | Pass | [Checks](#phase-14e-verification) |

## 15 Grounded answers and citations

PRD [15](VectorDB-PRD-v2.md#section18) and plan [page 27](VectorDB-Implementation-Plan-v2.md#document-api-contract-for-enhanced-requests), [page 28](VectorDB-Implementation-Plan-v2.md#r3-test-the-retrieval-pipeline-end-to-end).

| Task | Deliverable | Requires | Status | Evidence |
| --- | --- | --- | --- | --- |
| [15a](VectorDB-Implementation-Plan-v2.md#phase-15-ground-answers-in-source-text) | Freeze the evidence set | 12e | Pass | [Source identity](#phase-15-verification) |
| [15b](VectorDB-Implementation-Plan-v2.md#phase-15-ground-answers-in-source-text) | Check answerability and budget | 15a | Pass | [Token limits](#grounded-answer-review) |
| [15c](VectorDB-Implementation-Plan-v2.md#phase-15-ground-answers-in-source-text) | Validate quotes and labels | 15b | Pass | [Claim checks](#grounded-answer-review) |
| [15d](VectorDB-Implementation-Plan-v2.md#phase-15-ground-answers-in-source-text) | Reject unsupported claims | 15c | Pass | [CPU checks](#grounded-answer-review) |
| [15e](VectorDB-Implementation-Plan-v2.md#phase-15-ground-answers-in-source-text) | Show grounded answers and links | 15d | Pass | [Browser checks](#grounded-answer-review) |

## 16 Worker contract

PRD [16](VectorDB-PRD-v2.md#section19) and plan [pages 29–30](VectorDB-Implementation-Plan-v2.md#shared-worker-messages-and-acceptance-tests).

| Task | Deliverable | Requires | Status | Evidence |
| --- | --- | --- | --- | --- |
| [16a](VectorDB-Implementation-Plan-v2.md#phase-16-isolate-advanced-cpu-engines) | Negotiate engine capabilities | 04d, 05b, 08b, 09b | Pass | [16a](#local-cpu-worker-verification) |
| [16b](VectorDB-Implementation-Plan-v2.md#phase-16-isolate-advanced-cpu-engines) | Export immutable rows and IDs | 16a | Pass | [16b](#local-cpu-worker-verification) |
| [16c](VectorDB-Implementation-Plan-v2.md#phase-16-isolate-advanced-cpu-engines) | Supervise the worker | 16b | Pass | [16c](#local-cpu-worker-verification) |
| [16d](VectorDB-Implementation-Plan-v2.md#phase-16-isolate-advanced-cpu-engines) | Verify live results | 16c | Pass | [16d](#local-cpu-worker-verification) |
| [16e](VectorDB-Implementation-Plan-v2.md#phase-16-isolate-advanced-cpu-engines) | Display actual backend status | 16d | Pass | [16e](#local-cpu-worker-verification) |
| [16f](VectorDB-Implementation-Plan-v2.md#phase-16-isolate-advanced-cpu-engines) | Isolate CPU dependencies | 16e | Pass | [16f](#local-cpu-worker-verification) |

## 17 IVF-RaBitQ

PRD [17](VectorDB-PRD-v2.md#section20) and plan [page 30](VectorDB-Implementation-Plan-v2.md#shared-worker-messages-and-acceptance-tests).

| Task | Deliverable | Requires | Status | Evidence |
| --- | --- | --- | --- | --- |
| [17a](VectorDB-Implementation-Plan-v2.md#phase-17-add-ivf-rabitq-with-faiss-cpu) | Verify Faiss support | 16f, 06c | Pass | [17a](#ivf-rabitq-verification) |
| [17b](VectorDB-Implementation-Plan-v2.md#phase-17-add-ivf-rabitq-with-faiss-cpu) | Train and reload RaBitQ | 17a | Pass | [17b](#ivf-rabitq-verification) |
| [17c](VectorDB-Implementation-Plan-v2.md#phase-17-add-ivf-rabitq-with-faiss-cpu) | Probe and refine | 17b | Pass | [17c](#ivf-rabitq-verification) |
| [17d](VectorDB-Implementation-Plan-v2.md#phase-17-add-ivf-rabitq-with-faiss-cpu) | Measure memory and quality | 17c, 10f | Pass | [17d](#ivf-rabitq-verification) |
| [17e](VectorDB-Implementation-Plan-v2.md#phase-17-add-ivf-rabitq-with-faiss-cpu) | Verify the real backend | 17d | Pass | [17e](#ivf-rabitq-verification) |

## 18 Vamana and DiskANN

PRD [18](VectorDB-PRD-v2.md#section21) and plan [page 30](VectorDB-Implementation-Plan-v2.md#shared-worker-messages-and-acceptance-tests).

| Task | Deliverable | Requires | Status | Evidence |
| --- | --- | --- | --- | --- |
| [18a](VectorDB-Implementation-Plan-v2.md#phase-18a-build-a-vamana-graph) | Check robust pruning | 02a, 04d | Pass | [18a](#vamana-verification) |
| [18b](VectorDB-Implementation-Plan-v2.md#phase-18a-build-a-vamana-graph) | Explore the initial graph | 18a | Pass | [18b](#vamana-verification) |
| [18c](VectorDB-Implementation-Plan-v2.md#phase-18a-build-a-vamana-graph) | Build and validate Vamana | 18b | Pass | [18c](#vamana-verification) |
| [18d](VectorDB-Implementation-Plan-v2.md#phase-18a-build-a-vamana-graph) | Expose the native graph | 18c | Pass | [18d](#vamana-verification) |
| [18e](VectorDB-Implementation-Plan-v2.md#phase-18a-build-a-vamana-graph) | Compare with the exact scan | 18d | Pass | [18e](#vamana-verification) |
| [18f](VectorDB-Implementation-Plan-v2.md#phase-18b-serve-a-diskann-index-on-ssd) | Verify SSD and runtime support | 16f | Not run | — |
| [18g](VectorDB-Implementation-Plan-v2.md#phase-18b-serve-a-diskann-index-on-ssd) | Build the disk index | 18f | Not run | — |
| [18h](VectorDB-Implementation-Plan-v2.md#phase-18b-serve-a-diskann-index-on-ssd) | Serve and measure SSD reads | 18g | Not run | — |
| [18i](VectorDB-Implementation-Plan-v2.md#phase-18b-serve-a-diskann-index-on-ssd) | Expose the disk search budget | 18h | Not run | — |
| [18j](VectorDB-Implementation-Plan-v2.md#phase-18b-serve-a-diskann-index-on-ssd) | Recover an interrupted build | 18i | Not run | — |

## 19 ScaNN and SOAR

PRD [19](VectorDB-PRD-v2.md#section22) and plan [page 30](VectorDB-Implementation-Plan-v2.md#shared-worker-messages-and-acceptance-tests).

| Task | Deliverable | Requires | Status | Evidence |
| --- | --- | --- | --- | --- |
| [19a](VectorDB-Implementation-Plan-v2.md#phase-19-compare-scann-and-soar) | Verify the CPU wheel | 16f | Not run | — |
| [19b](VectorDB-Implementation-Plan-v2.md#phase-19-compare-scann-and-soar) | Map normalized rows | 19a | Not run | — |
| [19c](VectorDB-Implementation-Plan-v2.md#phase-19-compare-scann-and-soar) | Build baseline ScaNN | 19b | Not run | — |
| [19d](VectorDB-Implementation-Plan-v2.md#phase-19-compare-scann-and-soar) | Enable SOAR separately | 19c | Not run | — |
| [19e](VectorDB-Implementation-Plan-v2.md#phase-19-compare-scann-and-soar) | Compare both builds | 19d | Not run | — |

## 20 DiskBBQ

PRD [20](VectorDB-PRD-v2.md#section23) and plan [page 30](VectorDB-Implementation-Plan-v2.md#shared-worker-messages-and-acceptance-tests).

| Task | Deliverable | Requires | Status | Evidence |
| --- | --- | --- | --- | --- |
| [20a](VectorDB-Implementation-Plan-v2.md#phase-20-connect-a-real-diskbbq-index) | Test the local client and entitlement | 16f | Not run | — |
| [20b](VectorDB-Implementation-Plan-v2.md#phase-20-connect-a-real-diskbbq-index) | Verify an isolated mapping | 20a | Not run | — |
| [20c](VectorDB-Implementation-Plan-v2.md#phase-20-connect-a-real-diskbbq-index) | Reconcile the bulk import | 20b | Not run | — |
| [20d](VectorDB-Implementation-Plan-v2.md#phase-20-connect-a-real-diskbbq-index) | Search a filtered index | 20c | Not run | — |
| [20e](VectorDB-Implementation-Plan-v2.md#phase-20-connect-a-real-diskbbq-index) | Confirm the actual DiskBBQ path | 20d | Not run | — |

## 21 Scale and RAG evaluation

PRD [21](VectorDB-PRD-v2.md#section24) and plan [page 11](VectorDB-Implementation-Plan-v2.md#phase-05-measure-recall-and-cost), [page 37](VectorDB-Implementation-Plan-v2.md#phase-21b-evaluate-the-answers-people-read).

| Task | Deliverable | Requires | Status | Evidence |
| --- | --- | --- | --- | --- |
| [21a](VectorDB-Implementation-Plan-v2.md#phase-21a-scale-from-10000-to-one-million) | Freeze inputs and resource limits | 05b | Not run | — |
| [21b](VectorDB-Implementation-Plan-v2.md#phase-21a-scale-from-10000-to-one-million) | Run 10K and 100K | 21a | Not run | — |
| [21c](VectorDB-Implementation-Plan-v2.md#phase-21a-scale-from-10000-to-one-million) | Verify the one-million run | 21b | Not run | — |
| [21d](VectorDB-Implementation-Plan-v2.md#phase-21a-scale-from-10000-to-one-million) | Report supported workloads | 21b | Not run | — |
| [21e](VectorDB-Implementation-Plan-v2.md#phase-21b-evaluate-the-answers-people-read) | Label questions and passages | 11e, 12e | Not run | — |
| [21f](VectorDB-Implementation-Plan-v2.md#phase-21b-evaluate-the-answers-people-read) | Evaluate retrieval variants | 21e | Not run | — |
| [21g](VectorDB-Implementation-Plan-v2.md#phase-21b-evaluate-the-answers-people-read) | Audit answers and abstentions | 21f | Not run | — |
| [21h](VectorDB-Implementation-Plan-v2.md#phase-21b-evaluate-the-answers-people-read) | Publish the release evidence | 21d, 21g | Not run | — |

## Handoff log

Append one entry per attempted task. Use the actual task ID and a unique attempt number as the heading.

~~~text
Task ID and attempt
PRD step and prerequisite evidence
Repository revision and tested changes
Files, functions and contract decisions
Test input, expected outcome and observed outcome
Command or browser action, exit status and evidence path
Actual backend, versions, CPU and resource limits
Status, failures, unrun checks and safe recovery
Next eligible task and first check
~~~

### 00a attempt 1

**Pass.** PRD scope and compatibility, revision `61dba9fdf3b6f75d7f62f017695c8fb04ec148ff`. No tracked changes at entry. Existing untracked planning files, the interview guide and `docs/` were present. Both supplied Word files match the v2 copies here. See `initial-tree.log` for file hashes, status and toolchain. Windows x64, 16 logical CPUs, GCC 16.1.0, Python 3.12.5, Node 24.14.1, npm 11.11.0. CPU only, no scale run or special resource limits.

- In `main.cpp`, VectorDB dispatches to BruteForce, KDTree and HNSW. DocumentDB shares VectorItem, cosine, BruteForce and HNSW, scans below 10 chunks and uses the graph from 10 with a 0.7 cutoff. Workspaces owns both stores per hosted session. Local requests share one workspace.
- In `index.html`, `apiFetch` applies the hosted session header. `loadItems` projects the rounded display vectors with `pca2D`. `runSearch` reads the text, metric, slider and `selAlgo` (HNSW initially). `runBenchmark` re-encodes with random jitter through `textToEmbedding` and fixes k at 5. Reuse and stored-ID selection belong to 01.
- Built `baseline.exe` from the original sources using the README Windows command with the output redirected under the evidence directory. Build exit 0, SHA-256 prefix `F2A8A5516585840C`. The first probe could not connect due to Windows socket error 10013 in the sandbox. See `baseline.probe.log` and `baseline.retry.log`. Retried with loopback access using `python -u build/evidence/phase00-61dba9f/probe.py baseline`, exit 0. The child ran from the repo root with MODEL_ORIGIN unset on port 61955 and was stopped. The pre-existing db.exe was unused.
- `baseline.build.log`, `baseline.http.log` and `baseline.json` capture health true, 20 items, IDs 1–20 and 16 dimensions each. Querying ID 1's coordinates with cosine and k=3 returned IDs [1, 5, 2] at [0, 0.003953, 0.003991] on all three selectors and omitted algorithm (HNSW). Wrong length yielded a JSON error. Existing gaps include unknown algorithms and metrics echoed despite fallback, negative k clamped, malformed k defaulted and a trailing nonnumeric token ignored. Preserve this evidence for 01–03.
- `npm test` exited 0, 2/2 in `baseline.npm.log`. It checks gateway rejection, the public URL, secret exclusion and inline JS parsing. `deploy/build.mjs` rewrites one API declaration and Vercel serves `dist/index.html`. The previous generated page was restored byte for byte. Docker's copy and allowlist cover only main.cpp and httplib.h at baseline.
- The original smoke test always probes model status, checks at least 20 items, self-hits and a write/delete, adds one document and asks with `--ai`, and tests isolation only for HTTPS. Deferred to local doubles in 00c. The next task is 00b for independent engine and vector-only HTTP checks including defaults, benchmarks and graph data.

### 00b attempt 1

**Pass.** Same revision and toolchain as 00a. PRD compatibility, prerequisite [00a](#00a-attempt-1). Moved the existing metrics, VectorItem, three indexes and VectorDB into `vector_engine.h`. Only the free functions needed inline linkage. The shared DocumentDB call signatures and search decisions are unchanged. Added the header to Dockerfile and .dockerignore together. No new dependency. See `engine-inputs.log` and `engine-server.build.log` for fingerprints and the server build (exit 0).

- With `$out = 'build/evidence/phase00-61dba9f'`, changed E1 cosine winner 1 to 99 in a disposable copy only. `g++ -std=c++17 -O2 -Itests "$out/forced_failure.cpp" -o "$out/forced_failure.exe"` exited 0. Running it reported expected ID 99, got 1, exit 1 in `forced.log`. Compiled the correct source with `g++ -std=c++17 -O2 tests/vector_tests.cpp -o "$out/vector_tests.exe"`. Build and run exited 0, 82 checks in `vector_tests.log`. All selectors found A at 0 for cosine, B at 1 for Euclidean and Manhattan. Also checked duplicates, large k, empty data, root and last deletion, reinsertion and the zero-vector convention. Graph seed 42.
- `python -u "$out/probe.py" engine-server vector` launched the rebuilt binary (SHA-256 prefix `CF01D57D8C17B5D5`) on loopback and ran `python tests/vector_api.py http://127.0.0.1:58059`. Exit 0, 132 checks in 28 requests. See `engine-server.http.log` and `engine-server.json`. The original cosine results were reproduced, all nine method/metric pairs worked, the default matched HNSW, the benchmark and graph fields survived, malformed dimensions and NaN were rejected, and marker cleanup restored the original records. No model calls.
- Docker and WSL are absent. Check the allowlisted build context locally and leave the Linux/OpenSSL image build explicitly unverified. Retain `baseline.exe` separately. Next is 00c with the D1 legacy fixture.

### 00c attempt 1

**Pass.** PRD compatibility and the original document path, prerequisite [00b](#00b-attempt-1). Same revision and toolchain as 00a. The [offline runner](../../tests/phase00.py) and [README instructions](../../README.md#offline-regression-checks) reproduce the checks. Raw logs are relative to `build/evidence/phase00-61dba9f/`.

**Changes and safeguards**

- The production entry point still chooses the original Ollama or HTTPS deployment endpoint and checks hosted configuration. `ModelClient` accepts its endpoint and key by constructor. `configureServer` registers the same handlers against the supplied model client and workspaces.
- `tests/rag_server.cpp` compiles its own entry point and binds both ends to loopback with a dummy key. `tests/rag_api.py` supplies synthetic 768D embeddings and deterministic generation behind the real HTTP client. No provider, cloud deployment, credential change or real model inference was used. No test route or model override was added to the shipped server. Stop the disposable processes to discard their state.

**Observed results**

- `python -u tests/phase00.py` exited 0. See `full-run.log` for each compile command, test port, captured responses and general-mode prompt. Fresh binaries in `build/evidence/phase00-qgfp3uvj/` have SHA-256 prefixes `9d64fa5357031585` (server), `8f8824a213534dd7` (engine tests) and `86727124f9f535b3` (document test server). `verify.log` contains full input and output hashes, including the uncommitted sources. It confirms the handlers, retrieval logic and model request code match the original, and all 00a/00b probe responses match apart from latency.
- 82 engine checks and 132 vector API checks passed again. Hosted-style checks passed 290 assertions over 153 requests, local checks 67 over 40. The existing `smoke.run(..., ai=True)` also passed with local doubles. Separate C++ checks verified 29/31-minute idle ages, protection of an in-use workspace, and the 30/120 hourly POST limits.
- D1 used [Bluebird 47](../../tests/fixtures/bluebird.json) without enhanced fields. Insert returned ID 1, one chunk and 768 dimensions. List showed the expected title, preview and 13 words. Search returned chunk 1 at distance 0 and made no generation call. Ask returned “Bluebird 47” with the same ID, text and model. The exact prompt permits general knowledge. Delete cleared the first session and left a different chunk with the same ID in the second. A second local key saw the shared local workspace.
- A separate comparison ran the local contract on both `61dba9f` and the final sources. Only the hardcoded loopback model port changed in disposable source copies so both used the same isolated double. All 40 API responses per build matched after excluding numeric query latency. All 35 model requests per build matched, including the complete prompts. See `d1-compare.build.log` and `d1-compare.log` for the two builds and `python -u build/evidence/phase00-61dba9f/d1-compare.py run` (exit 0).
- Checked 9 and 10 chunks, inclusive distance 0.7, default k=3 and clamping to 1–5. Rejected 767D embeddings, invalid session keys, oversized bodies, document and vector field overflows, excess chunks and excess vectors. All three numeric methods remained available during a simulated model outage.
- `npm test` exited 0, 2/2, see `final.npm.log`. The static test build matched the original test build byte for byte. The previous dist output was restored. `context/audit.log` confirms the Docker allowlist matches COPY and the three files alone built successfully with MinGW. **Not run** on Linux/OpenSSL or Docker because Docker and WSL are unavailable.
- `browser.log` records actual requests and responses. A loopback proxy served the fresh normal server's page with a simulated status failure. Clicked Retry, saw the offline badge, typed “binary tree”, searched using HNSW, KD-Tree and Brute Force, and clicked Compare. Five hits per method and three timings appeared. Insert and refresh showed 21 items. Repeated the three selectors and Compare on the built page with only the API origin redirected to loopback. The hosted-style session header was present. Inserted Lanternbay, asked the fixture question, expanded the correct source under “Bluebird 47” and reloaded the document list. All temporary servers stopped. The stored-vector UI belongs to 01. The numeric equivalent ran via the API.

**Known baseline failures and next step**

`diagnostic.py` ran E2 and E3 on fresh in-memory copies of both builds. See `diagnostic.log`. E2 cosine selected the root (ID 21, 0.051317) instead of the child (ID 22, 0). E3 KD-Tree selected ID 25 rather than the smaller tied ID 24 under Euclidean and Manhattan distance. Brute Force returned the expected winners. The pre-existing mismatches are unchanged and remain open for 02b. The comparison command exited 0 for identical behavior across builds, not for exactness.

Next eligible row is **01a**. Reproduce the two different keyword vectors in `browser.log` and compare the slider with the fixed k=5 in Compare. Keep all Phase 00 tests active. No later phase or release has been marked complete.

### 01a attempt 1

**Pass.** PRD 01, after [00c](#00c-attempt-1), at `61dba9f` with the local Phase 00 files. Logs for this phase are in `build/evidence/phase01/`. The source state and tool versions are in `initial.log`. Both Word inputs matched the v2 documents. The first `node --test tests/query.test.mjs` reproduced the differing coordinates (exit 1 in `01a-before.log`). In index.html, Search and Compare now share normalized deterministic input, metric and slider k. The star uses the same PCA axes as the plotted items. The same test passed with no random draws, identical vectors at k=3, and unchanged coordinates and query point at k=1 (exit 0 in `01a-after.log`). Next is 01b for server versions and Q2–Q3.

### 01b attempt 1

**Pass.** Phase 01 is complete. PRD Step 01 and [01a](#01a-attempt-1) were rechecked on the final tree. The base commit was `61dba9fdf3b6f75d7f62f017695c8fb04ec148ff` with local Phase 00 and 01 changes. The evidence directory below is `build/evidence/phase01/`. The Word input hashes are in `requirements.log`. See `fingerprints.log` for SHA-256 hashes of the tested sources, binaries, build output, screenshots and captured responses.

**Implementation**

- `index.html` shares one request builder between Search and Compare. It accepts keywords, numeric coordinates or a stored ID, displays eligibility and distances, keeps the query point fixed while k changes and ignores out-of-order responses. A write clears the current ranking and comparison. A replacement workspace clears old ID selections.
- `main.cpp` validates both endpoints and preserves the original numeric requests, HNSW default, benchmark timings and rounded `/items` array. The UI uses `/items?versioned=1`. Invalid input, missing IDs and stale versions return HTTP 400, 404 and 409 respectively.
- `vector_engine.h` resolves the original source coordinates, checks the workspace instance and revision, and runs all methods under one lock. Only successful writes advance the revision. Each method returns ordered results, distance, execution time and exactness. An excluded ID can still be traversed and cannot occupy a result slot.
- Tests changed in `tests/vector_tests.cpp`, `tests/vector_api.py`, `tests/rag_api.py` and `tests/query.test.mjs`. The new `tests/phase01.py` shares the disposable server startup in `tests/phase00.py`. The README documents the API and test commands. Python Playwright is an optional test dependency. Production dependencies are unchanged.

**Evidence**

| Check | Command and outcome | Evidence |
| --- | --- | --- |
| Engine, vector HTTP and RAG | `python -u tests/phase00.py` exited 0. Passed 101 engine checks, 390 vector API checks over 131 requests, 296 hosted-style document checks over 157 requests and 67 local document checks over 40 requests. Session isolation, expiry, quotas, smoke tests and model downtime passed. | `verified-native.log` and `build/evidence/phase00-wonb7uvm/` |
| Gateway, build and inline handlers | `npm test` exited 0 with 8/8 passing. The original dist output was restored. | `verified.npm.log` |
| Compiled server and static page | `python -X utf8 -u tests/phase01.py --channel chrome` exited 0. Chrome 159.0.8154.113, Python Playwright 1.59.0. Both pages passed all five groups below. | `browser-verified.log` and `build/evidence/phase01-browser-wrxjlbl4/` |
| Packaging | The Docker COPY inputs alone compiled under MinGW with C++17 and static linking, exit 0. Their hashes match the current sources. The browser test's static build matched the npm build byte for byte. | `isolated.log`, `context-build.log` and `fingerprints.log` |

The browser suite used separate fresh sessions, the starter data and graph seed 42. The static test changed only the build's test API origin in memory to reach a loopback hosted-style server. Each page generated 14 search or comparison requests. The static page sent its session header and the local one did not. The browser evidence directory contains `local-queries.json`, `static-queries.json`, `local-excluded.png` and `static-excluded.png`. Earlier manual checks are in `browser.log`. The interrupted static run was superseded by the complete two-page suite.

1. **Q1** — With model status unavailable after retry, two “binary tree” searches and Compare used the same vector, cosine distance, k=3, instance and revision 20. The IDs were [2, 1, 5]. At k=2 the vector stayed unchanged and the IDs became [2, 1]. The handler test also verified no random draws and a stable projected point during and after the slider change.
2. **Q2** — Euclidean source 1 ranked first at distance zero. Excluding it produced [5, 2] across all three methods. The native S1 precision fixture at 1.00004 and 1.00001 ranked [2, 1] for numeric 1.0, then returned ID 1 for its stored query and ID 2 after exclusion. The HTTP fixture verified the values collide in the rounded display. Snapshot persistence belongs to Phase 09.
3. **Input recovery** — A missing selection produced an explicit error. The short input `1,2` remained editable. Correcting it to 16 coordinates returned [5, 1].
4. **Q3** — The test held the Manhattan reply [2, 5], completed “sushi” with [12, 11] and then released the old reply. The new cards and coordinates remained visible. Inserting ID 21 cleared the comparison and advanced the revision to 21.
5. **Deletion and reload** — The first automated run exposed a slow local DELETE and contradictory eligibility text (`browser-suite.log`, exit 1). The local client now sends an explicit body so the HTTP reader knows its length. A deleted selection shows “unavailable”. Both final runs reached revision 22 within the original timeout, received “Source ID not found” (404), reloaded without ID 21 and returned [1, 5, 2, 4, 3] for source 1.

**Limits and recovery**

All model behavior was simulated locally. No paid inference or deployment occurred. Docker and a usable Linux/WSL environment were unavailable, so the Linux/OpenSSL image remains unverified. The tests create disposable in-memory workspaces and stop their own servers. To reproduce a failure, rerun the documented commands in a new evidence directory. Keep the server and UI versions paired. No data migration is needed.

**Next eligible task is 02a.** Its prerequisite 01b passed. Start with the independent distance and ID-order reference for fixtures E1–E3. The known KD-Tree cosine pruning and tie cases remain for 02b. No Phase 02 task or later release is marked complete.

### 02a attempt 1

**Pass.** PRD Step 02, after 01b. The base commit is `61dba9fdf3b6f75d7f62f017695c8fb04ec148ff`. All 27 Phase 01 fingerprints matched on entry. See `build/evidence/phase02/` for the logs below, including `initial.log`, the original sources, `requirements.log` and `02a-source.log`.

- The independent scan in `tests/exact_tests.cpp` computes each live, eligible distance and sorts by distance then ID with its own comparator. It checks the arithmetic against E1–E3. The old engine returned ID 1 instead of 2 for query (0, 0) against (1, 0.0001) and (1, 0). The original float scores tied. See `baseline.log` (exit 1).
- The first fix still rounded a closer pair in the Euclidean test. A seeded equal-angle case also exposed inconsistent rounding in the reference. IDs 13, 14 and 15 lie at equal angles to (−6, −6), so ID 13 must come first. A hand-checked three-point regression now checks that rule independently. See `scan1.log`, `seedscan.log` and `scan2.log` for the original failures.
- `vector_engine.h` keeps float32 coordinates and uses wider scores, validates dimensions and finite coordinates before writes, skips the excluded ID and orders a bounded max-heap by the full pair. `main.cpp` serializes the score at full precision and retains the prior document scoring arithmetic. No new runtime dependencies.
- `g++ -std=c++17 -O2 -Wall -Wextra tests/exact_tests.cpp -o build/evidence/phase02/02a.exe` and `build/evidence/phase02/02a.exe bruteforce` exited 0. The scan matched 9,960 cases including 128 datasets with seed 202602. The 101 earlier engine checks also passed. See `02a.log` and `legacy.log`.
- `g++ -std=c++17 -O2 build/evidence/phase02/heap.cpp -o build/evidence/phase02/heap2.exe` and the resulting executable exited 0. The synthetic 16D cosine trial compared the same scores and IDs over 64 queries. At k=3 the median time per query for full sort and heap was 838 and 861 ns at 20 rows, 6,246 and 3,559 ns at 100, and 479,350 and 162,500 ns at 4,096. See `heap2.log`. The bounded heap helps the larger inputs and limits storage to k candidates. There is no speed claim for the starter dataset.
- Next is 02b. Both `02a.exe kdtree E2` and `02a.exe kdtree E3` still failed as expected before the tree fix. See `02b-before.log`.

### 02b attempt 1

**Pass.** PRD Step 02, after [02a](#02a-attempt-1), base `61dba9fdf3b6f75d7f62f017695c8fb04ec148ff`. All Phase 02 logs named here are under `build/evidence/phase02/`. The tested tree includes uncommitted changes. `fingerprints.log` records SHA-256 hashes for the exact sources, tests, executable files, page and captures. The final engine hash starts with `8ca2295ba0fadc2a`.

**Behavior and regression cases**

- `vector_engine.h` uses the same bounded heap for both exact methods. Excluded split nodes guide traversal without entering the heap. The Euclidean and Manhattan paths search the far side when the heap has space or the split gap is at most the worst retained distance. Cosine visits both sides. The engine reports its actual traversal policy through `main.cpp` on both routes. `index.html` uses the returned flag for the **Full traversal** label. HNSW remains approximate and is still the default.
- E2 previously returned root ID 1 at about 0.051317. The corrected search returns child ID 2 at zero. E3 previously returned ID 3. Both Euclidean and Manhattan now select ID 2 at distance 1. The first seeded tree mismatch was trial 0 with seed 202602, query (3, 2) and k=12. `baseline.log` preserves all 25 inserted points, their order and both rankings.
- `tests/exact_tests.cpp` now also checks excluded roots and the traversal flag. Each test compares ordered IDs exactly and applies 0.00001 only to distances. The final suite includes empty and singleton data, equal coordinates, close scores, oversized k, root deletion, rebuild, reinsertion and invalid input. The seeded trials cover 64 datasets each in 2D and 16D. No mismatch remained.

**Final verification**

| Command | Observed result | Evidence |
| --- | --- | --- |
| `g++ -std=c++17 -O2 -Wall -Wextra tests/exact_tests.cpp -o build/evidence/phase02/final-exact.exe` then run with `kdtree E2`, `kdtree E3` and no arguments | Exit 0. E2 passed 96 comparisons and E3 passed 108. The full run passed 14,748 per method, including those focused cases. | `final-exact.log` |
| `python -X utf8 -u tests/phase00.py` | Exit 0. Rebuilt both engine tests, server and document fixture. Passed 101 original engine checks, 29,496 exact comparisons, 415 vector HTTP checks in 131 requests, 298 hosted-style document checks in 158 requests and 69 local document checks in 41 requests. The rebuilt Q1 tree now returns [2, 1, 5], matching Brute Force. | `native.log` and `build/evidence/phase00-yioq4uga/` |
| `npm test` | Exit 0. All 9 tests passed, including the server-driven label in Search and Compare. Restored the previous dist output. | `npm.log` |
| `python -X utf8 -u tests/phase01.py --channel chrome` | Exit 0. Both page builds passed six browser checks each. Each sent 16 query requests including five comparisons. The two exact methods agreed on every result. Full traversal appeared for cosine and disappeared on switching to Euclidean. | `browser.log` and `build/evidence/phase01-browser-8hqh_975/` with query JSON and screenshots |
| `g++ -std=c++17 -D_WIN32_WINNT=0x0A00 -O2 -static build/evidence/phase02/context/main.cpp -o build/evidence/phase02/isolated.exe -lws2_32 -lcrypt32` | Exit 0. Checked the Docker allowlist against COPY and built with only the three listed inputs. The npm and browser static artifacts had identical hashes. | `isolated.log`, `context.log`, `fingerprints.log` |

Tests used MinGW GCC 16.1.0, Python 3.12.5, Node 24.14.1 and headless Chrome 159.0.8154.113. The existing runners now include the new exactness and browser checks. Updated `tests/vector_api.py`, `tests/rag_api.py`, `tests/query.test.mjs` and the README. Model tests used local doubles, including malformed embedding and outage checks. The hosted-style browser changed the test API origin to loopback in memory. No remote deployment or provider call occurred.

**Recovery and next step**

Docker and a usable Linux/WSL environment were unavailable. Linux/OpenSSL packaging remains unverified. All test servers used disposable in-memory workspaces. To reproduce a failure, rerun the focused binary with the method and fixture, or use `seeded` for the saved workload. The prior source copies remain in the Phase 02 evidence directory. No migration is required. Next is **03a**, which can start by checking whether the active HNSW graph matches the requested metric. Phase 03 and release R1 remain open.

### 03a attempt 1

**Pass.** PRD Step 03 after [02b](#02b-attempt-1), base `61dba9fdf3b6f75d7f62f017695c8fb04ec148ff` with prior work in the tree. Evidence under `build/evidence/phase03/` includes both document hashes and requirements, original sources, `03a-main.cpp` and `03a-hashes.log`.

- Reproduced the metric mismatch before editing. With data seed 123, graph seed 42 and 256 rows, Euclidean query 43 at breadth 10 returned different IDs for cosine and Euclidean links. See `before.cpp` and `before.log`.
- `vector_engine.h` binds the metric at construction. Each workspace retains up to six validated builds. The key includes revision, metric, M, construction breadth and seed. Writes invalidate old graphs and rebuilding uses surviving IDs in order. Structural failures discard the unpublished candidate and log the settings and insertion order. The document adapter in `main.cpp` binds the original cosine function.
- Compiled `tests/hnsw_tests.cpp` with `g++ -std=c++17 -O2 -Wall -Wextra`. Exit 0. H1 removed entry 13 and then each successive entry until empty. Each rank matched Brute Force and a separate fresh graph. Tested metric and setting changes, breadth reuse, invalid settings, stale builds and explicit rebuilding. `03a.log` records the operation sequence, build time, vector and link bytes, visited counts and every missed query and ID.
- `python -X utf8 -u tests/phase00.py` now includes H1. Exit 0. All previous engine, exact, vector API and document regressions passed. See `03a-regression.log` and `build/evidence/phase00-exwpu08i/`. Reproduce with the same command in a disposable workspace. No data migration. Next is **03b** for API controls and browser checks.

### 03b attempt 1

**Pass.** PRD Step 03 after [03a](#03a-attempt-1). Tested the working tree based on `61dba9fdf3b6f75d7f62f017695c8fb04ec148ff`. Evidence below is under `build/evidence/phase03/`. See `fingerprints.log` for full SHA-256 hashes of the tested files and binaries. The engine hash starts with `b8c3cd4248afb6ab`, server with `a70c5dbce0247430` and website with `cca5669e2b66cd3b`.

**Behavior and choices**

- `main.cpp` returns build settings and identity, layer counts, timing, reachability and effective breadth. `index.html` reads the defaults and limits from the versioned item list and reports the graph used in Search and Compare. `README.md` documents the API. The legacy query still defaults to cosine HNSW, k 5, M 16, efConstruction 200 and efSearch 50.
- The plan gives no numeric boundary for a small demo. Used the existing hosted cap of 100 for automatic builds. Larger local datasets require explicit permission to build a missing or outdated graph. Brute Force remains independently selectable. To bound per-workspace costs the cache holds six current builds, M ranges from 2 through 64 and both breadths have a maximum of 4096. Construction breadth must reach M. Search breadth must cover k and one replacement when excluding an ID.
- Rechecked 03a after separating structural failures from missing builds in `vector_engine.h`. A ten-vector fixture with two groups, Euclidean distance, M 2, efConstruction 20 and seed 1 produced two components. The candidate was discarded and the previous build retained. See `disconnected.log` and `final-native.log`.
- On 48 fixed Euclidean queries over 256 synthetic vectors, the default construction missed ID 172 on query 43 at efSearch 10. Recall at five was 239/240. At 25, 50 and 100 it was 240/240 for each. Mean distinct visits rose from 152.1 to 253.1. The log includes every miss for both additional M 4 configurations. Payload bytes count vector coordinates and links only. These measurements apply to this fixture.

**Final verification**

| Command | Result | Local evidence |
| --- | --- | --- |
| `python -X utf8 -u tests/phase00.py` | Exit 0. 101 engine checks, 29,496 exact comparisons, H1, 641 vector HTTP checks, 303 hosted-style and 69 local document checks. Fixed numeric inputs at 9, 10 and 9 chunks retained the cosine cutoff without calling a provider. | `final-native.log` and `build/evidence/phase00-2w0lkw4z/` |
| `npm test` | Exit 0. All 10 tests passed. The original dist page was restored. | `npm.log` |
| `python -X utf8 -u tests/phase01.py --channel chrome` | Exit 0. Chrome 159 passed both pages and the local 102-vector build, deletion and stale-graph test. All 36 graph responses matched their settings. All 12 comparisons had identical exact results. | `final-browser.log`, `verify.log` with build IDs and `build/evidence/phase01-browser-y6oxmouj/` with query JSON and screenshots |
| `g++ -std=c++17 -D_WIN32_WINNT=0x0A00 -O2 -static build/evidence/phase03/context/main.cpp -o build/evidence/phase03/isolated.exe -lws2_32 -lcrypt32` | Exit 0 with only the Docker allowlisted source files. Verified the COPY list, matching input hashes and matching static builds. | `isolated.log`, `final-context.log`, `verify.log` |

The regression coverage lives in `tests/hnsw_tests.cpp`, `tests/phase00.py`, `tests/vector_api.py`, `tests/rag_server.cpp`, `tests/rag_api.py`, `tests/query.test.mjs` and `tests/phase01.py`. No dependencies or data migrations were added. HTTP document tests used local model doubles. No live provider or deployment was used. Docker and WSL were unavailable, so Linux container packaging remains unverified.

**Recovery and resume**

Reproduce with the commands above using disposable workspaces. The pre-Phase 03 source copies and hashes are under `build/evidence/phase03/`. A failed graph build leaves compatible builds available. Next is **04a**, with 03b passed. First check record ownership and stable IDs across the store and indexes. Phase 04 and release R1 remain open.

### 04a attempt 1

**Pass.** PRD Step 04 after 03b, base `61dba9fdf3b6f75d7f62f017695c8fb04ec148ff` with earlier work in place. Phase 04 evidence is under `build/evidence/phase04/`. Rechecked both Word documents and all 41 previous fingerprints. `collections.h` and `main.cpp` give each workspace a registry with a separate legacy demo. `vector_engine.h` shares immutable records across indexes. `index.html` projects chunks separately by ID. Two collections reused ID 1 independently. A wrong 16D write to 768D changed nothing. `g++ -std=c++17 -Wall -Wextra -O2 tests/collection_tests.cpp` and the binary passed (`04a.log`). The first overlay test saw an unfinished list refresh. Awaiting the refresh fixed it. `node --test tests/query.test.mjs` passed all nine tests (`04a-ui.log`, `04a-ui-rerun.log`). Next is 04b. See 04e for final hashes and regression results.

### 04b attempt 1

**Pass.** PRD Step 04 after 04a. Pinned nlohmann JSON 3.11.3 in `json.hpp` (SHA-256 `9bea4c8066ef4a1c206b2be5a36302f8926f7fdc6087af5d20b417d0cf103ea6`). Updated the Docker inputs. `collection_api.h`, `collections.h` and `main.cpp` expose local-only registration, listing and atomic insertion. `tests/collection_api.py` passed 36 real HTTP requests on a fresh C++17 build, including the page 40 example, W1, malformed JSON, duplicate keys and IDs, zero cosine vectors and isolated 768D insertion. Exit 0 in `04b-build.log` and `04b.log`. No prior state changed on rejection. Next is 04c.

### 04c attempt 1

**Pass.** PRD Step 04 after 04b. `collections.h`, `collection_api.h` and `main.cpp` use a full replacement record for PUT and the expected instance and revision for both edits. A promise barrier in `tests/collection_tests.cpp` held the second writer until the first published. W2 returned a conflict without changing the winning view. Retrying the delete at the new revision succeeded. ID 2 remained retired and the next ID was 3. The focused binary and all 45 requests in `tests/collection_api.py` passed, exit 0 (`04c-writers.log`, `04c-build.log`, `04c.log`). Next is 04d.

### 04d attempt 1

**Pass.** PRD Step 04 after 04c. `collections.h` pins a data snapshot and the corresponding published indexes for the entire read. The HTTP build request performs work outside the publication lock. Concurrent clients can inspect Building, Ready, Stale or Failed in `collection_api.h`. The balanced KD-Tree uses the same immutable records as graph and scan. W3 paused between build reservation and completion across a deletion, then across a newer build. Both earlier tasks stayed stale. W4 pinned a comparison across a write and rejected a previous instance at equal revision. The native suite passed 384 additional exact comparisons. Page 40 returned [1, 2] at distances [1, 3], [2, 1] after replacement and [1] after deletion. A missing or stale build preserved the successful scan row. All 84 HTTP requests passed against the compiled server. Exit 0 in `04d-views.log`, `04d-build.log` and `04d.log`. Next is 04e.

### 04e attempt 1

**Pass.** PRD Step 04 after 04d. Final verification covers 04a through 04e and the earlier behavior they touched. Base `61dba9fdf3b6f75d7f62f017695c8fb04ec148ff` with uncommitted work. Logs below live under `build/evidence/phase04/`. The source and build manifest is `fingerprints.log`. SHA-256 prefixes are `78eefd18aceb44de` for collections, `0f05e3b51c5f0ee3` for the API and `af922982b7382eb2` for the page.

**Delivered behavior**

- `index.html` shows Collections only when the server enables it. The panel reads the catalog, dimensions, metrics, supported methods, limits, defaults, build states and results from the server. It supports batch entry, replacement, deletion, stored and typed queries, exclusion, index builds and comparisons. Conflicts refresh the version and preserve the draft. Only a user action retries a write.
- The local server assigns collection IDs and returns an instance ID plus revision. Clients submit both in JSON. GET vectors and indexes provide the current state. A build runs to completion on the requesting HTTP worker while concurrent readers and writers can proceed. A late or invalid candidate cannot replace a valid index. The page and API use the latest ready match by default. API callers can pin a build ID.
- `README.md` describes the API, ownership and build inputs. `json.LICENSE.MIT` accompanies the pinned header. No external database or inference service is required for numeric collections. All new collections are local and in memory. Restarting the process discards them. Persistence belongs to Phase 09.

**Final checks**

| Command | Verified result | Evidence |
| --- | --- | --- |
| `python -X utf8 -u tests/phase00.py` | Exit 0. W1–W4, reset, 384 additional balanced tree comparisons, 91 collection HTTP requests, 101 vector checks, 29,496 original exact comparisons, H1, 641 demo API checks, 307 hosted-style and 69 local document checks. A disconnected graph with seed 1 failed while build `554160950-1825496626-3970705046-2339590992-1` remained usable. | `final-native.log` and `build/evidence/phase00-u0qlv3il/` |
| `python -X utf8 -u tests/phase01.py --channel chrome` | Exit 0. Chrome 159 exercised every collection route, both page variants, missing builds, all three algorithms, two independent dimensions and the conflict retry. A real document insertion, Ask AI and deletion against a local model double left the demo list, revision and rankings unchanged, including a user record with category doc. | `final-browser.log` and `build/evidence/phase01-browser-8rxb05dj/` with screenshots and response captures |
| `npm test` | Exit 0. All 11 tests passed. Static output matched the browser build and the previous dist page was restored. | `npm.log`, `verify.log` |
| `g++ -std=c++17 -D_WIN32_WINNT=0x0A00 -O2 -static build/evidence/phase04/context/main.cpp -o build/evidence/phase04/isolated.exe -lws2_32 -lcrypt32` | Exit 0 using only the six Docker-listed inputs. The page 40 replay returned IDs [1, 2] at [1, 3], then [2, 1] at [3, 4], then [1] at [4]. The stale method reported a conflict alongside a successful scan until rebuilt. | `isolated.log`, `final-context.log`, `replay.py`, `replay.log` |

The test runners now include `tests/collection_tests.cpp`, `tests/collection_api.py`, `tests/collection_browser.py`, `tests/query.test.mjs` and the hosted isolation assertions in `tests/rag_api.py`. No live model, deployment or existing user dataset was involved. Docker and WSL were unavailable. Linux/OpenSSL container packaging remains unverified.

**Recovery and resume**

Run the commands above in disposable workspaces. Preserve any live in-memory collection before restarting. Rejected mutations retain the last published version. Original source copies and document checks are in `before/`, `initial.log` and `requirements.log`. Next is **05a** after 04e. Start by verifying the reproducible query export and dataset fingerprint requirements. R1 remains open until Phase 06.

### Phases 00 to 04 audit

**Pass for tasks 00a through 04e on Windows.** Rechecked the working tree based on `61dba9fdf3b6f75d7f62f017695c8fb04ec148ff` against the proposal and v2 plan. Logs below are relative to `build/evidence/audit04/`. The earlier entries record the original runs.

**Findings and fixes**

- The previous server accepted a valid insert followed by trailing garbage and advanced the revision from 21 to 22. It also lost escaped Unicode. The new build rejects the invalid body at revision 21 and preserves accented text and emoji. See `before.log` and `after.log`. Oversized IDs, invalid document embeddings and a failed second chunk leave stored data intact.
- The default 20 records and 16D encoder now live in [demo.json](../../demo.json). The page reads the dimension, vocabulary, groups, models, methods, defaults and limits from the API. [Local configuration](../../README.md#optional-configuration) explains how to change the dataset and model settings. The starter defaults and the hosted gateway model contract are preserved.
- Equal-distance HNSW candidates use ID ordering. A failed collection switch closes the previous editor. Query changes invalidate stale results. Document errors retain typed input. A one-dimensional dataset plots with a finite zero second coordinate.

| Verification | Result | Evidence |
| --- | --- | --- |
| `python -X utf8 -u tests/phase00.py` | Exit 0. 101 vector checks, 29,496 exact comparisons plus 384 balanced tree comparisons, H1, W1–W4, 665 vector API checks, 91 collection requests and 319 hosted-style plus 81 local document checks. | `native.log`, `build/evidence/phase00-8v5em72m/` |
| `python -X utf8 -u tests/phase01.py --channel chrome` | Exit 0. Chrome 159 passed the local and static pages, an alternate 4D demo, 2D and 768D collections, failed switch and recovery, conflict retry, document errors and successful insert, ask and delete. Captured exact methods agreed in all 12 comparisons. | `final-browser.log`, `build/evidence/phase01-browser-t9xgg_75/` |
| `npm test` | All 12 passed. The generated static page matched the browser test build. The prior dist page was restored. | `npm.log`, `verify.log` |
| Isolated build and page 40 replay | The six Docker build inputs compiled with MinGW. The runtime demo file matched the source. Expected IDs [1, 2], [2, 1] and [1] and stale index behavior passed. | `isolated.log`, `context.log`, `replay.py`, `replay.log` |
| Local executable | Backed up the previous ignored binary to `before/db.exe` and copied the tested server to `db.exe`. Custom model names, endpoint and 3D document retrieval passed. Startup rejected an invalid dataset and zero embedding dimension. | `config.py`, `config.log`, `fingerprints.log` |

**Limits and resume**

All model calls used local doubles. No live inference or deployment was performed. Docker and WSL were unavailable, so the Linux/OpenSSL image remains unverified. Launch the current executable from the repository root with the matching page and demo file. If rolling back, restore the matching sources and binary together from `before/`. The next task is **05a**. R1 remains open through 06c.

### 05a attempt 1

**Pass.** PRD Step 05 after 04e, base `d4cc78813ce6616232b282ac187e4b17c1646cb9`. Evidence under `build/evidence/phase05/`. Both supplied documents matched the local v2 Word files byte for byte (`initial.log`). The earlier demo comparison did not persist a repeatable workload.

- `benchmark/workload.py` saves exact little-endian float32 rows in ID order, separate warm-up and evaluation files, generator version, seed, query kinds, metric, filters, protocol and SHA-256 fingerprints. `benchmark/runner.cpp` exports the independent full ranking prefixes using `benchmark/reference.h`, shared with the E1–E3 tests in `tests/exact_tests.cpp`.
- Built both C++ targets with `g++ -std=c++17 -O2 -Wall -Wextra`. Exit 0. All 29,496 exact comparisons passed (`exact.log`). The focused `tests/phase05.py` fixtures produced byte-identical inputs and 200 identical ordered reference answers twice for 1,000 × 16D, seed 202605. The training SHA-256 starts with `67231e7c38770345`. Reversing the bytes failed validation. M1 returned 2/3, excluded empty references and rejected duplicate hits. M2 returned 50 and 95 microseconds (`05a.log`). Next is 05b for timing, memory and independent verification.

### 05b attempt 1

**Pass on Windows.** PRD Step 05 after [05a](#05a-attempt-1), base `d4cc78813ce6616232b282ac187e4b17c1646cb9` with the Phase 05 working tree. Paths below are relative to `build/evidence/phase05/`. See `full/build.json` and `context.log` for source hashes and compiler flags. The tested runner SHA-256 starts with `653c5494f3bbf1b4`.

**Implementation**

- [Run the benchmark](../../README.md#local-search-benchmarks) with Python 3.10+ and C++17. `benchmark/run.py` builds the native runner and saves settings before measurement. `benchmark/runner.cpp` uses the actual versioned collection reads. `collections.h` keeps sub-microsecond timing and `vector_engine.h` adds optional evaluation counts and graph payload accounting. Diagnostics run separately and must reproduce every timed ranking. The server's microsecond fields, website and quick comparison are unchanged. `.vercelignore` keeps the local runner out of the site.
- `benchmark/memory.h` records process resident bytes and the high-water mark through build completion. Each method runs alone for memory measurement. The shared collection and starter demo have separate profiles. Calculated payload sizes are reported separately. The scan has no extra index. The HNSW build for the isolated 10,000 × 768D workload took 20,215,456 µs, used 3,313,680 calculated index bytes and reached 51,740,672 peak process bytes. See `full/10000x768/hnsw.json`. The timed graph ID ends in `1550354732-2` in `full/10000x768/summary.json`.
- Used Euclidean distance, workload seed 202605, graph seed 42, M 16, construction breadth 200 and search breadth 50. Revision 1 includes one batch in ID order with no exclusions or filters. The proposed 95% mean recall target applies at both k values. Chose a configurable 256 MiB ceiling for isolated resident and peak bytes because the plan gives no numeric memory budget. A manual selection takes priority. Missing memory prevents qualification. If HNSW fails, use the exact scan when it fits or show it as a reference.

**Measured results at k = 10**

All four workloads were synthetic. No representative 768D corpus was present. Values below are pooled over 300 timed searches per method in the first run. Each exact method matched every reference ID in order. Timing varies with machine load and is not a release guarantee.

| Rows × dimensions | HNSW mean recall | Missed IDs across repetitions | Suggested method | Suggested p95 (µs) |
| --- | --- | --- | --- | --- |
| 1,000 × 16 | 100% | 0 | KD-Tree | 24.5 |
| 10,000 × 16 | 99.8% | 6 | HNSW | 146.0 |
| 1,000 × 768 | 99.2% | 24 | HNSW | 413.8 |
| 10,000 × 768 | 75.1% | 747 | Brute Force | 8,562.5 |

HNSW missed the recall target in the largest 768D test despite a p95 of 1,390.7 µs. Both k values, all method timings, per-run ranges and individual misses remain in each workload's `summary.json` and `samples.jsonl`.

**Verification**

| Command | Result | Evidence |
| --- | --- | --- |
| `python tests/phase05.py` | Exit 0. Rechecked 05a, M1, M2, data leakage, corrupt inputs, memory and recall thresholds, missing counters, manual selection, all three metrics and same-build replay. | `focused-final.log`, `build/evidence/phase05-tests-6d8f30v3/` |
| `python benchmark/run.py --output build/evidence/phase05/full` then `python tests/phase05.py --verify build/evidence/phase05/full` | Exit 0. 7,200 measurements. Each method ran 10 warm-ups and 100 measured queries in three rotating orders at k=5 and k=10. Independently recomputed recall, misses, p50, p95 and ranges from the raw samples. | `full.log`, `verify.log`, `full/` |
| `python -X utf8 -u tests/phase00.py` | Exit 0. 101 engine checks, 29,496 exact comparisons, H1, W1–W4, 384 balanced-tree checks, 665 vector API checks, 91 collection requests and 319 hosted-style plus 81 local document checks. | `native-final.log`, `build/evidence/phase00-209smn6e/` |
| `python -X utf8 -u tests/phase01.py --channel chrome` and `npm test` | Exit 0. Chrome 159 passed local and static search, comparison, collection controls, conflict retry, alternate configuration and document isolation. All 12 JavaScript tests passed. The static outputs matched and the prior dist page was restored. | `browser-final.log`, `build/evidence/phase01-browser-cm4zg1wf/`, `npm.log`, `context.log` |
| Same-build replay with `repeat.py` and a fresh CLI build with `--replay build/evidence/phase05/full/1000x16 --manual hnsw --budget-mib 1` | Exit 0. All 7,200 replayed rows reproduced ordered IDs, distances, misses, recall and evaluation counts. No absolute timing comparison. The separate CLI replay excluded all methods at 1 MiB, retained the exact reference and honored the manual HNSW choice. | `repeat.log`, `repeat/`, `replay-cli.log` |
| Isolated C++17 build with `-D_WIN32_WINNT=0x0A00 -O2 -static -lws2_32 -lcrypt32` and `tests/collection_api.py` | Exit 0. Only the six Docker build inputs were present in the source directory. Passed all 91 collection requests against the resulting server. | `isolated.log`, `isolated-api.log` |

**Limits and recovery**

The initial sandboxed API run hit Windows loopback error 10013 and the sandboxed browser run stalled before tests. Both suites passed with local server access. All document tests used local model doubles. Docker and WSL were unavailable, leaving the Linux/OpenSSL container and Linux memory counters unverified. No deployment or live inference took place. Benchmarks write to separate directories and leave existing collections and the site untouched. Reuse a saved workload with `--replay` and a new output directory. No migration is needed.

Next is **06a** after 05b. Start with seeded IVF-Flat training and assignment. R1 stays open through 06c.

### 06a attempt 1

**Pass.** PRD Step 06 after 05b, base `d4cc78813ce6616232b282ac187e4b17c1646cb9` with Phase 05 changes. Local evidence is under `build/evidence/phase06/`. The two supplied Word files matched the v2 project copies. See `initial.log` and `before/`. `vector_engine.h` trains on a seeded shuffle of distinct routing points, up to 1,024 or nlist if larger. This bounds training work while retaining enough centers. Cosine normalizes before deduplication. Every original, including duplicates, is assigned again after training. `collections.h` uses the versioned build workflow. Compiled `tests/ivf_tests.cpp` with `g++ -std=c++17 -Wall -Wextra -O2`. Exit 0. Seed 681 recovered an empty cluster. Replay, ID coverage, final assignment, invalid training inputs, failed builds, supersession and late publication passed (`06a.log`). Next is 06b.

### 06b attempt 1

**Pass after correction.** PRD Step 06 after 06a. Fixed-center I1 returned 4 at 0.9, then 5.5 at 0.6, then 4 after deletion. The first exhaustive seeded run found a cosine tie at seed 606, query 3, rank 29. Two positive multiples differed in the final bit and ID 24 displaced ID 17. See `build/evidence/phase06/06b-debug.log` for the original order and query. `vector_engine.h` now scales each nonzero collection vector by its largest absolute coordinate before cosine accumulation. Legacy demo arithmetic is unchanged. `collections.h` scores original records from selected lists with exclusions and category filtering. Recompiled and ran `tests/ivf_tests.cpp` as for 06a. Exit 0. I1, 768 independent seeded comparisons, invalid inputs, pending reads, insert, replacement and delete passed (`06b-fix.log`). Next is 06c and R1.

### 06c attempt 1

**Pass on Windows, including R1.** PRD Step 06 after 06b. Base `d4cc78813ce6616232b282ac187e4b17c1646cb9` plus local changes. Evidence paths below are relative to `build/evidence/phase06/` unless otherwise indicated. Source fingerprints and compiler details are in `context.log` and `final/build.json`.

**Implementation**

- `vector_engine.h` now uses seeded K-Means++ initialization on the 06a sample to spread initial centers across the data. It uses no category labels. The final assignment covers every live ID. The iteration limit is 50. The final tests include a second empty-cluster fixture with seed 76786.
- `collections.h`, `collection_api.h` and `main.cpp` expose IVF-Flat for Euclidean and cosine searches. Changing probes reuses a compatible build. Changing list count, metric or seed requires a matching build. Writes invalidate old membership. Manhattan keeps the original three methods.
- `index.html` reads supported methods, defaults and limits from the server. Search and Compare show actual build and query diagnostics, including centers, scanned lists, candidates, recall and missed IDs. The exact reference runs outside the IVF timer. The site has no benchmark results or cluster assignments embedded in it.
- Fixed the benchmark order rotation across k values. Corrected test assumptions about failed versus stale builds and the slider value after reloading the page. Reran the affected suites on the final sources.

**R1 verification**

| Command or check | Result | Evidence |
| --- | --- | --- |
| `python -X utf8 -u tests/phase00.py` | Exit 0. 104 engine checks, E1–E3, 29,496 exact comparisons, H1, W1–W4, 384 balanced tree checks, I1 and 768 seeded IVF comparisons. Covered pending and late builds, repeated training, exclusions, filters, inserts, replacements and deletes. | `native-final.log`, `build/evidence/phase00-04f5parz/` |
| HTTP and documents in the same run | Default HNSW and all named methods passed. 765 demo API checks, 122 collection requests including the page 40 example, 319 hosted-style and 81 local document checks. Insert, search, ask and delete used local model doubles. | `native-final.log` |
| `python -X utf8 -u tests/phase01.py --channel chrome` | Exit 0. Chrome 159 exercised the local and built static pages. Four-method Search and Compare at k=3, new k, insert, delete, graph and IVF build reuse, disabled settings, errors, reversed replies and retained inputs passed. Also exercised local collections, an alternate demo and document isolation. | `browser2.log`, screenshots and requests in `build/evidence/phase01-browser-rwkbp8t0/` |
| `npm test` and isolated packaging | All 12 JavaScript tests passed. The static page matched the one tested in Chrome. Restored the prior dist page. Verified the Docker input allowlist, then compiled only the six source inputs with `g++ -std=c++17 -D_WIN32_WINNT=0x0A00 -O2 -static main.cpp -o isolated.exe -lws2_32 -lcrypt32`. All 122 collection requests passed again. | `npm.log`, `context.log`, `isolated.log`, `isolated-api.log` |
| `python tests/phase05.py` | Exit 0. M1, M2, all three metrics, profiles, recommendation thresholds, manual selection, data validation and replay passed. | `focused-final.log`, `build/evidence/phase05-tests-aeh_r7ba/` |
| `python benchmark/run.py --output build/evidence/phase06/final` then `python tests/phase05.py --verify build/evidence/phase06/final` | Exit 0. Verified 14,400 raw samples at k=5 and 10 for 1,000 and 10,000 synthetic vectors in 16D and 768D. Each configuration used 10 warm-ups and 100 measured queries in three runs. | `final.log`, `verify-final.log`, `final/` |
| Same binary and inputs via `repeat.py` | All 14,400 rows reproduced ordered IDs, distances, references, missed IDs, evaluation counts, scanned lists and recall. Centers, list sizes, training IDs and iteration counts matched. | `repeat.log`, `repeat/` |

**Observed results**

At 10,000 synthetic Euclidean vectors with 64 lists, seed 42 and k=10, the measured mean recall was as follows.

| Dimensions | 1 probe | 4 probes | 16 probes | 64 probes | p95 at 16 probes | Peak process bytes after build |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 16 | 44.6% | 86.4% | 100% | 100% | 94.7 µs | 9,785,344 |
| 768 | 28.6% | 72.7% | 99.5% | 100% | 5,267.9 µs | 53,051,392 |

Both 10,000-row runs selected 16 probes under the 95% recall and 256 MiB limits. One and four probes missed the target on these workloads. Full probing matched Brute Force across the tested workloads. The numbers describe this Windows machine under concurrent load. Real embedding quality and deployment latency remain unmeasured.

**Limits and recovery**

Docker and WSL were unavailable. The Linux/OpenSSL container remains unverified. No deployment or live model call was made. The root `db.exe` matches the tested native server. See `fingerprints.log` and `before/db.exe` for the previous binary. Restore the matching sources, page and binary together if reverting. The test servers were disposable. No migration is needed.

Next is **07a**. Start with real search events on a pinned revision. R2 remains open for later phases.

### Phases 05 and 06 audit

**Pass on Windows after corrections.** Compared the supplied Word files with the v2 copies by SHA-256. Both matched. Checked the Phase 05 and 06 tasks, fixtures M1, M2 and I1, and R1 against the working tree based on `d4cc78813ce6616232b282ac187e4b17c1646cb9`. Evidence is in `build/evidence/audit56/`. Use this audit for the latest measurements. The earlier handoffs describe the earlier builds.

**Issues reproduced and fixed**

- A two-vector demo advertised two lists but used four when the API caller omitted `nlist`. The handler now uses the same count-based default as the website. The request returned HTTP 200 on retest. An explicitly excessive list count still returns HTTP 400.
- Collection search omitted the build duration, causing the details panel to show `NaN ms`. The response now includes the measured time from the pinned build. The page omits absent measurements.
- An unbuilt list or seed change could prevent all collection comparisons. Compatible methods now retain their results, and unavailable methods show the reason. Invalid settings in the demo become visible for correction. See `before.log`, `after.log` and `browser.log`.
- The benchmark now collects IVF list IDs and candidate counts in the separate diagnostic pass. It reads build memory before making large JSON copies of learned centers. Replay preserves saved list and probe settings. Invalid manual choices for the selected workload fail before creating output.

**Verification**

| Check | Result | Local evidence |
| --- | --- | --- |
| `python tests/phase00.py` | Passed 104 engine checks, 29,496 independent exact comparisons, H1, I1, 768 seeded IVF comparisons, W1–W4, 384 balanced-tree checks, 765 demo API checks, 123 collection HTTP requests and 400 document API checks. | `native.log`, `build/evidence/phase00-1gyjpqq1/` |
| `python tests/phase01.py --channel chrome` and `npm test` | Passed in Chrome 159 on local and built static pages, including the alternate 4D dataset, hidden invalid inputs, changed lists, build times and partial comparison. All 12 JavaScript tests passed. The static output matched and the previous dist page was restored. | `browser.log`, `build/evidence/phase01-browser-qhw8gjac/`, `npm.log`, `context.log` |
| `python tests/phase05.py` and `--verify` | Passed M1 and M2, three metrics, independent exports, memory and manual selection. Rechecked all 7,200 original Phase 05 samples. A further 3,600 samples with seed 713, seven lists and 2, 5 and 7 probes verified that the runner honors alternate settings. | `focused.log`, `verified-final.log`, `settings.log`, `custom/` |
| `python benchmark/run.py --output build/evidence/audit56/final`, export verification and same-build replay | All 14,400 rows passed. Ordered IDs, distances, misses, recall, lists and counts matched both the replay and the earlier Phase 06 run. Timings vary. | `full.log`, `verify.log`, `repeat.log`, `results.log`, `final/build.json` |
| Isolated Windows build from the six Docker source inputs | C++17 with MinGW, `-O2 -static -D_WIN32_WINNT=0x0A00 -lws2_32 -lcrypt32`. Passed the 123 collection HTTP requests again. | `isolated.log`, `isolated-api.log` |

The website takes data, dimensions, supported metrics, IVF defaults, measured timings, lists, distances and recall from the server. The specified benchmark sizes, default sweep, test fixtures and interface labels remain explicit. On 10,000 synthetic Euclidean vectors at k=10, 16 probes gave 100% mean recall in 16D and 99.5% in 768D. Pooled p95 was 109.9 µs and 8,280.7 µs respectively under concurrent load. Probing all 64 lists reproduced the exact rankings in both runs.

The tested `db.exe` is in the repository root. See `binaries.log` for hashes and `before/` for the previous executable and matching files. Smoke tests used disposable servers and local model doubles. Docker and WSL were unavailable, so Linux packaging remains unverified. No live inference or deployment took place. Next is **07a**.

### 07a attempt 1

**Pass on Windows.** PRD Step 07 after 06c, base `8a1c267b7b9aa41ded1cf5a716faa563b4ad32a8` plus local changes. The two supplied Word files matched the v2 project copies by SHA-256. Evidence below is relative to `build/evidence/phase07/`. See `context.log`, `fingerprints.log` and the initial missing-recorder failure in `before.log`.

`vector_engine.h`, `collections.h`, `collection_api.h` and `main.cpp` now accept optional search recording. Use `trace=1` on demo Search or `"trace": true` on collection Search. The server caps events at 1,024 to bound response size. An optional `traceLimit` can reduce that cap. The ordinary search runs first. A separate untimed run against the same locked demo or pinned collection must match its ordered IDs and native scores. Compare and the benchmark runner keep event recording off. Graph diagnostics remain separate.

The response keeps the resolved query and version once. Each event carries its ordinal, method, build ID, type, reason and relevant decision data. The demo tree and scans have no independent build, so their build ID is null. Top-k changes report rank and displaced ID. KD-Tree records actual branch tests. HNSW records layer entry, admitted and rejected neighbors, expansions, descent and stopping. IVF reports routing order, selected and skipped lists, scored candidates and the actual lists containing missed IDs.

| Check | Verified result | Evidence |
| --- | --- | --- |
| `g++ -std=c++17 -Wall -Wextra -O2 tests/trace_tests.cpp` and native execution | T1 passed for all 11 supported method and metric pairs with exclusion, recording off, on and capped at one. KD equality, strict pruning and cosine traversal passed. On I1 the second probe displaced 4 at distance 0.9 with 5.5 at 0.6. | `trace.log` |
| `python -X utf8 -u tests/phase00.py` | Exit 0. 104 engine checks, 29,496 independent exact comparisons, H1, I1, 768 seeded IVF comparisons, 384 balanced tree checks, W1–W4, T1 and HTTP tests passed. The 319 hosted-style and 81 local document checks used local doubles. | `native.log`, `build/evidence/phase00-otz7y9kh/` |
| `python tests/phase05.py` | Exit 0. M1, M2, workload validation, recommendations, exports and same-build replay passed. Checked 10,800 raw samples across the initial run, replay, cosine and Manhattan. | `benchmark.log`, `build/evidence/phase05-tests-u_1m_zm2/` |
| Final HTTP checks on the native server and a separate build from the six Docker-listed sources | Both passed 774 demo checks, 123 collection requests and `tests/trace_api.py`. Covered capped prefixes, ranked deltas, filter and source exclusion, stale versions, invalid limits, benchmark isolation and preserved precision for near-identical records. | `inputs.log`, `api-final.log` |

Windows sandbox error 10013 blocked the first loopback probe. The disposable local servers passed with loopback access. The next task was 07b.

### 07b attempt 1

**Pass on Windows.** PRD Step 07 after 07a on the same working tree. Evidence is in `build/evidence/phase07/`. The README covers usage, limits and regression commands.

`index.html` offers **Record search for replay** when the server advertises support. The demo and local collections share the plot and event controls. Back, Step and Finish reconstruct a bounded prefix of actual decisions. The event list supports keyboard navigation. Truncated recordings show the complete result separately. Replacing the query clears the old list. Before playback starts and before each move, the page checks the live instance, revision and applicable build. A delayed reply cannot restore a discarded list.

The plot fits the mean and axes to stored records. Queries and IVF routing centers reuse that transform. The versioned demo list preserves float precision while plain `/items` retains its original display rounding. Scores and splits use original dimensions. Document overlays stay outside the fit.

| Check | Verified result | Evidence |
| --- | --- | --- |
| `npm test` | Exit 0, 13 tests. Empty, single, identical, collinear, small and large coordinates, orientation, stored queries and delayed replies passed. | `npm-final.log` |
| Chrome 159 via `tests/phase01.py` helpers using the 07a server and RAG fixture | Exit 0. Local and built static pages passed all four methods, Back then Step, Finish, keyboard controls, one-event truncation, fixed query pixels after changing k, out-of-order validation replies, Compare isolation, alternate demo and existing document tests. | `chrome.log`, screenshots and request logs in `browser-ba0bcsxo/` |
| Local collection and external writer checks in the same run | Verified all four collection methods, single-record 768D projection, invalidation after a demo write, a replaced IVF index and a rebuilt collection tree at the same revision. | `tests/trace_browser.py`, `tests/collection_browser.py`, `browser-ba0bcsxo/collection-replay.png` |

The repeated-decimal test initially exposed a false direction. Averaging offsets from one record fixed it. Earlier browser runs recorded a reset after a bodyless fixture DELETE and a test that clicked Finish after the one-record scan had already finished. The second writer now sends an explicit body and closes its connections. The short replay test verifies the disabled state, goes back and exercises Finish. See `duplicate-before.log`, `browser.log` and `browser-final.log` for these earlier failures.

The root `db.exe` matches the tested Windows server. The static test build matched the Chrome build. Restored the prior ignored dist page from the Phase 05–06 audit backup. Source and binary hashes are in `fingerprints.log`. The previous server, page and engine sources are in `before/` for rollback together. No new dependency, migration, deployment or live provider call. Docker and WSL were unavailable, leaving the Linux/OpenSSL image unverified.

Next is **08a** after 06c. Check eligibility against fixture F1 and rerun T1 after filter changes. R2 awaits 08c, 09c and 10f.

### 08a attempt 1

**Pass on Windows.** PRD Step 08 after 06c. Started from `8a1c267b7b9aa41ded1cf5a716faa563b4ad32a8` with the Phase 07 working tree. Evidence for 08a–c is under `build/evidence/phase08/`. See `context.log` for the starting state and `before/` for the prior sources and executable.

`collections.h` publishes category membership with each record revision. `vector_engine.h` maintains the demo index under the existing write lock. A read uses live IDs for the selected category minus the exclusion. Brute Force scans those IDs. A KD-Tree split can guide traversal even if its record cannot enter the results.

The first test build exposed missing membership support in `missing.log`. After implementation, `tests/filter_tests.cpp` passed F1. Query 0, Euclidean k=3, category cs, exclude 4 returned [5, 6]. Moving 2 into cs gave [2, 5, 6]. Deleting 5 gave [2, 6]. The original pinned view still returned [5, 6]. A conflicting edit failed and the last food membership disappeared. Unknown categories scored zero vectors. See `08a.log`, `08a-demo.log` and `native2.log`. Next was 08b.

### 08b attempt 1

**Pass on Windows.** Filtered HNSW keeps a separate navigation queue and eligible result heap. Base-layer expansions start at the larger of k and efSearch, doubling when short up to four times the initial value or 4096, whichever is smaller. Replay records navigation and widening. IVF-Flat reports actual lists, eligible candidates evaluated and whether it scored every eligible ID.

In the 96-row test, five records qualified after excluding 91. The small graph search widened twice and stopped at 12 expansions without returning an ineligible record. Increasing breadth reached the same IDs as the exact scan through nonmatching nodes. One IVF probe scored no eligible vectors. Four probes scored all five and reproduced the exact ranking. Unknown categories triggered zero distance evaluations and zero probes. T1 capped and unrecorded ranks agreed. See `08b.log` and `native2.log`. Next was 08c.

### 08c attempt 1

**Pass on Windows.** The demo and collection APIs share category and exclusion semantics across Search and Compare. The page builds options from current records, keeps an empty selection distinct from all categories and clears stale results. Responses distinguish a shortage of eligible records from a search budget miss. An exact scan reuses the filter. The benchmark saves category labels and request settings and applies them to its independent reference, timing, diagnostics and replay.

| Check | Verified result | Evidence |
| --- | --- | --- |
| `python -X utf8 -u tests/phase00.py` | Exit 0. F1, T1, H1, I1, W1–W4, 104 engine checks, 29,496 exact comparisons, 384 tree checks and 768 IVF comparisons passed. The HTTP suite passed 774 demo checks, 123 collection requests, trace checks and 131 filter requests. Local doubles covered 319 hosted-style and 81 local document checks. | `native2.log`, `build/evidence/phase00-sx96q0fd/` |
| `python tests/phase05.py` | Exit 0. Verified 22,800 samples across three metrics, filtered and unfiltered replay, unknown categories and sparse matches. Checked ranks, eligibility, counters, recall and percentiles. | `benchmark.log`, `build/evidence/phase05-tests-nw6zktw0/run/` |
| `python benchmark/run.py --sizes 1000 --dims 16 --category cluster-0 --exclude-id 1 --ef-search 1 --output build/evidence/phase08/cli` then `python tests/phase05.py --verify build/evidence/phase08/cli` | Both exited 0. Verified 3,000 additional exported samples. | `cli.log`, `cli-verify.log`, `cli/` |
| `npm test` | Exit 0, 14 passed, including delayed replies and a literal empty category. | `npm-final.log` |
| Chrome 159 via the `tests/phase01.py` helpers using the native suite binaries | Exit 0. Local and static pages passed Search, Compare, exclusions, replay and invalidation. Local F1 covered both shortfalls, exact retry, all four methods, edits, deletion and a disappearing category. Alternate 4D configuration and document regressions passed. | `chrome-retest.log`, `browser-1_gde8uq/` |
| Windows rebuild using only the six Dockerfile inputs | Exit 0. Repeated demo, collection, trace and filter HTTP suites on this binary. | `inputs.log`, `isolated-final.log`, `isolated-api.log` |

The first full native run exposed a missing KD-Tree cosine traversal flag when exclusion left no matches. The flag now survives the early return. See `native.log` and `native2.log`. Two earlier browser runs interacted with the collection dialog during loading. The tests now wait for the dialog to accept input before creating or switching collections. See `chrome.log`, `chrome-final.log` and the passing rerun above.

The root `db.exe` matches the tested Windows server. The static test page matched the browser build, then the prior ignored dist page was restored. See `fingerprints.log`. No dependency change, migration, deployment or live inference. Docker and WSL were unavailable, so the Linux image remains unverified.

Next is **09a**. Verify S1 and repeat F1 on a reopened collection when Phase 09 adds restore. R2 still requires 09c and 10f.

### 09a attempt 1

**Pass on Windows.** Started with the Phase 08 working tree at `8a1c267b7b9aa41ded1cf5a716faa563b4ad32a8`. Both supplied Word files matched the repository copies by SHA-256. Evidence for 09a–c is in `build/evidence/phase09/`. See `context.log`, the extracted specifications and `before/`. The previous server returned 404 for the snapshot catalog in `missing.log`.

`snapshots.h` implements format v1 for local numeric collections. The [README](../../README.md#snapshot-format-v1) and independent [binary fixture](../../tests/snapshot_api.py) specify little-endian encoding, original float32 bits, text lengths, revision, high-water ID, insertion positions, active build recipes, training settings and payload CRC-32. File size, dimensions, counts and text lengths have explicit bounds. The server assigns opaque collection IDs so restarting and creating a new collection cannot reuse a sequential filename.

Save freezes one view, writes an exclusive temporary file beside the destination, flushes, closes, reads back and decodes it before atomic replacement. Only successful publication updates the saved revision. The default directory is `.vectordb/snapshots`, configurable with `VECTORDB_SNAPSHOT_DIR`. The browser cannot supply a path.

`tests/snapshot_tests.cpp` passed S1 bit-preserving round trip, positions, interrupted replacement, temporary file cleanup and successful overwrite. See `09a.log` and `native.log`. The HTTP test held the previous file open on Windows to force a real replacement failure. The previous bytes and unsaved state survived. Next was 09b.

### 09b attempt 1

**Pass on Windows.** Open validates a separate collection, reconstructs category membership, prepares fresh builds and checks the confirmed live version under lock before swapping. Old writers cannot publish to a retired instance. Brute Force stays available while derived indexes rebuild.

- A deterministic pause before replacement let an edit commit revision 4 while revision 3 was being saved. The saved revision stayed at 3. A conflicting swap and late write were rejected. Exact queries during Building succeeded. After rebuild, KD-Tree, HNSW and all-list IVF-Flat matched the reference. See `09b.log` and `native.log`.
- After a real process restart, S1 ranked [2, 1] for query 1.0 with unchanged distances. Source 1 ranked itself first and the next ID was 4. F1 ranked [2, 6] after recategorization, deletion, filtering and exclusion. All four methods achieved recall 1 on both fixtures. Unknown categories returned no results and null recall. T1, fresh build IDs, settings, training counts and stale request rejection passed.
- The independently encoded v1 file loaded. All 15 invalid copies were rejected, including truncation, bad checksums, incompatible versions, impossible sizes, duplicate IDs and positions, invalid coordinates and a low high-water mark. The active records and two known good saves remained intact. See `extended.log` for additional empty, fully deleted, out-of-order ID, Unicode and 768D cosine cases. Next was 09c.

### 09c attempt 1

**Pass on Windows.** `main.cpp` and `collection_api.h` expose local-only Save, snapshot listing and confirmed Open. The Collections panel reads the catalog, saved revision, unsaved state and index settings from the server. The server creates no snapshot directory before an explicit save. The hosted fixture returned 404 for each snapshot route.

| Check | Verified result | Evidence |
| --- | --- | --- |
| `python -X utf8 -u tests/phase00.py` | Exit 0. S1, F1, T1, W1–W4, H1, I1, 104 engine checks, 29,496 exact comparisons, 384 tree and 768 IVF checks passed. HTTP regressions included 774 demo checks, 123 collection requests, 131 filter requests and the snapshot restart suite. Local model doubles passed 322 hosted-style and 81 local document checks. | `native.log`, `build/evidence/phase00-_k1tnh4s/` |
| `python tests/snapshot_api.py build/evidence/phase00-_k1tnh4s/vectordb.exe` | Exit 0 on the expanded restart suite. All-deleted history resumed at ID 51 and position 3. | `extended.log`, `build/evidence/phase00-_k1tnh4s/snapshots-a63akjeq/` |
| `python tests/phase05.py` | Exit 0. Verified 22,800 synthetic samples including filtered replay, sparse and empty references, three metrics, profiles and recommendations. | `benchmark.log`, `build/evidence/phase05-tests-2le9hvbm/run/` |
| `npm test` | Exit 0. All 14 tests passed. | `npm.log` |
| Chrome 159 with the `tests/phase01.py` helpers and native suite binaries | Exit 0. Local and static pages, alternate demo, all methods, filtering, replay and document overlays passed. The snapshot flow tested a late edit, cancellation, replacement, restart, filtered KD-Tree and a second save. Hosted controls stayed hidden. | `chrome.log`, `browser-91jbub4u/snapshot-dirty.png` and `snapshot-open.png` |
| Windows build from the seven source inputs listed in Dockerfile and .dockerignore | Exit 0. Repeated the demo, collection, trace, filtering, snapshot and restart HTTP checks on the isolated executable. | `inputs.log`, `isolated.log`, `isolated-api.log` |

The local `db.exe` matches the tested Windows executable. The generated static page matched the browser build before restoring the prior ignored dist page. See `fingerprints.log`. The default snapshot directory is excluded from Git, Docker and Vercel uploads. No migration, external deployment or live inference. Docker and WSL were unavailable, leaving the Linux image unverified.

Next is **10a**. R2 still needs 10f and a combined run of replay, filtering, snapshot restore and IVF-PQ.

### Phase 10 decision before coding

Use the fixed synthetic Euclidean workload from `python benchmark/run.py --sizes 1000 --dims 768 --output build/evidence/phase10/baseline`. Seed 202605, 1,000 training records, 10 warm-ups and 100 held-out queries. The baseline manifest includes all three file hashes. `python tests/phase05.py --verify build/evidence/phase10/baseline` verified 3,000 samples. The isolated IVF-Flat process measured 9,478,144 resident bytes and 21,291,008 peak bytes through build. At k=10, one probe gave 77.1% mean recall and 278.2 µs p95. All four lists gave 100% and 662.9 µs.

The existing benchmark defaults are a 256 MiB screening budget and 95% mean recall. No deployment RAM allocation or maximum p95 was supplied. Keep IVF-PQ experimental, with no recommendation or change to the default release. Use equal centers and probes and compare a 50-ID shortlist with exhaustive rescoring. See `build/evidence/phase10/baseline.log`, `baseline-verify.log` and `baseline/1000x768/`.

### 10a attempt 1

**Pass on Windows.** PRD Step 10 after 06c. Scope for tasks 0–3 is the decision above and plan rows 10a–10c. The separate page headed Tasks 00 to 03 covers prior phases, which were regression tested. Started from `8a1c267b7b9aa41ded1cf5a716faa563b4ad32a8` with the Phase 09 working tree. Both Word sources match the repository copies. Evidence is under `build/evidence/phase10/`. See `context.log`, `before/` and `fingerprints.log`.

`ivfpq.h` pins a ready Euclidean IVF-Flat partition during training. The codec subtracts each assigned center and trains one shared seeded codebook per coordinate group using only IVF training IDs. Model format 1 carries the model, instance, revision and partition identities, centers, sample IDs, seed and training settings. A different center, partition, model version or training identity fails validation.

The first compile probe confirmed the missing codec in `missing.log`. `tests/ivfpq_tests.cpp` verified incompatible dimensions, invalid group counts, insufficient rows, cosine rejection, model reload and deterministic training. The hand decode of [1, 0] was [14, 17]. The 768D test reloaded the model and decoded every byte value from 0 through 255 in every group. See `10a.log` and `codec-final.log`. Next was 10b.

### 10b attempt 1

**Pass on Windows.** `vector_engine.h` shares probe ordering between IVF-Flat and IVF-PQ. Each list stores stable IDs and contiguous byte codes. Query tables use the current list center. Eligibility and exclusion are applied before a single bounded heap collects the best squared scores across lists.

P2 scored ID 1 at 7,921 and ID 2 at 1 for query 99. A second fixture verified that a later list can displace the first list's winner. Empty filters skipped all probes. Stale builds and stale revisions were rejected. Training on the original pinned partition survived a concurrent revision change. The first additional fixture failed to compile because of an ambiguous initializer. An explicit vector type fixed it. See `10b.log`, `fixture-compile.log` and `codec-final.log`. Next was 10c.

### 10c attempt 1

**Pass on Windows.** `pq::IVFPQ::knn` reads shortlisted originals from the pinned in-memory collection, returns Euclidean distances with stable ID tie-breaking, rejects budgets below k and labels the result approximate. P1 encoded both records as [0, 0]. One slot kept ID 1. Two slots recovered ID 2 at 0.141422. All 1,296 exhaustive comparisons against the independent full sort agreed on IDs and distances, including ties, exclusions and empty filters. Rebuild with `g++ -std=c++17 -Wall -Wextra -O2 tests/ivfpq_tests.cpp -o build/evidence/phase10/ivfpq_tests.exe` and run the executable. Exit 0 in `codec-final.log`.

The standalone worker in `benchmark/ivfpq.cpp` uses the same input reader as the baseline in `benchmark/points.h`. `benchmark/run.py` fingerprints that header. Run `python benchmark/ivfpq.py build/evidence/phase10/baseline/1000x768 --output build/evidence/phase10/verified` with a new output directory. See `verified.log`, `verified/model.json` and `verified/report.json`. Seed 42 reproduced identical codebooks from 990 distinct training IDs. The final model ID was `2154338249-2396229852-2689201691-1431582675` on partition `2443072309-2699131748-1061404361-3951189179-1`.

| Method at k=10 | One list, recall / p95 | All four lists, recall / p95 |
| --- | --- | --- |
| IVF-Flat | 77.1% / 409.0 µs | 100% / 1,089.3 µs |
| IVF-PQ, 50 candidates | 74.9% / 286.9 µs | 96.2% / 833.4 µs |
| IVF-PQ, every probed candidate | 77.1% / 671.6 µs | 100% / 2,310.3 µs |

The trial recorded 300 samples per cell. Training took 495.1 ms and encoding took 79.3 ms. The codes used 96,000 bytes alongside 3,072,000 original coordinate bytes. Resident memory in this process rose from 9,412,608 to 11,411,456 bytes with both indexes present. Peak working set was 21,258,240 bytes. The one-list trial missed the 95% screening target. No compact RAM saving or deployment recommendation is established.

An extra empty-filter test caught the benchmark routing IVF-Flat after IVF-PQ had skipped all work. The benchmark now uses the same empty-set shortcut and checks zero visits and scores. The corrected worker passed 5,400 additional samples across unknown, filtered and sparse 16D workloads at k=5, shortlist 15, seed 17. See `unknown-before.log`, `filtered-final.log` and `verified-*/report.json`.

| Regression | Result and evidence |
| --- | --- |
| `python tests/phase00.py` | Exit 0. The disposable wrong E1 expectation first returned exit 1 in `forced.log`. Correct sources passed 104 engine checks, 29,496 exact comparisons, H1, I1, P1, P2, W1–W4, T1, F1, S1, 774 demo checks, 123 collection requests, 131 filter requests and the restart suite. Local doubles passed 322 hosted-style and 81 local document checks. See `native.log` and `build/evidence/phase00-xu92he7i/`. Final codec additions were rebuilt separately in `codec-final.log`. |
| `python tests/phase05.py` | Exit 0. Verified 22,800 samples, including replay and all three metrics. See `benchmark-final.log` and `build/evidence/phase05-tests-rm7gutfv/run/`. |
| `python tests/phase01.py --channel chrome` and `npm test` | Both exited 0. Chrome 159 passed local and static Q1–Q3, H1, all methods, replay, filters, restart, alternate demo and document checks. All 14 JavaScript tests passed. See `chrome.log`, `npm.log` and `build/evidence/phase01-browser-5clh800z/`. |
| Isolated packaging | Compiled only the seven Docker-listed inputs on Windows. Demo, collection, trace, filter and snapshot HTTP tests passed. See `inputs.log`, `isolated.log` and `isolated-api.log`. The experimental header is used by the offline worker and tests. Linux/OpenSSL remains unverified. |

The root `db.exe` matches the tested server. The website source is unchanged and the previous ignored dist page was restored. No live inference, migration or deployment. To recover the prior server use the saved Phase 09 binary and sources together. Next is **10d** after 10c, 08c and 09b. Verify revision-bound reads by ID, missing and truncated originals, and actual I/O before exposing controls in 10e. R2 remains open through 10f.

### 10d attempt 1

**Pass on Windows.** PRD Step 10 after 10c, 08c and 09b. Tasks 4–6 map to 10d–10f on plan page 21. The table on page 19 covers Phases 04–06, included in the regression run. Started at `8a1c267b7b9aa41ded1cf5a716faa563b4ad32a8` with the previous working tree. Evidence for these rows is under `build/evidence/phase10-def/`. See `context.log` for both Word hashes and the starting tree, `before/` for recovery and `fingerprints.log` for tested files.

`collection_data.h` shares record types. `compact.h` adds `pq::Originals`, a temporary file per build with a versioned header and native binary records containing the stable ID, original float32 values and a check value. The OS closes and removes it with the last reader. A failed read stops the method. The server can still run a full scan. No user file path or new dependency is required.

The initial include failed before implementation (`missing.log`). Built `tests/compact_tests.cpp` with g++ 16.1, C++17 and -O2. Exit 0 in `10d.log` and `native.log`. The query read two sparse IDs out of order and returned 4 then 7 at full precision. Wrong revision, wrong instance, missing ID, corrupt record and a real truncated file produced five counted failures and no partial results. The exact scan stayed available.

`benchmark/ivfpq.cpp` and `benchmark/ivfpq.py --compact` release the original vectors and full indexes in a separate worker before measurement. The initial 1,200 disk-backed answers matched the resident run (`compact-first.log`). See 10f for the final measurements. Next check for 10e was build identity across shortlist and codebook changes.

### 10e attempt 1

**Pass on Windows.** PRD Step 10 after 10d. `collections.h`, `ivfpq.h`, `collection_api.h` and `snapshots.h` connect local builds, filtered queries, comparison, trace and recipe restore. `index.html` reads method availability, group defaults, training requirements and shortlist factor from the server. The local editor retains its records for edits and exact fallback, including when rescoring from disk. The demo and hosted session keep their original methods.

`python tests/ivfpq_api.py build/evidence/phase10-def/server.exe` exited 0 in `api.log`. With 300 rows of 8 dimensions, four lists and seed 17, changing probes or shortlist reused the build. Changing from two groups to four produced a different model on the same partition. The original build remained queryable by ID. Invalid settings failed. The exhaustive filtered results matched IVF-Flat and Brute Force.

`tests/ivfpq_browser.py` is part of `tests/phase01.py`. The initial check for a disabled metric misread an option whose DOM property was true (`focused.log`). The corrected property check and complete Chrome run passed (`focused2.log`, `chrome.log`, `browser-kn3tfl__/pq-disk.png`). Verified automatic and invalid shortlist sizes, disk reads, five methods, replay, rebuild and resident rescoring. Next check for 10f was the complete R2 restart and failure sequence.

### 10f attempt 1

**Pass on Windows for R2 in both modes.** PRD Step 10 after 10e, 07b, 08c and 09c. The same server from `build/evidence/phase00-0hygnsdm/vectordb.exe` ran the HTTP, restart and local browser checks. SHA-256 `1151507F6A179B1BB01F88F4184B07F7E8B2502392308D79D91F7DB63EA083A6` matches the updated root `db.exe`.

In each mode, recategorizing ID 18 and deleting ID 20 invalidated old queries. The rebuilt five-method comparison filtered by category and excluded the source. All 147 eligible vectors were rescored in the exhaustive case. Exact IDs and distances survived restart with new instance and build IDs. Replay reproduced the same hits. A real Windows replacement failure preserved the previous snapshot byte for byte. A failed build on 12 training rows left Brute Force usable. New negative tests recomputed checksums for invalid codebook versions and storage flags. Both opens failed and the live index kept answering. See `r2-final.log` and `phase00-0hygnsdm/r2-bsad8p9_/` under the evidence root.

| Regression | Exit 0 and evidence under `build/evidence/phase10-def/` |
| --- | --- |
| `python tests/phase00.py` | `native.log` covers 104 engine checks, 29,496 exact comparisons, H1, I1, P1, P2, W1–W4, T1, F1, S1, 774 demo checks, 123 collection and 131 filter requests. Classic RAG passed 322 hosted-style and 81 local checks with model doubles. |
| `python tests/ivfpq_api.py build/evidence/phase00-0hygnsdm/vectordb.exe` | `r2-final.log` includes both additional invalid recipe tests on the same binary. |
| `python tests/phase05.py` | `benchmark.log` verifies 22,800 samples, all metrics, sparse and filtered data, empty results and repeatability. Workloads under `build/evidence/phase05-tests-v9pha53f/run/`. |
| Chrome 159 and `npm test` | Ran all `tests/phase01.py` browser scenarios using the already compiled server and RAG fixture. Local and static tests passed including Q1–Q3, R1, replay, filters, Collections, save/reopen, alternate demo and document overlay. All 14 JS tests passed in an isolated copy. See `chrome.log`, `browser-kn3tfl__/` and `npm.log`. |
| Packaging | `Dockerfile`, `.dockerignore` and `benchmark/run.py` include the new headers. Compiled the ten Docker-listed inputs in isolation with MinGW g++ on Windows and reran both R2 modes. See `inputs.log`, `isolated.log` and `package-final.log`. Docker and WSL were unavailable. Linux/OpenSSL remains unverified. |

#### Measured comparison

Ran `python benchmark/ivfpq.py build/evidence/phase10/baseline/1000x768 --compact --output build/evidence/phase10-def/standalone` after the other suites finished. Exit 0. Same seed, inputs and screening criteria as the baseline decision. 100 queries × 3 repeats per cell, k=10. Values show mean recall and p95. Exhaustive means every eligible ID in the selected lists. See `standalone/report.json`, `standalone/compact.json`, both saved models and `standalone.log`.

| Method | One list | All four lists |
| --- | --- | --- |
| IVF-Flat | 77.1% / 420.8 µs | 100% / 1,218.1 µs |
| Resident IVF-PQ, 50 | 74.9% / 312.2 µs | 96.2% / 1,176.4 µs |
| Disk IVF-PQ, 50 | 74.9% / 771.2 µs | 96.2% / 1,145.2 µs |
| Resident IVF-PQ, exhaustive | 77.1% / 748.6 µs | 100% / 2,377.6 µs |
| Disk IVF-PQ, exhaustive | 77.1% / 3,692.0 µs | 100% / 7,699.0 µs |

All 1,200 disk-backed samples matched the corresponding resident samples. Zero read failures. Each 50-ID cell read 15,000 originals and 46,217,700 bytes. Exhaustive cells read 91,485 originals and 281,791,500 bytes at one probe, then 300,000 originals and 924,017,700 bytes at four. Counts include headers and represent application reads, which can be cached by the OS. Additional runs in `final/` and `filtered/` also passed. The latter used the 16D filtered workload, k=5, shortlist 15 and seed 17.

**Payload and live memory.** The 1,000 original vectors contain 3,072,000 coordinate bytes. Codes use 96,000 bytes. The temporary file occupied 3,080,059 bytes. Import and build took 644.0 ms with both indexes and 693.7 ms in the compact worker. These are local measurements.

| Process | Resident after build | Peak through build | Resident after queries including sample log | Peak through queries |
| --- | ---: | ---: | ---: | ---: |
| IVF-Flat plus IVF-PQ | 11,460,608 B | 21,291,008 B | 16,338,944 B | 22,536,192 B |
| Isolated compact IVF-PQ | 8,798,208 B | 21,295,104 B | 11,956,224 B | 21,295,104 B |

**Decision.** Compared with the isolated IVF-Flat baseline (9,478,144 B resident, 21,291,008 B peak through build), compact serving saved 679,936 B immediately after training. Peak build memory did not improve. One probe missed the 95% recall target. Four probes and 50 candidates cleared it but still missed some neighbors. No deployment RAM allocation or p95 ceiling was provided. Keep IVF-PQ experimental and the full-precision defaults available. No deployment or live inference was performed.

The existing dist page was untouched. For rollback use `before/` to restore the matching previous sources and executable together. Preserve snapshots containing PQ recipes for a compatible reader. Next is **11a**, after 00c, 04d and 08c. Start with the classic document retrieval fixtures.

### Tasks 07 to 09 joint check

**Pass on Windows for all eight rows and R2.** Plan page 20 lists 07a–09c for PRD Steps 07–09. Phase 10 ends at 10f. Verified the page 20 requirements on the current Phase 10 build after R1. The two downloaded Word files matched the reference files in this folder. Starting commit `8a1c267b7b9aa41ded1cf5a716faa563b4ad32a8` included pending local work. Evidence below is under `build/evidence/phase10-079/`. See `start.log`, `before/` and `fingerprints.log`.

| Rows | Change and result |
| --- | --- |
| 07a, 07b | The replay heading in `index.html` shows the returned method, revision, category and exclusion. T1 passed on all four methods before and after restart with identical ordered results and distances for recording off, on and capped at one. Compare had no trace. Chrome checked keyboard controls, Back then Step, Finish, a fixed query point when k changes and stale recordings after a second client reopens the same revision. The PCA tests covered empty, single and collinear input. |
| 08a, 08b | F1 returned [5, 6] and then [2, 6] after changing ID 2 to cs and deleting ID 5. Unknown categories performed zero evaluations, including after restore. Checked ineligible KD-Tree splits, HNSW navigation across a nonmatch, widening, limited probes, exact fallback and eligibility versus budget shortfalls. |
| 08c | The stored-query UI previously hid the separate exclusion (`before-filter.log`). Search, Compare, eligibility and replay now use the same selection. With stored query ID 1, category cs and ID 4 excluded, all four methods returned IDs 5 and 6 at distances 4 and 5. The source exclusion checkbox temporarily overrides the selected ID. The existing benchmark exports passed all filter checks. |
| 09a, 09b | S1 kept the float32 ranking [2, 1], self distance zero and next ID 4. Tests covered stale requests, rebuilt recall, exact scan during rebuild, failed atomic replacement, 15 malformed snapshots, sparse IDs and a 768D round trip. New post-restart tests in `tests/snapshot_api.py` cover T1 on both S1 and F1. |
| 09c | A new KD-Tree after saving revision 1 incorrectly reported a clean save (`before-recipe.log`). `collections.h`, `snapshots.h` and `collection_api.h` now compare active build settings with the settings frozen for the successful save. The same check returned unsaved at revision 1 (`after-recipe.log`). A concurrent new build stays unsaved, an equivalent rebuild stays clean and reopening recreates the saved indexes. Chrome verified this indicator, concurrent edits, cancel and confirm, restart and hosted isolation. |

| Verification | Result and evidence |
| --- | --- |
| `python tests/phase00.py` | Exit 0 in `native.log`. Fresh build `build/evidence/phase00-ehfpotng/`. Includes `tests/snapshot_tests.cpp`, 104 engine checks, 29,496 exact comparisons, 774 demo checks, 123 collection requests, 131 filter requests, P1/P2, both R2 modes and 322 hosted-style plus 81 local document checks using offline doubles. |
| `python tests/snapshot_api.py build/evidence/phase00-ehfpotng/vectordb.exe` | Exit 0 in `restored.log` for the expanded restart suite on the same server. |
| `python tests/phase05.py` | Exit 0 in `benchmark.log`. Recomputed 22,800 samples across eight runs under `build/evidence/phase05-tests-wd9gihop/run/`. |
| Chrome 159 and `npm test` | Both exited 0. Ran all `tests/phase01.py` scenarios against the same compiled server and RAG fixture, including expanded `filter_browser.py` and `snapshot_browser.py`. See `chrome.log`, `browser-linfyw6w/` and `npm.log`. All 14 JavaScript tests passed. The two isolated static builds matched. |
| Packaging | The ten Docker-listed sources compiled in isolation using Windows g++ and passed the trace, filter, snapshot and IVF-PQ HTTP suites. See `inputs.log`, `isolated.log` and `packaged-tests.log`. Docker is unavailable and WSL is not installed. Linux/OpenSSL remains unverified. |

The root `db.exe` matches the tested server with SHA-256 `4A0DB536EF531AE17D3CE063B375F49B8B14E92BB81246B2FA31974A9340DD18`. No snapshot format change, live provider calls or deployment. Tests used disposable directories. The existing dist page was untouched. For rollback, restore the previous sources and executable together from `before/`. Next is **11a** after 00c, 04d and 08c. Begin with the classic document API tests.

### Tasks 10 verification

**Pass on Windows for 10a–10f and R2.** PRD Step 10, plan pages 17 and 21, fixtures P1 and P2. Rechecked the six rows after 06c, 07b, 08c and 09c. Both downloaded Word documents matched the project copies. The baseline decision still applies. Evidence is under `build/evidence/phase10-audit/`. See `start.log` for starting commit `8a1c267b7b9aa41ded1cf5a716faa563b4ad32a8`, pending changes and document hashes. See `before/` and `fingerprints.log` for recovery and tested inputs.

| Row | Implementation and evidence |
| --- | --- |
| 10a | `ivfpq.h` validates training identity in the common model check. Reordered training IDs, stale builds, invalid dimensions, insufficient samples and mismatched centers were rejected. Known code [1, 0] decoded to [14, 17]. All byte values worked in 96 groups of eight coordinates. |
| 10b | P2 reconstructed squared scores 7,921 for ID 1 and 1 for ID 2. The global shortlist respected filters and exclusions, including a later list displacing a prior candidate. |
| 10c | P1 in RAM and on disk kept ID 1 with one candidate. Rescoring both returned ID 2 at 0.141422. The expanded `tests/ivfpq_tests.cpp` matched independent exact ranks and distances in 1,296 searches per mode with seed 1003. |
| 10d | `compact.h` checks the complete file length before reading the shortlist. `tests/compact_tests.cpp` detects a truncated tail even for an intact early ID. Wrong instance, wrong revision, missing ID, corruption and both truncation cases counted six failures with no partial answers. Exact fallback remained usable. |
| 10e | `before-compare.log` reproduced a two-list, one-probe flat comparison against a four-list, three-probe PQ query. `collections.h` and `collection_api.h` now pair matching settings on the pinned collection. `after-compare.log` shows the same four-list partition and three probes on both sides. Explicit choices are preserved. `index.html` loads compatible settings on refresh and metric changes and shows codebook, partition and replay I/O under details. Chrome and API tests checked shortlist reuse, codebook rebuild, different partitions, and missing builds. |
| 10f | Replay, edits, category changes, delete, restart, stale requests, failed save, failed compressed build, exact fallback, all base methods and classic document retrieval passed. Both storage modes produced identical answers. See `native.log`, `chrome.log`, `package.log` and `build/evidence/phase00-hprk8e0f/r2-cgx3t11p/`. |

#### Equal-probe measurements

Verified the original 3,000 IVF baseline samples with `python tests/phase05.py --verify build/evidence/phase10/baseline`. Ran `python benchmark/ivfpq.py build/evidence/phase10/baseline/1000x768 --compact --output build/evidence/phase10-audit/standalone`. Both exited 0. Same 1,000 rows, 768 dimensions, seed 202605, 100 held-out queries and three repeats. Each cell reports mean recall at k=10 and p95 across 300 samples.

| Mode | One probe | Four probes |
| --- | --- | --- |
| IVF-Flat | 77.1% / 461.5 µs | 100% / 1,997.1 µs |
| Resident PQ, shortlist 50 | 74.9% / 365.1 µs | 96.2% / 1,764.1 µs |
| Compact PQ, shortlist 50 | 74.9% / 1,918.6 µs | 96.2% / 2,377.5 µs |
| Resident PQ, exhaustive | 77.1% / 805.4 µs | 100% / 2,988.5 µs |
| Compact PQ, exhaustive | 77.1% / 6,793.4 µs | 100% / 11,953.8 µs |

The original coordinate payload is 3,072,000 bytes and the codes occupy 96,000 bytes. The temporary file measured 3,080,058 bytes. Per 300-query cell the 50-ID shortlist read 15,000 originals and 46,217,400 bytes including headers. Exhaustive reads totaled 91,485 records for one probe and 300,000 for four. No read failures. Counts measure application I/O, which the OS can cache.

| Process | Resident after build | Peak through build | Import and build |
| --- | ---: | ---: | ---: |
| IVF-Flat baseline | 9,478,144 B | 21,291,008 B | See frozen profile |
| Full originals plus both indexes | 11,460,608 B | 21,282,816 B | 713.8 ms |
| Isolated compact worker | 8,818,688 B | 21,307,392 B | 737.6 ms |

**Decision.** Compact serving saved 659,456 resident bytes versus IVF-Flat. Peak build memory rose by 16,384 bytes. One probe missed the 95% recall target. Four probes with 50 candidates cleared it, with higher compact p95 than IVF-Flat. No deployment RAM ceiling or maximum p95 was supplied. No recommendation or default change. The editable website retains its original records for writes and exact scans.

`benchmark/ivfpq.py` now writes `assessment.json` with per-probe reasons, matched flat results and measured I/O. See `standalone/`, `standalone.log` and `verification.log`. Two additional 16D runs used k=5, shortlist 15 and seed 17. The filtered negative control used test-only ceilings of 1 MiB and 0.01 µs with recall 1.0. All four configurations reported the failed constraints (`strict/`). The unknown filter recorded no hits, no I/O and unavailable recall (`unknown/`). Each run checked 1,800 resident samples and 1,200 compact samples.

#### Regression and handoff

- `python tests/phase00.py` exited 0. A fresh build in `build/evidence/phase00-hprk8e0f/` passed 104 engine checks, 29,496 exact comparisons, 774 demo checks, 123 collection requests, 131 filter requests, snapshot and R2 checks. Model doubles passed 322 hosted-style and 81 local document checks.
- `python tests/phase05.py` exited 0. `benchmark.log` covers 22,800 samples plus inclusive, missing and failed budget checks. Workloads are under `build/evidence/phase05-tests-1k92i0ks/run/`.
- Chrome 159 ran the complete `tests/phase01.py` scenarios using the same server and fixture. The local and static runs passed, including `tests/ivfpq_browser.py`. See `browser-_c7kkrtw/pq-disk.png`. All 14 `npm test` checks passed in an isolated copy. Static builds matched. The existing dist page was untouched.
- Recompiled the ten Docker-listed inputs separately with g++ on Windows. Trace, filter, snapshot and IVF-PQ HTTP suites passed. Linux/OpenSSL remains unverified because Docker and WSL are unavailable. No live provider, snapshot migration or deployment.

The updated root `db.exe` matches the tested server, SHA-256 `C4CBED32EC8A0FC27B36635ABECD8E0BEF7BB0690239782EA8E9CE46DF4457D7`. To roll back, use the corresponding previous files and executable in `before/`. Next eligible task is **11a** after 00c, 04d and 08c. Start with the classic document API fixtures.

### Phases 07 to 10 review

**All 14 rows and R2 passed on Windows.** Reviewed PRD Steps 07–10 and plan pages 14–17, 20–21 and the fixtures against commit `3b29f0384d46db7fb4385938a2b4648c02336d89`. Evidence is in `build/evidence/review-07-10/`. The starting files and executable are in `before/`. See `start.log` and `fingerprints.log`.

`collection_api.h` and `main.cpp` supply method labels, graph defaults and the local default algorithm. `index.html` uses the active catalog for labels and settings. A comparison with eligible records and zero hits now reports “No matches returned” alongside the budget shortfall. A zero-member filter reports “No eligible vectors”. The IVF support hint appears only for unsupported metrics.

The collection UI now selects a ready HNSW build by metric, M, construction breadth and seed. `tests/collection_browser.py` built graphs with seeds 0 and 1, changed metrics and selected seed 0. Search and Compare both returned that build ID. Seed 2 prompted a build while other comparison rows remained available. `tests/query.test.mjs` checked a custom label and both empty result cases. The README describes the updated contract.

| Check | Result |
| --- | --- |
| `python tests/phase00.py` | Exit 0. `native.log` covers T1, F1, S1, P1, P2 and 1,296 exhaustive comparisons per storage mode. R2 passed on `build/evidence/phase00-218ir88v/vectordb.exe` with filtering, replay, restart, failed save, failed build and exact fallback. Offline document doubles passed 322 hosted-style and 81 local checks. |
| Chrome 159 and `npm test` | Exit 0. All `tests/phase01.py` scenarios ran on the same server and fixture. Local and static replay, PCA, filters, snapshots and IVF-PQ passed. All 15 JS tests passed. See `chrome.log`, `browser-6aotlwm0/` and `npm.log`. |
| `python tests/phase05.py` | Exit 0. `benchmark.log` verifies 22,800 samples across eight runs in `build/evidence/phase05-tests-ag2umf5r/run/`. The separate `--verify build/evidence/phase10/baseline` check passed 3,000 samples in `baseline.log`. |
| Packaging | The ten Docker-listed inputs compiled separately on Windows. Trace, filter, snapshot and IVF-PQ HTTP tests passed in `package.log`. Docker and WSL are unavailable here. Linux/OpenSSL verification is pending. |

Ran `python benchmark/ivfpq.py build/evidence/phase10/baseline/1000x768 --compact --output build/evidence/review-07-10/standalone`. Exit 0. With seed 202605 and k=10, all 1,200 disk-backed samples matched resident results. Across four lists, the 50-ID shortlist reached 96.2% recall and exhaustive rescoring reached 100%. One probe reached 74.9% with 50 candidates. Four-list p95 was 1,383.3 µs for IVF-Flat, 1,043.3 µs for resident PQ and 1,387.5 µs for compact PQ with 50 candidates.

The 96,000 code bytes represent 3,072,000 bytes of original coordinates. The compact file occupied 3,080,061 bytes. Each 300-query shortlist run read 46,218,300 bytes with zero failures. Resident memory after building was 11,472,896 bytes with both indexes and 8,814,592 bytes in the separate compact worker. Both peaked at 21,299,200 bytes. The frozen IVF-Flat profile peaked at 21,291,008 bytes. The deployment RAM and p95 ceilings remain unspecified. Keep IVF-PQ experimental. See `standalone/assessment.json`.

The updated `db.exe` matches the tested server with SHA-256 `9F87382279669F1ACC31C3908EF3441CBBF842923C87068EE111D97F987CF7ED`. Restore the corresponding sources and executable from `before/` for rollback. Next eligible task is **11a** after 00c, 04d and 08c. Begin with classic document API fixtures.


### Phase 11 verification

**Pass on Windows for 11a–11e.** PRD Step 11 and plan pages 22 and 27, after 00c, 04d and 08c. Started at `3b29f0384d46db7fb4385938a2b4648c02336d89` with existing edits recorded in `tree.log`. Read the two downloaded Word files and checked the matching Markdown sections. The plan was open in another application and was read with shared access. The evidence directory is `build/evidence/phase11/`. See `fingerprints.log` for the tested source files.

| Task | Result |
| --- | --- |
| 11a | Both routes use the same retrieval handler. The Bluebird fixture matched the exact default JSON fields, model requests and prompt before and after the change. The 768D fixture used Brute Force at 9 chunks, HNSW at 10 and Brute Force again at 9. Distance 0.7 matched and 0.72 was excluded. Default k was 3 and legacy requests clamped to 1–5. |
| 11b | The 250-word input produced one chunk. The 251-word input produced two starting at words 0 and 220. The original UTF-8 ranges were [0, 3142) and [2752, 3153). Source reads preserved spaces, tabs, newlines, accented characters and emoji. The provider received the original single-window text and normalized multi-window text. |
| 11c | A short, nonfinite or nested vector on the second embedding left the list, revision, count and dimensions intact. Model and dimension mismatches and a stale batch after deletion or reset failed publication. The two indexes and records publish together under one version check. |
| 11d | Category and parent IDs intersect before ranking. Empty selections made zero provider calls. Deleting one of two overlapping chunks preserved the surviving passage and retired its sibling. Repeated delete left the revision intact. Deletion during generation returned 409. A foreign workspace could not resolve a source even with a matching numeric ID. |
| 11e | Chrome opened the requested same-title passage in Semantic search and Ask AI. The plot highlighted its chunk ID and removed the deleted marker. A stale source link cleared the results. The 16D demo's user record, rankings and revision survived insertion and deletion. Delayed replies could not restore a deleted hit or reuse a replacement workspace's ID. |

The first chunk ID identifies its parent throughout the document lifetime. Ordinals start at zero. A category on insert, a filter on retrieval and `/doc/list?details=1` opt into metadata. The source endpoint requires the list's instance and revision. The website reads model settings and k limits from the server. See the README for request examples.

The first run of the added tests exhausted the hourly session allowance. The retrieval fixture now uses a separate session and deletes its own records before the next local test. The multi-match check explicitly requests five results because the Bluebird fixture requests one. The browser waits for the asynchronous source text before comparing exact whitespace. Earlier logs are retained alongside the passing runs.

- `python -X utf8 -u tests/rag_api.py build/evidence/phase11/rag.exe` exited 0. See `api4.log` for 430 checks across 234 hosted-style requests and 187 checks across 112 local requests. See `baseline.log` for the original responses.
- `python -X utf8 -u tests/phase01.py --channel chrome` exited 0. See `chrome.log` and `build/evidence/phase01-browser-terf3jjx/`. The final document UI rerun passed on Chrome 159 in both modes with the original overlay test. See `browser2.log` and the two source screenshots.
- `npm test` passed all 16 tests. See `npm2.log`. Restored the previous dist page after the static build check.
- `python -X utf8 -u tests/phase00.py` exited 0. See `regression.log` for the native, HTTP, restart and document regressions. The rebuilt root `db.exe` matches `build/evidence/phase00-223noh2s/vectordb.exe` with SHA-256 `948140832C98FED06A30F622DEC91028AC944792BC7C4138F5D90CD8FD7715F6`. The previous executable is saved as `previous-db.exe`.

Model calls used loopback doubles. Real provider validation belongs to R3. Next eligible task is **12a** after 11d.

### Phase 11 review

Rechecked 11a–11e at `3b29f0384d46db7fb4385938a2b4648c02336d89` with local edits. Evidence is under `build/evidence/phase11-review/`. The earlier cases missed incorrect word counts, overflow in cosine arithmetic, stale filter selections and a delayed source read. See `before-api.log`, `before-js.log` and `before-source.log`.

| Task | Recheck |
| --- | --- |
| 11a | The legacy prompt, JSON fields, k limits, 9/10 routing and 0.7 cutoff passed. A self-match at 1e30 previously returned a null distance. On float overflow, the existing higher-precision cosine routine now returns zero for that case. |
| 11b | Detailed rows count the words found by the chunker. The whitespace fixture now reports 250, 250 and 31 words. The original list keeps its historical counting convention. Parent titles survive removal of the first chunk. |
| 11c | An incorrect provider model on the second embedding left both the list and revision intact. Malformed embeddings, conflicting publication and workspace reset passed again. |
| 11d | The UI clears old choices after a workspace change or list failure. Multiple parent IDs intersect with category. Empty selections and a deleted selection return zero matches. The hosted browser rejected a source from another session with the same numeric ID. |
| 11e | The browser held a successful source response until another connection deleted the chunk. The panel now checks the current view before displaying the text. The stale link and marker disappeared in both modes. The deployment notice uses the server's provider. Both search buttons fit the panel and the selected title is visible. |

`python -X utf8 -u tests/phase00.py` passed the native and HTTP suite including 444 hosted-style and 201 local document checks. See `regression.log`. `npm test` passed all 18 tests, including alternate provider settings and workspace replacement. See `final-npm.log`. The previous dist page was restored. The rebuilt `db.exe` matches `build/evidence/phase00-o1gsh426/vectordb.exe` with SHA-256 `597A50A9F21314010E8C16C9B2C287F5975E2BD04C710901E085E1AB2186A50E`. The prior server is saved in the review directory. Model tests used loopback doubles.

Chrome 159 passed the full browser suite against those same binaries. See `clean-chrome.log`, `browser-ec6dubj4/` and `check_browser.py` in the review directory. The delayed-source test now deletes after the intercepted read completes and sends the same local DELETE body as the page. A previous run reused a populated snapshot directory. The clean run isolated snapshots per run and passed restart, local and static checks. Next is **12a**.

### Phase 12 verification

**12a–12e passed on Windows on 29 December 2026.** PRD Step 12 and implementation plan pages 23, 27 and 28. Both downloaded Word files matched the v2 copies here. Starting commit `18f9c03a00824addf54c1d39e86e0042d937f77d` included the completed prerequisites 11d and 06c. The working tree already contained README edits and local documents. Evidence is under `build/evidence/phase12/`. See `tree.log` and `fingerprints.log` for the starting state and tested files.

The fresh baseline rejected BM25 and hybrid with HTTP 400 and silently used Brute Force for an IVF-Flat request. See `baseline.log`. The updated search and Ask AI handlers share one retrieval per request. The default website choice keeps classic semantic search. A request with just the older filter and version fields also retains the previous routing and cutoff. Explicit retrieval modes opt into the new ranking.

| Task | Verified outcome |
| --- | --- |
| 12a | `ascii-alnum-v1` split punctuation and non-ASCII bytes, kept digits, folded ASCII case and counted repeated question terms once. The independent B1 scan returned 0.953077 and 0.693147 for IDs 1 and 2. See `12a.log`. |
| 12b | All 60 postings comparisons matched the scan in ID, unrounded score and matched terms. Tests included ties, a subset, deletion through empty, zero mean length and reinsertion. HTTP checks verified the category and parent intersection, live statistics and no partial postings after a failed second embedding. See `12b.log` and `hybrid-final.log`. |
| 12c | Brute Force, HNSW and a ready cosine IVF-Flat index each retrieved a filtered chunk at distance 2. The default switched from Brute Force at 9 chunks to HNSW at 10. Classic calls still accepted 0.7 and excluded 0.72. A failed rebuild preserved the old index. Rebuild, insert, deletion and a late publication could not reuse stale builds. See `regression.log` and `hybrid-final.log`. |
| 12d | B1 gave dense 3, BM25 1 and hybrid 2 at k = 1. Deleting 2 made 1 win. B2 yielded [2, 1, 3] with and without duplicates. Equal sums favored the smaller ID. A keyword hit outside the first 20 dense candidates won on the ID tie. No lexical overlap preserved dense order. An embedding outage returned 503. See `12d.log` and `hybrid-final.log`. |
| 12e | Search and Ask AI selected the same passages. BM25 made zero embedding requests. Dense and hybrid made one per question. Only Ask AI generated. Both Chrome pages displayed branch ranks, scores, terms, the actual method and missing contributions. Lexical-only distances stayed null. A mode change during a request and a deletion cleared the comparison. See `chrome.log` and `cpu-final.log`. |

**Implementation decisions.** `document_search.h` holds the tokenizer, postings and rank fusion. `main.cpp` publishes them with the existing document view. `vector_engine.h` applies eligibility before IVF selection. The new `POST /doc/indexes` builds cosine IVF-Flat on a pinned document revision. The detailed list supplies readiness and build settings. `index.html` reads the available modes, methods and limits from the server. Hybrid shows the top IDs of both branches from the same request. No new runtime dependency or change to the inference gateway. See the README for usage.

**Verification commands** ran from the repository root and exited 0. Windows builds used MinGW g++ 16.1.0, C++17 and `-O2`. The HTTP builds also used `-D_WIN32_WINNT=0x0A00 -static -lws2_32 -lcrypt32`.

| Command | Evidence |
| --- | --- |
| `python -X utf8 -u tests/phase00.py` | `regression.log` and `build/evidence/phase00-2tatj7ce/`. Native, HTTP, restart, original smoke and document suites passed. The original document tests passed 444 hosted-style and 201 local checks using loopback doubles. |
| `python -X utf8 -u tests/hybrid_api.py build/evidence/phase00-2tatj7ce/rag_server.exe` | `hybrid-final.log`. The expanded cases passed 156 hosted-style and 153 local checks across 178 requests with loopback doubles. |
| `python -X utf8 -u tests/phase05.py` | `phase05-final.log` and `build/evidence/phase05-tests-ssrzdv7s/`. All three metrics, filtered workloads and replay passed. |
| `python -X utf8 -u tests/phase01.py --channel chrome` | `chrome.log` and `build/evidence/phase01-browser-txq_omrf/`. Chrome 159 passed the full local and static suites. See `hybrid-local.png` and `hybrid-static.png`. The first focused test tried to release a reply before interception completed. The corrected test switches modes inside the interception callback. |
| `npm test` | `npm.log`. All 19 tests passed. Restored the previous dist page after the static build test. |
| `python -X utf8 -u tests/hybrid_cpu.py build/evidence/phase00-2tatj7ce/vectordb.exe` | `cpu-final.log`. Real local Ollama 0.40.26 reported zero VRAM for nomic-embed-text and llama3.2. All three dense indexes selected the intended passage. Classic, dense, BM25 and hybrid Ask AI each answered Bluebird 47. This single fixture establishes connectivity and retrieval behavior only. |

The updated Docker inputs compiled in isolation on Windows. See `package.log`. Docker was unavailable, so the Linux/OpenSSL build remains unverified. The local `db.exe` matches the tested server with SHA-256 `AFF9120F9615FB838494A3CE921425E8BC586DA7EFF9D131E5360A571C5A3E70`. The prior executable is saved as `previous-db.exe`. No deployment or cloud inference was used.

Next is **13a**. Both 11c and 12b passed. First verify that the default indexing mode preserves the existing embedding and lexical inputs before adding a prefix. Contextual indexing, reranking and grounded answers remain separate R3 tasks.

### Phase 13 verification

**13a–13e passed on Windows on 29 December 2026.** PRD Step 13 and implementation plan pages 24, 27 and 28. The downloaded proposal and v2 plan matched the local v2 Word copies byte for byte. The starting commit was `59b3dc6a3a5fa9a4224607dd218f2da32cba1387` with 11c and 12b complete. Existing README edits and local documents were preserved. Evidence paths below are relative to `build/evidence/phase13/`. See `tree.log` and `fingerprints.log`.

| Task | Verified behavior |
| --- | --- |
| 13a | The fresh baseline sent the original Bluebird text to the embedder and rejected metadata and generated modes. The updated default retained the original single-window text and normalized multi-window input. Metadata added a title and an available heading once. Tests covered missing, repeated, explicit and Markdown headings. See `baseline.log`, `native.log` and `context-final.log`. |
| 13b | The complete target survived full and partial UTF-8 prompts. The raw byte-level BPE budget includes template, boundary tokens and 64 output tokens. This conservative bound can leave unused space. Missing or oversized targets, blank or excessive output, truncation, wrong models, insufficient running windows and nonzero VRAM failed validation. |
| 13c | Identical statements under two subjects received separate descriptions. A same-source retry used zero generation calls. A changed template, model digest, title, source text or deleted neighbor prevented stale reuse. Reindexing after deletion omitted the retired text. |
| 13d | BM25 scores matched an independent calculation on the embedding inputs. A failed second generation or embedding preserved the old list, revision, postings and IVF build. Explicit fallback reported only chunk 2 and used the title on both paths. A retry regenerated only that failed description. |
| 13e | The original hybrid response stayed available during a paused job. The worker rejected overlapping generation, foreign job reads and cancellation attempts. Cancellation stopped between chunks. A concurrent deletion prevented publication. Chrome displayed the actual mode, prefix, fallback and calls. A deliberately incorrect prefix stayed out of source text and both Ask AI prompts. |

`document_context.h` and `main.cpp` implement the prompt, generation, caching and atomic batch. A committed chunk holds its own reusable description. Both indexes derive their input from the same function. Reindexing uses live IDs and leaves unrelated parents alone. Replacing source text assigns fresh IDs under the same parent. The website in `index.html` reads its choices from the server. Local background jobs require a session header and the worker retains the latest job only. Generated indexing requires an explicit `VECTORDB_CONTEXT_WINDOW` and a compatible local Ollama model. The hosted gateway is unchanged. See the README for the API and configuration.

**Real CPU comparison.** `tests/context_cpu.py` used the same two documents, IDs and questions for each mode. Both passages read “It rose by 12%.” Ollama 0.40.26 reported zero VRAM for nomic-embed-text and llama3.2. The generated labels were “Wheat Harvest” and “Orion Railway Traffic”. Each prompt used 76 tokens out of a configured 4,096 and the labels took four and five output tokens. See `cpu-final.log`.

| Mode | Dense hits at 1 | BM25 hits at 1 | Hybrid hits at 1 | Total indexing time | Embeddings | Generation calls |
| --- | --- | --- | --- | --- | --- | --- |
| Original | 1/2 | 0/2 | 1/2 | 905.31 ms | 2 | 0 |
| Metadata | 2/2 | 2/2 | 2/2 | 65.84 ms | 2 | 0 |
| Generated | 2/2 | 2/2 | 2/2 | 9,437.38 ms | 2 | 2 |

These single-run totals include model startup when applicable. Two synthetic examples do not establish a general quality or speed advantage. Original text remains the default.

**Checks and recovery.** Run from the project root with Python 3.12.5, Node 24.14.1 and MinGW g++ 16.1.0. The Windows servers used C++17, `-O2 -D_WIN32_WINNT=0x0A00 -static -lws2_32 -lcrypt32`. All commands below exited 0. The two binary directories are under `build/evidence/`.

| Command | Evidence |
| --- | --- |
| `python -X utf8 -u tests/phase00.py` | `regression.log` and `phase00-r1v4lc0d/`. All native, HTTP, restart, smoke, hybrid and document checks passed. The original document suite passed 444 hosted-style and 201 local checks. Phase 13 passed 316 checks across 186 requests with loopback doubles. The exact polling count varies with completion time. |
| `python -X utf8 -u tests/phase01.py --channel chrome` | `chrome.log` and `phase01-browser-axuc0fdx/`. Chrome 159 passed both pages including the previous release checks. See `context-static.png` and `context-local.png` in that browser directory. |
| `python -X utf8 -u tests/phase05.py` | `phase05.log` and `phase05-tests-qwiwlheo/`. Three metrics, filtered, sparse and empty workloads and replay passed. |
| `npm test` | `npm-final.log`. All 20 tests passed. The previous dist page was restored and verified by hash. |
| `python -X utf8 -u tests/context_cpu.py build/evidence/phase00-r1v4lc0d/vectordb.exe` | `cpu-extended.log`. Repeated the comparison with the same ranks and calls as `cpu-final.log`. A 4,604-byte document produced three labeled excerpts with 595, 592 and 591 actual input tokens. All three original source ranges matched. |
| `python -X utf8 -u tests/hybrid_cpu.py build/evidence/phase01-browser-axuc0fdx/vectordb.exe` | `hybrid-cpu.log`. The real local CPU path returned Bluebird 47 for classic, dense, BM25 and hybrid Ask AI. |

The first long HTTP fixture exceeded the single-call test timeout. The contextual suite now allows 30 seconds for a batch of successive provider requests. The first paused-job assertion assumed insertion order. BM25 correctly ranked the shorter passage first. The test now compares the complete response before and during the pause. See `context.log`, `context2.log` and the passing `regression.log`.

The Docker inputs compiled in isolation on Windows (`package.log`). Docker and WSL were unavailable, so the Linux/OpenSSL container remains unverified. No cloud requests or deployment were made. The root `db.exe` matches the tested Phase 00 server with SHA-256 `AD741DA5D0162AB996876CF0F304EE84FAA21FE2D894674A036377E2D553DC16`. The previous executable is saved as `previous-db.exe`. Unset `VECTORDB_CONTEXT_WINDOW` to disable new generated indexing. Reindex a stored document with `none` to return both branches to the original text.

Next is **14a** after 12d. Start by verifying a controlled CPU scorer reversal and rejecting extra, duplicate and missing IDs. R3 still requires reranking and grounded answers through 15e.

### Phase 14a verification

**14a · Injectable pair scoring.** PRD Step 14, page 17 and implementation plan row 14a. Both downloaded Word files matched the v2 copies. Started from `e79d8211d0829111cb554f7111e86467278cd5b4` on 29 December 2026. The fresh B1 and B2 tests reconfirmed 12d. Before implementation the server returned the first fused ID at k = 1 and rejected a scoring request. The new native test initially failed to compile because the pair types were absent. See `baseline.log` and `missing-interface.log`.

Evidence is under `build/evidence/phase14a/`. See `tree.log`, `source.diff` and `fingerprints.log` for the starting state, tested changes and SHA-256 hashes. Existing README edits and local documents were preserved.

`document_search.h` defines `PairScorer` and validates the complete reply by chunk ID before reordering the leading eight or fewer hits. In `main.cpp`, Search and Ask AI use the same pinned source titles and original passages after filtering and fusion, before the final k. Only the local test server injects a scorer. It runs on explicit hybrid requests with `rerank="require"`. The normal server keeps its existing options. No website changes, new dependencies or gateway calls were needed.

| Check | Observed result |
| --- | --- |
| `tests/document_tests.cpp` | Shuffled negative scores reversed [3, 7] to [7, 3] and preserved branch data. Lists of 0, 1, 2, 7, 8, 9 and 20 verified the cap, empty input, ties and unchanged tail. Extra, substituted, missing, duplicate and empty replies, NaN and both infinities left the prior order intact. See `native.log`. |
| `tests/rag_server.cpp` and `tests/hybrid_api.py` | The controlled scorer promoted the second result at k = 1 on both routes. Only the winner reached the prompt. Candidate eight could win. Candidate nine could win only after filtering. A dense rank of 10 and BM25 rank of 1 produced fused rank 5, then final rank 1. A missing score returned 503 without generation. Omitted and off requests matched. The new cases passed 38 local and 15 hosted-style checks. See `hybrid-final.log`. |

**Verification commands.** All commands below exited 0 from the project root with MinGW g++ 16.1.0, Python 3.12.5 and Node 24.14.1. The Windows server builds used C++17, `-O2 -D_WIN32_WINNT=0x0A00 -static -lws2_32 -lcrypt32`. Windows initially blocked the loopback baseline connection. The repeat and HTTP suites used permitted disposable local servers.

| Command | Evidence |
| --- | --- |
| `python -X utf8 -u tests/hybrid_api.py build/evidence/phase14a/rag_server.exe` | `hybrid-final.log` covers both configurations with synthetic data. |
| `python -X utf8 -u tests/phase00.py` | `regression.log` and `build/evidence/phase00-rl_7kcng/`. Fresh native, HTTP, snapshot, restart, smoke and retrieval suites passed. The original document API passed 444 hosted-style and 201 local checks. The run includes all new pair tests. |
| `python -X utf8 -u tests/phase01.py --channel chrome` | `chrome.log` and `build/evidence/phase01-browser-emxbjute/`. Chrome 159 passed local and static page checks. |
| `python -X utf8 -u tests/phase05.py` | `phase05.log` and `build/evidence/phase05-tests-0dg2964p/`. All three metrics, filters, sparse and empty workloads and replay passed. |
| `npm test` | `npm.log`. All 20 tests passed and the previous dist page was restored by hash. |
| `python -X utf8 -u tests/hybrid_cpu.py build/evidence/phase01-browser-emxbjute/vectordb.exe` and the same command with `tests/context_cpu.py` | `hybrid-cpu.log` and `context-cpu.log`. Existing retrieval, generation and contextual indexing passed with installed Ollama 0.40.26 models on CPU. |

The Dockerfile inputs compiled in isolation on Windows (`package.log`). Docker and WSL were unavailable, so the Linux/OpenSSL container remains unverified. The root `db.exe` matches the Phase 00 server. The verified Phase 13 binary is saved as `previous-db.exe` for rollback. No cloud inference or deployment took place.

**Next is 14b.** The prerequisite 14a passed. Real cross-encoder acceptance remains blocked until a separate CPU worker is available. Verify a pinned model and tokenizer, CPU placement, memory and input limit with one pair and a batch. Tasks 14b–14e and R3 remain open.

### Phase 14b verification

**14b passed on Windows on 29 December 2026.** PRD Step 14, page 17 and implementation plan row 14b. Both downloaded documents matched the v2 copies. The working tree at `e79d8211d0829111cb554f7111e86467278cd5b4` included the 14a changes. A fresh native run confirmed 14a before integration. The original production entry point had no scorer. See `build/evidence/phase14b/` for `docs.log`, `tree.log`, `baseline.log`, `native.log`, `before.diff`, `source.diff`, the new source files and `fingerprints.log`.

**Local setup.** [Instructions](../../README.md#optional-local-cpu-reranking) cover the isolated Python 3.12 environment, explicit download, acceptance check and startup. `reranker/model.py` verifies four SHA-256 hashes before loading the ONNX classifier and tokenizer. `reranker/worker.py` uses one loopback process and batches of four. `main.cpp` injects the worker only for local use with a configured port and timeout. Only explicit hybrid requests with `rerank="require"` send pairs. The website and hosted model gateway are unchanged. `.vercelignore` excludes the worker.

| Measurement | Observed in `acceptance.log` |
| --- | --- |
| English model and tokenizer | [cross-encoder/ms-marco-MiniLM-L6-v2](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2/tree/233902d25c440f23af6f7d6e94d2946bac0bee0a) at `233902d25c440f23af6f7d6e94d2946bac0bee0a` for both. See `model.log` and `api.log`. |
| Runtime | Intel Core i5-1240P, CPU, only `CPUExecutionProvider`. ONNX Runtime 1.22.1, tokenizers 0.21.4, NumPy 2.2.6 and psutil 7.0.0. All 24 packages matched `reranker/requirements.txt` and passed `uv pip check` in `lock.log`. |
| Warm process memory and input | 366,465,024 resident bytes (349.5 MiB) after warmup and calibration. Maximum 512 tokens including the question and special tokens. |
| Full-length calibration | One pair took 66.10 ms, four took 281.09 ms and eight took 542.05 ms. The worker reported 1,627 ms for the client timeout, rounding up three times the slowest run to allow for scheduling and transport. This recalculates at startup. These are single measurements, not p95. |
| Real scoring | The Paris passage scored 7.374895 alone and in a mixed batch of four. Changing the query to Japan made the Tokyo passage win among eight. Four long passages reported truncation at 512 tokens. Renaming the temporary model directory after startup proved subsequent requests needed no reload. Missing weights and a corrupt tokenizer prevented startup. |

**Verification commands.** All checks below exited 0 from the project root with MinGW g++ 16.1.0, Python 3.12.5 and Node 24.14.1. Paths below use `E = build/evidence/phase14b`, `S = build/evidence/phase00-zrgrei1b/vectordb.exe`, `B = build/evidence/phase01-browser-3coawpam/vectordb.exe` and `P = build/reranker/venv/Scripts/python.exe`.

| Command | Evidence in E |
| --- | --- |
| `python -X utf8 -u tests/phase00.py` | `regression.log` covers the native, API, restart, snapshot and smoke suites. The original document contract passed 444 hosted-style and 201 local checks. The 14a fixture passed 15 hosted-style and 38 local checks. `tests/reranker_api.py` used the actual worker handler with a fake classifier. Both routes promoted ID 2 before k = 1. Omitted and off requests sent no pairs. Invalid input, failed scoring, missing settings, bad settings and a stopped worker left ordinary fusion usable. |
| `P -X utf8 -u tests/reranker_cpu.py S` | `acceptance.log` covers the real model checks above, plus 11 integration checks with synthetic embedding and generation. Search and Ask both changed the winner from ID 1 to ID 2. |
| `P -X utf8 -u E/combined.py S` | `combined.log` shows the real cross-encoder and Ollama 0.40.26 with CPU-only nomic-embed-text and llama3.2 on synthetic notes. Both routes selected ID 2 and Ask returned the Bluebird 47 meeting room. |
| `python -X utf8 -u tests/hybrid_cpu.py B` and `python -X utf8 -u tests/context_cpu.py B` | `hybrid-cpu.log` and `context-cpu.log` confirm prior local model behavior with scoring off. |
| `python -X utf8 -u tests/phase01.py --channel chrome`, `python -X utf8 -u tests/phase05.py`, `npm test` | `chrome.log` covers local and static pages in Chrome 159. `phase05.log` covers all metrics, filters and replay in `build/evidence/phase05-tests-fhxyd_am/`. All 20 Node tests passed in `npm.log`. The prior dist page was restored and its hash verified. |

The isolated Windows compile using the Dockerfile inputs passed in `package.log`. Docker and WSL were unavailable, so the Linux/OpenSSL container remains unverified. The local `db.exe` matches S. The prior 14a binary is saved as `E/previous-db.exe`. Unset both worker variables and restart VectorDB to disable the adapter. No deployment or hosted inference took place.

**Next is 14c.** The prerequisite 14a passed. Test question preservation at the input boundary, propagate truncation details and verify duration limits and shuffled IDs through the adapter. Tasks 14c–14e and R3 remain open. The 14b fixtures do not establish a general quality or latency improvement.

### Phase 14c verification

**14c · Pair limits and truncation by chunk ID.** PRD Step 14, page 17 and plan row 14c, 29 December 2026. The two downloaded Word files matched the v2 copies. The starting commit was `e79d8211d0829111cb554f7111e86467278cd5b4` with the 14a and 14b edits present. The Phase 14b hashes matched and a fresh native run confirmed 14a. With the previous server, a worker response with 512 tokens and truncation set returned neither detail to the caller. See `build/evidence/phase14c/` for `docs.log`, `tree.log`, `baseline.log`, `native-before.log`, the before and after diffs, Python source copies and SHA-256 fingerprints.

**Behavior.** In `main.cpp` and `document_search.h`, Search and Ask AI validate the entire reply and attach each score, token count and truncation flag by chunk ID before applying k. Scored contexts include `rerankTokens` and `rerankTruncated`. Off and legacy responses remain unchanged. The website and hosted gateway have no changes.

In `reranker/model.py` and `reranker/worker.py`, each input keeps the complete question paired with the source title and original UTF-8 passage. The model limit includes special tokens and excludes batch padding. Truncation shortens only the second sequence and retains its final separator. An input that cannot fit the question plus one second-sequence token fails. The request limits are 2,000 UTF-8 bytes per question, 128 KiB of worker JSON, eight pairs and four pairs per model call. Both batches share one deadline including queue time. The server rejects late replies. The worker requests cooperative ONNX cancellation and skips remaining work on expiry.

| Check | Observed result |
| --- | --- |
| Controlled HTTP and native tests | For 1 through 8 pairs every batch contained at most four. The ninth candidate stayed out. Original Unicode title, tabs, newlines and overlapping source slices reached the worker without metadata prefixes. A shuffled response promoted candidates 8 and 7 with their own lengths and opposite truncation flags on both routes. Bad IDs, scores, token counts and flags rejected the whole response. Expired work returned no partial scores or generation. See `adapter.log` and `regression-final.log`. |
| Pinned model | All input IDs, token types and attention masks matched the tokenizer's `only_second` reference. A 508-token question fit with three special tokens and one passage token. Another passage token triggered truncation. A 509-token question was rejected. Both routes reported truncation at 512 for a long passage, while Ask retained the full text in the answer context and generation prompt. See `reranker-cpu.log`. |
| Timing | The 14b CPU model and tokenizer revision remained unchanged. Full-length calibration for 1, 4 and 8 pairs took 69.38, 270.39 and 610.05 ms. The resulting deadline was 1,831 ms. A separate forced interruption of an eight-pair run signaled cancellation at a budget of 80.75 ms. ONNX returned its termination error after 99.66 ms and the next request succeeded on the same session. See `interrupt.log`. |

**Issues found during verification.** The first 500 ms test failed because the HTTP library waited up to a second for a 100 Continue response at 1 KiB and above. Sending the bounded body immediately reduced the four controlled requests to 32–47 ms under the same 500 ms limit. See `focused.log`, `focused2.log`, `regression.log`, `probe.log` and `probe-final.log`. The initial Windows timer rounded a short run to zero. The final worker uses the high-resolution monotonic performance counter. See `clock.log`, `acceptance.log` and `reranker-cpu.log`.

**Final checks passed on Windows** with MinGW g++ 16.1.0, Python 3.12.5 and Node 24.14.1. All commands below exited 0. Use `E = build/evidence/phase14c`, `S = build/evidence/phase00-9v1easc0/vectordb.exe` and `P = build/reranker/venv/Scripts/python.exe` from the project root.

| Command | Evidence in E |
| --- | --- |
| `python -X utf8 -u tests/phase00.py` and `python -X utf8 -u tests/reranker_api.py S` | `regression-final.log` and `adapter.log`. Native, HTTP, snapshot, restart, smoke, retrieval and context suites passed. The original document API passed 444 hosted-style and 201 local checks. The new shuffled HTTP case passed 29 checks. |
| `P -X utf8 -u tests/reranker_cpu.py S` and `P -X utf8 -u E/interrupt.py` | `reranker-cpu.log` and `interrupt.log`. Real MiniLM with controlled embedding and generation, plus a separate real CPU cancellation probe. |
| `P -X utf8 -u E/combined.py S`, `python -X utf8 -u tests/hybrid_cpu.py S` and `python -X utf8 -u tests/context_cpu.py S` | `combined-cpu.log`, `hybrid-cpu.log` and `context-cpu.log`. Real Ollama 0.40.26 with MiniLM selected ID 2 on both routes and answered Bluebird 47 on synthetic notes. Existing CPU retrieval and indexing also passed. |
| `python -X utf8 -u tests/phase01.py --channel chrome`, `python -X utf8 -u tests/phase05.py` and `npm test` | `chrome-final.log` and `build/evidence/phase01-browser-qa1gu0ma/` cover both pages on Chrome 159. `phase05.log` and `build/evidence/phase05-tests-penus5u7/` cover benchmark fixtures and replay. All 20 Node tests passed in `npm.log`. The original dist page was restored by hash. |

The isolated Windows build from Dockerfile inputs passed in `package.log`. Docker and WSL were unavailable for the Linux/OpenSSL run. The root `db.exe` matches S. The previous 14b build is saved as `E/previous-db.exe`. Omit reranking to use ordinary retrieval. No cloud inference or deployment occurred.

**Next is 14d.** The prerequisite 14c passed. Start by forcing a timeout and checking that preferred mode retains the entire prior order and reports why. Required mode must return unavailable, and off must send no pairs. Tasks 14d, 14e and R3 remain open.

## Phase 14d verification

**Pass on Windows.** Starting from `e79d821` and the local 14a–14c changes, the previous build rejected both Prefer and Require with HTTP 400 when unconfigured. See `build/evidence/phase14d/baseline-check.log`. In `document_search.h` the scorer validates all replies before reordering up to eight hits by descending score, prior rank and ID. Both routes in `main.cpp` use this order before applying k. The worker distinguishes an expired deadline from other outages. The public API returns 503 on required failure. Omitted and off requests bypass the worker.

The focused C++17 build of `tests/document_tests.cpp` and `python -X utf8 -u tests/reranker_api.py build/evidence/phase14d/vectordb.exe` exited 0. See `native.log` and `adapter.log` in that directory. A thrown timeout preserved all nine IDs, including the unscored tail. With a paused worker and a 500 ms budget, Prefer preserved all five returned contexts and warned about the timeout. Require returned 503 without generation. Invalid numbers and bad IDs discarded the entire batch. Missing settings, a stopped worker and restart on the same port were tested with loopback doubles. The same server recovered without a retry inside the failed request.

## Phase 14e verification

**Pass on Windows, 29 December 2026.** The worker returns the loaded model identity, revision, device, token limit, batch count and its own elapsed time. The server validates these fields and reports total scoring time separately. Each scored passage shows its fused and final ranks, branch ranks, raw logit, input length and truncation flag. The Hybrid selector uses the server's available modes. Off is the default. A fallback displays a warning without a model or reranked label.

### Labeled CPU comparison

[The evaluation](../../tests/reranker_eval.py) used [12 synthetic English questions](../../tests/fixtures/reranker.json) across three categories. Each question has one labeled passage. Both paths searched the same five eligible passages at a pinned revision with exact dense search and BM25. The test checked every candidate ID, fused position and branch contribution. It excluded one warm-up per path and alternated request order over three runs. Times include HTTP, a local counting proxy for embeddings, retrieval and optional scoring. P95 uses the nearest rank rounded upward.

| Observed result | Hybrid only | Hybrid with CPU scorer |
| --- | ---: | ---: |
| First result relevant, distinct questions | 7/12 | 12/12 |
| Recall at 3 | 100% | 100% |
| Mean reciprocal rank at 5 | 0.7917 | 1.0000 |
| P95 search time, 36 requests per path | 68.07 ms | 105.75 ms |
| Query embeddings | 36 | 36 |
| Scoring batches / pairs | 0 / 0 | 72 / 180 |
| Generation calls | 0 | 0 |

**Five winners changed.** The France and Japan questions moved from the quiz index to the answers (1 → 2 and 1 → 3). Airport departures and arrivals moved from the question to their respective boards (6 → 7 and 6 → 8). The meeting room moved from the directory to the booking (11 → 12). **Seven winners stayed the same** for Canada, Australia, storage, lost property, training, the replacement part and the maintenance interval. All repeats agreed. The sample is small and measures retrieval only. Keep scoring opt-in.

The run used Ollama 0.40.26 with `nomic-embed-text` (digest prefix `0a109f422b47`, zero VRAM) and `cross-encoder/ms-marco-MiniLM-L6-v2` at revision `233902d25c440f23af6f7d6e94d2946bac0bee0a`. ONNX Runtime used only `CPUExecutionProvider`. The worker measured 74.84, 270.16 and 638.37 ms for 1, 4 and 8 full-length pairs and set a 1,916 ms deadline. The input limit was 512 tokens and warm RSS was 369,922,048 bytes.

### Reproduction and checks

Both tasks were rechecked together on the final source. Base `e79d821`, staged Git tree before the tracker `b3792816b3e679a80abd6ffc400098351da56338`. The local `build/evidence/phase14e/` directory contains `source.diff`, `fingerprints.log` and the logs below. MinGW g++ 16.1.0, Python 3.12.5 and Node 24.14.1. All listed commands exited 0. Use `S = build/evidence/phase00-_3vo6qhf/vectordb.exe` and `P = build/reranker/venv/Scripts/python.exe`.

| Command | Evidence |
| --- | --- |
| `python -X utf8 -u tests/phase00.py` | `regression.log` covers native, HTTP, snapshots, restart, smoke, isolation and context checks. The original document contract passed 444 hosted-style and 201 local checks. The shuffled worker suite passed 113 checks, including invalid metadata and timeouts. |
| `P -X utf8 -u tests/reranker_cpu.py S` | `acceptance.log` covers the real scorer, missing and corrupt files, token boundaries, cancellation, single and batched scores, and both document routes with controlled embeddings and generation. |
| `P -X utf8 -u tests/reranker_eval.py S` | `evaluation.log` records the model revisions, CPU calibration, labels, paired rankings, timings, calls and summary above. |
| `python -X utf8 -u tests/phase01.py --channel chrome` | `browser.log` and `build/evidence/phase01-browser-42k8rs87/` cover Chrome 159 on the local and built static pages. Local tests checked all modes, escaping and error handling. The hosted fixture offered no scorer. |
| `python -X utf8 -u build/evidence/phase14e/browser_cpu.py S` | `browser-cpu.log` and `browser_cpu.png` show a real MiniLM promotion from rank 2 to 1 and the original winner after stopping the worker. Embeddings were controlled. |
| `P -X utf8 -u build/evidence/phase14c/combined.py S`, `python -X utf8 -u tests/hybrid_cpu.py S`, `python -X utf8 -u tests/context_cpu.py S` | `combined.log`, `hybrid-cpu.log` and `context-cpu.log`. Real Ollama and MiniLM selected ID 2 on Search and Ask. The generated answer gave Bluebird 47. |
| `python -X utf8 -u tests/phase05.py` and `npm test` | `benchmark.log` and `npm.log` cover the benchmark fixtures, replay and 20 passing Node tests. The previous ignored static build was restored by hash. |

The isolated Windows build using the Dockerfile source list passed in `package.log`. Docker and WSL were unavailable for the Linux/OpenSSL build. The local `db.exe` matches S (SHA-256 prefix `D8B11C9D51E697BD`). The previous binary is saved as `build/evidence/phase14e/previous-db.exe`. Omit `rerank` or use Off for ordinary retrieval. No hosted inference changes were made.

**Next is 15a.** The retrieval prerequisites have passed. Verify that a selected chunk ID resolves to its original source span and that deletion or revision changes invalidate pending evidence. R3 stays open.

## Phase 15 verification

**29 December 2026 · Windows.** Base `e01d2ac`, tested Git tree before this tracker `cce1f25e71ad37ab8a5866acbf82ed5588332dd1`. The prior server rejected `answerMode: "grounded"` with HTTP 400. The new path is opt-in. Omitting it preserves the old prompt, routing and response. The local evidence directory `build/evidence/phase15/` contains `probe.log`, `source.diff` and the verification logs. The working tree also had unrelated collection documentation and local planning files, excluded from this change.

| Task | Verified behavior |
| --- | --- |
| 15a | [The retrieval handler](../../main.cpp) uses one filtered ranking and pinned workspace. Two overlapping chunks contributed the same sentence only once at bytes [900, 984). A paused extraction followed by a write or deletion returned 409 without an answer. Equal titles and IDs across sessions did not cross workspaces. |
| 15b | [Evidence selection](../../document_grounding.h) keeps complete original sentences. Empty selections and absent categories made zero model calls. A 1,953-token preflight dropped secondary text, kept label 2 and fit at 1,952 tokens with 96 reserved. Unverified counts and overlong answers returned `source_only`. The gateway's character check is separate. |
| 15c | [Controlled replies](../../tests/grounded_api.py) rejected invented, duplicate and mismatched labels, empty quotes, prefix text, wrong offsets, free prose, additional claims and an exact but irrelevant quote. The server computes the half-open byte range from the selected source. |
| 15d | [Native checks](../../tests/document_tests.cpp) cover direct facts, missing detail, negation, unrelated times, cut qualifiers and contradictions. A second room beyond k = 1 caused abstention. A generated prefix could influence retrieval but could never supply the quotation. |
| 15e | [Browser checks](../../tests/grounded_browser.py) on local and built static HTML opened the correct second passage with Enter and Space, rendered markup as text, rejected a modified span and hid a delayed answer after deletion. Insufficient evidence, source-only results and a failed service had distinct displays. The question remained editable. |

### R3 document retrieval

The [real CPU run](../../tests/grounded_cpu.py) used synthetic notes, Ollama 0.40.26 with `nomic-embed-text` (`0a109f422b47`) and `llama3.2` (`a80c4f17acd5`), both reporting zero VRAM. MiniLM revision `233902d25c440f23af6f7d6e94d2946bac0bee0a` used only ONNX Runtime's CPU provider. Classic Ask AI found Bluebird 47. After generated reindexing and hybrid scoring, the instruction-bearing passage ranked first. Grounded Ask AI quoted the original booking in the second result, chunk 1, bytes [0, 84). The prompt used 115 tokens and the response used 26. The model also selected exact sentences for a capital and a start time.

Asking for a missing time, filtering away the answer and introducing a conflicting room all returned empty citations. Stopping the scorer preserved the answer with a warning in Prefer and returned 503 in Require. Controlled tests supplied invalid model output, concurrent writes and separate hosted-style sessions. The local browser opened the real answer at [17, 101) within a longer document. An initial synthetic pass exceeded the embedding model's input limit at insertion. A separate passage that fit ingestion but exceeded the templated generation window returned sources only. See `real-browser.log`, `real-browser2.log` and `real.png`.

**Scope.** One direct sentence can answer a simple English question. The wording checks can miss valid paraphrases and conflicts outside the retrieved candidates. Keep general mode as the default pending a broader human-reviewed evaluation. The updated [gateway](../../api/inference.js) and [model adapter](../../sagemaker/serve.py) require matching hosted versions for token verification. No cloud inference, model image publication or manual deployment was performed.

### Reproduce the Windows checks

MinGW g++ 16.1.0, Python 3.12.5, Node 24.14.1 and Chrome 159. All commands below exited 0. Use `S = build/evidence/phase00-xtuxcvr2/vectordb.exe`, `B = build/evidence/phase01-browser-hye6rv5g/vectordb.exe` and `P = build/reranker/venv/Scripts/python.exe`. Both builds used the same application source.

| Command | Evidence in `build/evidence/phase15/` |
| --- | --- |
| `python -X utf8 -u tests/phase00.py` | `regression-final.log` covers the native suites, HTTP, snapshots, smoke, B1 and B2, 444 hosted-style and 201 local legacy checks, context, scorer, grounded API and hosted Python adapter. |
| `python -X utf8 -u tests/phase01.py --channel chrome` | `browser-final.log` covers both pages. The browser build directory contains `grounded-local.png` and `grounded-static.png`. |
| `P -X utf8 -u tests/grounded_cpu.py S` | `grounded_cpu-acceptance.log` covers real CPU generation, reindexing, reranking, outage handling and prompt overflow. |
| `python -X utf8 -u tests/hybrid_cpu.py B` and `python -X utf8 -u tests/context_cpu.py B` | `hybrid_cpu-final.log` and `context_cpu-final.log` cover all dense indexes, indexing modes and original spans. |
| `P -X utf8 -u tests/reranker_cpu.py B` and `P -X utf8 -u tests/reranker_eval.py B` | `reranker_cpu-final.log` and `reranker_eval-final.log` verify the isolated scorer and 12 labeled retrieval cases. Five winners changed and seven stayed the same. |
| `npm test` and `python -X utf8 -u tests/phase05.py` | `npm.log` records 21 passing tests including the gateway. `benchmark.log` covers filters, exactness and replay. The previous ignored static build was restored by hash. |

The isolated Windows build from the Dockerfile input list passed in `package.log`. Docker and WSL were unavailable for Linux/OpenSSL verification. Root `db.exe` matches S (SHA-256 prefix `D062625A7583D130`). The previous build is saved in `previous-db.exe`. See `fingerprints.log` for hashes.

**Next is 16a.** The prerequisites 04d, 05b, 08b and 09b have passed. Start with worker capability negotiation and verify that an absent worker leaves native search and document Q&A available.

## Grounded answer review

**29 December 2026 · Windows.** The first pass on `fdf8d0c` missed two kinds of false positives. A competing booking could disappear when the sentence also contained a time or day. A rejection or cancellation could leave the original sentence looking valid. This review supersedes the earlier support check for 15d and R3. The code and test tree before the tracker update is `0f49975bf5d84ee42859c2dcc9d592a6aaf41f73`. Local logs and the staged patch are in `build/evidence/grounding-review/`.

The [evidence check](../../document_grounding.h) no longer selects answers by a fixed list of topics. It screens original text for instructions and qualifications. Only complete sentences from the top k results can supply a quote. The [server](../../main.cpp) asks the CPU generator to extract the specific value in a separate request for each candidate, without showing its earlier choice. A competing value in the filtered shortlist can veto an answer even outside k. Every prompt uses the model's own preflight. The server returns sources only if it cannot complete the review within budget.

### Controlled checks

| Check | Observed behavior |
| --- | --- |
| [API](../../tests/grounded_api.py) | Explicit general and reranking options enforce integer k from 1 to 5. Enhanced general answers have empty citations. Legacy calls keep the original prompt. Empty intersections skip generation. |
| [Evidence](../../tests/document_tests.cpp) | Overlapping chunks cannot create duplicate citations. Invalid labels, a prefix, a partial number, a question echo, a mismatched detail or an invented value cannot establish support. |
| Faults | Unknown counts, overflow and a changed token count return sources only. Review outages return 503. An edit during selection or deletion during review returns 409. The original BM25 whitespace search still returns an empty list. |
| [Chrome](../../tests/grounded_browser.py) | Local and static pages handle duplicate titles, Enter and Space, hostile markup, modified spans, late deletion and service failures. The page reads labels, hints and default retrieval from server capabilities. |

### Real CPU checks

- [The API run](../../tests/grounded_cpu.py) used Ollama with `llama3.2` and `nomic-embed-text` reporting zero VRAM, and MiniLM on ONNX Runtime's CPU provider. The original booking and each timed or dated alternative worked separately. Both pairs abstained at k = 1 and 2. The 27 additional checks returned nine expected exact quotes and 18 expected abstentions, including rejected proposals, a rumor, a cancellation and a retraction. Other checks covered generated context, embedded instructions, real prompt overflow and a stopped scorer.
- The Chrome run imported the page 27 text with metadata and used the returned document ID, category, hybrid retrieval, brute force and preferred reranking. Reranking ran on the CPU. Enter opened the exact sentence at bytes [0, 84). Asking for the missing time removed the link and displayed insufficient evidence.
- These are focused synthetic checks. The same model performs selection and review. The English text filters can reject valid complex sentences, and conflicts outside the shortlist may go unseen. General Ask AI stays the default. Linux container execution and live hosted inference remain unverified.

### Review evidence

Run from the repository root. In the commands below, `P` is the Python interpreter from the reranker environment and `S` is the freshly built server. The local package build used only the C++ inputs listed by the Dockerfile.

| Command | Local log |
| --- | --- |
| `python -X utf8 -u tests/phase00.py` | `regression-final.log` and `offline-resume.log` for native, HTTP, B1/B2, legacy, controlled model and hosted adapter checks |
| `python -X utf8 -u tests/phase01.py --channel chrome` | `browser-final.log` for the local and static pages with controlled replies |
| `P -X utf8 -u tests/grounded_cpu.py S` | `grounded_cpu-packaged.log` for the isolated Windows build |
| `python tests/grounded_browser.py S --channel chrome --scorer-python P` | `packaged-browser.log` for the page 27 example using installed models |
| `npm test` and `python tests/phase05.py` | `npm-final.log` with 21 passes and `benchmark.log` for metrics, filtering and replay |

Additional runs in `hybrid_cpu.log`, `context_cpu.log`, `reranker_cpu.log` and `reranker_eval.log` covered retrieval modes, original spans, cross-encoder scoring and 12 paired retrieval cases. The first full regression run caught a change to blank BM25 search. Restricting blank-question validation to enhanced answers restored that behavior. The direct check is in `package-contract.log`.

The final offline run used `phase00-fsgeyxqw/`. A paused scorer returned the required HTTP 503 but missed the expected timeout wording once while other CPU checks were running. Repeating the scorer suite on the same binary after the CPU checks passed the timeout and recovery assertions. The remaining API checks resumed in the same build directory. No timeout or assertion was relaxed.

Local `db.exe` matches the tested package executable (SHA-256 prefix `D7455F5565C2B928`). The previous Windows executable is saved as `previous-db.exe` in the review evidence directory. See `fingerprints.log` for hashes.


## Local CPU worker verification

PRD Step 16 and plan pages 29–30. Prerequisites 04d, 05b, 08b and 09b passed. Base commit `16c800878a390617471206fd5c4d5907135dd134`, tested Git tree before this tracker `1c6569b06e50929ff08c38c55edee2d62f4872dd`. Local evidence is under `build/evidence/phase16/`, including `baseline.log`, `source.patch` and `fingerprints.csv`. Existing untracked plans and interview guides are excluded.

| Task | Windows result |
| --- | --- |
| 16a | The C++ server started with no worker configured. A missing process reported Unavailable. The optional [CPU scan fixture](https://github.com/tanmayskotadia/VectorDB/blob/a256ed9c8153afc1f9d545e64c64f18d0b4780c8/workers/fixture/README.md) answered capabilities, status, build, open, search and close on loopback. Hosted routes and the default HNSW demo stayed independent. |
| 16b | The v1 export preserved insertion order [42, 7, 101] in 12 ID bytes and 24 coordinate bytes. Rows [2, 0] returned IDs [101, 42]. Corrupt lengths, duplicate IDs, changed coordinates and a different manifest version failed before open reached the worker. |
| 16c | A barrier held the worker during a write. The pending build returned 409 and its directory disappeared. Explicit cancellation also discarded the build. Overlapping operations returned busy. A late response and a process crash left Brute Force and KD-Tree results intact. The final focused run recorded 114 distinct request IDs. |
| 16d | Raw squared scores [1, 9] became distances [1, 3] after rescoring originals. Reversing candidate order retained the raw order for diagnostics. The host refused unsupported settings, filters, exclusions, wrong dimensions, duplicate or unknown rows, invalid scores, a substituted result set and stale identities. The 768D tie case returned [2, 8, 13] with k = 5. Switching collections closed the prior handle. |
| 16e | Chrome used the server label, metric, settings, limits and readiness in Collections. Tested typed and stored queries, candidate limits, timing, recall, disabled combinations, disconnect during Compare, manual restart and explicit reopen. A new revision required rebuilding. Screenshots are in `build/evidence/phase01-browser-h24dl4no/` under `worker.png` and `worker-offline.png`. |
| 16f | The isolated Windows build used only the Dockerfile source list. It passed native smoke checks with the model endpoint offline and the worker absent. The standalone worker ran with CPython 3.12.5, isolated from site packages, and zero third-party dependencies. The scalar IEEE 754 probe passed. Unsupported device and insufficient free space checks rejected the build. |

### Reproduction

All final commands below exited 0. The checks ran on Windows 11 AMD64 with an Intel Core i5-1240P, 16 logical CPUs, MinGW g++ 16.1.0, Node 24.14.1 and Chrome 159.0.8154.113. The standalone check reported 116,463,833,088 free bytes. Its worker used one thread with a 64 MiB memory budget, 16 MiB scratch budget and five-second deadline. These are configured budgets. No memory usage or ANN speedup is claimed.

| Command from the project root | Evidence |
| --- | --- |
| `python -X utf8 -u tests/phase00.py` | `offline-final.log` and `build/evidence/phase00-73feyph0/` for fresh C++ builds, HTTP, worker, snapshot, offline document and hosted-style tests |
| `python -X utf8 -u tests/worker_api.py db.exe` | `worker-final.log` includes the additional 768D and collection isolation assertions against the identical packaged binary |
| `python -X utf8 -u tests/phase01.py --channel chrome` | `chrome-final.log` and `chrome-recheck.log` for local and rebuilt static pages. The repeat used the same fresh executables with the final page. |
| `npm test` and `python -X utf8 -u tests/phase05.py` | `npm-final.log` with 21 passes and `benchmark.log` for all three metrics, filtering and replay |
| Standalone launch from the fixture README, core-only startup and offline smoke | `package.log` and `isolation.log` for an isolated compile, process restart, explicit reopen and stable search results |

The initial unoptimized Windows baseline failed at link time. The normal C++17 `-O2` build succeeded. A first API regression exposed a coarse Windows timer in the fixture. Switching to the high-resolution performance counter kept backend measurements inside the measured round trip. Three consecutive repeats passed (`timing.log`). Chrome's disabled option assertion now checks the DOM property directly.

The root `db.exe` matches the tested isolated executable (SHA-256 prefix `09F1287C88C5C998`). The previous executable is in `previous-db.exe`. To disable workers, clear `VECTORDB_WORKER_PORT` and restart the host. No snapshot format changes, package installations or cloud operations were required. Docker and WSL were unavailable. Linux execution remains unverified.

**Next is 17a.** Verify a pinned Faiss CPU build with the required IVF-RaBitQ implementation. The scan fixture does not satisfy any real-backend release check.


## IVF-RaBitQ verification

PRD Step 17, implementation plan tasks 17a–17e and shared worker checks. Prerequisites 16f, 06c and 10f passed. Tested on Windows 11 AMD64 on 30 December 2026 from commit `38c606bfca7b08eaebd999e56a263418819e2851`. The Git tree before this tracker was `1a06cf74387ff3ec81816c666c42f398e30ada78`. Evidence below is local to `build/evidence/phase17/`. Untracked planning and interview files remain separate.

| Task | Verified behavior |
| --- | --- |
| 17a | [Isolated worker](https://github.com/tanmayskotadia/VectorDB/blob/a256ed9c8153afc1f9d545e64c64f18d0b4780c8/workers/ivfrabitq/README.md) with Python 3.12.5, faiss-cpu 1.16.1, NumPy 2.6.0 and one CPU thread. Inspected the actual IndexPreTransform, RandomRotationMatrix, flat L2 quantizer and residual IndexIVFRaBitQ with one database bit and four query bits. The three-row mapping fixture warned that two centers should have at least 78 training points. The 320-row and 10,000-row builds had no training warnings. |
| 17b | Seed 17, 320 shuffled stable IDs, 768 dimensions, four lists. The serialized matrix equaled a separately initialized seeded rotation. Direct search on transformed coordinates matched raw worker IDs and squared scores. Build `3080017168-3744400471-104839235-215348162` returned identical scores, IDs and final distances after worker restart and explicit reopen. Reload took 44,397 µs. Changed rotation, truncated data, wrong training checksum, seed, dimension and foreign build were rejected. |
| 17c | The shared loopback protocol preserves short lists and raw ranks. C++ maps unique rows and reranks candidates by Euclidean distance using the original vectors. IDs 101 and 42 returned distances 1 and 3. On the seeded fixture all four probes with 10 candidates reached 50% recall. Rescoring every row reached 100%. Invalid probes, candidate counts below k, unsupported metrics, filters, exclusions and replay failed explicitly. |
| 17d | [Comparison](https://github.com/tanmayskotadia/VectorDB/blob/a256ed9c8153afc1f9d545e64c64f18d0b4780c8/benchmark/ivfrabitq.py) and independent verification covered 8,700 measured searches. The table below includes every tested probe and shortlist setting. No compressed method met 95% mean recall@10. Keep existing defaults. |
| 17e | [API](https://github.com/tanmayskotadia/VectorDB/blob/a256ed9c8153afc1f9d545e64c64f18d0b4780c8/tests/ivfrabitq_api.py) and [Chrome](https://github.com/tanmayskotadia/VectorDB/blob/a256ed9c8153afc1f9d545e64c64f18d0b4780c8/tests/ivfrabitq_browser.py) exercised the real worker. Collections used server capabilities and build IDs. Typed and stored queries, changing probes, four successful Compare rows, an incompatible build, disconnect, reopen and a stale write were checked. Missing Faiss left the native scan usable. The protocol regression also passed cancellation, late replies, duplicate IDs, invalid scores and concurrent write cases. |

### Synthetic comparison

Seed 202605, 10,000 float32 rows at 768 dimensions, Euclidean k = 10, 64 lists. Each configuration used 10 warm-ups and three passes over the same 100 held-out queries. Each method ran in a separate process in the order below. The runner checked available memory and scratch space against 1 GiB and 512 MiB, with a 600-second timeout per method. Timings describe this run on a shared Windows machine. Reference generation was outside the timers.

| Probes | IVF-Flat recall | IVF-PQ recall at 10 / 50 / 100 candidates | RaBitQ recall at 10 / 50 / 100 candidates | RaBitQ p95 in ms at 10 / 50 / 100 |
| --- | --- | --- | --- | --- |
| 1 | 33.0% | 15.4 / 26.8 / 30.8% | 12.9 / 16.7 / 16.9% | 27.625 / 27.026 / 27.468 |
| 4 | 80.5% | 25.8 / 54.8 / 66.0% | 23.8 / 40.9 / 46.0% | 27.135 / 26.720 / 27.892 |
| 16 | 99.2% | 27.4 / 61.8 / 76.5% | 33.8 / 68.0 / 80.4% | 26.903 / 26.770 / 28.298 |
| 64 | 100% | 27.4 / 62.1 / 76.9% | 34.0 / 69.3 / 82.7% | 28.436 / 29.040 / 30.183 |

Brute Force matched the independent NumPy sort on every query. At 64 probes and 100 candidates RaBitQ recovered 34.0% in its first ten raw hits. Its full shortlist covered 82.7% and rescoring retained all those exact neighbors. Faiss search p95 was 2.465 ms. The 30.183 ms method p95 includes local communication, validation and rescoring. Brute Force p95 was 10.687 ms. At 64 probes IVF-Flat p95 was 14.601 ms and IVF-PQ with 100 candidates took 14.503 ms at p95.

Native IVF-Flat and PQ used the same 1,024 distinct training rows and identical assignments. Faiss trained on all 10,000 rows. The partitions disagreed on whether 4,484,421 row pairs shared a list, independent of list numbering. These results compare complete configurations. They do not isolate the effect of the codec.

| Process | Build ms | Total resident bytes | Host peak bytes through build | Export bytes |
| --- | --- | --- | --- | --- |
| Brute Force | No index | 40,706,048 | 41,668,608 | 0 |
| IVF-Flat | 536.527 | 42,602,496 | 54,550,528 | 0 |
| IVF-PQ with Flat | 2,374.352 | 45,158,400 | 54,566,912 | 0 |
| IVF-RaBitQ with worker | 1,438.150 | 117,497,856 | 41,623,552 | 34,437,192 |

The host retained 30,720,000 original coordinate bytes. RaBitQ used 960,000 sign bytes, 80,000 correction bytes and 80,000 internal ID bytes inside a 3,676,656-byte serialized index with rotation and trained state. PQ used 960,000 code bytes. The full RaBitQ export includes originals, the separate stable ID table and manifest. Warm reopen took 300.970 ms. The resident estimate adds host serving memory to 75,898,880 bytes measured across the worker and launcher after queries. The interpreter peaked at 161,538,048 bytes. Peaks were measured separately. No RAM saving or speedup is claimed.

### Commands and recovery

Final commands exited 0. Run from the repository root with MinGW g++ 16.1.0, C++17 and `-O2`. Here `$cpu` means `build/rabitq/Scripts/python.exe`. The isolated environment and launch instructions are in the worker README.

| Command | Output |
| --- | --- |
| `python -X utf8 -u tests/phase00.py` | `offline-local.log`, fresh binaries under `build/evidence/phase00-vjifnxuv/`. Native, HTTP, snapshot, worker, reranker and offline document regressions passed with local doubles. |
| `& $cpu tests/ivfrabitq_api.py db.exe` | `verified-api.log` includes the real worker, missing package, seeded transform, corruption and restart checks. |
| `python tests/ivfrabitq_browser.py build/evidence/phase00-t1mngfwv/vectordb.exe $cpu` | `rabit-chrome.log` and `ivfrabitq.png` beside the tested binary. |
| `python -X utf8 -u tests/phase01.py --channel chrome` | `chrome.log`, local and static Chrome 159.0.8154.113 checks under `build/evidence/phase01-browser-hqss76tn/`. |
| `npm test` and `python -X utf8 -u tests/phase05.py` | `npm.log` with 21 passes and `metrics.log` with 22,800 regression samples including replay. The previous ignored static build was restored. |
| `& $cpu benchmark/ivfrabitq.py build/evidence/phase17/final` and the same command with `--verify` | `final.log`, `verified-metrics.log`, `final/summary.json`, per-method samples, query fingerprints, truth, settings and worker log. Use a fresh output directory to repeat the build. |

Initial sandbox runs blocked loopback. The first benchmark harness used a signed JSON list count, which the unsigned input validator rejected. The corrected harness preserves the parsed type. An earlier memory sample measured only the Windows launcher. The final run counts its Python child too. Reproducing the rotation with the system thread count changed the matrix. The final test uses the worker's one-thread BLAS settings and checks exact matrix equality. Earlier logs remain in the evidence directory.

The root `db.exe` matches the offline build with SHA-256 prefix `82C98A1780CC90D1`. The previous executable is in `previous-db.exe`. To disable the worker, clear its port and engine settings and restart the host. Linux and Docker execution remain unverified. Next is **18a** after 02a and 04d, beginning with the V1 pruning fixture.

## Vamana verification

PRD Step 18 and plan tasks 18a–18e cover the native in-memory Euclidean graph. Prerequisites 02a and 04d passed. Tested on Windows 11 AMD64 on 30 December 2026 with MinGW GCC 16.1.0, Python 3.12.5 and Chrome 159. Base commit `e40f314b1695215c25718c1dda1799e839dbb7c6`, source tree before the tracker update `8342266d7b4c3adc9a5dad8e442ec8fbf01c4ebb`. Local evidence is under `build/evidence/phase18a/`.

| Task | Verified behavior |
| --- | --- |
| 18a | [Robust pruning](https://github.com/tanmayskotadia/VectorDB/blob/a256ed9c8153afc1f9d545e64c64f18d0b4780c8/vamana.h) merges current links and candidates, removing self and duplicates. V1 at 0 selected ID 42 at 1 first. At α = 1 it discarded ID 7 at 10 because 9 ≤ 10. At α = 1.2 it kept both because 10.8 > 10. Inclusive equality, empty input, existing links only, degree one and ascending ID ties passed. |
| 18b | On the [five-point chain](https://github.com/tanmayskotadia/VectorDB/blob/a256ed9c8153afc1f9d545e64c64f18d0b4780c8/tests/vamana_tests.cpp), query 1 with list size 1 expanded only 42. Size 5 expanded 42, 7, 101, 9, 5 in order and reached ID 5 at distance zero. Eight directed edges were examined, with five scores and no repeat expansions. Trace order matched the actual walk. |
| 18c | Seeded initial links and two shuffled passes use the nearest point to the centroid, expanded candidates and reverse links. Each pass checks degree, valid targets, duplicates, self links and reachability. With degree 1 and seed 42 the three-point fixture failed on pass 1 with missing ID 91. The previous ready graph stayed available. A build finishing after an edit was stale. |
| 18d | [API](https://github.com/tanmayskotadia/VectorDB/blob/a256ed9c8153afc1f9d545e64c64f18d0b4780c8/tests/vamana_api.py) and [Chrome](https://github.com/tanmayskotadia/VectorDB/blob/a256ed9c8153afc1f9d545e64c64f18d0b4780c8/tests/vamana_browser.py) verified settings from the server, ordered hits, real edge events, early stopping, filters, exclusions, bounded replay and comparison. Seed 83 on IDs 10 through 70 by tens gave entry 40, degree 2, effective construction list 7 of 8, and 12 then 14 edges at α = 1 and 1.35. List size 1 expanded 40, 50, 60, 70 and size 7 expanded all seven with the same build ID. Deletion invalidated the graph and rebuilding excluded 70 from visits and hits. Reopening the pre-deletion snapshot restored its recipe, traversal and results with a fresh build ID. |
| 18e | Empty, singleton, tied centroid and clustered inputs passed. Repeated builds on this toolchain reproduced the entry point and every adjacency list. Query scores and recall used the independent [full-sort reference](../../benchmark/reference.h). Full traversal matched the exact ordered IDs on both smaller datasets. |

### Clustered Euclidean results

Four synthetic clusters, seed 1805, R = 32, construction list 64 and two passes. Each pass reached every node. The pass columns show directed edges, maximum degree and reverse-link prunes in that order. Recall@10 counts matching IDs over separately generated queries on the same graph.

| Rows × dimensions | Queries | Entry ID | Build (ms) | α = 1 | α = 1.2 | List 10 | List 64 |
| --- | ---: | ---: | ---: | --- | --- | ---: | ---: |
| 512 × 16 | 100 | 9 | 104.756 | 4,515 / 23 / 417 | 12,559 / 32 / 327 | 999/1,000 | 1,000/1,000 |
| 128 × 768 | 10 | 125 | 371.714 | 1,454 / 22 / 109 | 4,096 / 32 / 742 | 96/100 | 100/100 |
| 10,000 × 16 | 100 | 6,227 | 7,668.236 | 167,110 / 32 / 5,033 | 303,830 / 32 / 66,936 | 919/1,000 | 1,000/1,000 |

On 10,000 rows the larger query list increased mean expansions from 15.42 to 69.25. The observed full recall applies to these samples only. Vamana remains approximate.

### Reproduction and regression checks

- `g++ -std=c++17 -O2 -Wall -Wextra tests/vamana_tests.cpp -o build/evidence/phase18a/vamana.exe` followed by `build/evidence/phase18a/vamana.exe --large` passed. See `native.log` for the measured runs.
- `python tests/phase00.py` passed in `build/evidence/phase00-0o9p27e0/`, including native and HTTP tests. The focused API rerun passed after supplying the required category and metadata in the edit fixture. See `offline.log` and `api-recheck.log`.
- `python tests/phase01.py --channel chrome` passed local and static checks. The focused replay check passed after simplifying edge labels. The final page rerun with the same binaries also passed in `build/evidence/phase01-browser-gq5ldv42/`. See `chrome.log`, `chrome-final.log`, `browser-recheck.log` and `vamana.png`.
- `npm test` passed 21/21. `python tests/phase05.py` passed the metric and benchmark regressions. The real Faiss CPU worker API and Chrome tests passed against the updated host. See `npm.log`, `metrics.log`, `faiss-api.log` and `faiss-browser.log`.
- The Docker build input list and ignore rules include `vamana.h`. Linux and Docker execution remain unverified. Local `db.exe` matches the tested build with SHA-256 prefix `F31A6BF94F1263E6`. The previous binary is in `previous-db.exe`. Source hashes are in `fingerprints.csv`.

R4 remains in progress. Next is **18f** for the separate SSD implementation.
