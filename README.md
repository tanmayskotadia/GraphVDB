# VectorDB — Vector search and document Q&A in C++

**[Open VectorDB](https://graphvdb.vercel.app)** · [Backend health](https://graphvdb-api.onrender.com/healthz)

A demo search works as soon as Render is awake. To try document Q&A, add a title and some text under **Documents**, click **Embed and insert**, then choose **Ask with citations** on a stored passage. On desktop the library and question panel appear side by side. The first request after an idle period can take longer while the services start.

**Windows quick start.** Double-click [scripts/Start-VectorDB.cmd](scripts/Start-VectorDB.cmd). It builds a missing or outdated `bin/db.exe` with MinGW and opens the local page. It reuses an existing server to protect in-memory work. If the launcher reports newer sources, save your numeric collections and keep copies of documents before restarting the server. The launcher respects `PORT` and accepts `--no-browser`. With the default model address it tries to start Ollama from PATH if needed. Numeric search and collections work independently of Ollama.

[Project structure](#project-structure) · [Hosted deployment](#hosted-deployment) · [Vector benchmarks](#vector-search-at-scale)

| Version | Product requirements | Implementation plan |
|---|---|---|
| v3 | [PRD](docs/v3/VectorDB-PRD-v3.docx) | [Plan](docs/v3/VectorDB-Implementation-Plan-v3.docx) |
| v2 | [PRD](docs/v2/VectorDB-PRD-v2.docx) · [Markdown](docs/v2/VectorDB-PRD-v2.md) | [Plan](docs/v2/VectorDB-Implementation-Plan-v2.docx) · [Markdown](docs/v2/VectorDB-Implementation-Plan-v2.md) |

Use non-sensitive sample text in the hosted demo. The browser sends your text to Render, which calls a server-side Vercel function to reach AWS SageMaker. Each browser tab uses a random session key. Documents and custom vectors are held in memory and can disappear when Render sleeps, restarts, or deploys. The server expires inactive sessions after 30 minutes. Keep a separate copy of your documents.

## Hosted deployment

Use the repository root for Vercel and Render. Vercel runs [the frontend build](deploy/vercel/build.mjs) through `npm run build`. Keep the function at `api/inference.js` so the gateway URL stays the same. Render builds [Dockerfile](Dockerfile) with context `.`. The [AWS image workflow](.github/workflows/model-image.yml) uses [deploy/aws/sagemaker](deploy/aws/sagemaker) as its separate Docker context.

| Component | Where it runs | Configuration |
|---|---|---|
| Web UI | Vercel | `npm run build` inserts the public HTTPS origin from `BACKEND_URL` into `dist/index.html`. Custom domains work. Omit credentials, paths, queries and fragments. |
| Vector search and RAG | Render Docker web service | The root Dockerfile builds the C++17 server with OpenSSL. Set `APP_ORIGIN` and `MODEL_ORIGIN` to the HTTPS Vercel origin. Use `/healthz` for readiness. |
| Model access | Vercel function | `api/inference.js` authenticates Render and uses Vercel OIDC with `AWS_ROLE_ARN`. Set `SAGEMAKER_ENDPOINT` for a different endpoint. Set `SAGEMAKER_REGION` on Vercel and in GitHub repository variables for another region. Both default to `us-east-1`. Restrict the role to describing and invoking that endpoint. |
| Models | SageMaker Serverless, US East (N. Virginia) | A private CPU container serves `nomic-embed-text` and `llama3.2:1b` within the 3 GB memory quota. Local Ollama still uses the default 3B model. |

Set the same randomly generated `INFERENCE_KEY` of at least 32 characters in the Render service and Vercel production environment. Use the providers' secret settings. Never include it in frontend code or Git. In the cloud, the C++ API expects a random 32-character lowercase hexadecimal `X-VectorDB-Session` header for writes and document requests. The web UI generates it automatically. The local application uses Ollama directly and needs no cloud settings.

The hosted demo accepts up to four chunks per insert and 24 chunks per session. Each process allows up to 30 document POST requests per session and 120 in total per hourly window. These limits reset when the process restarts. AWS charges can still accrue for inference, storage and related services.

### Deployment checks

```sh
npm ci
npm test
python tests/smoke.py https://graphvdb-api.onrender.com
# Add --ai to test paid inference with a temporary sample.
```

The manual **Build SageMaker image** GitHub Actions workflow uses the `VECTORDB_BUILD_ROLE` repository variable and GitHub OIDC to publish a tested Linux image to private ECR. The role must trust the repository's current main branch. Set `VECTORDB_MODEL_REPOSITORY` to use an existing ECR repository instead of the default `vectordb-models`. The workflow leaves the running endpoint unchanged. To release a new model image, create a SageMaker model from its single-platform image tag, create a new serverless endpoint configuration, and update the endpoint. Keep the previous configuration until the live AI test passes.

Built with [Llama 3.2](https://www.llama.com/llama3_2/license/) and [Nomic Embed Text](https://huggingface.co/nomic-ai/nomic-embed-text-v1.5). Model licenses are separate from this repository's MIT license.

## Local version

A fully working **Vector Database** built from scratch in C++ with a web UI.  
The demo compares **HNSW**, **KD-Tree**, **Brute Force** and **IVF-Flat**. Local collections also support experimental **IVF-PQ**. Numeric search runs without any model service. Document Q&A can use local Ollama.

> Built as an educational project to show how production vector databases like Pinecone, Weaviate, and Chroma actually work under the hood.

---

## What This Project Does

| Feature | Description |
|---|---|
| **Demo search** | Compare Brute Force, KD-Tree, HNSW and IVF-Flat on the same query and inspect recall, misses and latency |
| **3 Distance Metrics** | Cosine distance, Euclidean distance, Manhattan distance |
| **16D Demo Vectors** | 20 starter vectors across four categories, with deterministic keyword queries |
| **Interactive 3D and 2D PCA** | Rotate the data, inspect overlapping points and replay search decisions |
| **Local collections** | Import numeric vectors, filter by category, save snapshots and experiment with IVF-PQ |
| **Real Document Embedding** | Paste any text → Ollama embeds it with `nomic-embed-text` (768D) |
| **RAG Pipeline** | Search by meaning, keywords or both, optionally rerank on CPU and open cited passages |
| **Full REST API** | CRUD endpoints: insert, delete, search, benchmark, hnsw-info |

---

## How It Works

```
Your Text
    │
    ▼
Ollama (nomic-embed-text)          ← converts text to a 768-dimensional vector
    │
    ▼
HNSW Index (C++)                   ← indexes the vector in a multilayer graph
    │
    ▼
Semantic Search                    ← finds nearest neighbors in vector space
    │
    ▼
Ollama (llama3.2)                  ← reads retrieved chunks, generates an answer
    │
    ▼
Answer
```

**HNSW (Hierarchical Navigable Small World)** builds a multilayer graph. Search starts in the sparse upper layers and explores nearby candidates at the base. The graph settings and data distribution affect how much work it saves and which neighbors it misses. Use Compare to check the results against Brute Force.

---

## Prerequisites

You need **3 things** installed on your Windows laptop:

1. **MSYS2** (gives you g++ compiler)
2. **Git**
3. **Ollama** (runs the local AI models)

---

## Step-by-Step Setup (Windows)

### Step 1 — Install MSYS2 (C++ Compiler)

1. Go to **https://www.msys2.org** and download the installer
2. Run the installer, keep default path (`C:\msys64`)
3. After install, open **MSYS2 UCRT64** from Start Menu (the orange icon)
4. Run these commands inside the MSYS2 terminal:

```bash
pacman -Syu
```
*(Close and reopen the terminal if it asks you to)*

```bash
pacman -S mingw-w64-ucrt-x86_64-gcc
```

5. Add g++ to your Windows PATH:
   - Press `Win + R`, type `sysdm.cpl`, press Enter
   - Click **Advanced** → **Environment Variables**
   - Under **System variables**, find **Path**, click **Edit**
   - Click **New** and add: `C:\msys64\ucrt64\bin`
   - Click OK on all windows
   - **Open a new PowerShell** and verify:
   ```
   g++ --version
   ```
   You should see something like `g++ (GCC) 15.x.x`

---

### Step 2 — Install Git

1. Go to **https://git-scm.com/download/win** and download Git for Windows
2. Run the installer with default settings
3. Verify in PowerShell:
```
git --version
```

---

### Step 3 — Install Ollama (Local AI Models)

1. Go to **https://ollama.com** and click **Download for Windows**
2. Run the installer
3. Ollama starts automatically in the system tray
4. Open **PowerShell** and pull the two required models:

```powershell
ollama pull nomic-embed-text
```
*(~274 MB — this is the embedding model)*

```powershell
ollama pull llama3.2
```
*(~2 GB — this is the language model)*

5. Verify Ollama is running:
```powershell
ollama list
```
You should see both models listed.

> **Minimum specs for Ollama:** 8GB RAM recommended. The models will use ~3GB total.

---

### Step 4 — Clone the Repository

Open **PowerShell** and run:

```powershell
git clone https://github.com/tanmayskotadia/VectorDB.git
cd VectorDB
```

---

### Step 5 — Compile the C++ Server

Run this command inside the `VectorDB` folder on Windows 10 or later.

```powershell
New-Item -ItemType Directory -Path bin -Force | Out-Null
g++ -std=c++17 -D_WIN32_WINNT=0x0A00 -O2 -static backend/main.cpp -o bin/db.exe -lws2_32 -lcrypt32
```

This produces `bin/db.exe`. The Windows version flag makes the file APIs used by `httplib.h` available to MinGW.
Keep the `backend/` and `third_party/` directories side by side. The server still compiles from one translation unit. Strict collection requests use the vendored [nlohmann JSON 3.11.3 header](https://github.com/nlohmann/json/releases/tag/v3.11.3) with its [MIT notice](third_party/json.LICENSE.MIT). No system JSON package is required.

For a local Linux build, use `mkdir -p bin && g++ -std=c++17 -O2 -pthread backend/main.cpp -o bin/vectordb` and run `./bin/vectordb` from the repository root. The hosted Docker build also enables OpenSSL and links libssl and libcrypto.

> **Troubleshooting:**
> - `g++: command not found` → MSYS2 not in PATH, redo Step 1 point 5
> - `undefined reference to WSA...` → missing `-lws2_32` flag, add it
> - The first optimized build can take several minutes. Keep `-O2` on MinGW. Later launches can reuse the executable.

---

### Step 6 — Run Everything

**Terminal 1** — Start Ollama (if not already running):
```powershell
ollama serve
```
*(If Ollama is already in the system tray, skip this)*

**Terminal 2** — Start the server from the repository root so it can read `frontend/index.html` and `config/demo.json`.
```powershell
./bin/db.exe
```

With the default port and local model configuration, the server prints
```
VectorDB on port 8080 using local Ollama
```

**Open your browser** and go to:
```
http://localhost:8080
```

### Optional configuration

Vector search and local numeric collections work without Ollama. Set environment variables in the server terminal before starting the process. Restarting clears in-memory changes.

- The default [config/demo.json](config/demo.json) contains the 20 starter items and the keyword encoder. To use a different dataset, copy the file and set `$env:VECTORDB_DEMO_FILE = 'my-demo.json'`. Use a unique ID for each group and reference that ID in each item's category. The number of groups times the number of weights determines the required vector length. The server validates the file at startup. The browser reads the settings and records from the API. Only include public data in a hosted demo.
- Local model settings default to `OLLAMA_URL=http://127.0.0.1:11434`, `OLLAMA_EMBED_MODEL=nomic-embed-text`, `OLLAMA_EMBED_DIMS=768` and `OLLAMA_GEN_MODEL=llama3.2`. Set the embedding dimension to the output width of the chosen model. The hosted inference gateway uses its own approved models.

---

### Optional local CPU reranking

The [English MiniLM cross-encoder](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2/tree/233902d25c440f23af6f7d6e94d2946bac0bee0a) runs in a separate process. It is off by default. The website and hosted gateway need no setup. To try it locally, compile the server first, then run these PowerShell commands from the project root with Python 3.12 and uv.

```powershell
uv venv --python 3.12 build/reranker/venv
$python = '.\build\reranker\venv\Scripts\python.exe'
uv pip sync --python $python reranker/requirements.txt
& $python reranker/model.py
& $python tests/reranker_cpu.py .\bin\db.exe
```

The model command downloads and verifies the weights and tokenizer under `build/reranker/model`. The acceptance test uses those files offline. After it passes, run `& $python reranker/worker.py` and leave that terminal open. The worker loads once and prints a JSON line with its loopback port, revision, CPU provider, warm memory, token limit and timings. It sets the timeout to three times the slowest full-length measurement for one, four or eight pairs.

In a second PowerShell terminal, paste the worker's startup line when prompted.

```powershell
$worker = (Read-Host 'Worker JSON') | ConvertFrom-Json
$env:VECTORDB_RERANK_PORT = $worker.port
$env:VECTORDB_RERANK_TIMEOUT_MS = $worker.timeoutMs
.\bin\db.exe
```

With the worker configured, choose **Hybrid** in Ask AI to see the reranking options. Search and Ask AI use the same settings. API clients can set `"retrieval":"hybrid"` on `/doc/search` or `/doc/ask` and choose a `rerank` value.

| Mode | Behavior |
| --- | --- |
| `off` (default) | Use the original order and send no passages. |
| `prefer` | Score the passages if possible. On failure, keep the full hybrid order and explain why in `warnings` and `rerank.reason`. |
| `require` | Return HTTP 503 if scoring fails. Ask AI stops before generating an answer. |

The worker scores the first eight fused candidates at most, in batches of four. VectorDB orders them by descending model score, then earlier fused rank and lower ID, before taking the top k. Empty candidate sets skip scoring. Restart VectorDB without the two environment variables to disconnect the worker.

On success, the response's `rerank` object reports `status: "applied"`, model ID, revision, device, token limit, pair and batch counts, total scoring time (`elapsedMs`) and worker time (`workerMs`). Each scored context keeps its original branch ranks and `fusedRank` for comparison with its final `rank`. The raw `rerankScore` is a model-specific logit. A preferred fallback has `status: "fallback"` and omits scores and model identity.

Each scored context includes `rerankTokens` (including special tokens, excluding padding) and `rerankTruncated`. The worker keeps the full question and shortens only the second input, which contains the source title and original passage. Ask AI still receives the complete source slice. All batches share one deadline. Scoring fails if the question leaves no room for the second input, the worker request exceeds 128 KiB, or the deadline expires.

To compare against fusion alone, run `& $python tests/reranker_eval.py .\bin\db.exe` with Ollama and `nomic-embed-text` installed. The test uses [labeled synthetic questions](tests/fixtures/reranker.json) and the pinned CPU model. It checks the same candidates and branch scores on both paths, prints each ranking and reports changed winners, recall, reciprocal rank, model calls and p95 search latency. It excludes warm-ups and makes no generation calls.

## Evaluate document answers

The [document evaluation](tests/answers_eval.py) compares five retrieval modes on the same [synthetic questions](tests/fixtures/answers-v1.json). The offline suite uses local doubles. For real measurements, use a freshly compiled server, installed Ollama models and the [CPU reranker environment](#optional-local-cpu-reranking). The runner starts temporary local processes and requires a new output folder.

```powershell
$run = 'build/evidence/my-answers'
& $python tests/answers_cpu.py .\bin\db.exe $run
python tests/answers_eval.py $run
```

The first audit checks the raw responses and creates `review.json`. Read each answer alongside its retrieved passages. Set `verdict` to `correct`, `incorrect` or `abstain`. Count supported and unsupported factual claims in `supported` and `unsupported`. Record the subset contradicted by the evidence in `incorrectClaims`. A direct answer that chooses between conflicting sources lacks support. An explicit refusal with no factual claims has zero counts. Keep every other field intact.

Run `python tests/answers_eval.py $run` again to write `summary.json`. Compare held-out results separately from development results. Check the safety flags even when all requests finished. Keep the raw samples and reviews together for replay.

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

### Vector search at scale

Run the [synthetic CPU comparison](benchmark/scale.py) locally on Windows or Linux. Start with a new directory. The first command runs both dimensions through one million input rows and can take a long time. For a shorter check, add `--through 10000 --dims 16`.

```sh
python benchmark/scale.py --output build/evidence/vector-scale
python benchmark/scale_report.py build/evidence/vector-scale
```

The runner measures 16D and 768D separately. It generates 10,000 rows, extends the same training sequence to 100,000, then streams one million rows. Training, tuning, warm-up and evaluation splits have separate fingerprints. The first size must reproduce the same seed, insertion order and exact results. A blocked oracle merges each block's best candidates by distance and ID and must match a full sort at 10,000 rows. An independent audit checks the exported samples before the next size.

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

The [application test client](tests/scale_api.py) exercises the local server and records timings, browser checks and recovery results. To test the HTTP service separately, build the server, install NumPy and psutil in your test environment, and use the Euclidean workload generated above. Add Playwright and Chrome for `--browser`. Each output path must be new.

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
- `tests/reranker_api.py` uses controlled loopback scorers for ordering, truncation, timeout, invalid replies, fallback and restart checks. [Real CPU verification](#optional-local-cpu-reranking) runs separately.
- `tests/context_api.py` checks prefix isolation, prompt limits, caching, fallback, failed writes and cancellable reindex jobs. `tests/context_browser.py` tests the controls on both pages. Run `python tests/context_cpu.py <path-to-fresh-server>` to compare the same two synthetic notes and questions on the installed local CPU models. The report includes first relevant ranks, recall at one, indexing time and calls.

For an optional real CPU check, run `python tests/hybrid_cpu.py <path-to-fresh-server>` with Ollama, `nomic-embed-text` and `llama3.2` already installed. It starts temporary loopback servers, checks CPU use and retrieves the sample meeting room in every mode. No model download is needed during the test.

Run `npm test` after `npm ci` for the JavaScript gateway, query and static build checks. The tests build in a temporary directory and preserve your configured `dist/index.html`. Run `node --test tests/query.test.mjs` for just the inline UI handlers, including delayed replies and errors. The Python runner retains its Phase 00 filename and runs the expanded native and HTTP regression suites.

For the browser regression suite, use Python Playwright and an installed Chrome browser. This dependency is only used for testing. The suite checks the KD-Tree traversal label in Search and Compare on both builds.

```powershell
python -m pip install playwright
python tests/phase01.py --channel chrome
```

Use `--channel msedge` for Edge or omit the flag for Playwright's installed Chromium. The suite builds both servers and a separate static page under `build/evidence/phase01-browser-*/`. It runs headlessly with fresh browser sessions, redirects the static page's test API origin to loopback and simulates a model outage. It saves query responses and screenshots for each page. The tests cover repeated requests, stored IDs, exclusions, numeric input, delayed replies, writes, deleted sources and reloads.

For focused builds, these commands assume an empty `build/check` directory. The engine needs no HTTP or TLS libraries.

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

## Using the Application

### Vector search and results

On smaller screens, use the **Search**, **Documents** and **Ask AI** tabs at the top. Search moves to the results automatically. **Vector space**, **Results** and **Edit query** jump between sections. On a keyboard, use the arrow keys, Home or End while a tab has focus.

Press Enter in the keyword field to search or Shift+Enter to compare. For multiline coordinates, hold Ctrl or Command as well. Click a point or choose **Similar** on a result to search with that exact stored vector and exclude its own ID. Your category filter stays active. In a comparison, select any successful method to inspect its matches and plot highlights without repeating the request. **Back to comparison** returns to the same timings.

1. Choose **Keywords**, the coordinate entry option or **Use stored vector**. With the starter data, try `binary tree` or enter 16 comma- or space-separated numbers. The demo encoder uses the vocabulary, weights and dimensions in `demo.json`. Unmatched keywords give the same baseline vector and a warning. Use **Documents** for semantic search.
2. Optionally select a category and an ID to exclude. Categories come from the current records. A stored vector can supply the query even if its ID falls outside the filter.
3. Choose **HNSW**, **KD-Tree**, **Brute Force** or **IVF-Flat**. Set the distance metric and the number of neighbors. Lower distances are closer.
4. Click **Search** to see the query coordinates, revision, method and ranked IDs. Changing the slider reuses the vector and reruns the active action.
5. Click **Compare all algorithms** to see compatible rankings, recall, missed IDs and timings for the same query and data. The selected method supplies the detailed cards. If an index needs a build, the other methods still show their results. After a write or a version conflict, run a new search or comparison.

Brute Force and KD-Tree return exact results for all three metrics. They rank by distance, then by smaller ID on a tie. Both skip the excluded ID before ranking and return all eligible records when fewer than k remain. HNSW is approximate and remains the default.

Open **HNSW settings** to adjust the graph. A different metric, M, construction breadth or seed needs a matching build. Each workspace keeps up to six recent builds for its current revision. After a write, the next graph request uses the surviving records. Through 100 vectors this is automatic. Above that size, select **Build index and retry** or run **Brute Force** separately.

Changing **efSearch** reuses the current build. Try 10, 25, 50 and 100 with the same stored ID and compare the ranked IDs with Brute Force. The method label shows the effective breadth. The graph panel reports construction time and an untimed replay with distinct visited nodes, distance evaluations and the base-layer stop reason. The search timer excludes both construction and replay.

### Explore vector space

**3D** opens by default. Drag to rotate, Shift-drag to pan and scroll or pinch to zoom. With the plot focused, use the arrow keys, `+`, `-` and `0` to rotate, zoom and reset. Switch to **2D** for a flat view. A local collection replay has its own camera.

Select a category in the legend or choose **Query** after a search to focus on its matches. For overlapping points, select an ID and click **Find similar**. **Show all** restores the full plot.

PCA fits the records first, then projects the white query star onto the same axes. The percentage measures how much of the records’ variation the visible axes retain. Search recall is measured separately against Brute Force. Distances and KD-Tree splits always use the original coordinates. A line or a single point can be the correct projection for low-rank or identical records.

### Replay a search

Check **Record search for replay** in the demo or a local collection and select **Search**. The recording shows the method, revision, and any category or exclusion used. Use **Back**, **Step** and **Finish**, or focus the event list and use Left, Right and End. A new query, a change to the records or index, or reopening a snapshot invalidates the recording. Compare runs without recording.

Brute Force shows the best IDs after each score. KD-Tree explains each far branch decision. HNSW distinguishes visited and queued IDs from final matches. IVF-Flat shows routing centers, selected and skipped lists, and the list containing each missed ID. Increase the probe count and search again to see which matches return.

### Local collections

Open **Collections** in the local header. Create a named collection with its dimension, vector source and default metric. Each collection has its own records and ID sequence. Numeric collections work without a model. Hosted sessions keep the temporary demo and document tools.

1. Enter one vector per line, with comma-separated coordinates. Metadata and category apply to the whole batch. To replace or delete one record, select its ID under **Action**.
2. Enter query coordinates or select a stored ID. Optionally choose a category and an **Exclude ID**. With a stored query, **Exclude this ID** temporarily overrides that choice and excludes the query itself. Brute Force works immediately. Select KD-Tree, HNSW or IVF-Flat and click **Build index** for the selected metric. Adjust the optional graph settings before building.
3. Select **Search** for one method or **Compare all** for ordered results and recall. Missing and stale indexes appear alongside the methods that succeeded. Rebuild after a write. If another writer wins, review the latest revision and retained draft before choosing **Retry with latest revision**.

**Working with large collections.** Move between pages or enter a starting ID and select **Go**. The query source and excluded ID stay selected across pages. If the category list is incomplete, enter the full category name in **Other category**. Search and replay still use every eligible record. Selecting a category from the dropdown clears the typed filter.

**Checking approximate results.** Use **Check recall** to compare an unverified HNSW result with Brute Force. If a comparison finds missing IDs, the site can try a larger search breadth, more probes or a larger shortlist when the index allows it. Each retry uses the current query and filter. Choose **Run exact scan** for the exact neighbors. Wider searches may take longer and can still miss neighbors.

**During a build.** Choose **Use Brute Force** to search without waiting for the build. You can also switch collections. Changing records invalidates the build. If a write succeeds but the page fails to reload, click **Refresh** to read the current revision before making another change.

#### Try IVF-PQ

Choose Euclidean distance and **IVF-PQ** in a local collection with enough distinct training vectors. Choose a group count that divides the dimension and click **Build index**. The server reuses a compatible IVF-Flat partition or builds one. Change probes or the shortlist without retraining. Changing the groups, list count, seed or storage mode requires a matching build.

Leave the shortlist blank for the server default. Compare against IVF-Flat using the same probe count. A larger shortlist can improve recall. Results remain approximate even though each returned distance uses the original vector. Expand the result to check the codebook, partition, training settings and storage details. Refreshing the collection selects matching settings even if a different IVF-Flat build was added later.

**Rescore from disk** reads the shortlisted originals from a temporary file tied to this build. The editable collection stays in memory for writes and exact comparisons. Use the isolated benchmark above to measure memory savings. If a build or read fails, Brute Force remains available.

#### Save and reopen a local collection

Click **Save snapshot** to keep the current numeric collection. Each save replaces its previous snapshot only after the new file has been written and verified. Check **Last saved revision** before stopping the server. New index settings can cause **Unsaved changes** even when the record revision stays the same. If records or settings changed during the save, save again to include them.

If a different server has replaced that snapshot, Save reports a conflict and leaves the open collection intact. Preserve your edits before opening the newer snapshot. Opening it replaces the in-memory collection.

After a restart, open **Collections**, choose a saved revision and click **Open snapshot**. Confirm the replacement if that collection is already open. Brute Force works immediately while the other indexes rebuild. Run **Compare all** to check recall. Opening a snapshot discards later edits to that collection. Other collections stay open. The starter demo, documents and chat are outside the snapshot.

The default directory is `.vectordb/snapshots` under the server's working directory. Set `VECTORDB_SNAPSHOT_DIR` before starting the local server to choose another private directory. Use the same directory on restart. Files contain the original coordinates and text in plain binary form. The server never saves or opens them automatically. If validation fails, the current records remain available. Keep the damaged file separate and recover from a known good copy.

### Tab 2: Documents (Real Embeddings)

On desktop the **Documents** and **Ask AI** tabs show pink markers for keyword previews of chunks. Actual semantic retrieval uses the stored embeddings. After insertion, use the new **Ask** link beside the confirmation to ask about that document immediately. Selecting a pink marker or **Ask with citations** on a passage also scopes the question to its parent document. **Clear filters** restores all documents and categories. Document changes leave demo vectors, revision, PCA axes and search rankings unchanged.

The default local setup uses Ollama to generate 768-dimensional embeddings.

1. Type a title (e.g., `Operating Systems Notes`)
2. Paste any text — lecture notes, textbook paragraphs, Wikipedia articles
3. Click **Embed and insert**
4. Check the live chunk estimate before submitting. The server splits long documents into 250-word chunks with a 30-word overlap. With title or generated context you can supply a section heading.
5. The server validates every chunk's embedding before storing the batch in the document collection. A failed embedding leaves the collection unchanged.

### Tab 3: Ask AI (RAG Pipeline)

1. Make sure you have inserted some documents in Tab 2 first
2. Type a question about your documents
3. Click **Ask AI** or press Ctrl+Enter (Command+Enter on Mac). Hold Shift as well to retrieve passages only. Use **Edit question** to bring back your last question.

**General answer** is the default and may use general knowledge. Choose **Answer from my documents** for a direct quote. Click the number after the answer or focus it and press Enter or Space to highlight the sentence in its original chunk. You can change the filters and retry the same question.

Ask for one specific detail in English. The model selects a sentence and checks the requested detail in a separate pass. For a “what time” question, the extracted value must include a recognizable time such as `08:45`, `9 AM` or `noon`. This can reject a valid answer written in words. The model can also miss paraphrases or overlook a contradiction. Check the highlighted text before relying on an answer.

**Semantic (classic)** keeps the original behavior. With the default local models, retrieval works as follows.
```
1. Your question → embedded with nomic-embed-text (768D vector)
2. Cosine search → scans below 10 chunks and uses HNSW from 10 onward
   Up to 3 chunks by default, with distance at most 0.7
3. Retrieved chunks → sent as context to llama3.2
4. llama3.2 → answers with relevant context or general knowledge
```

Use **Semantic search** to retrieve passages without generating an answer. Select a category and one or more documents to narrow the results. Hold Ctrl or Command to select multiple titles. Clearing the selection returns no passages. Choose **All documents** to search every document in the selected category.

For more control, choose a retrieval mode, then click **Search** or **Ask AI**.

| Mode | What you see |
| --- | --- |
| Dense | The actual vector index, rank and cosine distance. The classic distance cutoff is off. |
| BM25 | Matching terms, rank and a score that accounts for passage length and gives diminishing weight to repetitions. |
| TF-IDF | Matching terms, rank and cosine similarity between the weighted query and passage. Higher scores indicate a closer match. |
| Hybrid | Choose BM25 (default) or TF-IDF to combine with dense search. Each passage shows the contributing ranks, matched terms, reciprocal rank fusion (RRF) score and any missing contribution. |

BM25 and TF-IDF can search indexed text while the embedding service is offline. Ask AI still needs a generator. Changing the selection or deleting a passage clears the results. Search again to rank the remaining passages.

The vector selector offers automatic routing, Brute Force, HNSW and IVF-Flat. For IVF-Flat choose a list count, click **Build**, then adjust probes to search more or fewer lists. Rebuild after adding or deleting passages. Ask AI can use general knowledge. Ranking scores describe retrieval and cannot establish factual support.

Click a result to open the original passage with its whitespace preserved. The chunk ID distinguishes passages with the same title. The plot highlights those IDs when no vector query is active.

---

## REST API Reference

The server exposes a full REST API at `http://localhost:8080`.

### Demo Vector Endpoints

Search defaults to HNSW, cosine distance and five results. Lower distances are closer. The legacy demo returns a cosine distance of 1 if either vector has zero or near-zero norm.

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/search?v=f1,f2,...&k=5&metric=cosine&algo=hnsw` | K-NN search |
| `POST` | `/insert` | Insert a demo vector |
| `DELETE` | `/delete/:id` | Delete by ID |
| `GET` | `/items` | List all demo vectors |
| `GET` | `/benchmark?v=...&k=5&metric=cosine` | Compare compatible algorithms |
| `GET` | `/hnsw-info` | HNSW graph structure and layer stats |
| `GET` | `/stats` | Database statistics |

For version-checked demo writes, read `instanceId` and `revision` from `/items?versioned=1`. Send both in the JSON insert body or as query parameters on deletion. The browser does this automatically. A stale write returns HTTP 409 without changing the data. Document deletes use the separate version from `/doc/list?details=1`. Legacy unversioned calls remain supported. For full float32 coordinates use the versioned list or search results. The original `/items` display still rounds to four decimal places.

#### Category filters and missing results

Add a URL-encoded `category` to `/search` or `/benchmark`. Collection search and comparison use a JSON field such as `"filter":{"category":"cs"}`. Both accept `excludeId`. Equality is case-sensitive. Omit the category for all records. An empty string selects only records with an empty category. A missing category value in the data yields zero hits and zero distance evaluations. Recall is unavailable for an empty reference.

`eligibleCount` counts matching records after exclusion. `eligibilityShortfall` counts slots that no method could fill. `budgetShortfall` counts additional slots left by a limited search. They sum to `shortfall`. For example, requesting five neighbors when two qualify and one is found leaves three slots due to eligibility and one due to the search limit. Increase probes or graph breadth, or run an exact scan with the same filter. IVF reports the lists visited, eligible candidates scored and `allEligibleScored`.

#### IVF-Flat parameters

Select **IVF-Flat** for Euclidean or cosine distance. The starter demo defaults to four lists and one probe. Use `/items?versioned=1` for the actual defaults and supported metrics. For example, `/search?algo=ivfflat&metric=euclidean&sourceId=1&k=3&nlist=4&nprobe=2` scores all eligible vectors in the two nearest lists. Use the same settings on `/benchmark` to compare methods. The original three methods still support Manhattan.

- `nlist` sets the number of lists. Each live ID belongs to one list. A new list count, metric, seed or data revision requires a new build. The demo builds automatically through its configured limit and otherwise requires `build=1`. Local collections always require an explicit build.
- `nprobe` selects how many lists to visit, from 1 through `nlist`. Changing it reuses the build. Fewer probes can miss neighbors or return fewer than k. Probing every list is exact. Open the center details to see coordinates and the number of vectors in each list. List IDs start at zero.
- Cosine uses unit vectors for training and routing, rejects zero vectors and scores original coordinates with cosine distance. Euclidean search returns ordinary distances. Ranking breaks ties by record ID. Recall and missed IDs come from a separate exact scan outside the search timer. A failed IVF comparison row has an error message and no timing.
- Seeded K-Means++ initialization spreads out the starting centers. Training samples up to 1,024 distinct routing points, or more if needed to initialize every center. It stops on stable assignments or after 50 iterations. Empty centers take the farthest eligible point from a cluster with spare members. An unresolved empty list or too few distinct points fails the build. A previous valid build remains available.

#### HNSW parameters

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

#### Search events

Add `trace=1` to a demo search or `"trace": true` to a local collection search. The optional integer `traceLimit` ranges from 1 to the server's `maxTraceEvents`, which is also the default cap. Both settings are specific to Search. The existing HNSW `diagnostics` option still returns aggregate counts.

The server first measures the ordinary search. It then records the same search against the same pinned records and checks that both rankings agree. The response contains the resolved vector, instance, revision, final results and `trace` with `events`, `limit` and `truncated`. Each event identifies the method and build. A null build ID denotes a scan or the demo's revision-bound tree. Axes and lists start at zero. Ranks and event ordinals start at one. Reaching the cap leaves the final results intact.

#### Repeat a search against the same data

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

### Local collection API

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

#### Snapshot format v1

The [independent fixture](tests/snapshot_api.py) encodes little-endian unsigned integers and IEEE 754 float32 coordinates. Strings have a uint32 byte length followed by UTF-8 bytes. The file starts with `GVDB`, then three uint32 values for the format version, payload byte count and CRC-32 of the payload.

| Payload section | Fields in order |
| --- | --- |
| Collection | uint64 revision, ID, name, source, metric, uint32 dimension and highest issued ID, uint64 last insertion position, uint32 active count |
| Each active record | uint32 ID, uint64 insertion position, metadata, category, one float32 per dimension |
| Index recipes | uint32 count, then each type and metric followed by six uint32 fields for M, construction breadth, seed, list count, IVF sampling limit and iteration limit |
| Extra fields per `ivfpq` recipe | Three uint32 values immediately after the common fields for model format, group count and disk flag (0 or 1). Reopening retrains the codebooks and recreates any temporary files. |

The snapshot includes ready and building recipes for the saved revision. Training uses the saved vectors and seed. Limits are 256 MiB per file, 1 MiB per text field, 1,000,000 records, 65,536 dimensions and 64 recipes. Exceeding a limit fails the operation and preserves the previous save.

#### Opening older snapshots

Keep an untouched backup. Open a copy in a separate snapshot directory. The reader validates the fixed 16-byte extension of an older Vamana recipe and skips those settings. The page shows the skipped names returned by `POST /snapshots/open` in `skippedIndexes`. Supported indexes rebuild from the original vectors. Opening leaves the file unchanged. Saving again writes only supported settings.

Version 1 has no length field for an entire index recipe. If the reader encounters an unknown layout it rejects the file before replacing the active collection. To recover a valid older file, use the [record exporter](tools/export_records.cpp) with headers from the version that created it. For example, run these commands from the project root in PowerShell, using a separate checkout for the compatible version.

```powershell
$reader = Read-Host 'Folder containing snapshots.h from the compatible version'
$copy = Read-Host 'Full path to the copy with its original .gvdb filename'
$output = Read-Host 'New recovery directory'
New-Item -ItemType Directory -Path bin -Force | Out-Null
g++ -std=c++17 -I "$reader" tools/export_records.cpp -o bin/export_records.exe
if ($LASTEXITCODE -eq 0) { .\bin\export_records.exe "$copy" "$output" }
```

The exporter creates a new snapshot without index settings and refuses to overwrite existing files. If the compatible reader also rejects the file, use a known good backup. After a successful export, start a fresh local server with `VECTORDB_SNAPSHOT_DIR` set to the recovery directory. Open the new snapshot and compare `GET /collections/{id}/vectors` against the compatible server's response. Verify IDs, positions, full coordinates, metadata, categories and `highestId`, including any deleted IDs above the largest live ID. Rebuild the indexes you need.

#### Collection writes and index state

Each successful batch, replacement or delete advances the revision once. Explicit positive IDs must exceed the previous high-water mark. Automatic IDs follow any explicit IDs reserved in that batch. Inputs must fit finite float32 coordinates at the declared dimension. Cosine rejects zero vectors, including during builds on data originally stored with another metric.

Build requests wait for completion while other clients can read status and publish changes. Only a validated build matching the current instance and revision can become Ready. A failed build reports a message. An earlier compatible build stays usable. Queries without a build ID select the latest ready match for the algorithm and metric. In Collections, Search and Compare send the HNSW build ID matching the displayed metric, M, construction breadth and seed. If the settings need a new build, select **Build index**. Changing only `efSearch` reuses the graph.

Invalid input returns 400, missing resources 404 and stale versions, duplicate names or unavailable builds 409. Errors include `code`, `field` and `message`. Compare keeps successful rows and reports missing builds per method. See [the executable API examples](tests/collection_api.py).

### Document & RAG Endpoints

| Method | Endpoint | Body | Description |
|---|---|---|---|
| `POST` | `/doc/insert` | `{"title":"...","text":"..."}` | Embed and store document |
| `POST` | `/doc/reindex` | `instanceId`, `revision`, `documentId`, `contextMode` | Rebuild one local document |
| `GET` or `DELETE` | `/doc/reindex/{jobId}` | Same session header as the job | Check progress or request cancellation |
| `GET` | `/doc/list` | — | List all stored documents |
| `DELETE` | `/doc/delete/:id` | — | Delete document chunk |
| `POST` | `/doc/indexes` | `instanceId`, `revision`, `type: "ivfflat"`, `nlist` | Build a cosine index on the current document embeddings |
| `POST` | `/doc/search` | `{"question":"...","k":3}` | Retrieve chunk IDs, titles and distances without generating an answer |
| `POST` | `/doc/ask` | `{"question":"...","k":3}` | RAG: retrieve + generate |
| `GET` | `/status` | — | Ollama status and model info |

For document metadata, send a string `category` with an insert or use `GET /doc/list?details=1`. The detailed insert returns the parent `documentId` and ordered `passages`. The first chunk ID identifies the parent for its lifetime. Ordinals start at zero. The half-open range `[startByte, endByte)` addresses the original UTF-8 text. The legacy indexing and generation inputs use normalized whitespace for multi-chunk documents.

#### Search context

In **Documents**, choose **Search context** before inserting. To change an existing local document, select its title and ID and click **Reindex**. Choosing a different template alone leaves the stored index unchanged. Expand a stored chunk to see its search prefix separately from the source preview.

- `contextMode: "none"` is the default. Existing requests keep their inputs and responses.
- `contextMode: "metadata"` adds the title and the Markdown heading active at the chunk start. An optional `heading` supplies a section when the text has none.
- `contextMode: "generated"` asks the configured local CPU generator for one description per uncached chunk. Set `$env:VECTORDB_CONTEXT_WINDOW = '4096'` before starting the server to opt in with a 4,096-token window. Leave it unset to disable generation for indexing. The hosted demo supports original text and metadata only.

Generated indexing uses the existing loopback Ollama endpoint. It requires a local byte-level BPE model with a verifiable digest, tokenizer, CPU placement and context limit. The raw prompt reserves 64 output tokens and uses a conservative UTF-8 byte bound for input. This can select a shorter excerpt than an exact token count would allow. A labeled excerpt always contains the entire target or indexing fails. The response reports the actual token counts and source coverage. A published description can be reused only on its original live span with the same source revision, template, window and model revision.

Read `demo.documents` from `GET /items?versioned=1` for available `contextModes`, `contextTemplates` and `canReindex`. Pass an advertised `templateVersion` for generated mode. Generation errors leave the previous view intact unless you explicitly request `contextFallback: "metadata"`. That option uses a title prefix for failed chunks and reports their `fallbackIds`. Detailed writes include `indexingMs`, `generationCalls`, `embeddingCalls` and per-passage details. Only retrieval uses the prefix. Source links and Ask AI use the original passage.

Reindex with the current list's instance and revision. The default response waits for the commit. For background work, send `"async":true` and a random 32-character lowercase hex `X-VectorDB-Session` header. Poll the returned job ID with that header. HTTP 202 means work is pending. DELETE requests cancellation between calls. The local worker keeps the latest job only. A conflict returns 409. Failed and cancelled batches leave both indexes intact. A successful commit invalidates the prior IVF-Flat build.

Reindex preserves live chunk IDs and skips deleted chunks. API clients can also supply an edited `title`, `heading` or `text`. Replacing the text assigns new chunk IDs under the same parent.

#### Retrieval and answers

Send `filter` with `/doc/search` or `/doc/ask` to get detailed results. For example, `{"category":"ops","documentIds":[7]}` limits ranking to document 7 in that category. An empty ID array selects zero documents. Use `filter: {}` for all documents. All modes apply filters before ranking. Include the list's `instanceId` and `revision` to require that view. To read a passage, use `GET /doc/source/{id}?instanceId=...&revision=...` with the chunk ID and both version fields. A stale view returns 409 and a missing chunk returns 404.

Both routes accept the same search options.

```json
{"question":"Where are planning meetings held?","retrieval":"hybrid","lexicalMethod":"tfidf","denseAlgorithm":"bruteforce","k":3}
```

- Set `retrieval` to `dense`, `bm25`, `tfidf` or `hybrid`. Specifying only `denseAlgorithm` selects enhanced dense search. Omitting the new options keeps the classic routing, cutoff and response format. Enhanced requests require an integer `k` from 1 to 5 and default to 3.
- For dense and hybrid requests, set `denseAlgorithm` to `bruteforce`, `hnsw` or `ivfflat`. Automatic routing uses Brute Force below ten live chunks and HNSW otherwise. BM25 and TF-IDF reject `denseAlgorithm`, `buildId` and `nprobe`. The detailed list reports IVF-Flat readiness, list count, default probes and `buildId`. Pass the returned build ID to pin a build and choose `nprobe` from 1 through `nlist`. Invalid combinations return 400, unavailable or stale builds return 409, and provider failures return 503.
- Both keyword methods split on non-ASCII-alphanumeric characters, lowercase ASCII letters and count each query term once. Only eligible live chunks contribute to the statistics. Equal scores favor the lower chunk ID. Unmatched queries return no keyword hits.
- TF-IDF uses `1 + ln((N + 1) / (df + 1))` for each known query term, where N counts eligible chunks and df counts those containing the term. Passage weights multiply this value by the term count. Cosine normalization includes every term in the passage.
- Only hybrid requests accept `lexicalMethod`. Use `bm25` (default) or `tfidf` on either route. Other values and combinations return 400. The hybrid entry in `demo.documents.retrievalModes` advertises `lexicalMethods` in default-first order.
- Hybrid embeds the question once and takes up to `min(eligibleCount, max(20, 3*k))` candidates per branch from the same filtered revision. It sums `1/(60+rank)` once per branch per chunk and breaks ties by ascending chunk ID. The response echoes `lexicalMethod`, uses it alongside `dense` in `comparison` and keeps each passage's `fusedRank` even when reranking is off. An empty keyword list preserves dense order.
- Enhanced contexts include `rank`, `denseRank`, `denseScore` (unrounded distance), `bm25Rank`, `bm25Score`, `tfidfRank`, `tfidfScore`, `matchedTerms` and `rrfScore`. Missing ranks and scores are null, as is `distance` on a keyword-only hit. Hybrid returns each branch's top IDs in `comparison`. A successful branch can have zero matches. A failed branch fails the request.

#### Answers from documents

Send `answerMode` only to `POST /doc/ask`. Omitting it keeps the general prompt. The website reads the available modes from `demo.documents.answerModes`. Grounded requests use enhanced dense retrieval by default and also accept the filters, indexing and reranking options above.

```json
{"question":"Which room hosts the planning meetings?","answerMode":"grounded","retrieval":"hybrid","k":3}
```

On `status: "ok"`, `answer` is one original sentence. Its entry in `citations` carries the numeric `label`, `documentId`, `chunkId`, exact `quote` and half-open UTF-8 byte range in the parent document. Match the label to a returned context and use the response's instance and revision to open that chunk. Subtract the chunk's `startByte` before slicing its bytes locally.

Only the top k results can supply the answer. The server also checks competing sentences in the filtered retrieval shortlist, including those outside the displayed results. It screens for qualifications and embedded instructions, then asks the same CPU model to extract the requested value from each candidate without seeing its initial choice. The selected sentence must contain the value. Disagreement or an invalid review blocks the answer. This adds model calls and does not verify facts outside the retrieved text.

- `insufficient_evidence` returns an empty answer and no citations. The model cannot fill gaps from general knowledge.
- `source_only` returns passages when the model budget or output cannot be verified. Every selection and review measures the templated prompt with a discarded one-token request and reserves 96 of 2,048 tokens for output. The selection prompt can drop whole lower-overlap sentences while keeping the original labels. Review inputs together have a 2,048-token budget. The response reports token counts for selection and each entry in `reviews`. The hosted gateway separately limits prompts to 32,000 characters.
- HTTP 409 means the sources changed. HTTP 503 means a required service failed.

The hosted path needs the updated gateway and CPU model image to report token counts. For local verification with installed Ollama models and the [reranker environment](#optional-local-cpu-reranking), run `& $python tests/grounded_cpu.py .\bin\db.exe`. With Playwright and Chrome installed, run `python tests/grounded_browser.py .\bin\db.exe --channel chrome --scorer-python $python` to exercise the real UI and models. The regular API and browser suites use loopback doubles.

### Example: Search via curl

```powershell
curl "http://localhost:8080/search?v=0.9,0.8,0.7,0.6,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1&k=3&metric=cosine&algo=hnsw"
```

### Example: Ask a question via curl

```powershell
curl -X POST http://localhost:8080/doc/ask `
  -H "Content-Type: application/json" `
  -d '{"question":"What is dynamic programming?","k":3}'
```

---

## Project Structure

```
VectorDB/
├── frontend/           Website, interactive PCA plot and document tools
├── backend/            C++ server, search algorithms, collections and snapshots
├── config/             Starter vectors and demo encoder settings
├── third_party/        Vendored HTTP and JSON headers and license notice
├── api/                Vercel inference gateway
├── deploy/
│   ├── vercel/         Static site build script
│   └── aws/sagemaker/  CPU model image and inference adapter
├── reranker/           Optional local model and scoring worker
├── scripts/            Windows launcher
├── tools/              Snapshot recovery utility
├── benchmark/          Synthetic workloads, CPU runners and result audits
├── tests/              C++, Python, Node and browser tests with fixtures
├── docs/               v2 and v3 product requirements and implementation plans
├── .github/workflows/  Regression and SageMaker image workflows
├── Dockerfile          Render service build
├── vercel.json         Vercel output and function settings
├── package*.json       Node dependencies and build commands
├── LICENSE
└── README.md
```

Generated files stay in `bin/` (local binaries), `build/` (test evidence and model caches), `dist/` (Vercel output) and `node_modules/`. Local snapshots stay under `.vectordb/` unless configured otherwise.

### Architecture

```
BruteForce          Exact scan with a bounded heap of up to k neighbors
KDTree              Exact spatial search with full traversal for cosine
HNSW                O(log N)    Approximate, multilayer small-world graph

IVFFlat             Learned lists and original-vector scoring
VectorDB            Shared demo interface for all four methods
DocumentDB          Versioned passages, BM25, TF-IDF, BruteForce, HNSW and cosine IVF-Flat
ModelClient         HTTP client for local Ollama or the hosted inference gateway
```

---

## Algorithm Deep Dive

### HNSW (Hierarchical Navigable Small World)

Nodes are inserted into a multilayer graph. Each node randomly gets assigned a maximum layer. Layer 0 has all nodes with many connections; higher layers have fewer nodes (exponentially fewer) with longer-range connections.

**Insertion** starts with a greedy descent. From the new node's highest shared layer down to the base, the build explores candidates using efConstruction. It adds links in both directions and prunes each node to the layer capacity. Pruning can leave one-way links.

**Search:** Same greedy descent from top layer. At layer 0, expand to ef nearest candidates using a priority queue.

**Why it's fast:** The upper layers act like a highway — you quickly get to the right neighborhood, then zoom in at layer 0.

### KD-Tree (K-Dimensional Tree)

Each node splits the data along one axis. For Euclidean and Manhattan distance, the tree can skip the far branch when the heap is full and the gap to the split exceeds the worst retained distance. On equality it checks both branches because a smaller ID could win the tie.

For cosine distance, two points with very different coordinates can point in the same direction. The tree visits both branches and the website shows **Full traversal**.

As dimensions increase, the split bound can become less useful. Compare timings on your own data before choosing an index.

---

## Common Issues

| Problem | Fix |
|---|---|
| Model connection failed | Run `ollama serve`, then select the model badge to retry. |
| `MISSING MODEL` | Check `ollama list`. For the defaults, install missing models with `ollama pull nomic-embed-text` and `ollama pull llama3.2`. |
| `g++: command not found` | Add `C:\msys64\ucrt64\bin` to Windows PATH |
| Port 8080 already in use | In PowerShell set `$env:PORT='8081'` and run `.\scripts\Start-VectorDB.cmd` from the same window. |
| LLM answer is slow | Normal — llama3.2 takes 10–30s on a laptop CPU. Use llama3.2:1b for faster answers |

### Use a Smaller/Faster LLM

If llama3.2 is too slow on your laptop, switch to the 1B model:

```powershell
ollama pull llama3.2:1b
```

Start the local server with the new model in the same PowerShell session.
```powershell
$env:OLLAMA_GEN_MODEL = 'llama3.2:1b'
./bin/db.exe
```

