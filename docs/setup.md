# Configuration and deployment

[VectorDB](../README.md) · [Windows](#windows-compiler-and-manual-build) · [Local settings](#local-configuration) · [CPU reranker](#optional-local-cpu-reranking) · [Hosted deployment](#hosted-deployment)

Run commands from the repository root. Start with the [quick start](../README.md#quick-start) for the local UI. Environment changes take effect when the server starts. Keep copies of source documents and save numeric collections before stopping it.

## Windows compiler and manual build

Install [MSYS2](https://www.msys2.org/) and run the following in **MSYS2 UCRT64**. Reopen that shell if the update requests it.

```sh
pacman -Syu
pacman -S mingw-w64-ucrt-x86_64-gcc
```

Add `C:\msys64\ucrt64\bin` to your Windows user PATH if you used the default installation directory. Check `g++ --version` in a new PowerShell window. Use the launcher or run the foreground build below.

Run this command inside the `VectorDB` folder on Windows 10 or later.

```powershell
New-Item -ItemType Directory -Path bin -Force | Out-Null
g++ -std=c++17 -D_WIN32_WINNT=0x0A00 -O2 -static backend/main.cpp -o bin/db.exe -lws2_32 -lcrypt32
```

Run `.\bin\db.exe` from the repository root. The Windows version flag makes the file APIs used by `httplib.h` available to MinGW.
Keep the `backend/` and `third_party/` directories side by side. The server still compiles from one translation unit. Strict collection requests use the vendored [nlohmann JSON 3.11.3 header](https://github.com/nlohmann/json/releases/tag/v3.11.3) with its [MIT notice](../third_party/json.LICENSE.MIT). No system JSON package is required.

For a local Linux build, use `mkdir -p bin && g++ -std=c++17 -O2 -pthread backend/main.cpp -o bin/vectordb` and run `./bin/vectordb` from the repository root. The hosted Docker build also enables OpenSSL and links libssl and libcrypto.

> **Troubleshooting:**
> - `g++: command not found` → MSYS2 not in PATH, check the compiler directory above
> - `undefined reference to WSA...` → missing `-lws2_32` flag, add it
> - The first optimized build can take several minutes. Keep `-O2` on MinGW. Later launches can reuse the executable.

### Windows launcher

The launcher builds `bin/db.exe` when needed, starts a background server and opens the UI. It reuses a running instance to preserve in-memory work. Add `--no-browser` to skip opening a tab. For a foreground process you can stop with Ctrl+C, use the [manual build](#windows-compiler-and-manual-build).

## Local configuration

Set variables in the server terminal before launch. Save your work before restarting. For example, in PowerShell use `$env:PORT = '8081'` and then `.\scripts\Start-VectorDB.cmd`.

| Variable | Default | Purpose |
| --- | --- | --- |
| `PORT` | `8080` | HTTP port |
| `VECTORDB_DEMO_FILE` | `config/demo.json` | Starter vectors, category groups and keyword weights |
| `VECTORDB_SNAPSHOT_DIR` | `.vectordb/snapshots` | Directory for local numeric snapshots |
| `OLLAMA_URL` | `http://127.0.0.1:11434` | Local model endpoint |
| `OLLAMA_EMBED_MODEL` / `OLLAMA_EMBED_DIMS` | `nomic-embed-text` / `768` | Embedding model and matching output width |
| `OLLAMA_GEN_MODEL` | `llama3.2` | Answer model. Pull `llama3.2:1b` first to use the smaller variant. |
| `VECTORDB_CONTEXT_WINDOW` | Disabled | Opt into [generated indexing context](api.md#search-context) with a compatible local CPU model |
| `VECTORDB_RERANK_PORT` / `VECTORDB_RERANK_TIMEOUT_MS` | Unset | Values printed by the [optional worker](#optional-local-cpu-reranking) |

- The default [config/demo.json](../config/demo.json) contains the 20 starter items and the keyword encoder. To use a different dataset, copy the file and set `$env:VECTORDB_DEMO_FILE = 'my-demo.json'`. Use a unique ID for each group and reference that ID in each item's category. The number of groups times the number of weights determines the required vector length. The server validates the file at startup. The browser reads the settings and records from the API. Only include public data in a hosted demo.
- Set the embedding dimension to the output width of the chosen model. The hosted inference gateway uses its own approved models.

### Troubleshooting

- **Server fails to start.** Check `g++ --version`, the port and the working directory. Make sure `config/demo.json` and `frontend/index.html` are present. Run the [foreground build](#windows-compiler-and-manual-build) to see the error.
- **Search works but document insertion fails.** Check `/status` and `ollama list`. Start Ollama and verify the embedding model and dimension. Keyword queries on existing passages still work.
- **Index unavailable or HTTP 409.** Refresh the current revision. Rebuild the index for the selected metric and settings. Use Brute Force while it builds.
- **Fewer results than expected.** Check the category, excluded ID and number of eligible rows. Then raise `efSearch`, `nprobe` or the IVF-PQ shortlist and compare with the exact scan.

## Optional local CPU reranking

The [English MiniLM cross-encoder](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2/tree/233902d25c440f23af6f7d6e94d2946bac0bee0a) runs in a separate process. It is off by default. Reranking is available only in the local application. To try it locally, compile the server first, then run these PowerShell commands from the project root with Python 3.12 and uv.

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

To compare against fusion alone, run `& $python tests/reranker_eval.py .\bin\db.exe` with Ollama and `nomic-embed-text` installed. The test uses [labeled synthetic questions](../tests/fixtures/reranker.json) and the pinned CPU model. It checks the same candidates and branch scores on both paths, prints each ranking and reports changed winners, recall, reciprocal rank, model calls and p95 search latency. It excludes warm-ups and makes no generation calls.

## Hosted deployment

```mermaid
sequenceDiagram
    participant B as Browser
    participant V as Vercel static site
    participant C as Render C++ API
    participant G as Vercel inference function
    participant S as AWS SageMaker
    B->>V: Load the UI
    V-->>B: HTML with the public API origin
    B->>C: Search with the tab session key
    alt Numeric query
        C->>C: Rank vectors in this workspace
    else Dense document query
        C->>G: Request embedding with server credential
        G->>S: Invoke endpoint using AWS role
        S-->>G: Embedding
        G-->>C: Embedding
        C->>C: Rank eligible passages
    end
    C-->>B: Ranked results as JSON
```

An answer request can make further model calls through the same gateway for generation or evidence checks. The browser receives only the public API origin at build time. The inference secret stays on the two servers.

Use the repository root for Vercel and Render. The local server binds to loopback. Setting `MODEL_ORIGIN` enables hosted mode, binds to `0.0.0.0` and disables the local UI, named collections, snapshots, reindexing and reranking. Vercel runs [the frontend build](../deploy/vercel/build.mjs) through `npm run build`. Keep the function at `api/inference.js` so the gateway URL stays the same. Render builds [Dockerfile](../Dockerfile) with context `.`. The [AWS image workflow](../.github/workflows/model-image.yml) uses [deploy/aws/sagemaker](../deploy/aws/sagemaker) as its separate Docker context.

| Component | Where it runs | Configuration |
|---|---|---|
| Web UI | Vercel | `npm run build` inserts the public HTTPS origin from `BACKEND_URL` into `dist/index.html`. Custom domains work. Omit credentials, paths, queries and fragments. |
| Vector search and RAG | Render Docker web service | The root Dockerfile builds the C++17 server with OpenSSL. Set `APP_ORIGIN` and `MODEL_ORIGIN` to the HTTPS Vercel origin. Use `/healthz` for readiness. |
| Model access | Vercel function | [api/inference.js](../api/inference.js) authenticates Render and uses Vercel OIDC with `AWS_ROLE_ARN`. The default `SAGEMAKER_ENDPOINT` is `graphvdb-inference`. Set `SAGEMAKER_REGION` on Vercel and in GitHub repository variables to change the default region `us-east-1`. Restrict the role to describing and invoking that endpoint. |
| Models | SageMaker Serverless, US East (N. Virginia) | A private CPU container serves `nomic-embed-text` and `llama3.2:1b` in the image tested with a 3 GiB memory limit. Local Ollama still uses the default 3B model. |

Set the same randomly generated `INFERENCE_KEY` of at least 32 characters in the Render service and Vercel production environment. Use the providers' secret settings. Never include it in frontend code or Git. In the cloud, the C++ API expects a random 32-character lowercase hexadecimal `X-VectorDB-Session` header for writes and document requests. The web UI generates it automatically. The local application uses Ollama directly and needs no cloud settings.

Send the same header on reads to see your own changes. Hosted workspaces expire after 30 minutes of inactivity. A process supports up to 128 workspaces, 100 demo vectors per workspace including starter rows, and request bodies up to 32 KiB. Document titles, text and categories are capped at 300, 16,000 and 32 UTF-8 bytes respectively.

The hosted demo accepts up to four chunks per insert and 24 chunks per session. Each process allows up to 30 document POST requests per session and 120 in total per hourly window. These limits reset when the process restarts. AWS charges can still accrue for inference, storage and related services.

### Deployment checks

Use Node.js 22 or later for the locked dependencies. The smoke test contacts the specified service and inserts and deletes a temporary vector. It advances the demo revision. Use a disposable workspace. The optional `--ai` flag also sends a sample document and question and may incur charges.

```sh
npm ci
npm test
python tests/smoke.py https://graphvdb-api.onrender.com
# Add --ai to test paid inference with a temporary sample.
```

The manual **Build SageMaker image** GitHub Actions workflow uses the `VECTORDB_BUILD_ROLE` repository variable and GitHub OIDC to publish a tested Linux image to private ECR. The role must trust the repository's current main branch. Set `VECTORDB_MODEL_REPOSITORY` to use an existing ECR repository instead of the default `vectordb-models`. The workflow leaves the running endpoint unchanged. To release a new model image, create a SageMaker model from its single-platform image tag, create a new serverless endpoint configuration, and update the endpoint. Keep the previous configuration until the live AI test passes.

Built with [Llama 3.2](https://www.llama.com/llama3_2/license/) and [Nomic Embed Text](https://huggingface.co/nomic-ai/nomic-embed-text-v1.5). Model licenses are separate from this repository's MIT license.
