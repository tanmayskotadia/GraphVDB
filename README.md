# VectorDB

A C++17 vector database with a browser interface for comparing search algorithms, replaying index decisions and asking questions about your documents.

[Live demo](https://graphvdb.vercel.app) · [Quick start](#quick-start) · [Architecture](#architecture) · [Algorithms](#search-algorithms) · [Document Q&A](#document-search-and-answers) · [API](docs/api.md)

![Search results for “binary tree” alongside a 3D projection of the starter vectors and rankings from four algorithms](docs/images/compare.png)

## Quick start

Try the [search experiment](#find-a-missed-neighbor) in the hosted demo or run VectorDB locally. Numeric search needs only a C++17 compiler and a browser.

```sh
git clone https://github.com/tanmayskotadia/VectorDB.git
cd VectorDB
```

**Windows** · Put [MinGW-w64](docs/setup.md#windows-compiler-and-manual-build) on your PATH, then run the launcher from PowerShell. It builds the server and opens the UI.

```powershell
.\scripts\Start-VectorDB.cmd
```

**Linux** · Build and run from the repository root.

```sh
mkdir -p bin
g++ -std=c++17 -O2 -pthread backend/main.cpp -o bin/vectordb
./bin/vectordb
```

Open [127.0.0.1:8080](http://127.0.0.1:8080) to start searching.

## Find a missed neighbor

The demo maps keywords to 16 coordinates using a [fixed vocabulary](config/demo.json). Ask for three neighbors from the 20 starter vectors and see how an approximate search can miss a match.

1. In **Vector search**, enter `chess algorithm` under **Keywords**. Keep all categories and exclude no IDs.
2. Select **IVF-Flat**, **Cosine distance**, `k = 3`, **Lists = 4** and **Probes = 1**. Click **Compare all algorithms**.
3. Increase **Probes** to **2** and compare again.

| Method | Three nearest results | Recall@3 |
| --- | --- | ---: |
| Brute Force | Chess → Hash Table → Basketball | 100% |
| IVF-Flat, 1 probe | Chess → Basketball → Football | 66.7% |
| IVF-Flat, 2 probes | Chess → Hash Table → Basketball | 100% |

**Recall@3** measures how many of the three exact neighbors were found. One probe searches the sports list and misses Hash Table. The second probe adds the computer science list and recovers it.

Enable **Record search for replay** and click **Search** to step through the decisions. Rotate the 3D plot, zoom in or click a point to find similar vectors. The 2D and 3D views use principal component analysis (PCA). Distances always use the original coordinates.

## Architecture

The browser turns demo keywords into coordinates and draws the results. The [C++ server](backend/main.cpp) handles HTTP requests, stores the records and ranks matches. Demo vectors, local collections and document chunks each have independent indexes and revisions.

```mermaid
flowchart TD
    UI["Browser or API client"] -->|HTTP and JSON| API["C++17 server"]
    API --> Demo["Demo vectors"]
    API --> Local["Local collections"]
    API --> Docs["Document chunks"]
    Demo --> V["Vector search engine"]
    Local --> V
    Local -->|Save and open| Disk[("Snapshot files")]
    Docs --> V
    Docs --> K["Keyword index"]
    Docs --> M["Model client"]
    M -->|Local| O["Ollama"]
    M -->|Hosted| G["Vercel gateway"]
    G --> S["AWS SageMaker"]
```

**Local collections** let you import numeric vectors, filter by category, edit records and build indexes. Brute Force works immediately. Rebuild other indexes after edits. Use **Save snapshot** before stopping the server and **Open snapshot** after restarting. Snapshots exclude documents and demo edits. [Collection guide](docs/guide.md#local-collections)

**Hosted demo** runs the UI on Vercel and the API on Render. Use sample text only. Document requests can reach AWS through the Vercel gateway. Sessions expire after 30 idle minutes or when the server restarts. [Deployment guide](docs/setup.md#hosted-deployment)

## Search algorithms

The engine ranks by distance, breaking ties by smaller ID. Euclidean measures straight-line distance, Manhattan sums absolute differences and cosine compares direction.

| Algorithm | How it finds neighbors | Accuracy |
| --- | --- | --- |
| Brute Force | Scores every eligible vector and keeps the best k | Exact |
| KD-Tree | Splits on one coordinate at a time and skips branches that cannot improve the result | Exact, with full traversal for cosine |
| HNSW | Follows a layered graph, then explores nearby candidates at the base | Approximate. Increase `efSearch` to explore more. |
| IVF-Flat | Groups vectors around learned centers and scores the nearest lists | Exact when all lists are probed |
| IVF-PQ | Uses compressed codes to shortlist candidates, then rescores original vectors | Approximate, experimental and local only |

IVF-Flat supports Euclidean and cosine distance. IVF-PQ supports Euclidean only. [See the algorithm diagrams, worked examples and tuning parameters](docs/algorithms.md).

## Document search and answers

For local document Q&A, start [Ollama](https://ollama.com/) and pull the embedding and answer models. Keep copies of your documents because the server stores them in memory.

```sh
ollama pull nomic-embed-text
ollama pull llama3.2
```

In **Documents**, add a title and paste a sentence such as *Planning meetings take place in the Bluebird 47 meeting room.* Click **Embed and insert**, then **Ask with citations**. Ask *Which room hosts the planning meetings?* Open the numbered citation to check the source.

```mermaid
flowchart TD
    T["Source text"] --> C["250-word chunks with 30-word overlap"]
    C --> E["Embeddings"]
    C --> K["Keyword index"]
    Q["Question"] --> D["Dense search by meaning"]
    Q --> L["BM25 or TF-IDF by keyword"]
    E --> D
    K --> L
    D --> H["Hybrid search combines both rankings"]
    L --> H
    H --> R["Top passages after optional reranking"]
    R -->|Search| P["Inspect passages"]
    R -->|Answer from my documents| A["Verify a quote or return no answer"]
```

**Hybrid** combines dense and keyword rankings. Either method can also run independently. **General answer** may use the model’s own knowledge. **Answer from my documents** returns a source sentence with a citation when the evidence checks pass. [Retrieval and citation details](docs/guide.md#ask-ai)

## API and benchmarks

Find the three closest vectors to ID 1, excluding itself.

```sh
curl "http://127.0.0.1:8080/search?sourceId=1&excludeId=1&metric=euclidean&algo=bruteforce&k=3"
```

On the starter data, the expected IDs are `5, 2, 4`. See the [HTTP reference](docs/api.md) for collection writes, filters, snapshots and document requests.

To measure speed and recall, run the synthetic benchmark with Python 3.10+ and `g++`. Use a fresh output directory.

```sh
python benchmark/run.py --sizes 1000 --dims 16 --output build/evidence/quick
python tests/phase05.py --verify build/evidence/quick
```

[Example results](docs/benchmarks.md#example-results) · [Test suites](docs/benchmarks.md#offline-regression-checks) · [Configuration and troubleshooting](docs/setup.md#local-configuration)

## License

[MIT](LICENSE). [Third-party libraries](third_party/) and [models](docs/setup.md#hosted-deployment) have separate licenses.
