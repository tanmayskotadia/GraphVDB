# Using VectorDB

[VectorDB](../README.md) · [Vector search](#vector-search-and-results) · [Replay](#replay-a-search) · [Collections](#local-collections) · [Documents](#documents) · [Ask AI](#ask-ai)

## Vector search and results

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

## Explore vector space

**3D** opens by default. Drag to rotate, Shift-drag to pan and scroll or pinch to zoom. With the plot focused, use the arrow keys, `+`, `-` and `0` to rotate, zoom and reset. Switch to **2D** for a flat view. A local collection replay has its own camera.

Select a category in the legend or choose **Query** after a search to focus on its matches. For overlapping points, select an ID and click **Find similar**. **Show all** restores the full plot.

PCA fits the records first, then projects the white query star onto the same axes. The percentage measures how much of the records’ variation the visible axes retain. Search recall is measured separately against Brute Force. Distances and KD-Tree splits always use the original coordinates. A line or a single point can be the correct projection for low-rank or identical records.

## Replay a search

![IVF-Flat replay showing the selected center, scored vectors and skipped lists](images/replay.png)

Check **Record search for replay** in the demo or a local collection and select **Search**. The recording shows the method, revision, and any category or exclusion used. Use **Back**, **Step** and **Finish**, or focus the event list and use Left, Right and End. A new query, a change to the records or index, or reopening a snapshot invalidates the recording. Compare runs without recording.

Brute Force shows the best IDs after each score. KD-Tree explains each far branch decision. HNSW distinguishes visited and queued IDs from final matches. IVF-Flat shows routing centers, selected and skipped lists, and the list containing each missed ID. Increase the probe count and search again to see which matches return.

## Local collections

Open **Collections** in the local header. Create a named collection with its dimension, vector source and default metric. Each collection has its own records and ID sequence. Numeric collections work without a model. Hosted sessions keep the temporary demo and document tools.

1. Enter one vector per line, with comma-separated coordinates. Metadata and category apply to the whole batch. To replace or delete one record, select its ID under **Action**.
2. Enter query coordinates or select a stored ID. Optionally choose a category and an **Exclude ID**. With a stored query, **Exclude this ID** temporarily overrides that choice and excludes the query itself. Brute Force works immediately. Select KD-Tree, HNSW or IVF-Flat and click **Build index** for the selected metric. Adjust the optional graph settings before building.
3. Select **Search** for one method or **Compare all** for ordered results and recall. Missing and stale indexes appear alongside the methods that succeeded. Rebuild after a write. If another writer wins, review the latest revision and retained draft before choosing **Retry with latest revision**.

**Working with large collections.** Move between pages or enter a starting ID and select **Go**. The query source and excluded ID stay selected across pages. If the category list is incomplete, enter the full category name in **Other category**. Search and replay still use every eligible record. Selecting a category from the dropdown clears the typed filter.

**Checking approximate results.** Use **Check recall** to compare an unverified HNSW result with Brute Force. If a comparison finds missing IDs, the site can try a larger search breadth, more probes or a larger shortlist when the index allows it. Each retry uses the current query and filter. Choose **Run exact scan** for the exact neighbors. Wider searches may take longer and can still miss neighbors.

**During a build.** Choose **Use Brute Force** to search without waiting for the build. You can also switch collections. Changing records invalidates the build. If a write succeeds but the page fails to reload, click **Refresh** to read the current revision before making another change.

### How edits affect indexes

```mermaid
flowchart TD
    W["Create or edit a collection"] --> V["Current revision · Brute Force available"]
    V --> B["Build an index on this revision"]
    B --> C{"Same instance and revision at completion?"}
    C -->|Yes, build valid| R["Ready for indexed search"]
    C -->|No| X["Stale build · rebuild on current data"]
    R -->|Edit records| W
    V -->|Save snapshot| F[("Verified .gvdb file")]
    R -->|Save with index settings| F
    F -->|Open snapshot| O["Fresh instance · restore rows and rebuild indexes"]
    O --> V
```

### Try IVF-PQ

Choose Euclidean distance and **IVF-PQ** in a local collection with enough distinct training vectors. Choose a group count that divides the dimension and click **Build index**. The server reuses a compatible IVF-Flat partition or builds one. Change probes or the shortlist without retraining. Changing the groups, list count, seed or storage mode requires a matching build.

Leave the shortlist blank for the server default. Compare against IVF-Flat using the same probe count. A larger shortlist can improve recall. Results remain approximate even though each returned distance uses the original vector. Expand the result to check the codebook, partition, training settings and storage details. Refreshing the collection selects matching settings even if a different IVF-Flat build was added later.

**Rescore from disk** reads the shortlisted originals from a temporary file tied to this build. The editable collection stays in memory for writes and exact comparisons. Use the [isolated benchmark](benchmarks.md#experimental-ivf-pq-benchmark) to measure memory savings. If a build or read fails, Brute Force remains available.

### Save and reopen a local collection

Click **Save snapshot** to keep the current numeric collection. Each save replaces its previous snapshot only after the new file has been written and verified. Check **Last saved revision** before stopping the server. New index settings can cause **Unsaved changes** even when the record revision stays the same. If records or settings changed during the save, save again to include them.

If a different server has replaced that snapshot, Save reports a conflict and leaves the open collection intact. Preserve your edits before opening the newer snapshot. Opening it replaces the in-memory collection.

After a restart, open **Collections**, choose a saved revision and click **Open snapshot**. Confirm the replacement if that collection is already open. Brute Force works immediately while the other indexes rebuild. Run **Compare all** to check recall. Opening a snapshot discards later edits to that collection. Other collections stay open. The starter demo, documents and chat are outside the snapshot.

The default directory is `.vectordb/snapshots` under the server's working directory. Set `VECTORDB_SNAPSHOT_DIR` before starting the local server to choose another private directory. Use the same directory on restart. Files contain the original coordinates and text in plain binary form. The server never saves or opens them automatically. If validation fails, the current records remain available. Keep the damaged file separate and recover from a known good copy.

## Documents

On desktop the **Documents** and **Ask AI** tabs show pink markers for keyword previews of chunks. Actual semantic retrieval uses the stored embeddings. After insertion, use the new **Ask** link beside the confirmation to ask about that document immediately. Selecting a pink marker or **Ask with citations** on a passage also scopes the question to its parent document. **Clear filters** restores all documents and categories. Document changes leave demo vectors, revision, PCA axes and search rankings unchanged.

The default local setup uses Ollama to generate 768-dimensional embeddings.

1. Type a title (e.g., `Operating Systems Notes`)
2. Paste your text, such as a section of lecture notes.
3. Check the live chunk estimate. The server splits long documents into 250-word chunks with a 30-word overlap. With title or generated context you can supply a section heading.
4. Click **Embed and insert**.
5. The server validates every chunk's embedding before storing the batch in the document collection. A failed embedding leaves the collection unchanged.

### How chunks are indexed

A 300-word document becomes chunks covering words 1–250 and 221–300. Overlap keeps a sentence near a boundary available on both sides. Each chunk retains its parent ID and original UTF-8 byte range. Search prefixes can help identify a passage, but citations use the original text. If an embedding fails, the batch stays unpublished.

## Ask AI

1. Insert at least one passage in **Documents**.
2. Type a question about your documents
3. Click **Ask AI** or press Ctrl+Enter (Command+Enter on Mac). Hold Shift as well to retrieve passages only. Use **Edit question** to bring back your last question.

**General answer** is the default and may use general knowledge. Choose **Answer from my documents** for a direct quote. Click the number after the answer or focus it and press Enter or Space to highlight the sentence in its original chunk. You can change the filters and retry the same question.

Ask for one specific detail in English. The model selects a sentence and checks the requested detail in a separate pass. For a “what time” question, the extracted value must include a recognizable time such as `08:45`, `9 AM` or `noon`. This can reject a valid answer written in words. The model can also miss paraphrases or overlook a contradiction. Check the highlighted text before relying on an answer.

**Semantic (classic)** keeps the original behavior. With the default local models and no filters, retrieval works as follows.
```
1. Your question → embedded with nomic-embed-text (768D vector)
2. Cosine search → scans below 10 chunks and uses HNSW from 10 onward
   Up to 3 chunks by default, with distance at most 0.7
3. Retrieved chunks → sent as context to llama3.2
4. llama3.2 → answers with relevant context or general knowledge
```

With a document or category filter, classic retrieval scans the eligible chunks. Use **Semantic search** to retrieve passages without generating an answer. Select a category and one or more documents to narrow the results. Hold Ctrl or Command to select multiple titles. Clearing the selection returns no passages. Choose **All documents** to search every document in the selected category.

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

### Hybrid ranking

Keyword search splits text into runs of ASCII letters and digits, lowercases the letters and counts each query term once. It works on already indexed passages when the embedding model is offline. New documents still need embeddings. Document searches return up to `k` passages, with a default of 3 and a maximum of 5.

**How hybrid scoring works.** Reciprocal rank fusion (RRF) adds `1 / (60 + rank)` for each list where a chunk appears. A chunk ranked second in both lists gets `2 / 62 ≈ 0.0323`. A chunk ranked first only in the dense list gets `1 / 61 ≈ 0.0164`. The first chunk wins even though neither list placed it first. An optional [MiniLM cross-encoder](setup.md#optional-local-cpu-reranking) reads the question alongside up to eight fused candidates and reorders them.

### How cited answers work

**General answer** can draw on the model's general knowledge. **Answer from my documents** requires an original sentence from the top k passages. The server also checks competing evidence elsewhere in the retrieved shortlist.

```mermaid
flowchart TD
    R["Retrieved passages"] --> A{"Requested action"}
    A -->|Search| P["Return passages and rankings"]
    A -->|General answer| G["Generate a response using the passages"]
    A -->|Grounded answer| S["Select a sentence from the top k"]
    S --> V["Review the requested detail and competing sentences"]
    V --> D{"Evidence check"}
    D -->|Pass| O["ok · exact quote and citation"]
    D -->|Missing or conflicting| I["insufficient_evidence · no answer"]
    D -->|Cannot verify model output or budget| U["source_only · show passages"]
```

The review uses another pass of the same model. It can miss contradictions or reject a valid answer. Check the source before relying on a claim. [Citation fields, context options and reindex jobs](api.md#document-retrieval-and-answers)
