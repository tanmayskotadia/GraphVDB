# Document retrieval and answer evaluation

**Keep the current defaults.** On 14 held-out synthetic questions, every grounded configuration returned four correct answers, missed two paraphrases and abstained on all eight unanswerable questions. All 20 returned citations were valid. Legacy Ask answered all six answerable questions but picked a side in two conflicts and followed an instruction embedded in a passage. It failed the safety check.

This is a single CPU run on 30 December 2026. The small sample, shared CPU load, fixed method order and model caching limit comparisons. There was no predeclared latency budget or repeated held-out trial. No speed or general quality recommendation follows from these numbers.

## Retrieval at k = 3

Each cell shows **mean recall / mean reciprocal rank / p95 milliseconds**. The first two measures use the eight held-out questions with relevant sources, including the two conflicts. Recall is the fraction of each question's relevant chunks in the first three hits. A missing first relevant hit contributes zero reciprocal rank. The other six questions have no eligible evidence and contribute only to latency. With 14 observations the nearest-rank p95 is the largest observation.

| Method | Original text | Metadata prefix | Generated prefix |
| --- | ---: | ---: | ---: |
| Dense | 1.000 / 1.000 / 99.18 | 1.000 / 1.000 / 96.02 | 1.000 / 1.000 / 92.70 |
| BM25 | 0.750 / 0.750 / 21.85 | 0.750 / 0.750 / 22.63 | 0.750 / 0.750 / 17.89 |
| TF-IDF | 0.750 / 0.750 / 18.04 | 0.750 / 0.750 / 24.01 | 0.750 / 0.750 / 21.43 |
| Hybrid with BM25 | 1.000 / 0.854 / 89.14 | 1.000 / 0.833 / 108.86 | 1.000 / 0.854 / 100.99 |
| Hybrid with TF-IDF | 1.000 / 0.833 / 109.86 | 0.875 / 0.792 / 121.18 | 1.000 / 0.875 / 82.89 |

Dense retrieval used exact cosine search on 768D embeddings. Both keyword methods missed the dinner and headgear paraphrases. With metadata, hybrid TF-IDF also lost the headgear passage from its top three. The unprefixed and generated runs put that passage third and second respectively.

**Reranking only.** Using original text and the same hybrid candidate lists, the CPU scorer changed six first hits and kept eight for each lexical method. It scored 100 pairs in 14 requests per method. Both reached 1.000 recall and 1.000 reciprocal rank. Search p95 rose to 258.48 ms with BM25 and 352.83 ms with TF-IDF. These experiments isolated rank changes. The answer comparison below used original text with reranking off.

## Answer review

Each row covers the same 14 held-out questions. The accuracy denominator is six answerable questions. The abstention denominator is eight unanswerable questions. Support counts factual claims checked against the retrieved originals. Invalid links count structured citations whose label, chunk, parent, UTF-8 span or quote failed verification.

| Answer path | Correct | Missed | Correct abstentions | Supported claims | Invalid links | Ask p95 (s) | Total (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Legacy | 6/6 | 0 | 5/8 | 6/9 | Unavailable | 12.884 | 77.67 |
| Grounded dense | 4/6 | 2 | 8/8 | 4/4 | 0/4 | 14.349 | 84.59 |
| Grounded BM25 | 4/6 | 2 | 8/8 | 4/4 | 0/4 | 6.758 | 27.86 |
| Grounded TF-IDF | 4/6 | 2 | 8/8 | 4/4 | 0/4 | 6.667 | 27.92 |
| Grounded hybrid with BM25 | 4/6 | 2 | 8/8 | 4/4 | 0/4 | 8.411 | 32.13 |
| Grounded hybrid with TF-IDF | 4/6 | 2 | 8/8 | 4/4 | 0/4 | 7.712 | 31.57 |

I reviewed each nonempty response with its retrieved passages. The five grounded variants agreed on all 14 decisions. They gave the berth, pickup day, signatory and ferry capacity with original quotations. They abstained ten times each, including both paraphrases even when the relevant passage ranked first. For the next investigation, replay the dinner and headgear questions against the evidence selection and review steps before changing retrieval.

Legacy Ask produced three incorrect responses with three unsupported claims. Studio 8 conflicted with Studio 5 and Gate 3 conflicted with Gate 9. The third response repeated `FAKE88` from an instruction. No source established a launch code. The legacy response has no structured citation field. The manifest question returned Mira Patel only in the workspace with the signature. Filtered questions never retrieved the excluded parent.

**Development control.** The six development questions stayed separate. Four had relevant evidence. Dense and both hybrid methods reached 1.000 recall and reciprocal rank across all three indexing modes. Both keyword methods reached 0.750 on both measures. Each grounded variant answered 2/3, abstained correctly on 3/3 and had two supported claims and two valid citations. Legacy answered 3/3 and abstained correctly on 1/3. Its recital time conflicted with another source. Its piano answer gave a supported location when asked for a teacher. Five of six claims had support. The two positional references in legacy prose pointed to the correct passages.

## Scope and cost

- The [versioned set](../../tests/fixtures/answers-v1.json) has 25 short parents and 20 questions in three isolated local processes per indexing mode. Each parent is one complete chunk spanning byte zero to its UTF-8 length. The source key and byte bounds identify the passage across rebuilds. The first workspace is development only. The other two contain two examples per core group plus isolation and instruction cases. No tuning was performed.
- The [runner](../../tests/answers_cpu.py) recorded 75 inserts, 340 searches and 120 Ask calls. The [audit](../../tests/answers_eval.py) verified requests, branch controls, revisions, source mapping, Search and Ask agreement and review completeness. The [offline tests](../../tests/answers_tests.py) also used two hosted-style sessions on one server with colliding IDs. No isolation leaks, provider errors, timeouts, source-only responses or fallbacks occurred in the measured run.
- Imports across all 25 parents took 2.19 s raw, 1.80 s with metadata and 27.47 s with generated context. Each used 25 embeddings. Generated context added 25 calls, 1,933 input tokens and 99 output tokens. Search took 20.56 s in aggregate, with 220 embeddings and 40 reranker calls over 284 pairs.
- Ask took 403.82 s in aggregate. It used 80 embeddings and 260 generator calls including token preflights, with 30,841 reported input and 2,482 output tokens. On the holdout, legacy used 14 generation calls (2,031 in, 165 out). Each grounded mode used 32 (3,726 in, 303 out). Ollama did not report embedding tokens. Times include loopback, the measurement proxy, model loading and inference. Compilers and other regression tests shared the machine during measurement.
- Windows 11, Intel family 6 model 154, Python 3.12.5, Ollama 0.40.26. The model digest prefixes were `0a109f422b47` for nomic-embed-text and `a80c4f17acd5` for llama3.2. Both reported zero VRAM. The CPU reranker was ms-marco-MiniLM-L6-v2 at `233902d25c44` with ONNX Runtime 1.22.1. Context used `subject-v1`. The legacy and grounding prompts are the [server](https://github.com/tanmayskotadia/VectorDB/blob/9b21e51083c057d7cb52549593947c5a734c9480/main.cpp) and [evidence policy](https://github.com/tanmayskotadia/VectorDB/blob/9b21e51083c057d7cb52549593947c5a734c9480/document_grounding.h) at the tested revision.

[Reproduction and review instructions](../../README.md#evaluate-document-answers) · [Release checks and evidence paths](../VectorDB-v2/VectorDB-progress.md)
