# ViBioMIR Retrieval

![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
![PyTorch 2.5 FP16](https://img.shields.io/badge/PyTorch-2.5%20FP16%20%284%20GB%20VRAM%29-EE4C2C?logo=pytorch&logoColor=white)
![Retrieval](https://img.shields.io/badge/Retrieval-BGE--M3%20%2B%20BM25%2FFTS5%20%2B%20FAISS-0A66C2)
![Reranker](https://img.shields.io/badge/Reranker-bge--reranker--v2--m3-2E7D32)
![Status](https://img.shields.io/badge/Status-Frozen%20%2F%20Archived%20%282026--10--27%29-546E7A)

A resource-constrained, end-to-end biomedical information retrieval pipeline built for the **ViBioMIR** competition. Given **1,200 Vietnamese biomedical queries**, the system acquires and cleans heterogeneous medical web and PubMed documents, indexes them with hybrid dense (`BAAI/bge-m3`) and sparse (`BM25` / SQLite `FTS5`) retrieval, reranks candidate pools with a pinned multilingual cross-encoder (`BAAI/bge-reranker-v2-m3`), and emits deterministic competition outputs containing official document IDs and **source-verbatim evidence spans** — engineered to run safely on a **4 GB VRAM laptop GPU** and **~6 GiB usable host RAM**.

> **Project Status:** Research and competition execution were formally **frozen and archived on 2026-10-27** ([`PROJECT_FREEZE.json`](PROJECT_FREEZE.json)). The production retrieval pipeline is predominantly Vietnamese; English (PubMed) and Chinese retrieval were exploratory research branches. This is a research retrieval system returning document IDs and verbatim excerpts — **not** a clinically validated or production medical application.

## At a Glance

| Dimension | Evidence-Backed Summary |
|---|---|
| **Official Snapshot** | **1,194,469** document IDs across **93** domains and **1,200** Vietnamese queries (frozen post-migration competition snapshot; migrated from 4,394,718 IDs / 97 domains) |
| **Locally Processed Scale** | **275,877** unique official documents in the Milestone 1.5 canonical registry (**275,586** docs / **1,268,343** chunks in the M1 union — **239,896** English PubMed + **35,690** broad-existing — plus **291** valid pilot docs), followed by bounded Vietnamese tranches (Phases 14–29) |
| **Retrieval & Ranking** | Hybrid `BAAI/bge-m3` dense (FAISS `IndexFlatIP` + blockwise exact search) & BM25 / SQLite FTS5 → Reciprocal Rank Fusion (`k=60`) → per-source caps → FP16 `BAAI/bge-reranker-v2-m3` with exact-key SQLite score caching |
| **Hardware Envelope** | NVIDIA GeForce RTX 3050 Laptop GPU (**4 GB VRAM**, FP16) and ~6 GiB usable host RAM; crash-resumable streaming memmaps, byte-level completion bitmaps, and disk/RAM preflight gates |
| **Best Recorded Result** | **Phase 27 `FINAL_SCORE = 0.0923`** (`USER_REPORTED_ORGANIZER_RESULT`, up from `0.0760` in Phase 17 and `0.0001` at the pilot baseline; not directly API-verified; no competition rank claimed; 0.1000 target not reached) |
| **Codebase & Testing** | 134 modules under [`src/`](src/), 46 scripts, 68 operational/ablation tools, 49 YAML/JSON configs, and 61 unit/integration test modules under [`tests/`](tests/) |

---

## Project Overview & Problem Statement

Biomedical evidence retrieval for Vietnamese consumer and clinical health queries presents three compounding engineering challenges:

1. **Raw URL-to-Evidence Acquisition at Scale:** The competition dataset supplies query text (`query.parquet`, 1,200 Vietnamese questions spanning 18–1,243 characters, median 81 characters) and a manifest of official document IDs and URLs rather than pre-cleaned text. Sources span 93 domains — Vietnamese hospital and health portals, Chinese medical Q&A sites, and 240,000 English PubMed records — with heterogeneous HTML templates, mixed encodings (`UTF-8`, `GB2312`, `GB18030`), `robots.txt` restrictions, Cloudflare 403s, JavaScript shells, and heavy navigation boilerplate.
2. **Strict Provenance & Verbatim Grounding:** Competition outputs (`relevant_docs` and `relevant_chunks`) require exact official document IDs and verbatim substrings of canonical source text — never generated, translated, or paraphrased medical advice.
3. **Hardware & Supervision Constraints:** Exhaustive crawling of the initial 4.39M-URL corpus was projected at ~428 GB retained storage (~575 GB transient peak) and ~28 days, exceeding local laptop capacity. Furthermore, no local gold relevance judgments (`qrels`) existed, requiring disciplined experimental design, controlled ablations, and exact-key reuse of GPU computations across iterations.

### Official Snapshot vs. Locally Processed Corpora

Official competition ID counts are explicitly separated from acquired, extracted, indexed, and reranked populations across every stage of the repository:

| Population / Audit Checkpoint | Official Scope | Locally Usable Docs | Indexed / Processed Chunks | Retrieval Role & Notes |
|---|---:|---:|---:|---|
| **Frozen Official Snapshot (Post-Migration)** | 1,194,469 IDs (93 domains) | — | — | Authoritative membership (`714,469` VI, `240,000` ZH, `240,000` EN declared); migrated from 4,394,718 IDs / 97 domains ([`PHASE11B_NEW_CORPUS_MIGRATION.md`](docs/PHASE11B_NEW_CORPUS_MIGRATION.md)) |
| **Phase 2–9 Pilot Baseline** | 1,225 sampled URLs | 1,097 | 5,643 | End-to-end validation of crawling, extraction, BGE-M3 dense, BM25/RRF, reranking, and submission validation |
| **Auxiliary English PubMed Branch (Phase 12)** | 240,000 official PMIDs | 239,896 | 744,861 | 800 NCBI EFetch batches (239,770 abstracts, 126 title-only, 104 unavailable); indexed with blockwise BGE-M3 dense & SQLite FTS5 ([`PHASE12_FULL_PUBMED_MULTILINGUAL.md`](docs/PHASE12_FULL_PUBMED_MULTILINGUAL.md)) |
| **Milestone 1.5 Audited Local Union** | 1,194,469 official IDs | 275,877 | 1,268,343 (M1 union) | Canonical deduplicated registry: 239,896 PubMed + 35,690 broad-existing (26,639 focused dense+BM25 + 9,051 broad-extra BM25) + 291 valid pilot docs; 918,883 official IDs unacquired at M1 audit |
| **Phase 15B Unified Vietnamese FTS5 Pilot** | Local VI subset (38 domains) | 37,786 | — (doc-level FTS5) | Contentless SQLite FTS5 index (187 MB) evaluated on 120 stratified Vietnamese queries |
| **Late-Stage Vietnamese Tranches (Phases 14–29)** | Bounded official VI tranches | Tranche-scoped | Tranche-scoped | Incremental acquisitions across `medlatec.vn` (+2,996 usable), `suckhoedoisong.vn`, `hellobacsi.com`, `tiemchunglongchau.com.vn` (8,270 IDs), and `bachmai.gov.vn` (2,679 IDs) |
| **Auxiliary VI→ZH Dev Branch (M4.2)** | Frozen ZH dev subset | 361 owners | 2,188 | Evaluated on 12 Vietnamese development queries using cached Colab BGE-M3 embeddings ([`M42_COLAB_ANALYSIS.md`](artifacts/multilingual_retrieval_m42/colab_analysis/M42_COLAB_ANALYSIS.md)) |

---

## Key Engineering Achievements

- **Resumable, Robots-Aware Web Crawling & PubMed Ingestion:** Built an async `httpx` crawler ([`src/ingestion/`](src/ingestion/)) enforcing global/per-domain concurrency limits, request delays, cached `robots.txt` compliance, exponential backoff with jitter, and SQLite WAL checkpoints. Raw HTTP payloads are stored in fsync-backed, append-only gzip shards ([`src/storage/body_archive.py`](src/storage/body_archive.py), 0.2323 measured compression ratio in pilot) supporting O(1) byte-offset reads, SHA-256 verification, and partial-tail crash recovery. Separately acquired all 240,000 official PubMed PMIDs via rate-limited NCBI EFetch batches (≤2.5 req/s) with raw XML/Parquet/marker durability ([`tools/phase12_pubmed.py`](tools/phase12_pubmed.py)).
- **Provenance-Preserving Extraction & Real-Tokenizer Chunking:** Implemented multi-stage encoding resolution (HTTP header → BOM/meta → `charset-normalizer` → UTF-8 fallback) with Unicode NFC normalization, hybrid semantic + text-density HTML extraction, structured Q&A section splitting, and explicit non-content status tracking ([`src/processing/`](src/processing/)). Validated and regenerated chunks using the actual `BAAI/bge-m3` fast tokenizer (508 content tokens + 2 special tokens, 64-token overlap, zero >512-token overflows) while guaranteeing exact substring provenance: `raw_text == document.normalized_text[start_offset:end_offset]` ([`src/indexing/tokenizer_validation.py`](src/indexing/tokenizer_validation.py)).
- **Hybrid Dense + Sparse Retrieval & Controlled Source Competition:** Combined pinned `BAAI/bge-m3` dense vectors (1,024-dim L2-normalized float32) over exact FAISS `IndexFlatIP` ([`src/indexing/faiss_index.py`](src/indexing/faiss_index.py)) and blockwise exact memmap search with two deterministic lexical engines — a custom multilingual SQLite BM25 inverted index (`unicode_words_han_unigrams_bigrams_v1`, [`src/retrieval/sparse_retriever.py`](src/retrieval/sparse_retriever.py)) and disk-backed SQLite FTS5 BM25 indexes for PubMed and Vietnamese corpora ([`src/retrieval/pubmed_lexical.py`](src/retrieval/pubmed_lexical.py), [`src/retrieval/vietnamese_lexical.py`](src/retrieval/vietnamese_lexical.py)). Fused rankings via deterministic Reciprocal Rank Fusion (`k=60`, [`src/retrieval/fusion.py`](src/retrieval/fusion.py)) with per-source candidate caps (`M8`/`M16`) and final source caps (`cap16`).
- **Cross-Encoder Reranking & Exact-Key Score Caching:** Executed FP16 `BAAI/bge-reranker-v2-m3` (567.8M parameters, batch size 2, max 512 tokens) with transactional SQLite score caches keyed strictly on `(query_id, chunk_id)` ([`src/reranking/`](src/reranking/)). Exact-key caching allowed zero-inference source unions, leave-one-source-out ablations, and incremental expansions (e.g., 250,114/254,400 cached scores reused in Phase 14; 695,539 unique exact scores replayed in Phase 13A), guarded by FP16 contract and ordering-invariance gates ([`src/reranking/equivalence.py`](src/reranking/equivalence.py)).
- **Memory-Efficient Inference & Crash-Safe Orchestration on 4 GB VRAM:** Solved Windows `c10.dll` native memory crashes on a ~6 GiB RAM / 4 GB VRAM laptop by isolating CPU preparation from GPU inference via a standard-library-only continuation parent, preallocating float32 memmaps with per-row `uint8` completion bitmaps, streaming 128-row Parquet windows ([`src/indexing/streaming_embeddings.py`](src/indexing/streaming_embeddings.py)), and adding lock-protected unattended supervision with RAM/commit/20 GiB disk preflight gates ([`tools/competition_supervisor.py`](tools/competition_supervisor.py)).
- **Data Integrity, Scientific Validation Gates & Controlled Ablations:** Separated structural ZIP validation from scientific readiness (`READY_FOR_LEADERBOARD`) via mandatory pre-submission audits verifying schema, official ID membership, verbatim span closure, score-cache non-degeneracy, byte-identical historical control replay, deterministic regeneration, and CRC/SHA-256 hashes ([`src/submission/validator.py`](src/submission/validator.py), [`src/validation/pre_submission.py`](src/validation/pre_submission.py)). Applied adaptive group-testing census across 63 domains and rigorously documented negative results across multilingual and post-ranking ablations.

---

## System Architecture

```mermaid
flowchart TB
    subgraph Inputs["Frozen Competition Inputs"]
        Q["1,200 Vietnamese Queries<br/>(query.parquet)"]
        S["Official ID / URL Snapshot<br/>(1,194,469 IDs · 93 Domains)"]
    end

    subgraph Acquisition["1. Resumable Acquisition and Storage"]
        C["Async Robots-Aware Crawler<br/>(httpx · per-domain limits · SQLite WAL)"]
        P["NCBI E-utilities EFetch<br/>(800 PubMed batches · <=2.5 req/s)"]
        B["Append-Only Gzip Body Shards<br/>(BodyArchive + SHA-256 SQLite index)"]
    end

    subgraph Processing["2. Extraction and Provenance-Preserving Chunking"]
        E["Multi-Stage Decoder + Hybrid HTML Cleaner<br/>(NFC · semantic/density · Q&A sections)"]
        CH["BGE-M3 Tokenizer-Validated Chunker<br/>(<=512 tokens · 64 overlap · exact char offsets)"]
    end

    subgraph Retrieval["3. First-Stage Hybrid Retrieval and Source Control"]
        D["Dense Arm: BAAI/bge-m3 (FP16, 1024-d)<br/>FAISS IndexFlatIP + Blockwise Memmap Search"]
        L["Sparse Arms: Custom SQLite BM25 (VI/Han)<br/>and Disk-Backed SQLite FTS5 (PubMed / VI)"]
        F["Deterministic RRF (k=60)<br/>Per-Source Candidate Caps (M8 / M16)"]
    end

    subgraph Reranking["4. Cross-Encoder Reranking and Caching"]
        RC["Exact-Key SQLite Score Cache<br/>PK: (query_id, chunk_id)"]
        CE["BAAI/bge-reranker-v2-m3 (FP16, batch=2)<br/>+ FP16 Equivalence and Ordering Gates"]
    end

    subgraph Packaging["5. Ranking, Verbatim Packaging and Scientific Gates"]
        AG["Document Aggregation (best_chunk / top_n_mean)<br/>+ SourceWindowExpander (~1024-token verbatim)"]
        VG["Pre-Submission Audit and Validator<br/>Membership · Verbatim · Replay · Determinism · SHA-256"]
        OUT["Deterministic Competition Output<br/>(Docs@20 / Chunks@40 JSON + ZIP)"]
    end

    subgraph Ops["Runtime and Governance Guardrails"]
        SUP["Supervisor · Lock/Heartbeat · Preflight Gates<br/>PROJECT_FREEZE.json Fail-Closed Guard"]
    end

    S --> C --> B --> E --> CH
    S --> P --> E
    CH --> D
    CH --> L
    Q --> D
    Q --> L
    D --> F
    L --> F
    F --> RC
    RC -->|"missing keys only"| CE
    CE -->|"transactional upsert"| RC
    RC --> AG --> VG --> OUT
    SUP -.->|"monitors and gates"| Acquisition
    SUP -.->|"RAM / disk / freeze gates"| Reranking
```

All large intermediate datasets (Parquet shards, SQLite crawl/score databases, float32 memmap embeddings, FAISS indexes, and submission ZIPs) remain disk-backed and streaming so host memory stays bounded throughout indexing, candidate generation, reranking, and packaging.

---

## Retrieval and Ranking Pipeline

1. **Acquisition & Archival Storage** ([`src/ingestion/`](src/ingestion/), [`src/storage/body_archive.py`](src/storage/body_archive.py), [`configs/crawler.yaml`](configs/crawler.yaml))
   - Streams `doc_id` and `url` columns from Parquet in bounded Arrow batches without collapsing duplicate URLs across distinct IDs.
   - Enforces global (`8`) and per-domain (`1–2`) semaphores, per-domain start delays (`1–3 s`), cached `robots.txt` policies, and explicit non-bypass lists for Cloudflare-restricted domains (`ACCESS_RESTRICTED`).
   - Writes raw bytes into independent gzip members (5,000 docs/shard) fsynced before SQLite index commits, eliminating BLOB bloat in the crawl state DB.

2. **Extraction, Decoding & Provenance Chunking** ([`src/processing/`](src/processing/), [`src/indexing/tokenizer_validation.py`](src/indexing/tokenizer_validation.py))
   - Resolves character encodings dynamically (handling `UTF-8`, `GB2312`, `GB18030`, `ASCII`) and normalizes to Unicode NFC while tracking replacement-character thresholds.
   - Compares semantic containers (`article`, `main`, content roles) against text-density scored DOM candidates, preserving structured Q&A blocks separately.
   - Re-validates chunk boundaries with the real `BAAI/bge-m3` tokenizer (fixing a 20.32% over-512-token exceedance caught from the initial offline proxy tokenizer) and hashes chunk identity from `(doc_id, config, index, offsets, exact_text)`.

3. **First-Stage Hybrid Retrieval** ([`src/indexing/`](src/indexing/), [`src/retrieval/`](src/retrieval/), [`configs/dense_retrieval.yaml`](configs/dense_retrieval.yaml), [`configs/hybrid_retrieval.yaml`](configs/hybrid_retrieval.yaml))
   - **Dense:** `BAAI/bge-m3` (pinned revision `5617a9f61b028005a4858fdac845db406aefb181`), CLS pooling, FP16 CUDA at batch size 4, persisted as L2-normalized 1,024-d float32 memmaps, searched exactly via FAISS `IndexFlatIP` (pilot/focused arms) and blockwise inner product (239,896-doc PubMed arm).
   - **Sparse:** Offline deterministic multilingual tokenizer (`unicode_words_han_unigrams_bigrams_v1`, [`src/retrieval/lexical_tokenizer.py`](src/retrieval/lexical_tokenizer.py)) feeding an atomic SQLite BM25 inverted index (`k1=1.2, b=0.75`), complemented by disk-backed SQLite FTS5 BM25 indexes (`unicode61 remove_diacritics 2`, title weight `4.0`, body/abstract weight `1.0`, bounded 32 MiB cache) for PubMed and Vietnamese documents.
   - **Fusion & Source Control:** Deterministic Reciprocal Rank Fusion (`1 / (60 + rank)`) with reproducible tie-breaking and per-source candidate caps (`M8` → `M16`, final `cap16`) to prevent large sources from crowding out high-density domains.

4. **Cross-Encoder Reranking & Exact-Key Score Reuse** ([`src/reranking/`](src/reranking/), [`configs/reranking.yaml`](configs/reranking.yaml))
   - Scores deduplicated `(query_id, chunk_id)` candidate pools using `BAAI/bge-reranker-v2-m3` (pinned revision `953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e`, FP16 CUDA, batch size 2, max 512 tokens, `longest_first` truncation, float32 output logits).
   - Seeds new experiments from existing SQLite score caches strictly on exact composite keys `(query_id, chunk_id)` and infers only missing pairs on GPU.
   - Verifies scorer contracts, finite logits, ordering invariance, and measured FP16 batch-padding envelopes ([`src/reranking/equivalence.py`](src/reranking/equivalence.py)) before accepting resumed or incremental scores.

5. **Aggregation, Verbatim Window Expansion & Pre-Submission Gates** ([`src/retrieval/ranking.py`](src/retrieval/ranking.py), [`src/submission/`](src/submission/), [`src/validation/pre_submission.py`](src/validation/pre_submission.py))
   - Aggregates chunk scores to deduplicated official document rankings (`best_chunk` default; `top_n_mean` tested in controlled ablations).
   - Expands ranked chunks into ~1,024-token contiguous verbatim context windows via `SourceWindowExpander` ([`src/submission/expansion.py`](src/submission/expansion.py)) without modifying source characters.
   - Blocks release until schema checks, official ID membership, verbatim span reconstruction, score-cache non-degeneracy, byte-identical historical control replay, deterministic regeneration, and ZIP CRC/SHA-256 verification all pass.

6. **Auxiliary Multilingual Research Branches (VI→EN & VI→ZH)** ([`src/multilingual_retrieval/`](src/multilingual_retrieval/), [`src/retrieval/grounded_query_bridge.py`](src/retrieval/grounded_query_bridge.py), [`docs/MULTILINGUAL_RETRIEVAL.md`](docs/MULTILINGUAL_RETRIEVAL.md))
   - Built an executable 60-unit VI→VI / VI→EN / VI→ZH benchmark harness with SHA-256 development/held-out splits and a blinded localhost review server (`127.0.0.1:8765`, [`src/multilingual_retrieval/review_server.py`](src/multilingual_retrieval/review_server.py)).
   - Investigated VI→EN PubMed dense retrieval, FTS5 lexical bridging, and translation feasibility, as well as VI→ZH structural page typing, query-text concept transfer (`retrieve_by_text`), and cached-vector evidence-window ablations.

---

## Technology Stack

| Layer | Technologies & Libraries |
|---|---|
| **Language & Runtime** | Python 3.11+ ([`pyproject.toml`](pyproject.toml)), PowerShell automation, `psutil` & Win32 `ctypes` memory/sleep guards |
| **Neural Retrieval & Reranking** | PyTorch 2.5 (CUDA 12.1, FP16), `transformers` (`<4.49`), `sentence-transformers`, `BAAI/bge-m3`, `BAAI/bge-reranker-v2-m3` |
| **Vector & Lexical Search** | `faiss-cpu` (`IndexFlatIP`), blockwise NumPy memmap inner product, custom SQLite BM25 inverted index, SQLite FTS5 (`unicode61`) |
| **Data Engineering & Storage** | Apache Parquet (`pyarrow`, `pandas`), SQLite (WAL mode), append-only gzip shards (`BodyArchive`), `numpy` memory-mapped arrays |
| **Web & Scientific Acquisition** | `httpx` (pooled async client), `beautifulsoup4`, `charset-normalizer`, `urllib.robotparser`, NCBI E-utilities EFetch |
| **Testing, Config & Portability** | `pytest`, `unittest` (61 test modules), `PyYAML`, deterministic SHA-256 / CRC verification, Colab A100/L4 PoC runners ([`notebooks/`](notebooks/)) |

---

## Experimental Results

### Metric Provenance & Comparability Caveats

- **`FINAL` is the competition organizer's aggregate score** (combining document-level and chunk-level F2-macro where component metrics were recorded). It is **not** classification accuracy, standalone Recall, or a verified leaderboard rank.
- All scores below come from organizer evaluations recorded by the project owner in [`docs/leaderboard_history.csv`](docs/leaderboard_history.csv). The best recorded result (**Phase 27 `FINAL = 0.0923`**) is recorded as `USER_REPORTED_ORGANIZER_RESULT` — not a directly verified organizer API response — and its component metrics were not recovered. No final competition placement is claimed, and the 0.1000 target was not reached.
- Historical phases span a **mid-competition official corpus migration** (4.39M → 1.19M IDs after Phase 11A) and an output-depth change (`Docs@10 / Chunks@20` → `Docs@20 / Chunks@40`). Scores across different corpus/evaluator eras must not be assumed strictly comparable.

### Recorded Experimental Progression

| Phase | Submission / Experiment | Corpus & Output Era | Recorded `FINAL` | Key Takeaway |
|---|---|---|---:|---|
| Phase 9 | `phase9_A_pure_best_chunk` | Pre-migration (4.39M) · D10/C20 | `0.0001` | Valid pilot baseline (1,097 docs); exposed corpus coverage as dominant bottleneck |
| Phase 10B3 | `S4 suckhoecongdongonline` (1K) | Pre-migration · D10/C20 | `0.0004` | First clear multi-metric source signal (`S3`/`S5` moved local ranks without gain) |
| Phase 10C1 | `C1 S4-5K` | Pre-migration · D10/C20 | `0.0014` | Confirmed positive depth scaling on Vietnamese source; `S2` (FamilyDoctor 5K) stayed flat at `0.0002` |
| Phase 10D | Adaptive census + repaired depth-1000 (`G1A`/`G6B`/`G5A`) | Pre-migration · D10/C20 | `0.0062` | Group-tested 63 sources; repaired SQLite cache bug; `G1A` achieved highest yield per doc |
| Phase 10E | Focused scaling + 9-source union (`G1A` + `G6B` + `G5A`) | Pre-migration · D10/C20 | `0.0383` | `G1A 10K` (`0.0234`) + `G6B 15K` (`0.0140`) → `0.0332` → +`G5A 11.2K` (`0.0383`) with zero new inference |
| Phase 10F | `FULL_MEDLATEC_10000` (after leave-out ablations) | Pre-migration · D10/C20 | `0.0426` | Leave-out ablations isolated `medlatec.vn` (`-0.0095` drop); scaling Medlatec to 10K lifted score |
| Phase 11A | `OUTPUT20_CHUNKS40` / `CANDIDATE_M16` | Pre-migration · D20/C40 | `0.0470` | Increasing legal output depth (`0.0470`) and candidate cap `M8→M16` (`0.0450`) both helped |
| Phase 11C | `BROAD_EXISTING_NEW` | Post-migration (1.19M) · D20/C40 | `0.0492` | First post-migration baseline combining focused sources + broad-existing BM25 |
| Phase 12 | `FULL_PUBMED_DENSE` (239,896 PubMed docs) | Post-migration · D20/C40 | `0.0451` | **Negative result:** 349K PubMed chunks flooded max-chunk competition, displacing 5,913 VI doc slots |
| Phase 13A | `TOP3MEAN_DOCS20` (frozen Phase 12 pool) | Post-migration · D20/C40 | `0.0472` | Top-3 mean aggregation partially mitigated volume competition but stayed below Phase 11C |
| Phase 14 | `MEDLATEC_COVERAGE_3000` (+2,996 usable docs) | Post-migration · D20/C40 | `0.0533` | Bounded Vietnamese coverage gain without altering ranking policy (`250K/254K` scores reused) |
| Phase 16 | `SUCKHOEDOISONG_20K_LEXICAL_CAP16` | Post-migration · D20/C40 | `0.0723` | Large Vietnamese lexical tranche with source cap `16`; chunk diversity ablation regressed (`0.0524`) |
| Phase 17 | `HELLOBACSI_FULL_LEXICAL_CAP16` | Post-migration · D20/C40 | `0.0760` | Historical late-stage control after full current-official Hello Bacsi lexical expansion |
| Phase 21 | `SUCKHOEDOISONG_NEW20K_DENSE_BM25_CAP16` | Post-migration · D20/C40 | `0.0815` | Adding hybrid Dense+BM25+RRF Vietnamese tranche improved recorded score (`+0.0055`) |
| Phase 23 | `p23_M32_CAP16_D20_C40` (`M16 → M32`) | Post-migration · D20/C40 | `0.0815` | **No displayed FINAL gain** (Docs F2 `0.0821`, Chunks F2 `0.0808`; `M16` retained) |
| Phase 25 | `phase25_tiemchung_remaining_8270` | Post-migration · D20/C40 | `0.0869` | Remaining official `tiemchunglongchau.com.vn` tranche improved every recorded component metric |
| Phase 29 | `p29_bachmai2679_cap16` | Post-migration · D20/C40 | `0.0874` | Remaining official `bachmai.gov.vn` tranche (`USER_REPORTED_ORGANIZER_RESULT`) |
| **Phase 27** | **`p27_sdso20749_cap16`** | **Post-migration · D20/C40** | **`0.0923`** | **Final best (`+0.0049` vs. Phase 29; rebased onto Phase 29; `USER_REPORTED_ORGANIZER_RESULT`; remaining `suckhoedoisong.vn` tranche)** |

Full metrics (including Docs/Chunks F2, Precision, Recall where recorded, and invalidated Phase 10D cache-corruption rows preserved for transparency) are documented in [`docs/leaderboard_history.csv`](docs/leaderboard_history.csv) and [`docs/EXPERIMENT_JOURNAL.md`](docs/EXPERIMENT_JOURNAL.md).

### What Improved Performance vs. What Did Not

**What consistently improved recorded scores:**
- **Evidence-driven Vietnamese source expansion:** Adaptive group testing (Phase 10D) and leave-one-source-out ablations (Phase 10F) identified high-yield Vietnamese clinical domains (`medlatec.vn`, `suckhoedoisong.vn`, `hellobacsi.com`, `tiemchunglongchau.com.vn`, `bachmai.gov.vn`), driving the progression from `0.0001` to `0.0426` (pre-migration) and `0.0492` → `0.0760` → `0.0923` (post-migration). Source gains were non-linear and domain-dependent.
- **Full cross-source competition over complementary sources:** Combining independently validated source groups via full reranked competition (`G1A` + `G6B` + `G5A`) produced additive gains without new inference.
- **Output depth, candidate cap (`M16`), and verbatim context expansion:** Moving from `D10/C20` to `D20/C40`, increasing source candidate caps from `M8` to `M16`, and expanding emitted chunks to ~1,024-token verbatim windows improved recall/precision balance.

**What did NOT improve performance (preserved negative results):**
- **Unconstrained cross-lingual PubMed addition (Phase 12):** Adding 239,896 English documents dropped `FINAL` from `0.0492` to `0.0451`. Diagnostics ([`artifacts/phase13_diagnosis/diagnosis_summary.md`](artifacts/phase13_diagnosis/diagnosis_summary.md)) traced the regression to candidate-volume asymmetry (349,187 PubMed chunks vs. 19,200/source) amplified by `best_chunk` max pooling.
- **Deeper candidate expansion (`M16 → M32`, Phase 23):** Produced no displayed `FINAL` gain (`0.0815` vs. `0.0815`).
- **Cheap URL/search corpus reduction (Phases 8C, 10B0, 10B1, 10C0):** URL-text BM25 retained only 0.2534% of pilot candidates; Bing RSS mapped only 21 unique official docs across 300 queries; site-native search achieved 3.85% weighted coverage (<10% gate); within-source metadata targeting missed >75% of proxies at 20K URLs.
- **Cross-lingual VI→EN & VI→ZH branches without human relevance labels:** Dense-seed PRF suffered severe medical topic drift (e.g., tonsillectomy → endometriosis, liver nodule → thyroid nodule), grounded local bilingual anchors matched only 15/60 diagnostic queries, and local `Helsinki-NLP/opus-mt-vi-en` translation was blocked by physical RAM gates. On the 12-query VI→ZH development branch (361 owners / 2,188 chunks), cached Colab `BAAI/bge-m3` embeddings exposed document-vs-window mismatch, and fixed-document best-cosine window selection increased navigation proxies (`54 → 79` @20) and ended **NO-GO** ([`M42_WINDOW_ABLATION.md`](artifacts/multilingual_retrieval_m42/window_ablation/M42_WINDOW_ABLATION.md)).
- **Post-ranking heuristics without verified labels:** Per-document chunk diversity regressed `0.0533 → 0.0524` (Phase 16), and rebasing document-owner corroboration onto Phase 27 proposed 40 document substitutions across 38 queries while risking displacement of complementary single-window subquestions, ending **NO-GO** ([`OWNER_ALIGNMENT_REPORT.md`](artifacts/phase27_owner_alignment_ablation/OWNER_ALIGNMENT_REPORT.md)).

---

## Engineering Challenges and Solutions

| Challenge | Root Cause & Measured Evidence | Implemented Engineering Solution |
|---|---|---|
| **4 GB VRAM OOM & ~6 GiB Host RAM Native Crashes** | `bge-reranker-v2-m3` OOMed at batch 4; full-corpus `bge-m3` embedding triggered Windows `0xC0000005` access violations in PyTorch `c10.dll` when corpus text, lookups, memmaps, and CUDA coexisted. | Benchmarked safe batch limits (`bge-m3` batch 4; reranker batch 2). Split CPU prep from GPU inference via a stdlib-only continuation parent ([`tools/phase10e_embedding_continuation.py`](tools/phase10e_embedding_continuation.py)), deferred memmap opening until after CUDA init, and streamed 128-row Parquet windows with `uint8` completion bitmaps ([`src/indexing/streaming_embeddings.py`](src/indexing/streaming_embeddings.py)) — stabilizing at ~615 MiB RSS / ~3,926 MiB private commit. |
| **Silent SQLite Score-Cache Corruption** | In Phase 10D depth-1000, an ambiguous correlated SQL update copied one score across all 86,400 pairs while `PRAGMA integrity_check` and row counts still passed. | Quarantined invalid packages, replaced seeding with explicitly aliased composite-key `UPDATE ... FROM` on `(query_id, chunk_id)`, and added mandatory score-distribution non-degeneracy checks, reuse-value audits, and byte-identical control replay ([`src/validation/pre_submission.py`](src/validation/pre_submission.py)). |
| **FP16 Dynamic-Padding Variance vs. Model Drift** | Re-scoring cached pairs in different batch-2 neighbor contexts caused deterministic `~0.0059` FP16 logit differences; naive float equality falsely halted runs, while unverified Colab A100 scores risked silent drift. | Built contract-verified equivalence gates enforcing exact model/revision/batch/precision fields, ordering invariance, and measured tolerances ([`src/reranking/equivalence.py`](src/reranking/equivalence.py)), historical batch reconstruction ([`notebooks/colab_embedding_poc.py`](notebooks/colab_embedding_poc.py)), and prohibited cross-runtime reranker score imports. |
| **Volume-Sensitive Cross-Source Competition** | Phase 12 PubMed added 349,187 reranked chunks (vs. 19,200/source), giving extreme-value `best_chunk` ranking an opportunity advantage that displaced 5,913 Vietnamese doc slots (`0.0492 → 0.0451`). | Built deterministic displacement and score-margin diagnostics ([`tools/phase13_diagnosis.py`](tools/phase13_diagnosis.py)), CPU-only aggregation/fusion replay ([`tools/phase13a_fusion_replay.py`](tools/phase13a_fusion_replay.py)), and enforced bounded per-source candidate/output caps (`M16`, `cap16`). |
| **Mid-Competition Corpus Migration & Provenance Drift** | Official corpus changed from 4.39M to 1.19M IDs (removing 3.44M IDs including all Vinmec rows and adding 240K PubMed IDs), invalidating historical candidate pools and pilot provenance. | Reconciled candidate parts, pilot pools, and canonical document registries jointly against the new snapshot ([`docs/PHASE11B_NEW_CORPUS_MIGRATION.md`](docs/PHASE11B_NEW_CORPUS_MIGRATION.md)), enforcing zero non-official IDs and zero non-verbatim spans via strict validators ([`src/submission/validator.py`](src/submission/validator.py)). |
| **Unattended Reliability & Disk / Pagefile Spikes** | Multi-hour runs faced OS sleep, unplanned reboots, and multi-GB Windows pagefile spikes when comparing large JSON outputs in memory. | Implemented lock-protected supervision with sleep prevention, PID heartbeats, stale-run recovery, streaming JSON comparators, and hard 20 GiB disk-floor + evidence-based RAM preflight gates ([`tools/competition_supervisor.py`](tools/competition_supervisor.py)). |

---

## Repository Structure

```text
vibiomir_retrieval/
├── src/                        # Core Python library (134 modules)
│   ├── ingestion/              # Async robots-aware crawler, scheduler, URL utils, SQLite checkpoints
│   ├── storage/                # Append-only gzip BodyArchive with SHA-256 SQLite index
│   ├── processing/             # Multi-encoding decoder, hybrid HTML/Q&A extractor, offset chunker
│   ├── production/             # Capacity projections, disk safety guards, partitioned batch stages
│   ├── indexing/               # BGE-M3 embedder, FAISS IndexFlatIP, streaming memmap recovery, tokenizer validation
│   ├── retrieval/              # Dense, custom SQLite BM25, FTS5 (PubMed & VI), RRF, query bridge, owner alignment
│   ├── reranking/              # Cross-encoder wrapper, SQLite score checkpoints, FP16 equivalence gates
│   ├── source_census/          # Adaptive group testing, focused scaling, union experiments
│   ├── submission/             # SourceWindowExpander, deterministic JSON/ZIP generator, strict validator
│   ├── validation/             # Pre-submission scientific audits, score-cache & control-replay verification
│   ├── evaluation/             # Provenance-validated offline evaluator & canonical registry
│   ├── multilingual_retrieval/ # VI→EN / VI→ZH M1–M4.2 pipeline & blinded local review server
│   └── runtime/                # Progress contract, atomic state files, fail-closed PROJECT_FREEZE guard
├── scripts/                    # Pipeline stage CLIs & hardware benchmarks (46 scripts)
├── tools/                      # Unattended supervisor, recovery utilities, diagnostics & freeze/archive tools (68 files)
├── tests/                      # Unit, regression, provenance & freeze-guard test suite (61 test modules)
├── configs/                    # Versioned YAML/JSON experiment configs & current best pointer (49 files)
├── notebooks/                  # Bounded Colab A100/L4 embedding & reranker equivalence runners (2 files)
├── docs/                       # Architecture specs, experiment journal, timeline & leaderboard history (35 files)
├── artifacts/                  # Compact JSON/CSV/Markdown audit reports, diagnostics & ablation studies
├── submissions/                # Historical submission registry (MANIFEST.csv & README.md; ZIPs gitignored)
├── PROJECT_FREEZE.json         # Fail-closed project freeze policy (2026-10-27)
├── pyproject.toml              # Package metadata, Python 3.11+ requirement & dependency ranges
└── AGENTS.md                   # Repository Git workflow, experiment logging & worker handoff conventions
```

---

## Reproducibility, Verification & Project Status

### Freeze Governance & Limitations

- **Frozen Scope:** Per [`PROJECT_FREEZE.json`](PROJECT_FREEZE.json), new crawling, model inference, leaderboard optimization, experiments, and organizer submissions are disabled. [`src/runtime/project_freeze.py`](src/runtime/project_freeze.py) enforces a fail-closed check inside the repository supervisor; direct scripts remain outside an OS sandbox and are prohibited by project policy. Only read-only verification, archival maintenance, and documentation updates are permitted.
- **Not a Clinical System:** The system retrieves document IDs and verbatim source excerpts for an IR research benchmark. It does not generate medical advice, has no clinical validation, and did not establish a general-purpose multilingual medical search benchmark.
- **Private Data & Reproduction Boundary:** A Git clone contains the full source code, experiment configurations, tests, and compact reports, but **cannot alone regenerate the frozen Phase 27 package** ([`configs/current_best.json`](configs/current_best.json)). Full end-to-end reproduction requires the private official competition snapshot, acquired body archives, canonical text, embeddings/indexes, exact-score caches, pinned Hugging Face model revisions, and untracked local working artifacts documented in [`docs/FINAL_STATUS.md`](docs/FINAL_STATUS.md) and [`docs/ARCHIVE_PLAN.md`](docs/ARCHIVE_PLAN.md). [`pyproject.toml`](pyproject.toml) records dependency ranges rather than a complete historical lockfile.

### Safe Read-Only Verification

Freeze-guard, archive-classification, and checksum-verifier tests use only the Python standard library and run locally without downloading models, accessing private datasets, or launching workers:

```powershell
# PowerShell
$env:PYTHONPATH = "."
python -m unittest discover -s tests -p test_final_freeze_archive.py -v
```

```bash
# Bash / zsh
PYTHONPATH=. python -m unittest discover -s tests -p test_final_freeze_archive.py -v
```

Additional source-only unit tests in [`tests/`](tests/) can be inspected or run in an environment matching [`pyproject.toml`](pyproject.toml); tests that require local private artifacts skip explicitly rather than fabricating cache data.

---

## Supporting Documentation

| Category | Documents & Evidence Reports |
|---|---|
| **Status & Archival Governance** | [Final Status & Scope](docs/FINAL_STATUS.md) · [Archive & Recovery Plan](docs/ARCHIVE_PLAN.md) · [`PROJECT_FREEZE.json`](PROJECT_FREEZE.json) · [Workflow Rules](AGENTS.md) |
| **Experiment History & Scores** | [Experiment Journal](docs/EXPERIMENT_JOURNAL.md) · [Project Timeline](docs/TIMELINE.md) · [Leaderboard History CSV](docs/leaderboard_history.csv) · [Submission Registry](submissions/README.md) |
| **Core Pipeline Architecture** | [Dataset Report](docs/DATASET_REPORT.md) · [Crawler Architecture](docs/CRAWLER_ARCHITECTURE.md) · [Cleaning & Chunking](docs/CLEANING_AND_CHUNKING.md) · [Dense Baseline](docs/DENSE_RETRIEVAL_BASELINE.md) · [Hybrid Baseline](docs/HYBRID_RETRIEVAL_BASELINE.md) · [Reranking Baseline](docs/RERANKING_BASELINE.md) · [Submission Generation](docs/SUBMISSION_GENERATION.md) |
| **Scaling, Migration & Ablations** | [Full-Corpus Scaling Audit](docs/FULL_CORPUS_SCALING.md) · [New Corpus Migration](docs/PHASE11B_NEW_CORPUS_MIGRATION.md) · [Phase 12 PubMed Branch](docs/PHASE12_FULL_PUBMED_MULTILINGUAL.md) · [Phase 12 Failure Diagnosis](artifacts/phase13_diagnosis/diagnosis_summary.md) · [Multilingual Retrieval](docs/MULTILINGUAL_RETRIEVAL.md) · [M4.2 Colab Analysis](artifacts/multilingual_retrieval_m42/colab_analysis/M42_COLAB_ANALYSIS.md) · [M4.2 Window Ablation](artifacts/multilingual_retrieval_m42/window_ablation/M42_WINDOW_ABLATION.md) · [Phase 27 Owner-Alignment Report](artifacts/phase27_owner_alignment_ablation/OWNER_ALIGNMENT_REPORT.md) |
