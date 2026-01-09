# Week 11 — Day 2: Vector Databases & FAISS (ANN Indexing)

## Goal
Learn the core ideas behind **approximate nearest neighbor (ANN)** search used in vector databases and FAISS:
- brute-force search baseline
- **IVF (inverted file) / coarse quantization**
- recall/latency tradeoffs
- index build vs query time

This lab is offline and uses NumPy.

## Outcome
By the end you will be able to:
- Implement cosine similarity top-k search
- Implement k-means coarse quantizer
- Build an IVF index (lists of vector IDs per centroid)
- Query IVF with `n_probe` and measure Recall@k vs work
- Explain why ANN is needed and what it sacrifices

## How to Start
Open:
- `vectordb_student_lab.ipynb`

Run top-to-bottom.

## Lab Rules
- Offline-only.
- Deterministic RNG.
- No hardcoded outputs.

## Out of Scope
- Production FAISS APIs
- HNSW implementation details (we discuss conceptually)
- GPU indexing

## Dataset + Why
We create synthetic embeddings with clustered structure so IVF behaves realistically.

---

## Sections / Tasks

### 0 — Data
- Generate clustered embeddings
- Create queries with ground-truth nearest neighbors

### 1 — Baseline
- Brute-force top-k with cosine similarity

### 2 — IVF index build
- K-means centroids
- Assign vectors to inverted lists

### 3 — IVF query
- Probe top `n_probe` centroids
- Search only candidates

### 4 — Evaluate
- Recall@k vs `n_probe`
- Candidate counts vs recall

---

## Checkpoint Questions
1. Why does brute-force become too slow at scale?
2. What does IVF assume about the embedding space?
3. How does `n_probe` affect recall and latency?
4. What are typical failure modes of ANN?

## Interview Angles / Gotchas
- Normalize vectors for cosine.
- Build-time vs query-time tradeoff.
- Measuring recall requires a ground-truth baseline.

## Submission Expectations
- Completed notebook
- Reported recall/work curve for at least 3 `n_probe` values

## Stretch Problems
- Add PQ-style product quantization sketch (coarse).
- Add re-ranking: ANN candidates → exact top-k.
- Implement a simple graph-based search (toy HNSW step).
