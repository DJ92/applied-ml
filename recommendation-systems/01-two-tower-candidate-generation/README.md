# Two-Tower Candidate Generation

**Read the note:** [Two-Tower Retrieval](https://dj92.github.io/tech-notes/notes/two-tower-retrieval/)

Candidate generation for commerce, with a measured comparison of seven models on real shopping clicks.

## What This Shows

- Retrieval-focused recommendation systems with shared user/item embeddings
- Candidate generation under recall, coverage, and latency constraints
- Two-tower modeling with public-safe commerce framing
- Candidate handoff quality that can be discussed alongside downstream ranking

## Problem

Commerce recommendation systems rarely score the full catalog directly. They first retrieve a compact candidate set that is broad enough to preserve relevant items and small enough for downstream rankers to handle. This project focuses on that retrieval stage and how to evaluate it honestly.

## Dataset And Candidate Construction

- Primary dataset: Criteo Sponsored Search Conversion Logs
- Fallback dataset: MovieLens 20M with synthetic product and query metadata
- Shared schema: [../../data/README.md](../../data/README.md)

Positive interactions are derived from `click == 1` rows. Training pairs are built by sampling negatives from the item catalog for each positive interaction.

## Models And Baselines

- Popularity baseline
- Matrix factorization baseline
- Two-tower retrieval model

## Public Interfaces

```bash
python src/train.py --config configs/two_tower.yaml
python src/build_index.py --checkpoint checkpoints/two_tower.pt
python src/retrieve.py --user-id 123 --topk 100
python src/evaluate.py --topk 50,100,500
```

## Results

**Task:** given the clicks so far in a shopping session, retrieve the next item clicked from a catalog of 17,870. Models train on 26 days of [YooChoose](https://s3-eu-west-1.amazonaws.com/yc-rdata/yoochoose-data.7z) clicks (RecSys Challenge 2015) and are scored once on the following 3 days: 86,871 predictions from 24,153 sessions.

| Model | Recall@20 | Recall@100 | MRR@100 | Catalog coverage@100 |
| --- | --- | --- | --- | --- |
| Popularity, last day | 16.6% | 40.4% | 0.044 | 1% |
| Matrix factorization | 39.6% | 69.5% | 0.114 | 16% |
| Item co-occurrence | 62.9% | 82.3% | 0.258 | 98% |
| Two-tower, binary loss, no temperature | 7.8% | 14.4% | 0.023 | 3% |
| Two-tower, binary loss, temperature | 58.5% | 82.4% | 0.153 | 90% |
| Two-tower, in-batch softmax | 59.4% | 78.6% | 0.232 | 100% |
| **Two-tower, in-batch softmax, logQ correction** | **65.6%** | **83.7%** | **0.269** | **97%** |

Two-tower rows are means of 3 seeds. Recall@100 varied by less than 1 point between seeds in every row.

What the numbers say:

- **The loss matters more than the architecture.** All four two-tower rows use the same network. The version without a temperature, which this project's `train.py` used, was worse than recommending popular items. Cosine scores stay between -1 and 1, so the loss has almost no range to work with. `train.py` now divides by a temperature.
- **logQ correction was worth 5 points of recall@100.** In-batch negatives over-sample popular items, and the correction removes that bias.
- **The best two-tower model beats item co-occurrence by a small margin:** 1.4 points of recall@100 (95% interval 1.3 to 1.6, resampling sessions, seed 0). On the validation days the two were level.
- **Item co-occurrence is the cheaper system here.** It fits in about 2 seconds instead of about 110, and it answered faster in this Python code:

| One request, top 100, one CPU thread | Median latency |
| --- | --- |
| Item co-occurrence, sparse lookup | 123 µs |
| Two-tower, session encoding and exact search | 459 µs |

For this catalog and task, co-occurrence is the sensible first system. A two-tower model earns its cost when it can use features that co-occurrence cannot, such as item content for new items or long-term user history. This study does not test those cases.

### Limits

- One retailer, one month in 2014, and a 3-day test period. Sessions have no user identity, so nothing here measures long-term personalization.
- Consecutive clicks on the same item are merged. Clicks on items with fewer than 5 training clicks count as misses for every model (0.7% of the test).
- Settings were picked by recall@100 on 2 validation days, from small grids: 9 for co-occurrence, 8 for matrix factorization, and 3 temperatures per two-tower loss. Some selected temperatures sit at the edge of their grid, so the two-tower results may not be the best possible. Embedding size and training length were not tuned.
- Latency was measured on a shared 4-CPU cloud machine in Python, with untrained weights for the two-tower model (weights do not change the work). It excludes feature lookup and network time.

### Reproduce

The archive is about 290 MB. Its license (CC BY-NC-ND 4.0) allows non-commercial use, and this repository does not include the data.

```bash
python src/session_study.py --clicks yoochoose-clicks.dat
python src/session_latency.py --clicks yoochoose-clicks.dat
```

The study took under an hour on 4 CPUs. Raw results: [session_study.json](results/session_study.json) and [session_latency.json](results/session_latency.json).

### The original pipeline

`train.py`, `build_index.py`, `retrieve.py`, and `evaluate.py` use the user and item features in `configs/two_tower.yaml` on the shared commerce table. They have tests, but no results on a real dataset yet.

## Architecture

```text
interaction table
  -> positive interaction extraction
  -> negative sampling
  -> user tower / item tower training
  -> item embedding index build
  -> top-k retrieval
  -> candidate-set evaluation
```

## Trade-offs

- Better recall vs tighter candidate sets
- Richer user and item features vs embedding simplicity
- Approximate search speed vs retrieval exactness (the current index is exact)
- Head-item quality vs catalog coverage

## Failure Modes

- Popularity collapse toward head items
- Weak cold-start performance for new users or items
- Retrieval metrics that look good but fail downstream ranking needs
- Index drift when embeddings or item metadata change

## What I Would Improve In Production

- Add hard-negative mining and more realistic sequence-aware user state
- Add feature freshness guarantees and online index update paths
- Connect candidate retrieval metrics to downstream ranker deltas more explicitly
- Replace the exact FAISS index with approximate search, and benchmark FAISS and ScaNN variants on larger public catalogs

## Testing

```bash
pytest tests -q
```
