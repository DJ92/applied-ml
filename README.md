# Applied ML Systems

Recommendation, ranking, serving, and payment-risk projects, built as connected stages of production-style ML systems.

## Projects

| Project | What it covers |
| --- | --- |
| [Two-Tower Candidate Generation](recommendation-systems/01-two-tower-candidate-generation/) | Embedding-based retrieval, popularity and matrix factorization baselines, recall, coverage, novelty, and cold-start evaluation |
| [DCN-V2 Commerce Ranking](ranking-systems/01-dcnv2-commerce-ranking/) | Sparse and dense features, logistic, MLP, and DCN baselines, ablations, and calibration |
| [ONNX Low-Latency Serving Lab](serving-systems/01-onnx-latency-lab/) | Ranker export to ONNX, a reproducible CPU benchmark, and a scoring path with a mock feature store |
| [Real-Time Payment Risk Decisioning](risk-systems/01-realtime-payment-risk-decisioning/) | Event-time features, approve, review, and decline thresholds, fallback rules, and a manual-review simulation |

## Measured Results

On one CPU thread, ONNX Runtime scored a single row 4-5x faster than eager PyTorch, and 512 rows 1.3-1.4x faster. About 77% of PyTorch's one-row latency was fixed per-call overhead. The model had untrained weights, so this measures latency only. See the [method, limits, and raw data](serving-systems/01-onnx-latency-lab/#results).

**Two-tower retrieval on real shopping clicks.** The best two-tower model reached 83.7% recall@100, against 82.3% for simple item co-occurrence. The choice of loss moved the same network from 14% to 84%. [Method, limits, and raw data](recommendation-systems/01-two-tower-candidate-generation/#results)

The other projects include evaluation scripts, but their results are not published yet.

## Shared Data Contract

The recommender projects share a common interaction-table convention documented in [data/README.md](data/README.md). The risk project adds a second public-safe dataset path for PaySim-style payment events so the repository covers both recommendation and risk systems.

## Repository Structure

```text
applied-ml/
├── data/
│   ├── raw/
│   ├── processed/
│   └── README.md
├── ranking-systems/
│   └── 01-dcnv2-commerce-ranking/
├── recommendation-systems/
│   └── 01-two-tower-candidate-generation/
├── risk-systems/
│   └── 01-realtime-payment-risk-decisioning/
└── serving-systems/
    └── 01-onnx-latency-lab/
```

## Running the Tests

Each project has its own requirements and tests:

```bash
cd ranking-systems/01-dcnv2-commerce-ranking
pip install -r requirements.txt
pytest tests -q
```

## Related Work

- [Commerce Recommendation Stack](https://github.com/DJ92/ml-system-design/blob/main/designs/02-commerce-recommendation-stack.md): the system design that connects retrieval, ranking, and serving
- [Technical notes](https://dj92.github.io/tech-notes/)
