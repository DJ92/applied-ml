# ONNX Low-Latency Serving Lab

Production-shaped serving project for exporting ranking models to ONNX, benchmarking CPU inference, and simulating online feature lookup with cache and timeout behavior.

## What This Shows

- Exporting PyTorch ranking models to ONNX
- Comparing native framework and ONNX Runtime latency
- Mocking online feature access patterns instead of pretending model inference is the whole serving story
- Framing serving quality around latency, parity, and graceful degradation

## Problem

Good offline relevance is not enough if the serving path misses latency targets or depends on brittle feature access. This project treats serving as a systems problem: export compatibility, feature lookup overhead, cache behavior, timeout handling, and benchmarkable CPU inference.

## Model Source

- Primary source: best checkpoint from `../../ranking-systems/01-dcnv2-commerce-ranking/`
- Optional follow-up: export the candidate-generation user tower for retrieval benchmarks

## Public Interfaces

These commands need a trained checkpoint from the ranking project. To run without one, see [Reproduce](#reproduce).

```bash
python src/export.py --checkpoint ../../ranking-systems/01-dcnv2-commerce-ranking/checkpoints/dcnv2.pt
python src/benchmark.py --engine pytorch,onnx --batch-sizes 1,8,32
python src/serve.py --model artifacts/dcnv2.onnx
```

## Results

**ONNX Runtime was 5.0x faster than eager PyTorch when scoring one row, and the advantage was mostly gone at 512 rows.** Against `torch.compile`, it went from 3.6x faster to roughly a tie on one thread, and was slower on four.

Median latency in microseconds. Parentheses show the range of medians across five separate processes.

One thread:

| Batch | PyTorch eager | `torch.compile` | ONNX Runtime | ONNX vs eager | ONNX vs compile |
| --- | --- | --- | --- | --- | --- |
| 1 | 76 (75-148) | 55 (55-72) | 15 (15-15) | 5.0x | 3.6x |
| 8 | 90 (88-153) | 71 (69-95) | 21 (20-21) | 4.4x | 3.4x |
| 32 | 100 (99-209) | 79 (77-83) | 29 (28-29) | 3.4x | 2.7x |
| 128 | 153 (141-232) | 116 (114-120) | 71 (70-72) | 2.2x | 1.6x |
| 512 | 393 (361-590) | 295 (257-429) | 274 (266-405) | 1.4x | 1.1x |

Four threads:

| Batch | PyTorch eager | `torch.compile` | ONNX Runtime | ONNX vs eager | ONNX vs compile |
| --- | --- | --- | --- | --- | --- |
| 1 | 78 (75-123) | 55 (53-75) | 16 (14-22) | 5.0x | 3.5x |
| 8 | 94 (87-146) | 69 (69-102) | 21 (19-33) | 4.4x | 3.3x |
| 32 | 123 (108-149) | 91 (81-115) | 44 (40-51) | 2.8x | 2.1x |
| 128 | 208 (177-226) | 131 (124-159) | 108 (98-125) | 1.9x | 1.2x |
| 512 | 415 (345-516) | 277 (253-332) | 409 (395-467) | 1.0x | 0.7x |

What this suggests for a small ranking model on CPU:

- **Single-row scoring gains the most.** On one thread, ONNX Runtime saved 61-82 us per call for batches of 1 to 128. A nearly constant saving points to lower per-call overhead more than faster math, though I haven't profiled it.
- **Large candidate batches need their own test.** At 512 rows on four threads, `torch.compile` was the fastest option.
- **More threads didn't help ONNX Runtime here.** At 128 and 512 rows, its median was higher with four threads than with one. The model has only 13k parameters outside its embedding tables.

The exported model matched PyTorch to within 1e-6 on the logits over 16,384 random rows.

### Method and Limits

- DCN-V2 from the ranking project's `configs/dcnv2.yaml` (16-dim embeddings, two cross layers, 64/32 deep layers), with assumed vocabularies totaling about 350k IDs.
- **Weights are untrained and inputs are random.** The run measures latency, not ranking quality.
- Each process runs one engine, with 200 warmup calls and 2,000 timed calls per batch size. Processes run one at a time in shuffled order.
- Timing covers NumPy input to NumPy output. Feature lookup, networking, and concurrent requests are excluded.
- Measured on a shared 4-vCPU Intel Xeon 2.30 GHz cloud VM with PyTorch 2.16.0 and ONNX Runtime 1.32.0. Expect different absolute numbers, and possibly different ratios, on other hardware.
- Tail latency on a shared VM is noisy. p95 and p99 are in the raw data but aren't used for these conclusions.

Raw results: [results/latency_study.json](results/latency_study.json)

### Reproduce

```bash
pip install -r requirements.txt
python src/synthetic.py --output artifacts/synthetic_dcnv2.pt
python src/export.py --checkpoint artifacts/synthetic_dcnv2.pt --output artifacts/dcnv2.onnx
python src/latency_study.py
```

The full study took about three minutes. `torch.compile` needs a C++ compiler.

## Architecture

```text
ranking checkpoint
  -> ONNX export
  -> runtime selection (PyTorch or ONNX)
  -> mock feature store lookup
  -> cache / timeout handling
  -> score response
  -> latency benchmark summary
```

## Trade-offs

- Better model quality vs stricter latency budgets
- Feature freshness vs lookup overhead
- Cache hit rate vs stale features
- ONNX portability vs export/runtime complexity

## Failure Modes

- Export mismatch between training and serving graphs
- Missing or stale online features
- Cache misses causing p99 regressions
- Runtime dependencies absent in the deployment environment

## What I Would Improve In Production

- Add real rollout hooks and canary/rollback instrumentation
- Benchmark larger batch windows and async request fan-out
- Measure feature-store tail latency separately from model latency
- Add observability for parity drift between training and serving

## Testing

```bash
pytest tests -q
```
