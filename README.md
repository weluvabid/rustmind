# RustMind

**A language model, built from first principles.**

RustMind is a TypeScript implementation of a decoder-only Transformer trained on a curated Rust async and futures corpus. It includes a CPU tensor engine, reverse-mode automatic differentiation, WebGPU compute, AdamW optimization, autoregressive generation and checkpoint persistence.

## Model

The default model is a pre-LayerNorm decoder-only Transformer:

| Configuration | Value |
|---|---:|
| Vocabulary | 260 byte-level tokens |
| Embedding dimension | 128 |
| Transformer blocks | 4 |
| Attention heads | 4 |
| Head dimension | 32 |
| Feed-forward dimension | 512 |
| Context length | 256 |
| Activation | GELU |
| Normalization | Pre-LayerNorm |
| Output projection | Tied token embeddings |
| Parameters | 859,392 |

The model starts with seeded random parameters and learns through next-token prediction.

## Implemented components

- **Tokenizer:** UTF-8 byte encoding with BOS, EOS, PAD and UNK token IDs.
- **Corpus:** JSONL parsing, schema validation, source provenance, source-disjoint training/validation/test splits and an automated leakage audit.
- **Tensor engine:** Contiguous Float32 storage, broadcasting, matrix multiplication, batched matrix multiplication, reshape, permutation, embedding lookup and reductions.
- **Autograd:** Dynamic computation graph, reverse-mode differentiation and gradient accumulation.
- **Transformer:** Token and position embeddings, causal multi-head attention, feed-forward blocks, GELU, residual connections and tied embeddings.
- **Training:** Deterministic batches, next-token cross-entropy, gradient clipping, AdamW and learning-rate scheduling.
- **WebGPU:** Tiled and batched matrix multiplication, softmax, GELU, LayerNorm, GPU-resident inference and a GPU reverse-mode autograd graph used by Transformer training.
- **Inference:** CPU and WebGPU autoregressive generation with temperature, top-k sampling and incremental per-layer KV caching.
- **Persistence:** Versioned binary checkpoints and IndexedDB storage.
- **Evaluation:** Validation loss/perplexity and normalized phrase coverage for held-out questions, with phrase-boundary matching and macro/micro aggregation.

## Benchmark highlights

Benchmarks were collected on a Mac Studio M4 Max using Chrome 160 and an Apple Metal 3 WebGPU adapter. The profile suite used three warm-up samples and 20 measured samples per workload.

| Workload | CPU | WebGPU |
|---|---:|---:|
| Training step, small model, batch 8 × sequence 64 | 256.2 ms | 161.7 ms |
| Training step, medium model, batch 1 × sequence 64 | 157.6 ms | 101.1 ms |
| Training step, large model, batch 1 × sequence 64 | 731.9 ms | 242.7 ms |

GPU-resident KV-cached inference generated 16 tokens from a 256-token prompt in 26.3 ms, compared with 2,151.1 ms for full-context reference generation. All seven inference profiles produced exact reference/cached token matches.

See [the benchmark report](docs/benchmarks.md) for the full training and inference matrices, methodology and memory results.

## Requirements

- Node.js 26.13.0 (`.node-version`)
- pnpm 12.x
- A WebGPU-capable browser for GPU examples

## Install and verify

```bash
pnpm install
pnpm check
```

## Audit the corpus

```bash
pnpm corpus:audit
```

The audit checks globally unique record IDs, source separation across all three splits and duplicate normalized documents between training and validation. A failing audit exits with a non-zero status and is included in `pnpm check`.

## Run the CPU benchmark

```bash
pnpm benchmark
```

The benchmark reports the runtime, random seed, CPU matrix multiplication latency, model parameter count, training-step loss, gradient norm, elapsed time and throughput.

## Run the WebGPU smoke test

Serve the repository through a secure context:

```bash
pnpm build
python3 -m http.server 8000
```

Open `http://localhost:8000/examples/webgpu-smoke.html`. The validation runs the WGSL kernels against the CPU reference, exercises concurrent pipeline creation and dispatch, checks Transformer training and inference, reports adapter limits and timings, and verifies that pooled buffers have been released before the device is destroyed.

## Project layout

```text
src/
  core/          Configuration, shapes and deterministic PRNG
  tensor/        CPU tensor representation and operations
  backends/
    webgpu/      Device lifecycle, buffer pool and WGSL kernels
  nn/            Transformer and parameter utilities
  optim/         AdamW
  training/      Training loop and learning-rate schedule
  inference/     Autoregressive generation and sampling
  evaluation/    Corpus split audit and generation metrics
  tokenizer/     Byte-level tokenizer
  dataset/       Dataset batching and JSONL corpus validation
  persistence/   Binary checkpoints and IndexedDB store

tests/            Numerical, gradient, unit and integration tests
benchmarks/       CPU benchmark entrypoint
examples/         CPU/WebGPU training examples and GPU smoke page
```

## Design decisions

- Model parameters are initialized locally from a deterministic seed.
- The Transformer, autograd, optimizer and training loop are implemented in RustMind.
- `ml-matrix` is used as an independent CPU reference in numerical tests.
- CPU tensor operations provide the reference implementation.
- WebGPU kernels provide GPU execution for the implemented operations.
- The core library has no UI-framework dependency. A browser demo can consume it through the library API.
