# RustMind

**A from-scratch Transformer system in TypeScript, with CPU and WebGPU execution.**

RustMind implements the complete path from byte-level tokenization and tensor operations to automatic differentiation, Transformer training, autoregressive inference and checkpoint persistence. Its browser runtime trains and runs the model on-device, with WebGPU acceleration and a dedicated worker.

## Architecture

```text
Corpus
  └─ JSONL validation and source-aware splits
       └─ Byte tokenizer and deterministic dataset windows
            └─ Transformer
                 ├─ Tensor engine
                 ├─ Reverse-mode autograd
                 ├─ AdamW and learning-rate schedule
                 └─ Training loop
                      ├─ CPU reference execution
                      └─ WebGPU execution
                           ├─ GPU tensor and command lifecycle
                           ├─ WGSL compute kernels
                           ├─ GPU autograd
                           └─ Device-resident optimizer state

Inference
  ├─ CPU autoregressive generation
  └─ WebGPU generation with per-layer KV caching

Persistence
  ├─ Versioned binary checkpoints
  └─ Browser IndexedDB store
```

## Model configuration

The default model is a pre-LayerNorm decoder-only Transformer.

| Configuration          |                 Value |
| ---------------------- | --------------------: |
| Vocabulary             | 260 byte-level tokens |
| Embedding dimension    |                   128 |
| Transformer blocks     |                     4 |
| Attention heads        |                     4 |
| Head dimension         |                    32 |
| Feed-forward dimension |                   512 |
| Context length         |                   256 |
| Activation             |                  GELU |
| Normalization          |         Pre-LayerNorm |
| Output projection      | Tied token embeddings |
| Parameters             |               859,392 |

The model starts from seeded random parameters and learns through next-token prediction.

## Core capabilities

### Tokenization and data

- UTF-8 byte-level tokenizer with BOS, EOS, PAD and UNK token IDs.
- JSONL corpus parsing and schema validation.
- Source provenance and canonical source separation across training, validation and test splits.
- Deterministic dataset packing and window sampling.
- Automated corpus audit for globally unique record IDs, split source separation and duplicate normalized training/validation documents.

### Tensor engine and automatic differentiation

- Contiguous Float32 tensor storage.
- Broadcasting, matrix multiplication, batched matrix multiplication, reshape, permutation, embedding lookup and reductions.
- Dynamic computation graphs and reverse-mode differentiation.
- Gradient accumulation across model parameters.

### Transformer and training

- Token and positional embeddings.
- Causal multi-head self-attention.
- Pre-LayerNorm blocks, residual connections and GELU feed-forward layers.
- Tied token embeddings.
- Next-token cross-entropy training.
- Deterministic batches, gradient clipping, AdamW and learning-rate scheduling.

### WebGPU compute

- WGSL compute kernels for tiled and batched matrix multiplication, softmax, GELU and LayerNorm.
- GPU tensor storage with explicit backend ownership and buffer lifecycle.
- Reverse-mode GPU autograd.
- Device-resident Transformer parameters, gradients and AdamW moments throughout training.
- GPU-side global gradient norm reduction and clipping.
- Per-step scalar readback for loss and gradient norm.
- GPU-resident autoregressive inference with incremental KV caching.

### Inference and persistence

- CPU and WebGPU autoregressive generation.
- Temperature and top-k sampling.
- Incremental per-layer key/value caches.
- Versioned binary checkpoints containing model, optimizer, training-step and random-generator state.
- Checkpoint restoration and browser IndexedDB storage.

## Browser runtime

The browser demo runs the model in a dedicated module worker. The worker owns the model, WebGPU device, training loop and checkpoint store; the main thread remains available for interaction.

The demo supports:

- Training with configurable step counts and live loss and gradient-norm metrics.
- Cancellation between training steps.
- Text generation from an editable prompt.
- Held-out question evaluation with macro question coverage and micro concept coverage.
- Saving, restoring and exporting portable `.rmckpt` checkpoints.
- Local checkpoint persistence through IndexedDB.

## Performance

Benchmarks were collected on a Mac Studio M4 Max using Chrome 160 and an Apple Metal 3 WebGPU adapter. The profile suite used three warm-up samples and 20 measured samples per workload.

| Workload                                           |      CPU |   WebGPU |
| -------------------------------------------------- | -------: | -------: |
| Training step, small model, batch 8 × sequence 64  | 256.2 ms | 161.7 ms |
| Training step, medium model, batch 1 × sequence 64 | 157.6 ms | 101.1 ms |
| Training step, large model, batch 1 × sequence 64  | 731.9 ms | 242.7 ms |

GPU-resident KV-cached inference generated 16 tokens from a 256-token prompt in 26.3 ms, compared with 2,151.1 ms for full-context reference generation. All seven inference profiles produced exact reference/cached token matches.

The historical seeded 250-step CPU training run on the original 28-document corpus reduced validation loss from 5.6129 to 2.9903 and validation perplexity from 273.95 to 19.89. It processed 15,150 training tokens and 4,513 validation tokens with a 35,840-parameter model. The run configuration and measurements are preserved as a reproducible baseline. The current corpus snapshot is described in [the corpus guide](corpus/README.md).

See [the benchmark report](docs/benchmarks.md) for the test environment, workload matrices, numerical comparisons, memory measurements and experiment details.

## Requirements

- Node.js 26.13.0 (`.node-version`)
- pnpm 12.x
- A WebGPU-capable browser for GPU examples

## Install and verify

```bash
pnpm install
pnpm check
```

`pnpm check` runs TypeScript type-checking, the test suite and the corpus audit.

## Corpus audit

```bash
pnpm corpus:audit
```

The audit checks globally unique record IDs, source separation across all three splits and duplicate normalized documents between training and validation. A failing audit exits with a non-zero status and is included in `pnpm check`.

See [the corpus guide](corpus/README.md) for the data schema, split policy and evaluation metric.

## CPU training experiment

Run the seeded corpus training experiment and save its metrics to `experiments/results/rust-async-cpu-training.json`:

```bash
pnpm experiment:cpu -- 250
```

The report includes the runtime, random seed, CPU matrix multiplication latency, model parameter count, training-step loss, gradient norm, elapsed time and throughput.

## Browser training demo

Build the TypeScript modules and start the static demo server:

```bash
pnpm build
pnpm demo:serve
```

Open `http://127.0.0.1:4173/`. The page creates a dedicated module worker that owns the model, WebGPU device, training loop and checkpoint store. The main thread receives step metrics, can request cancellation between training steps, and can ask the worker to generate text or save and restore a checkpoint. Checkpoints are stored in the browser's IndexedDB.

## WebGPU validation and profiling

Serve the repository through a secure context:

```bash
pnpm build
python3 -m http.server 8000
```

Open `http://localhost:8000/examples/webgpu-smoke.html`. The validation runs the WGSL kernels against the CPU reference, checks Transformer forward/backward and device-resident AdamW updates, exercises multi-step training, saves and restores an IndexedDB checkpoint, compares resumed training with an uninterrupted run, and verifies buffer release.

Open `http://localhost:8000/examples/webgpu-profile-suite.html` to run the CPU/WebGPU workload matrix and device-resident training profiles for the small, medium and large models. The Workload selector runs an individual profile with a fresh backend and reports outstanding GPU buffer leases after cleanup. The JSON report includes per-profile lease checkpoints.

## Evaluation and diagnostics

Run the deterministic CPU-reference diagnostic harness:

```bash
pnpm diagnose
```

It writes `experiments/results/diagnostics.json` and exits non-zero if a required invariant fails. The report covers tokenizer round trips, corpus and token counts, next-token batch alignment, finite forward logits, per-parameter gradient coverage, optimizer parameter mutation, a fixed-batch tiny-corpus overfit experiment, greedy and sampled generation, KV-cache parity, validation loss and checkpoint round-trip integrity.

The overfit experiment defaults to 300 repeated updates on one fixed sequence. Change its budget with:

```bash
RUSTMIND_DIAGNOSTIC_STEPS=600 pnpm diagnose
```

The diagnostic harness uses the CPU reference implementation and a fresh tiny model for the overfit experiment. Its report includes seeds, model dimensions, intermediate overfit losses and generated samples.

### Export and inspect a browser checkpoint

In the browser demo, select a saved checkpoint under **Checkpoints** and choose **Export selected**. The `.rmckpt` file contains model weights, optimizer moments, training step, random-generator state and model/trainer configuration.

Inspect a checkpoint locally:

```bash
pnpm diagnose:checkpoint -- ./rustmind-demo.rmckpt
```

An optional second argument selects the JSON report path:

```bash
pnpm diagnose:checkpoint -- ./rustmind-demo.rmckpt ./experiments/results/checkpoint-23k.json
```

The report includes checkpoint metadata, training and validation loss on the repository corpus, parameter statistics, and deterministic greedy samples with token IDs and malformed UTF-8/control-character counts.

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
examples/         Worker-based browser demo, CPU/WebGPU training and GPU diagnostics
```

## Design decisions

- Model parameters are initialized locally from a deterministic seed.
- The Transformer, autograd, optimizer and training loop are implemented in RustMind.
- `ml-matrix` provides an independent CPU reference in numerical tests.
- CPU tensor operations provide the reference implementation.
- WebGPU kernels provide GPU execution for the implemented operations.
- The core library exposes a framework-independent API.

## Limitations and future expansion

The current training corpus contains 61 training documents and 20 validation documents, with 34 held-out evaluation questions. Its topic coverage and source diversity are still growing, which limits the breadth and consistency of generated output.

The next expansion focuses on:

- Adding high-quality, technically deep Rust async and systems material from diverse primary sources.
- Broadening coverage across futures, executors, scheduling, lifetimes, synchronization, cancellation, pinning and related concepts.
- Maintaining source provenance and source-disjoint training, validation and test splits.
- Expanding held-out evaluation questions and tracking results against a stable evaluation set as the corpus grows.
