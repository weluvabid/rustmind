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
- **WebGPU:** Tiled and batched matrix multiplication, softmax, GELU, LayerNorm, GPU-resident inference, a GPU reverse-mode autograd graph, and persistent device-resident Transformer parameters, gradients and AdamW moments during training. Global gradient norm and clipping are computed on the GPU; each training step reads back only the loss and norm scalars.
- **Inference:** CPU and WebGPU autoregressive generation with temperature, top-k sampling and incremental per-layer KV caching.
- **Persistence:** Versioned binary checkpoints, optimizer/RNG state restoration and IndexedDB storage.
- **Evaluation:** Validation loss/perplexity and normalized phrase coverage for held-out questions, with phrase-boundary matching and macro/micro aggregation.

## Benchmark highlights

Benchmarks were collected on a Mac Studio M4 Max using Chrome 160 and an Apple Metal 3 WebGPU adapter. The profile suite used three warm-up samples and 20 measured samples per workload.

| Workload | CPU | WebGPU |
|---|---:|---:|
| Training step, small model, batch 8 × sequence 64 | 256.2 ms | 161.7 ms |
| Training step, medium model, batch 1 × sequence 64 | 157.6 ms | 101.1 ms |
| Training step, large model, batch 1 × sequence 64 | 731.9 ms | 242.7 ms |

GPU-resident KV-cached inference generated 16 tokens from a 256-token prompt in 26.3 ms, compared with 2,151.1 ms for full-context reference generation. All seven inference profiles produced exact reference/cached token matches.

A historical reproducible 250-step CPU training run on the original 28-document corpus reduced validation loss from 5.6129 to 2.9903 and validation perplexity from 273.95 to 19.89. The run processed 15,150 training tokens and 4,513 validation tokens with a 35,840-parameter model. The current corpus has since expanded to 61 training documents, 20 validation documents and 34 held-out questions; the historical metric is retained as a fixed baseline, not presented as a measurement on the expanded data. See [the benchmark report](docs/benchmarks.md) for the run details and the full WebGPU training and inference matrices.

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

Run the seeded corpus training experiment and save its metrics to `experiments/results/rust-async-cpu-training.json`:

```bash
pnpm experiment:cpu -- 250
```

The benchmark reports the runtime, random seed, CPU matrix multiplication latency, model parameter count, training-step loss, gradient norm, elapsed time and throughput.

## Run the browser training demo

Build the TypeScript modules and start the repository's static demo server:

```bash
pnpm build
pnpm demo:serve
```

Open `http://127.0.0.1:4173/`. The page creates a dedicated module worker that owns the model, WebGPU device, training loop and checkpoint store. The main thread receives step metrics, can request cancellation between training steps, and can ask the worker to generate text or save/restore a checkpoint. Checkpoints stay in the browser's IndexedDB; no hosted model or inference API is used. The default demo model is intentionally small so the workflow can be exercised on a typical WebGPU device.

The held-out evaluation button runs greedy generation for every test question and reports macro question coverage, micro concept coverage and missing rubric phrases. The evaluator is a deterministic lexical baseline: it does not establish semantic correctness and can under-score paraphrases or be gamed by keyword stuffing. The held-out question set is a repeatable regression signal, not a generalization benchmark for broad language understanding.

## Run the WebGPU smoke test

Serve the repository through a secure context:

```bash
pnpm build
python3 -m http.server 8000
```

Open `http://localhost:8000/examples/webgpu-smoke.html`. The validation runs the WGSL kernels against the CPU reference, checks Transformer forward/backward and device-resident AdamW updates, exercises multi-step training, saves and restores an IndexedDB checkpoint, compares resumed training with an uninterrupted run, and verifies buffer release.

Open `http://localhost:8000/examples/webgpu-profile-suite.html` to run the complete CPU/WebGPU workload matrix plus separate device-resident training profiles for the small, medium and large models. Use the Workload selector to run one profile in isolation; each isolated run creates a fresh backend and reports outstanding GPU buffer leases after cleanup. The JSON report includes per-profile lease checkpoints.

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
examples/         Worker-based browser demo, CPU/WebGPU training examples and GPU diagnostics
```

## Design decisions

- Model parameters are initialized locally from a deterministic seed.
- The Transformer, autograd, optimizer and training loop are implemented in RustMind.
- `ml-matrix` is used as an independent CPU reference in numerical tests.
- CPU tensor operations provide the reference implementation.
- WebGPU kernels provide GPU execution for the implemented operations.
- The core library exposes a framework-independent API.

## Training diagnostics

Run the deterministic CPU-reference diagnostic harness before changing the model, optimizer, tokenizer, or corpus:

```bash
pnpm diagnose
```

It writes `experiments/results/diagnostics.json` and exits non-zero if a required invariant fails. The report includes tokenizer round trips, corpus/token counts, next-token batch alignment, finite forward logits, per-parameter gradient coverage, optimizer parameter mutation, a fixed-batch tiny-corpus overfit experiment, greedy/sampled generation, KV-cache parity, validation loss, and checkpoint round-trip integrity.

The overfit experiment defaults to 300 repeated updates on one fixed sequence. To change its budget without editing source:

```bash
RUSTMIND_DIAGNOSTIC_STEPS=600 pnpm diagnose
```

This harness intentionally uses the CPU reference implementation and a fresh tiny model for the overfit test. It does not mutate the browser demo's in-memory model or diagnose a previously trained WebGPU checkpoint. A passing CPU report validates the reference training path; it does not establish WebGPU parity or semantic language quality. Keep the full report when comparing code changes because it includes seeds, model dimensions, intermediate overfit losses, and generated samples.


### Export and inspect a trained browser checkpoint

In the browser demo, select an existing saved checkpoint under **Checkpoints** and choose **Export selected**. This downloads a portable `.rmckpt` file containing model weights, optimizer moments, training step, random-generator state, and model/trainer configuration. Export reads the saved IndexedDB record and does not modify or restore it.

Inspect that exact checkpoint locally (CPU-side diagnostics; the checkpoint is read-only):

```bash
pnpm diagnose:checkpoint -- ./rustmind-demo.rmckpt
```

An optional second argument selects the JSON report path:

```bash
pnpm diagnose:checkpoint -- ./rustmind-demo.rmckpt ./experiments/results/checkpoint-23k.json
```

The report includes checkpoint metadata, training/validation loss on the current repository corpus, parameter statistics, and deterministic greedy samples with token IDs and malformed UTF-8/control-character counts. The diagnostic does not train or mutate the imported model. CPU metrics are not a CPU/WebGPU parity test.

## Training diagnostics

Run the deterministic CPU-reference diagnostic harness before changing the model, optimizer, tokenizer, or corpus:

```bash
pnpm diagnose
```

It writes `experiments/results/diagnostics.json` and exits non-zero if a required invariant fails. The report includes tokenizer round trips, corpus/token counts, next-token batch alignment, finite forward logits, per-parameter gradient coverage, optimizer parameter mutation, a fixed-batch tiny-corpus overfit experiment, greedy/sampled generation, KV-cache parity, validation loss, and checkpoint round-trip integrity.

The overfit experiment defaults to 300 repeated updates on one fixed sequence. To change its budget without editing source:

```bash
RUSTMIND_DIAGNOSTIC_STEPS=600 pnpm diagnose
```

This harness intentionally uses the CPU reference implementation and a fresh tiny model for the overfit test. It does not mutate the browser demo's in-memory model or diagnose a previously trained WebGPU checkpoint. A passing CPU report validates the reference training path; it does not establish WebGPU parity or semantic language quality. Keep the full report when comparing code changes because it includes seeds, model dimensions, intermediate overfit losses, and generated samples.
