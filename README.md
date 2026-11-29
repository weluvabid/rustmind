# RustMind

**A language model, built from first principles.**

RustMind is a TypeScript implementation of a small decoder-only Transformer trained on a curated Rust async and futures corpus. It includes a CPU tensor engine, reverse-mode automatic differentiation, a WebGPU compute backend, AdamW optimization, autoregressive generation, and checkpoint persistence.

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
- **WebGPU:** Tiled and batched matrix multiplication, softmax, GELU, LayerNorm, device-resident inference and a GPU reverse-mode autograd graph for core tensor primitives.
- **Inference:** CPU and asynchronous WebGPU autoregressive generation with temperature, top-k sampling, and incremental per-layer KV caching.
- **Persistence:** Versioned binary checkpoints and IndexedDB storage.
- **Evaluation:** Validation loss/perplexity and normalized phrase coverage for held-out questions, with phrase-boundary matching and macro/micro aggregation.

The existing `Trainer` WebGPU path uses the CPU-visible `Tensor` graph: matrix multiplication and selected forward kernels execute on WebGPU, while embeddings, residual/elementwise graph operations, several vector-Jacobian products, cross-entropy and canonical AdamW state remain host-resident. The separate `GpuAutogradGraph` API now records GPU-resident forward and backward operations for matrix multiplication, elementwise add/multiply, scaling, GELU, softmax, LayerNorm and scalar reductions. Transformer-level training integration is the next P9 step.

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

Open `http://localhost:8000/examples/webgpu-smoke.html`. The validation runs every WGSL kernel against the CPU reference, exercises concurrent pipeline creation and dispatch, checks a complete Transformer training step, reports adapter limits and timings, and verifies that all pooled buffers have been released before the device is destroyed.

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

corpus/
  train/         Training documents
  validation/    Validation documents
  test/          Held-out evaluation questions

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

## License

A license has not been selected yet.


## GPU-resident execution

For the full benchmark history and observed CPU/WebGPU results, see [docs/benchmarks.md](docs/benchmarks.md).

`WebGPUBackend` exposes an explicit GPU-resident API alongside the existing
`AsyncMathBackend` methods. The existing tensor/autograd path remains unchanged
and continues to use CPU-visible `Float32Array` values.

```ts
const backend = await WebGPUBackend.create();

const left = backend.createGpuTensor(new Float32Array([1, 2, 3, 4, 5, 6]), [2, 3]);
const right = backend.createGpuTensor(new Float32Array([1, 2, 3, 4, 5, 6]), [3, 2]);

const batch = backend.createCommandBatch();
const product = await batch.matmul(left, right);
const activated = await batch.gelu(product);
batch.commit();

const values = await backend.readGpuTensor(activated);

// GPU tensors own pooled device buffers. Dispose them when no longer needed.
await Promise.all([activated.dispose(), product.dispose(), left.dispose(), right.dispose()]);
await backend.dispose();
```

A command batch records dependent operations into one command encoder and
submits once at `commit()`. Inputs and outputs remain on the device; no
operation performs an implicit readback. `readGpuTensor()` is an explicit
synchronization/readback boundary. `GpuAutogradGraph` builds a reverse-mode graph
over these resident tensors and encodes its backward operations into the same
command batch. The browser smoke test compares its loss and gradients against
the CPU `Tensor` reference. GPU tensors are backend-affine and must not
be used with another backend. Disposing the backend aborts open batches and
releases outstanding GPU tensors.
