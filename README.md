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
- **Corpus:** JSONL parsing, schema validation, source provenance and separate training, validation and test splits.
- **Tensor engine:** Contiguous Float32 storage, broadcasting, matrix multiplication, batched matrix multiplication, reshape, permutation, embedding lookup and reductions.
- **Autograd:** Dynamic computation graph, reverse-mode differentiation and gradient accumulation.
- **Transformer:** Token and position embeddings, causal multi-head attention, feed-forward blocks, GELU, residual connections and tied embeddings.
- **Training:** Deterministic batches, next-token cross-entropy, gradient clipping, AdamW and learning-rate scheduling.
- **WebGPU:** Tiled and batched matrix multiplication, softmax, GELU, LayerNorm and AdamW WGSL kernels.
- **Inference:** CPU and asynchronous WebGPU autoregressive generation with temperature and top-k sampling.
- **Persistence:** Versioned binary checkpoints and IndexedDB storage.
- **Evaluation:** Validation loss/perplexity and expected-concept coverage for held-out questions.

The WebGPU training path uses GPU matrix multiplication in forward and backward passes, selected forward kernels and packed AdamW updates. Embedding lookup, residual and elementwise graph operations, selected vector-Jacobian products, and cross-entropy execute on the CPU. GPU primitives currently use explicit input uploads and result readback.

## Requirements

- Node.js 26.13.0 (`.node-version`)
- pnpm 12.x
- A WebGPU-capable browser for GPU examples

## Install and verify

```bash
pnpm install
pnpm check
pnpm build
```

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

Open `http://localhost:8000/examples/webgpu-smoke.html`. The page compares WebGPU kernel results with the CPU tensor implementation and releases the device when the test completes.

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
docs/             Architecture, mathematics and implementation notes
```

## Design decisions

- Model parameters are initialized locally from a deterministic seed.
- The Transformer, autograd, optimizer and training loop are implemented in RustMind.
- `ml-matrix` is used as an independent CPU reference in numerical tests.
- CPU tensor operations provide the reference implementation.
- WebGPU kernels provide GPU execution for the implemented operations.
- The core library has no UI-framework dependency. A browser demo can consume it through the library API.

## Documentation

- [Architecture](docs/architecture/overview.md)
- [Mathematics and tensor semantics](docs/mathematics/tensors-and-autograd.md)
- [GPU execution](docs/implementation/gpu-execution.md)
- [Training and evaluation](docs/implementation/training-and-evaluation.md)
- [Evaluation methodology](docs/implementation/evaluation.md)
- [Execution progress](docs/execution/progress.md)

## License

A license has not been selected yet.
