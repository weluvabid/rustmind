# RustMind benchmark record

This file records the measurements collected during RustMind development through P8.1. It is an observation log: each result is tied to its workload, runtime and benchmark run. New measurements should be appended with the exact model configuration, prompt/batch/sequence sizes, sample count, seed, browser/runtime and GPU adapter.

## Benchmark environment and method

### Target browser/GPU runs

The browser profile runs were collected on the Mac Studio M4 Max using Chrome 160 on macOS, with an Apple Metal 3 WebGPU adapter. The browser reported 14 logical hardware threads, a 256 MiB `maxBufferSize`, 128 MiB `maxStorageBufferBindingSize`, 65,535 maximum compute workgroups per dimension and 256 maximum invocations per workgroup.

The P6.3+ profile suite uses seed `20261129`, three warm-up samples and 20 measured samples. CPU/GPU training order alternates; reference/cached inference order alternates. No samples are discarded. Timing uses `performance.now()` host elapsed time, with separate event accounting for upload calls/bytes, queue submissions, readback copies, `mapAsync` waits and optional GPU timestamps. Event duration samples use a bounded deterministic reservoir; total event counts and byte totals are exact.

### Container CPU runs

The early CPU reference run used Node v22.16.0 on Linux x64 in an isolated container. It is recorded separately from Mac Studio browser measurements.

## 1. CPU reference baseline

Artifact: `experiments/results/container-cpu-baseline.json`

| Workload | Configuration | Observed result |
|---|---|---:|
| Matrix multiplication | 128 × 128 multiplied by 128 × 128; 20 measured samples | 4.640 ms median; 5.214 ms p95 |
| Training step | 35,840 parameters; batch 2; sequence 32 | 165.717 ms; 386.20 tokens/s |

Training loss was 5.59865 and gradient norm was 1.98323. The run used five matmul warm-ups and measured one training step. This established a runnable CPU reference before target-browser GPU profiling.

## 2. CPU training smoke experiment

Artifact: `experiments/results/rust-async-training-smoke.json`

| Item | Observed result |
|---|---:|
| Seed | 20261129 |
| Model | 35,840 parameters |
| Training / validation tokens | 6,125 / 854 |
| Training steps | 25 |
| Last training loss | 4.59561 |
| Validation loss | 5.59065 → 4.47131 |
| Validation perplexity | 267.91 → 87.47 |
| Checkpoint size | 436,581 bytes |

The 25-step CPU run reduced validation loss by 1.11934 and validation perplexity by about 67.4%. It showed that the CPU reference training loop could optimize the Rust async corpus and save/restore a checkpoint.

## 3. P1/P2 numerical and training correctness

The numerical work added finite-difference gradient checks for tensor operations and Transformer parameters, an independent two-step AdamW reference, gradient clipping checks, checkpoint restoration checks, failure-atomicity checks and a fixed-batch tiny-corpus overfit test.

The checkpoint/resume experiment compared uninterrupted training with save/restore/resume training. Model parameters, optimizer moments, optimizer step and sampler/RNG state matched exactly after continuation. The test suite reached 63 passing tests during the P5/P6 sequence; the suite was expanded further afterward.

## 4. P3 actual WebGPU hardware validation

Artifact lineage: `rustmind-p3.patch`, `examples/webgpu-smoke.ts`, subsequent P3 smoke reports.

The browser smoke suite validated concurrent first-use pipeline creation, odd-dimension tiled matmul, batched matmul, softmax and LayerNorm boundary widths, GELU workgroups, two-step AdamW, concurrent dispatch/pipeline reuse, Transformer forward/training and incremental KV-cache generation.

Observed on Apple Metal 3:

| Check / operation | Observed time or result |
|---|---:|
| Concurrent first-use pipeline activity | 7 ms |
| Odd-dimension matmul | 0.7 ms |
| Batched matmul | 0.4 ms |
| Concurrent matmul | 0.5 ms |
| Transformer GPU training step | 8.7 ms |
| Transformer reference generation | 14.4 ms |
| Transformer cached generation | 98.1 ms |
| CPU/GPU forward maximum absolute error | 4.5635 × 10⁻⁸ |
| GPU training loss / gradient norm | 5.55693 / 1.91696 |
| Outstanding buffer leases after smoke | 0 |

At this point the incremental WebGPU KV-cache generation was correct but slower than reference generation. This later drove the GPU-resident inference work.

## 5. P5 CPU cached-inference and CPU execution benchmark

Artifact: P5 benchmark output captured during the CPU inference implementation work.

Inference workload: 22 prompt tokens and 32 generated tokens, three measured samples.

| Path | Median latency | Throughput |
|---|---:|---:|
| Full-context reference | 167.748 ms | 190.76 tokens/s |
| CPU KV-cached generation | 23.170 ms | 1,381.09 tokens/s |

The CPU KV cache was 7.24× faster for this workload.

The accompanying CPU optimization comparison recorded:

| Workload | Before | After |
|---|---:|---:|
| CPU matmul median | 1.700 ms | 1.510 ms |
| CPU training-step median | 46.868 ms | 40.431 ms |
| CPU training throughput | 1,365.54 tokens/s | 1,582.96 tokens/s |

These are earlier CPU-only measurements and are separate from the later 20-sample browser profile matrix.

## 6. P6 profiling suite and P7 inference correctness

The profiling suite expanded to cover four prompt lengths (16, 64, 128 and 256 tokens), three model sizes (small, medium and large), four batch sizes (1, 2, 4 and 8), four sequence lengths (16, 64, 128 and 256), plus training model scaling.

The model profiles used:

| Model | dModel | Layers | Heads | FFN | Parameters in profile |
|---|---:|---:|---:|---:|---:|
| Small | 32 | 2 | 4 | 128 | 50,176 |
| Medium | 64 | 4 | 4 | 256 | 249,472 |
| Large | 128 | 6 | 4 | 512 | 1,288,704 |

An earlier report had six of seven inference profiles pass; `sequence-64`, measured sample 2, diverged between reference and cached token generation. After the P7.2 profiler and inference correction work, the next full run reported all seven profiles passing: sequence-16/64/128/256 and model-small/medium/large. Exact generated-token IDs matched for reference and cached generation; training metrics were finite and no GPU buffer leases remained outstanding.

## 7. P8 GPU-resident inference and fixed-capacity KV storage

Artifact: `rustmind-complete-profile(3).json`.

This run measured seven inference profiles with 20 samples each, plus ten training workloads. The new cached path uploaded model weights and embeddings once, encoded prefill/decode operations into device command batches, kept KV tensors resident and read back final logits.

### Inference by prompt length

Small model, 16 generated tokens:

| Prompt tokens | Full-context reference | GPU-resident cached | Speedup |
|---:|---:|---:|---:|
| 16 | 189.4 ms | 22.6 ms | 8.38× |
| 64 | 363.6 ms | 23.0 ms | 15.81× |
| 128 | 771.0 ms | 23.3 ms | 33.09× |
| 256 | 2,239.0 ms | 23.7 ms | 94.47× |

GPU-resident small-model prefill measured 2.6–2.9 ms across those prompt lengths. Steady-state single-token decode measured approximately 1.4 ms.

### Inference by model size

32-token prompt, 16 generated tokens:

| Model | Reference | GPU-resident cached | Speedup |
|---|---:|---:|---:|
| Small | 233.5 ms | 23.0 ms | 10.15× |
| Medium | 563.9 ms | 45.5 ms | 12.39× |
| Large | 1,241.4 ms | 81.7 ms | 15.19× |

The cached implementation's latency scaled with model size, while prompt-length growth had little impact on the 16-token small-model generation time.

### Training before P8.1 AdamW routing

Large model, batch 1, sequence 64:

| Stage | CPU | GPU |
|---|---:|---:|
| Forward | 196.7 ms | 114.4 ms |
| Backward | 498.6 ms | 91.9 ms |
| AdamW update | 28.3 ms | 60.5 ms |
| Total step | 724.0 ms | 266.9 ms |

GPU training took 2.71× less time for this large-model workload. AdamW's GPU path was slower than the CPU update because parameters, gradients and canonical optimizer moments were still host-resident.

### KV-cache and memory observations

The sequence-256 report estimated about 15.99× fewer QKV token positions and attention-score elements on the cached path than the full-context reference. The profiler recorded no outstanding buffer leases, 15.46 MB peak leased buffer-pool memory and 106.16 MB retained in the buffer pool after the run.

## 8. P8.1 host-resident AdamW path

Artifact: `rustmind-complete-profile(4).json`, captured after applying P8.1 and the profiler type fix.

All seven inference profiles and all ten training profiles passed. Reference/cached generated token IDs matched exactly. Training losses and gradient norms were finite. No GPU buffer leases remained outstanding.

### Optimizer update change

| Model | P8 GPU AdamW update | P8.1 host AdamW update | Reduction |
|---|---:|---:|---:|
| Small | 3.0 ms | 1.0 ms | 66.7% |
| Medium | 14.0 ms | 5.4 ms | 61.4% |
| Large | 60.5 ms | 27.5 ms | 54.5% |

The P8.1 backend reported `optimizerUpdateLocation: host`. Training now uses the CPU AdamW implementation because weights and gradients are still CPU `Float32Array`s. This removed the redundant GPU optimizer upload/dispatch/readback path.

### Training after P8.1

All values are medians from 20 samples; throughput is tokens/second.

| Workload | CPU step | GPU step | CPU tokens/s | GPU tokens/s |
|---|---:|---:|---:|---:|
| Batch 1, sequence 64 | 34.2 ms | 37.9 ms | 1,871 | 1,689 |
| Batch 2, sequence 64 | 66.1 ms | 56.0 ms | 1,936 | 2,286 |
| Batch 4, sequence 64 | 129.8 ms | 91.3 ms | 1,972 | 2,804 |
| Batch 8, sequence 64 | 258.2 ms | 162.1 ms | 1,983 | 3,159 |
| Batch 1, sequence 16 | 8.1 ms | 23.9 ms | 1,975 | 669 |
| Batch 1, sequence 64 | 34.0 ms | 38.3 ms | 1,882 | 1,671 |
| Batch 1, sequence 128 | 84.9 ms | 71.4 ms | 1,508 | 1,793 |
| Batch 1, sequence 256 | 247.5 ms | 190.8 ms | 1,034 | 1,342 |
| Medium model, batch 1, sequence 64 | 158.4 ms | 94.3 ms | 404 | 679 |
| Large model, batch 1, sequence 64 | 733.6 ms | 234.9 ms | 87 | 272 |

The large-model GPU step fell from 266.9 ms in P8 to 234.9 ms in P8.1, a 12.0% improvement. The GPU/CPU speed ratio for that workload improved from 2.71× to 3.12×. Batch sizes 2–8, sequences 128–256 and medium/large models favoured GPU. Small batch-1 workloads at sequences 16 and 64 favoured CPU.

### Inference remained stable after P8.1

| Profile | Reference | GPU-resident cached | Speedup |
|---|---:|---:|---:|
| Prompt 16 | 189.6 ms | 22.9 ms | 8.28× |
| Prompt 64 | 381.9 ms | 23.0 ms | 16.60× |
| Prompt 128 | 805.8 ms | 23.4 ms | 34.44× |
| Prompt 256 | 2,298.7 ms | 23.4 ms | 98.24× |
| Small model | 233.8 ms | 22.9 ms | 10.21× |
| Medium model | 570.1 ms | 45.8 ms | 12.45× |
| Large model | 1,268.4 ms | 83.1 ms | 15.26× |

The sequence-256 cached path used 2.8 ms median GPU-resident prefill and 1.4 ms median single-token decode. Exact token match remained true across all seven profiles.

The P8.1 buffer-pool report recorded zero outstanding leases, 11.62 MB peak leased bytes and 87.10 MB cached bytes after profiling.

## 9. P9 device-resident autograd and Transformer training

### P9.1 autograd primitives

P9 adds `GpuAutogradGraph` alongside the CPU `Tensor` engine. Its primitive graph covers matrix multiplication, elementwise addition/multiplication, scaling, GELU, softmax, LayerNorm, scalar reduction and reverse-mode gradient accumulation. Forward activations and gradients are stored in GPU buffers and encoded into a command batch.

The browser smoke test compares the loss and gradients for a matrix-multiply → GELU → LayerNorm objective against the CPU tensor reference.

### P9.2 complete Transformer graph integration

The training graph now covers the complete decoder-only Transformer:

- Token and position embedding lookup, including backward scatter/reduction into the tied embedding table.
- Pre-LayerNorm attention and feed-forward blocks.
- QKV projection, causal multi-head attention, head merge and attention output projection.
- GELU feed-forward projection and residual connections.
- Final LayerNorm, tied output projection and stable cross-entropy.
- Backward gradients for every named model parameter, including the shared token embedding.

`Trainer.trainBatchWebGPU()` selects this graph when the backend exposes the GPU autograd interface. Each step uploads the current model parameters, performs forward and backward operations in the GPU command batch, then reads back the final parameter gradients. The existing CPU `AdamW` remains the canonical optimizer and checkpoint state; it applies updates to the host model parameters, which are uploaded for the next step. The earlier async-operation training path remains available for non-WebGPU backends.

The browser smoke suite compares GPU and CPU loss and every named parameter gradient for batch sizes 1 and 2. The full profile suite delegates GPU tensor creation, command-batch creation and readback through its profiling backend so its batch-size matrix exercises this training path.

### P9.2 local verification

| Check | Result |
|---|---:|
| TypeScript strict check | Passed |
| Existing automated test suite | 77 / 77 passed |
| Browser smoke coverage added | Full Transformer loss/gradient parity at batch sizes 1 and 2 |
| Hardware benchmark | Awaiting the next Mac Studio browser run |

The next profile should record full GPU-graph training-step latency, parameter-gradient readback bytes/calls, loss and per-parameter gradient maximum absolute error, and buffer leases after the run. Keep the same seed, warm-up count, measured-sample count, model scaling and batch/sequence matrix so the P9 result can be compared with P8.1.
