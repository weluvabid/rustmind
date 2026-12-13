# RustMind benchmarks

RustMind's CPU and WebGPU paths were benchmarked in Chrome on a Mac Studio M4 Max. The results below cover Transformer training, autoregressive generation, KV-cached inference, numerical agreement and GPU buffer usage.

## Test environment

| Item                     | Configuration                         |
| ------------------------ | ------------------------------------- |
| Machine                  | Mac Studio M4 Max                     |
| Browser                  | Chrome 160 on macOS                   |
| WebGPU adapter           | Apple Metal 3                         |
| Reported logical threads | 14                                    |
| Random seed              | `20261129`                            |
| Warm-up                  | 3 samples                             |
| Measured samples         | 20 per profile                        |
| Timing                   | `performance.now()` host elapsed time |

CPU and GPU training runs alternated execution order. Reference and cached inference runs also alternated order. All 20 measured samples were retained. Values in the tables are medians unless stated otherwise.

## Training performance

The training benchmark covers three model sizes, batch sizes from 1 to 8, and sequence lengths from 16 to 256 tokens.

| Model  | Parameters | Width | Layers | Heads | Feed-forward width |
| ------ | ---------: | ----: | -----: | ----: | -----------------: |
| Small  |     50,176 |    32 |      2 |     4 |                128 |
| Medium |    249,472 |    64 |      4 |     4 |                256 |
| Large  |  1,288,704 |   128 |      6 |     4 |                512 |

### Batch-size scaling

Small model, sequence length 64. Each step processes `batch size × 64` tokens.

| Batch size | CPU step | WebGPU step | CPU tokens/s | WebGPU tokens/s |
| ---------: | -------: | ----------: | -----------: | --------------: |
|          1 |  34.0 ms |     40.4 ms |        1,882 |           1,584 |
|          2 |  65.5 ms |     57.3 ms |        1,954 |           2,234 |
|          4 | 129.4 ms |     91.8 ms |        1,978 |           2,789 |
|          8 | 256.2 ms |    161.7 ms |        1,998 |           3,166 |

At batch size 8, the WebGPU path completes a training step in 161.7 ms compared with 256.2 ms on CPU, with throughput increasing from 1,998 to 3,166 tokens/s.

### Sequence-length scaling

Small model, batch size 1.

| Sequence length | CPU step | WebGPU step | CPU tokens/s | WebGPU tokens/s |
| --------------: | -------: | ----------: | -----------: | --------------: |
|              16 |   8.0 ms |     23.9 ms |        2,000 |             669 |
|              64 |  33.6 ms |     37.8 ms |        1,905 |           1,693 |
|             128 |  84.2 ms |     72.1 ms |        1,520 |           1,775 |
|             256 | 246.0 ms |    185.9 ms |        1,041 |           1,377 |

### Model-size scaling

Batch size 1, sequence length 64.

| Model  | CPU step | WebGPU step | CPU tokens/s | WebGPU tokens/s |
| ------ | -------: | ----------: | -----------: | --------------: |
| Small  |  34.0 ms |     40.4 ms |        1,882 |           1,584 |
| Medium | 157.6 ms |    101.1 ms |          406 |             633 |
| Large  | 731.9 ms |    242.7 ms |           87 |             264 |

For the 1.29-million-parameter model, the WebGPU training step takes 242.7 ms versus 731.9 ms on CPU, approximately 3.0× faster for this workload.

## Inference performance

The inference suite compares full-context reference generation with GPU-resident KV-cached generation. Each profile uses a 16-token generation and 20 measured samples.

### Prompt-length scaling

Small model, 50,176 parameters.

| Prompt length | Full-context reference | GPU-resident KV cache | Speedup |
| ------------: | ---------------------: | --------------------: | ------: |
|     16 tokens |               188.8 ms |               23.5 ms |   8.03× |
|     64 tokens |               367.3 ms |               24.5 ms |  14.99× |
|    128 tokens |               772.8 ms |               25.8 ms |  29.95× |
|    256 tokens |             2,151.1 ms |               26.3 ms |  81.79× |

For a 256-token prompt, cached generation takes 26.3 ms compared with 2,151.1 ms for full-context generation.

### Model-size scaling

32-token prompt, 16 generated tokens.

| Model  | Parameters | Full-context reference | GPU-resident KV cache | Speedup |
| ------ | ---------: | ---------------------: | --------------------: | ------: |
| Small  |     50,176 |               239.4 ms |               24.3 ms |   9.85× |
| Medium |    249,472 |               564.2 ms |               48.1 ms |  11.73× |
| Large  |  1,288,704 |             1,263.5 ms |               85.5 ms |  14.78× |

Generated token IDs matched exactly between reference and cached generation in all seven inference profiles.

## Numerical and memory results

- All 7 inference profiles completed and produced exact reference/cached token matches.
- All training profiles produced finite loss and gradient-norm metrics.
- CPU and WebGPU training loss and gradient norms closely matched across the small and medium workloads. The large-model profile recorded CPU loss 3.0601 and WebGPU loss 3.0547.
- No GPU buffer leases remained outstanding after the benchmark suite.
- Peak leased buffer-pool memory was 11.62 MB; 87.10 MB remained cached in the pool after the run.

## Corpus training run

The historical seeded CPU experiment trained the 35,840-parameter model for 250 steps on the original Rust async corpus snapshot. Evaluation uses the same deterministic validation windows before and after training.

| Metric                             |          Result |
| ---------------------------------- | --------------: |
| Seed                               |      `20261129` |
| Training / validation documents    |          28 / 8 |
| Training / validation tokens       |  15,150 / 4,513 |
| Held-out questions                 |              10 |
| Training steps                     |             250 |
| Elapsed time                       |         15.01 s |
| Throughput                         |   16.65 steps/s |
| Mean training loss, final 20 steps |          3.0312 |
| Validation loss                    | 5.6129 → 2.9903 |
| Validation perplexity              |  273.95 → 19.89 |
| Checkpoint size                    |   436,582 bytes |

This run used the 28-document training and 8-document validation snapshot available at the time, with 10 held-out questions. Its configuration and complete metrics are stored in `experiments/results/rust-async-cpu-training.json`; reproduce the run with `pnpm experiment:cpu -- 250`.

## Device-resident WebGPU training

The browser profile suite reports a separate `deviceTraining` matrix for the small, medium and large models. Each profile includes per-step latency, throughput, loss, gradient norm, optimizer step count, persistent parameter and AdamW-state bytes, scalar readback bytes, gradient readback bytes, optimizer dispatch count and gradient-norm reduction workgroups. The training path keeps parameter, gradient and optimizer tensors on the device between steps; it reads back the loss and global gradient norm scalars per step and synchronizes model and optimizer state at the run boundary.

## Earlier CPU reference measurements

These measurements were collected separately from the Mac Studio browser suite, using Node.js 22.16.0 on Linux x64.

| Workload                 | Configuration                           |                        Result |
| ------------------------ | --------------------------------------- | ----------------------------: |
| Matrix multiplication    | 128 × 128 by 128 × 128; 20 samples      | 4.640 ms median; 5.214 ms p95 |
| Training step            | 35,840 parameters; batch 2; sequence 32 |   165.717 ms; 386.20 tokens/s |
| CPU KV-cached generation | 22-token prompt; 32 generated tokens    |  23.170 ms; 1,381.09 tokens/s |
| Full-context generation  | Same workload                           |   167.748 ms; 190.76 tokens/s |

The CPU KV cache was 7.24× faster than full-context generation for that workload.
