import { performance } from 'node:perf_hooks';
import { Random } from '../src/core/random.js';
import { Tensor } from '../src/tensor/tensor.js';
import { Transformer } from '../src/nn/transformer.js';
import { TokenDataset } from '../src/dataset/token-dataset.js';
import { Trainer } from '../src/training/trainer.js';

function percentile(values: readonly number[], quantile: number): number {
  const sorted = [...values].sort((left, right) => left - right);
  return sorted[Math.min(sorted.length - 1, Math.floor((sorted.length - 1) * quantile))]!;
}

async function main(): Promise<void> {
  const random = new Random(20261129);
  const left = Tensor.randn([128, 128], random);
  const right = Tensor.randn([128, 128], random);

  for (let index = 0; index < 5; index += 1) {
    left.matmul(right);
  }

  const matmulSamples: number[] = [];

  for (let index = 0; index < 20; index += 1) {
    const start = performance.now();
    left.matmul(right);
    matmulSamples.push(performance.now() - start);
  }

  const config = {
    vocabSize: 260,
    dModel: 32,
    numLayers: 2,
    numHeads: 4,
    contextLength: 64,
    ffnDim: 128,
    layerNormEpsilon: 1e-5,
  };
  const model = new Transformer(config, 20261129);
  const dataset = new TokenDataset([
    'A Future represents a computation that may not be complete.',
    'Poll Pending means the future cannot currently make progress.',
    'A Waker notifies an executor that a task may be polled again.',
  ]);
  const trainer = new Trainer(model, {
    batchSize: 2,
    sequenceLength: 32,
    optimizer: { learningRate: 1e-3, weightDecay: 0.01, maxGradientNorm: 1 },
    seed: 20261129,
  });
  const trainingStart = performance.now();
  const result = trainer.trainBatch(dataset.sampleBatch(2, 32, random));
  const trainingMilliseconds = performance.now() - trainingStart;

  const report = {
    runtime: process.version,
    platform: process.platform,
    architecture: process.arch,
    benchmark: 'rustmind-cpu-reference',
    seed: 20261129,
    matmul: {
      shape: '128x128 * 128x128',
      samples: matmulSamples.length,
      medianMilliseconds: percentile(matmulSamples, 0.5),
      p95Milliseconds: percentile(matmulSamples, 0.95),
    },
    training: {
      modelParameters: model.parameterCount,
      batchSize: 2,
      sequenceLength: 32,
      loss: result.loss,
      gradientNorm: result.gradientNorm,
      milliseconds: trainingMilliseconds,
      tokensPerSecond: (2 * 32) / (trainingMilliseconds / 1000),
    },
  };

  process.stdout.write(`${JSON.stringify(report, null, 2)}\n`);
}

await main();
