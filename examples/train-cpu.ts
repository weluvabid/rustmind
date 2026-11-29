import { readFile, writeFile } from 'node:fs/promises';
import { resolve } from 'node:path';
import { performance } from 'node:perf_hooks';
import { parseCorpusJsonl } from '../src/dataset/corpus.js';
import { TokenDataset } from '../src/dataset/token-dataset.js';
import { Transformer } from '../src/nn/transformer.js';
import { Trainer } from '../src/training/trainer.js';
import { encodeCheckpoint } from '../src/persistence/checkpoint.js';

const steps = Number(process.argv[2] ?? 250);
if (!Number.isSafeInteger(steps) || steps <= 0) {
  throw new RangeError('Training steps must be a positive safe integer');
}

const trainingText = await readFile(resolve('corpus/train/foundations.jsonl'), 'utf8');
const validationText = await readFile(resolve('corpus/validation/core-concepts.jsonl'), 'utf8');
const trainingDocuments = parseCorpusJsonl(trainingText);
const validationDocuments = parseCorpusJsonl(validationText);
const trainingDataset = new TokenDataset(
  trainingDocuments.map((document) => `${document.title}\n\n${document.content}`),
);
const validationDataset = new TokenDataset(
  validationDocuments.map((document) => `${document.title}\n\n${document.content}`),
);

const modelConfig = {
  vocabSize: 260,
  dModel: 32,
  numLayers: 2,
  numHeads: 4,
  contextLength: 64,
  ffnDim: 128,
  layerNormEpsilon: 1e-5,
} as const;
const trainerConfig = {
  batchSize: 2,
  sequenceLength: 48,
  optimizer: {
    learningRate: 1e-3,
    weightDecay: 0.01,
    maxGradientNorm: 1,
  },
  seed: 20261129,
} as const;

const model = new Transformer(modelConfig, 20261129);
const trainer = new Trainer(model, trainerConfig);
const validationBefore = trainer.evaluate(validationDataset, 8);
const recentLosses: number[] = [];
const started = performance.now();
const run = await trainer.train(trainingDataset, steps, {
  onStep: ({ step, loss, gradientNorm }) => {
    recentLosses.push(loss);
    if (recentLosses.length > 20) recentLosses.shift();
    if (step % 25 === 0 || step === steps) {
      process.stdout.write(`step=${step} loss=${loss.toFixed(4)} grad_norm=${gradientNorm.toFixed(4)}\n`);
    }
  },
});
const elapsedMilliseconds = performance.now() - started;
const validationAfter = trainer.evaluate(validationDataset, 8);
const checkpoint = encodeCheckpoint(model, trainer);
const report = {
  experiment: 'rust-async-cpu-training',
  environment: {
    node: process.version,
    platform: process.platform,
    architecture: process.arch,
  },
  seed: 20261129,
  model: {
    ...modelConfig,
    parameters: model.parameterCount,
  },
  trainer: trainerConfig,
  corpus: {
    trainingDocuments: trainingDocuments.length,
    validationDocuments: validationDocuments.length,
    trainingTokens: trainingDataset.length,
    validationTokens: validationDataset.length,
  },
  training: {
    completedSteps: run.completedSteps,
    elapsedMilliseconds,
    stepsPerSecond: run.completedSteps / (elapsedMilliseconds / 1000),
    meanLossLast20Steps: recentLosses.reduce((sum, value) => sum + value, 0) / recentLosses.length,
    lastStep: run.lastStep,
  },
  validationBefore,
  validationAfter,
  checkpointBytes: checkpoint.byteLength,
};

const outputPath = resolve('experiments/results/rust-async-cpu-training.json');
await writeFile(outputPath, `${JSON.stringify(report, null, 2)}\n`);
process.stdout.write(`${JSON.stringify({ ...report, resultFile: outputPath }, null, 2)}\n`);
