import { readFile } from 'node:fs/promises';
import { resolve } from 'node:path';
import { parseCorpusJsonl } from '../src/dataset/corpus.js';
import { TokenDataset } from '../src/dataset/token-dataset.js';
import { Transformer } from '../src/nn/transformer.js';
import { Trainer } from '../src/training/trainer.js';
import { encodeCheckpoint } from '../src/persistence/checkpoint.js';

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

const model = new Transformer({
  vocabSize: 260,
  dModel: 32,
  numLayers: 2,
  numHeads: 4,
  contextLength: 64,
  ffnDim: 128,
  layerNormEpsilon: 1e-5,
}, 20261129);
const trainer = new Trainer(model, {
  batchSize: 2,
  sequenceLength: 48,
  optimizer: {
    learningRate: 1e-3,
    weightDecay: 0.01,
    maxGradientNorm: 1,
  },
  seed: 20261129,
});

const before = trainer.evaluate(validationDataset, 2);
const run = await trainer.train(trainingDataset, 25, {
  onStep: ({ step, loss, gradientNorm }) => {
    if (step % 5 === 0) {
      process.stdout.write(`step=${step} loss=${loss.toFixed(4)} grad_norm=${gradientNorm.toFixed(4)}\n`);
    }
  },
});
const after = trainer.evaluate(validationDataset, 2);
const checkpoint = encodeCheckpoint(model, trainer);

process.stdout.write(`${JSON.stringify({
  modelParameters: model.parameterCount,
  trainingTokens: trainingDataset.length,
  validationTokens: validationDataset.length,
  run,
  validationBefore: before,
  validationAfter: after,
  checkpointBytes: checkpoint.byteLength,
}, null, 2)}\n`);
