import assert from 'node:assert/strict';
import test from 'node:test';
import { decodeCheckpoint, encodeCheckpoint, restoreCheckpoint } from '../../src/persistence/checkpoint.js';
import { Transformer } from '../../src/nn/transformer.js';
import { TokenDataset } from '../../src/dataset/token-dataset.js';
import { Trainer } from '../../src/training/trainer.js';

const config = {
  vocabSize: 260,
  dModel: 8,
  numLayers: 1,
  numHeads: 2,
  contextLength: 8,
  ffnDim: 16,
  layerNormEpsilon: 1e-5,
};

test('checkpoint format rejects invalid magic and truncated payloads', () => {
  const model = new Transformer(config, 1);
  const trainer = new Trainer(model, {
    batchSize: 1,
    sequenceLength: 4,
    optimizer: { learningRate: 0.001 },
  });
  const checkpoint = encodeCheckpoint(model, trainer);
  const invalidMagic = checkpoint.slice();
  invalidMagic[0] = 0;

  assert.throws(() => decodeCheckpoint(invalidMagic), /magic/);
  assert.throws(() => decodeCheckpoint(checkpoint.subarray(0, checkpoint.length - 1)), /payload size/);
});

test('checkpoint restore resumes training deterministically', async () => {
  const training = new TokenDataset([
    'A future represents asynchronous computation.',
    'An executor polls futures and schedules ready tasks.',
    'A waker notifies the executor when a task may progress.',
  ]);
  const createModel = (seed: number) => new Transformer(config, seed);
  const createTrainer = (model: Transformer, seed: number) =>
    new Trainer(model, {
      batchSize: 1,
      sequenceLength: 4,
      optimizer: { learningRate: 0.001, weightDecay: 0.01, maxGradientNorm: 1 },
      seed,
    });

  const uninterruptedModel = createModel(17);
  const uninterruptedTrainer = createTrainer(uninterruptedModel, 29);
  await uninterruptedTrainer.train(training, 5);
  const checkpoint = decodeCheckpoint(encodeCheckpoint(uninterruptedModel, uninterruptedTrainer));
  await uninterruptedTrainer.train(training, 5);

  const resumedModel = createModel(999);
  const resumedTrainer = createTrainer(resumedModel, 999);
  restoreCheckpoint(checkpoint, resumedModel, resumedTrainer);
  await resumedTrainer.train(training, 5);

  assert.equal(resumedTrainer.getState().step, 10);
  assert.deepEqual(resumedModel.getParameterState(), uninterruptedModel.getParameterState());
  assert.deepEqual(resumedTrainer.getState(), uninterruptedTrainer.getState());
});

test('validation uses stable batches without advancing training state', () => {
  const model = new Transformer(config, 31);
  const trainer = new Trainer(model, {
    batchSize: 1,
    sequenceLength: 4,
    optimizer: { learningRate: 0.001 },
    seed: 37,
  });
  const validation = new TokenDataset([
    'Pending futures wait for a wake notification.',
    'Ready futures return their completed output.',
  ]);
  const before = trainer.getState();
  const first = trainer.evaluate(validation, 3);
  const second = trainer.evaluate(validation, 3);

  assert.deepEqual(second, first);
  assert.deepEqual(trainer.getState(), before);
});
