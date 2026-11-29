import assert from 'node:assert/strict';
import test from 'node:test';
import { Transformer } from '../../src/nn/transformer.js';
import { TokenDataset } from '../../src/dataset/token-dataset.js';
import { Trainer } from '../../src/training/trainer.js';
import { Generator } from '../../src/inference/generator.js';
import { encodeCheckpoint, decodeCheckpoint, restoreCheckpoint } from '../../src/persistence/checkpoint.js';

const tinyConfig = {
  vocabSize: 260,
  dModel: 8,
  numLayers: 1,
  numHeads: 2,
  contextLength: 16,
  ffnDim: 16,
  layerNormEpsilon: 1e-5,
};

test('causal attention prevents future tokens from changing earlier logits', () => {
  const model = new Transformer(tinyConfig, 42);
  const first = model.forward(Int32Array.of(256, 97, 98), { batchSize: 1, sequenceLength: 3 });
  const second = model.forward(Int32Array.of(256, 97, 99), { batchSize: 1, sequenceLength: 3 });

  const vocabularySize = tinyConfig.vocabSize;

  for (let token = 0; token < 2; token += 1) {
    for (let vocabulary = 0; vocabulary < vocabularySize; vocabulary += 1) {
      assert.ok(Math.abs(
        first.data[token * vocabularySize + vocabulary]!
          - second.data[token * vocabularySize + vocabulary]!,
      ) < 1e-5);
    }
  }
});

test('tiny Transformer trains, generates and restores a checkpoint', async () => {
  const model = new Transformer(tinyConfig, 7);
  const dataset = new TokenDataset([
    'A Future is a value representing an asynchronous computation.',
    'Poll::Pending means the future is not ready yet.',
    'A Waker notifies an executor that a task may make progress.',
  ]);
  const trainer = new Trainer(model, {
    batchSize: 2,
    sequenceLength: 8,
    optimizer: { learningRate: 0.01, weightDecay: 0, maxGradientNorm: 1 },
    seed: 11,
  });
  const batch = dataset.sampleBatch(2, 8, trainer.random);
  const losses: number[] = [];

  for (let step = 0; step < 8; step += 1) {
    losses.push(trainer.trainBatch(batch).loss);
  }

  assert.ok(losses[losses.length - 1]! < losses[0]!);

  const bytes = encodeCheckpoint(model, trainer);
  const decoded = decodeCheckpoint(bytes);
  const restoredModel = new Transformer(tinyConfig, 999);
  const restoredTrainer = new Trainer(restoredModel, {
    batchSize: 2,
    sequenceLength: 8,
    optimizer: { learningRate: 0.01, weightDecay: 0, maxGradientNorm: 1 },
    seed: 22,
  });
  restoreCheckpoint(decoded, restoredModel, restoredTrainer);

  assert.equal(restoredTrainer.getState().step, trainer.getState().step);
  assert.deepEqual(
    [...restoredModel.parameters[0]!.tensor.data],
    [...model.parameters[0]!.tensor.data],
  );

  const generator = new Generator(restoredModel);
  const generated = generator.generate('A Future', {
    maxNewTokens: 4,
    temperature: 0,
  });
  assert.equal(generated.generatedTokens, 4);
  assert.ok(generated.text.startsWith('A Future'));
});

test('evaluation does not perturb the training sampler sequence', () => {
  const model = new Transformer(tinyConfig, 123);
  const trainer = new Trainer(model, {
    batchSize: 1,
    sequenceLength: 4,
    optimizer: { learningRate: 0.001, weightDecay: 0 },
    seed: 77,
  });
  const dataset = new TokenDataset(['A future can return Pending until it is ready.']);
  const before = trainer.getState().randomState;

  trainer.evaluate(dataset, 2);

  assert.equal(trainer.getState().randomState, before);
});

test('training loop yields and stops at an abort boundary without retaining all step results', async () => {
  const model = new Transformer(tinyConfig, 321);
  const trainer = new Trainer(model, {
    batchSize: 1,
    sequenceLength: 4,
    optimizer: { learningRate: 0.001, weightDecay: 0 },
    seed: 55,
  });
  const dataset = new TokenDataset(['A Future is polled by an executor.']);
  const controller = new AbortController();
  let callbacks = 0;
  const result = await trainer.train(dataset, 20, {
    signal: controller.signal,
    onStep: () => {
      callbacks += 1;
      if (callbacks === 2) {
        controller.abort();
      }
    },
  });

  assert.equal(result.completedSteps, 2);
  assert.equal(result.stopped, true);
  assert.equal(result.lastStep?.step, 2);
});
