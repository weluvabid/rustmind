import assert from 'node:assert/strict';
import test from 'node:test';
import { decodeCheckpoint, encodeCheckpoint } from '../../src/persistence/checkpoint.js';
import { Transformer } from '../../src/nn/transformer.js';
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
