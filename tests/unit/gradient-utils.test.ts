import assert from 'node:assert/strict';
import test from 'node:test';
import { Tensor } from '../../src/tensor/tensor.js';
import {
  calculateGradientClipScale,
  summarizeGradients,
  validateMomentShape,
  validateUniqueNames,
} from '../../src/optim/gradient-utils.js';

function parameter(name: string, values: number[], gradient?: Float32Array) {
  const tensor = new Tensor(values, [values.length], { requiresGrad: true });
  if (gradient !== undefined) tensor.grad = gradient;
  return { name, tensor };
}

test('summarizeGradients collects active gradients and computes one global norm', () => {
  const entries = [
    parameter('first', [1], Float32Array.of(3)),
    parameter('unused', [2]),
    parameter('second', [4], Float32Array.of(4)),
  ];
  const result = summarizeGradients(entries);
  assert.equal(result.gradientNorm, 5);
  assert.equal(result.totalSize, 2);
  assert.deepEqual(
    result.active.map(({ name }) => name),
    ['first', 'second'],
  );
});

test('summarizeGradients rejects malformed and non-finite gradients', () => {
  const malformed = parameter('bad-shape', [1, 2], Float32Array.of(1));
  assert.throws(() => summarizeGradients([malformed]), /shape mismatch/);

  const nonFinite = parameter('bad-value', [1], Float32Array.of(Number.NaN));
  assert.throws(() => summarizeGradients([nonFinite]), /non-finite gradient/i);
});

test('summarizeGradients preserves finite norms above the Float32 range and rejects missing gradients', () => {
  const huge = parameter('huge', [1, 1], Float32Array.of(3e38, 3e38));
  const result = summarizeGradients([huge]);
  assert.ok(Number.isFinite(result.gradientNorm));
  assert.ok(result.gradientNorm > 3.4e38);
  assert.throws(() => summarizeGradients([parameter('empty', [1])]), /no parameter gradients/);
});

test('optimizer gradient helpers validate names, clipping and moment shapes', () => {
  const first = parameter('same', [1], Float32Array.of(1));
  const second = parameter('same', [2], Float32Array.of(2));
  assert.throws(() => validateUniqueNames([first, second]), /duplicate optimizer parameter name/i);
  assert.equal(calculateGradientClipScale(0.5, 1), 1);
  assert.equal(calculateGradientClipScale(2, 1), 1 / (2 + Number.EPSILON));
  assert.throws(() => calculateGradientClipScale(Number.NaN, 1), /finite and non-negative/);
  assert.throws(
    () => validateMomentShape('weight', 2, Float32Array.of(0), Float32Array.of(0, 0)),
    /optimizer state shape mismatch/i,
  );
});
