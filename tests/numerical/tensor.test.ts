import assert from 'node:assert/strict';
import test from 'node:test';
import { Matrix } from 'ml-matrix';
import { Tensor, crossEntropy, layerNorm, softmax } from '../../src/tensor/tensor.js';

function close(actual: number, expected: number, tolerance = 1e-4): void {
  assert.ok(
    Math.abs(actual - expected) <= tolerance,
    `Expected ${actual} to be within ${tolerance} of ${expected}`,
  );
}

test('matmul agrees with ml-matrix reference', () => {
  const leftValues = Float32Array.from([1, 2, 3, 4, 5, 6]);
  const rightValues = Float32Array.from([7, 8, 9, 10, 11, 12]);
  const left = new Tensor(leftValues, [2, 3]);
  const right = new Tensor(rightValues, [3, 2]);
  const actual = left.matmul(right);
  const expected = new Matrix([
    [1, 2, 3],
    [4, 5, 6],
  ]).mmul(
    new Matrix([
      [7, 8],
      [9, 10],
      [11, 12],
    ]),
  );

  for (let index = 0; index < actual.size; index += 1) {
    close(actual.data[index]!, expected.get(Math.floor(index / 2), index % 2));
  }
});

test('broadcast addition accumulates gradients into broadcast dimensions', () => {
  const input = new Tensor([1, 2, 3, 4, 5, 6], [2, 3], { requiresGrad: true });
  const bias = new Tensor([0.1, 0.2, 0.3], [3], { requiresGrad: true });
  input.add(bias).sum().backward();

  assert.deepEqual([...input.grad!], [1, 1, 1, 1, 1, 1]);
  assert.deepEqual([...bias.grad!], [2, 2, 2]);
});

test('softmax remains stable for large logits and its gradient sums to zero', () => {
  const input = new Tensor([1000, 1001, 999], [3], { requiresGrad: true });
  const output = softmax(input);

  close(
    output.data.reduce((sum, value) => sum + value, 0),
    1,
    1e-6,
  );
  assert.ok([...output.data].every(Number.isFinite));
  output
    .mul(new Tensor([1, 2, 3], [3]))
    .sum()
    .backward();
  close(
    input.grad!.reduce((sum, value) => sum + value, 0),
    0,
    1e-6,
  );
});

test('layer normalization produces zero-mean normalized rows', () => {
  const input = new Tensor([1, 2, 3, 4, 5, 6], [2, 3]);
  const gamma = Tensor.ones([3]);
  const beta = Tensor.zeros([3]);
  const output = layerNorm(input, gamma, beta);

  for (let row = 0; row < 2; row += 1) {
    const offset = row * 3;
    const mean = (output.data[offset]! + output.data[offset + 1]! + output.data[offset + 2]!) / 3;
    close(mean, 0, 1e-5);
  }
});

test('cross entropy is finite and computes the expected gradient', () => {
  const logits = new Tensor([2, 0, -1], [1, 3], { requiresGrad: true });
  const loss = crossEntropy(logits, Int32Array.of(0));
  assert.ok(loss.data[0]! > 0 && Number.isFinite(loss.data[0]));
  loss.backward();

  close(
    logits.grad!.reduce((sum, value) => sum + value, 0),
    0,
    1e-6,
  );
  assert.ok(logits.grad![0]! < 0);
});

test('batched matmul broadcasts a shared right-hand matrix', () => {
  const left = new Tensor([1, 2, 3, 4, 5, 6, 7, 8], [2, 2, 2]);
  const right = new Tensor([1, 0, 0, 1], [2, 2]);
  const output = left.matmul(right);

  assert.deepEqual([...output.data], [...left.data]);
  assert.deepEqual(output.shape, [2, 2, 2]);
});

test('noGrad disables graph construction for inference operations', () => {
  const input = new Tensor([1, 2, 3], [3], { requiresGrad: true });
  const output = Tensor.noGrad(() => input.mul(2).softmax());

  assert.equal(output.requiresGrad, false);
  assert.throws(() => output.backward(), /does not require gradients/);
});

test('batched matmul backward reduces gradients across broadcast batches', () => {
  const left = new Tensor(new Float32Array(8).fill(1), [2, 1, 2, 2], { requiresGrad: true });
  const right = new Tensor(new Float32Array(12).fill(1), [1, 3, 2, 2], { requiresGrad: true });
  left.matmul(right).sum().backward();

  assert.deepEqual([...left.grad!], new Array(8).fill(6));
  assert.deepEqual([...right.grad!], new Array(12).fill(4));
});

test('embedding backward accumulates repeated token occurrences', () => {
  const weight = new Tensor([1, 2, 3, 4, 5, 6], [3, 2], { requiresGrad: true });
  const output = Tensor.embedding(weight, Int32Array.of(1, 1, 2), [3]);
  output.sum().backward();

  assert.deepEqual([...weight.grad!], [0, 0, 2, 2, 1, 1]);
});
