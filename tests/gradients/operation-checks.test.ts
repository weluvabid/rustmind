import assert from 'node:assert/strict';
import test from 'node:test';
import { Tensor, crossEntropy, softmax } from '../../src/tensor/tensor.js';

const EPSILON = 1e-3;

function finiteDifference(
  values: readonly number[],
  index: number,
  evaluate: (candidate: number[]) => number,
): number {
  const plus = [...values];
  const minus = [...values];
  plus[index] = plus[index]! + EPSILON;
  minus[index] = minus[index]! - EPSILON;
  return (evaluate(plus) - evaluate(minus)) / (2 * EPSILON);
}

function assertGradient(
  actual: Float32Array | undefined,
  values: readonly number[],
  evaluate: (candidate: number[]) => number,
  tolerance = 4e-3,
): void {
  assert.ok(actual, 'Expected an accumulated gradient');
  assert.equal(actual.length, values.length);

  for (let index = 0; index < values.length; index += 1) {
    const numerical = finiteDifference(values, index, evaluate);
    assert.ok(
      Math.abs(actual[index]! - numerical) <= tolerance,
      `Gradient mismatch at ${index}: analytic=${actual[index]}, numerical=${numerical}`,
    );
  }
}

test('broadcast binary operations produce correct gradients for both operands', () => {
  const leftValues = [0.7, 1.2, 1.8, 2.1, 2.7, 3.4];
  const rightValues = [0.4, 0.8, 1.3];
  const weights = [0.2, -0.5, 0.7, 0.9, 0.3, -0.4];

  const left = new Tensor(leftValues, [2, 3], { requiresGrad: true });
  const right = new Tensor(rightValues, [3], { requiresGrad: true });
  left
    .div(right)
    .mul(new Tensor(weights, [2, 3]))
    .sum()
    .backward();

  const evaluateLeft = (candidate: number[]): number =>
    new Tensor(candidate, [2, 3])
      .div(new Tensor(rightValues, [3]))
      .mul(new Tensor(weights, [2, 3]))
      .sum().data[0]!;
  const evaluateRight = (candidate: number[]): number =>
    new Tensor(leftValues, [2, 3])
      .div(new Tensor(candidate, [3]))
      .mul(new Tensor(weights, [2, 3]))
      .sum().data[0]!;

  assertGradient(left.grad, leftValues, evaluateLeft);
  assertGradient(right.grad, rightValues, evaluateRight);
});

test('exp, log and negation gradients agree with finite differences', () => {
  const values = [0.4, 0.9, 1.7];
  const weights = [0.3, -0.6, 0.8];
  const input = new Tensor(values, [3], { requiresGrad: true });
  input
    .log()
    .exp()
    .neg()
    .mul(new Tensor(weights, [3]))
    .sum()
    .backward();

  const evaluate = (candidate: number[]): number =>
    new Tensor(candidate, [3])
      .log()
      .exp()
      .neg()
      .mul(new Tensor(weights, [3]))
      .sum().data[0]!;

  assertGradient(input.grad, values, evaluate);
});

test('exponential and logarithm gradients are independently correct', () => {
  const exponentialValues = [-0.7, 0.2, 0.9];
  const logarithmValues = [0.3, 0.8, 1.9];
  const weights = [0.4, -0.6, 0.2];
  const exponentialInput = new Tensor(exponentialValues, [3], { requiresGrad: true });
  const logarithmInput = new Tensor(logarithmValues, [3], { requiresGrad: true });

  exponentialInput
    .exp()
    .mul(new Tensor(weights, [3]))
    .sum()
    .backward();
  logarithmInput
    .log()
    .mul(new Tensor(weights, [3]))
    .sum()
    .backward();

  const evaluateExp = (candidate: number[]): number =>
    new Tensor(candidate, [3])
      .exp()
      .mul(new Tensor(weights, [3]))
      .sum().data[0]!;
  const evaluateLog = (candidate: number[]): number =>
    new Tensor(candidate, [3])
      .log()
      .mul(new Tensor(weights, [3]))
      .sum().data[0]!;

  assertGradient(exponentialInput.grad, exponentialValues, evaluateExp);
  assertGradient(logarithmInput.grad, logarithmValues, evaluateLog);
});

test('softmax vector-Jacobian product agrees with finite differences', () => {
  const values = [-0.8, 0.2, 1.1, 0.6];
  const weights = [0.4, -0.3, 0.9, 0.1];
  const input = new Tensor(values, [1, 4], { requiresGrad: true });
  softmax(input)
    .mul(new Tensor(weights, [1, 4]))
    .sum()
    .backward();

  const evaluate = (candidate: number[]): number =>
    softmax(new Tensor(candidate, [1, 4]))
      .mul(new Tensor(weights, [1, 4]))
      .sum().data[0]!;

  assertGradient(input.grad, values, evaluate);
});

test('cross entropy logits gradient agrees with finite differences', () => {
  const values = [0.4, -0.2, 1.1, 0.7, -0.5, 0.3];
  const targets = Int32Array.of(2, 0);
  const logits = new Tensor(values, [2, 3], { requiresGrad: true });
  crossEntropy(logits, targets).backward();

  const evaluate = (candidate: number[]): number =>
    crossEntropy(new Tensor(candidate, [2, 3]), targets).data[0]!;

  assertGradient(logits.grad, values, evaluate);
});

test('LayerNorm gradients for scale and offset parameters agree with finite differences', () => {
  const inputValues = [0.2, -0.7, 1.3, 0.8, 0.1, -0.4];
  const gammaValues = [0.9, 1.2, 0.7];
  const betaValues = [0.1, -0.2, 0.05];
  const weights = [0.3, -0.5, 0.8, -0.2, 0.6, 0.4];

  const input = new Tensor(inputValues, [2, 3]);
  const gamma = new Tensor(gammaValues, [3], { requiresGrad: true });
  const beta = new Tensor(betaValues, [3], { requiresGrad: true });
  input
    .layerNorm(gamma, beta)
    .mul(new Tensor(weights, [2, 3]))
    .sum()
    .backward();

  const evaluateGamma = (candidate: number[]): number =>
    input
      .layerNorm(new Tensor(candidate, [3]), new Tensor(betaValues, [3]))
      .mul(new Tensor(weights, [2, 3]))
      .sum().data[0]!;
  const evaluateBeta = (candidate: number[]): number =>
    input
      .layerNorm(new Tensor(gammaValues, [3]), new Tensor(candidate, [3]))
      .mul(new Tensor(weights, [2, 3]))
      .sum().data[0]!;

  assertGradient(gamma.grad, gammaValues, evaluateGamma);
  assertGradient(beta.grad, betaValues, evaluateBeta);
});

test('reshape, permutation and last-dimension slicing route gradients to original positions', () => {
  const values = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6];
  const input = new Tensor(values, [2, 3], { requiresGrad: true });
  input.reshape([3, 2]).permute([1, 0]).sliceLastDim(1, 3).sum().backward();

  assert.deepEqual([...input.grad!], [0, 0, 1, 1, 1, 1]);
});

test('backward supports explicit vector-Jacobian seeds and clears stale graph gradients', () => {
  const input = new Tensor([1, 2, 3], [3], { requiresGrad: true });
  const output = input.mul(input);
  output.backward(Float32Array.of(0.5, -1, 2));
  assert.deepEqual([...input.grad!], [1, -4, 12]);

  output.backward(Float32Array.of(1, 1, 1));
  assert.deepEqual([...input.grad!], [2, 4, 6]);
});

test('shared graph branches accumulate all contributions', () => {
  const input = new Tensor([0.5, -1.5], [2], { requiresGrad: true });
  input.mul(input).add(input.mul(3)).sum().backward();

  assert.deepEqual([...input.grad!], [4, 0]);
});

test('backward rejects invalid seeds without mutating existing gradients', () => {
  const input = new Tensor([1, 2], [2], { requiresGrad: true });
  const output = input.mul(input);
  output.backward(Float32Array.of(1, 1));
  const before = [...input.grad!];

  assert.throws(() => output.backward(Float32Array.of(1)), /incompatible size/);
  assert.deepEqual([...input.grad!], before);
  assert.throws(() => output.backward(Float32Array.of(1, Number.NaN)), /non-finite/);
  assert.deepEqual([...input.grad!], before);
});
