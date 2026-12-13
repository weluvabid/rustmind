import assert from 'node:assert/strict';
import test from 'node:test';
import { Tensor } from '../../src/tensor/tensor.js';

function finiteDifference(
  values: number[],
  index: number,
  evaluate: (candidate: number[]) => number,
  epsilon = 1e-3,
): number {
  const plus = values.slice();
  const minus = values.slice();
  plus[index] = plus[index]! + epsilon;
  minus[index] = minus[index]! - epsilon;
  return (evaluate(plus) - evaluate(minus)) / (2 * epsilon);
}

test('matmul backward agrees with finite differences', () => {
  const aValues = [0.2, -0.4, 0.7, 1.1];
  const bValues = [0.3, 0.8, -0.2, 0.5];
  const a = new Tensor(aValues, [2, 2], { requiresGrad: true });
  const b = new Tensor(bValues, [2, 2], { requiresGrad: true });
  a.matmul(b).mul(a.matmul(b)).sum().backward();

  const evaluate = (candidate: number[]): number => {
    const product = new Tensor(candidate, [2, 2]).matmul(new Tensor(bValues, [2, 2]));
    return product.mul(product).sum().data[0]!;
  };

  for (let index = 0; index < aValues.length; index += 1) {
    const numerical = finiteDifference(aValues, index, evaluate);
    assert.ok(Math.abs(a.grad![index]! - numerical) < 2e-3);
  }
});

test('layer normalization backward agrees with finite differences', () => {
  const inputValues = [0.2, -0.4, 0.7];
  const weights = [0.9, 1.1, 0.8];
  const biases = [0.1, -0.2, 0.05];
  const input = new Tensor(inputValues, [1, 3], { requiresGrad: true });
  const gamma = new Tensor(weights, [3], { requiresGrad: true });
  const beta = new Tensor(biases, [3], { requiresGrad: true });
  input
    .layerNorm(gamma, beta)
    .mul(new Tensor([0.5, -0.3, 0.8], [1, 3]))
    .sum()
    .backward();

  const evaluate = (candidate: number[]): number =>
    new Tensor(candidate, [1, 3])
      .layerNorm(new Tensor(weights, [3]), new Tensor(biases, [3]))
      .mul(new Tensor([0.5, -0.3, 0.8], [1, 3]))
      .sum().data[0]!;

  for (let index = 0; index < inputValues.length; index += 1) {
    const numerical = finiteDifference(inputValues, index, evaluate);
    assert.ok(Math.abs(input.grad![index]! - numerical) < 3e-3);
  }
});

test('GELU backward agrees with finite differences', () => {
  const values = [-1.2, -0.1, 0.4, 1.3];
  const input = new Tensor(values, [4], { requiresGrad: true });
  input
    .gelu()
    .mul(new Tensor([0.3, -0.2, 0.5, 0.8], [4]))
    .sum()
    .backward();

  const evaluate = (candidate: number[]): number =>
    new Tensor(candidate, [4])
      .gelu()
      .mul(new Tensor([0.3, -0.2, 0.5, 0.8], [4]))
      .sum().data[0]!;

  for (let index = 0; index < values.length; index += 1) {
    const numerical = finiteDifference(values, index, evaluate);
    assert.ok(Math.abs(input.grad![index]! - numerical) < 2e-3);
  }
});
