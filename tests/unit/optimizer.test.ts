import assert from 'node:assert/strict';
import test from 'node:test';
import { Tensor } from '../../src/tensor/tensor.js';
import { AdamW } from '../../src/optim/adamw.js';

test('AdamW updates parameters and round-trips optimizer state', () => {
  const parameter = new Tensor([1, -1], [2], { requiresGrad: true });
  parameter.grad = Float32Array.of(0.5, -0.25);
  const optimizer = new AdamW({ learningRate: 0.01, weightDecay: 0.1 });
  const result = optimizer.step([{ name: 'weight', tensor: parameter }]);

  assert.equal(optimizer.stepNumber, 1);
  assert.ok(result.gradientNorm > 0);
  assert.notDeepEqual([...parameter.data], [1, -1]);

  const state = optimizer.getState();
  const restored = new AdamW({ learningRate: 0.01, weightDecay: 0.1 });
  restored.loadState(state, [{ name: 'weight', tensor: parameter }]);
  assert.deepEqual(restored.getState().parameters[0]!.firstMoment, state.parameters[0]!.firstMoment);
});

test('AdamW rejects non-finite gradients without mutating parameters', () => {
  const parameter = new Tensor([2], [1], { requiresGrad: true });
  parameter.grad = Float32Array.of(Number.NaN);
  const optimizer = new AdamW({ learningRate: 0.01 });

  assert.throws(() => optimizer.step([{ name: 'weight', tensor: parameter }]), /non-finite/i);
  assert.equal(parameter.data[0], 2);
  assert.equal(optimizer.stepNumber, 0);
});

test('WebGPU AdamW stages updates and leaves parameters untouched on invalid output', async () => {
  const parameter = new Tensor([1, -2], [2], { requiresGrad: true });
  parameter.grad = Float32Array.of(0.2, -0.3);
  const optimizer = new AdamW({ learningRate: 0.001, weightDecay: 0 });
  const backend = {
    async adamw() {
      return {
        parameters: Float32Array.of(Number.NaN, 0),
        firstMoment: Float32Array.of(0, 0),
        secondMoment: Float32Array.of(0, 0),
      };
    },
  };

  await assert.rejects(
    optimizer.stepWebGPU([{ name: 'weight', tensor: parameter }], backend),
    /non-finite parameters/,
  );
  assert.deepEqual([...parameter.data], [1, -2]);
  assert.equal(optimizer.getState().step, 0);
});
