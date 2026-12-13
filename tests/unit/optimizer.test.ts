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
    /non-finite parameter/,
  );
  assert.deepEqual([...parameter.data], [1, -2]);
  assert.equal(optimizer.getState().step, 0);
});

test('WebGPU AdamW parameter-only path computes CPU-canonical moments and updates state atomically', async () => {
  const parameter = new Tensor([1, -2], [2], { requiresGrad: true });
  parameter.grad = Float32Array.of(0.2, -0.3);
  const optimizer = new AdamW({ learningRate: 0.001, weightDecay: 0 });
  let calls = 0;
  const backend = {
    async adamw() {
      throw new Error('legacy three-readback path must not run');
    },
    async adamwApply(
      parameters: Float32Array,
      firstMoment: Float32Array,
      secondMoment: Float32Array,
      options: {
        step: number;
        learningRate: number;
        beta1?: number;
        beta2?: number;
        epsilon?: number;
        weightDecay?: number;
      },
    ) {
      calls += 1;
      const beta1 = options.beta1 ?? 0.9;
      const beta2 = options.beta2 ?? 0.999;
      const firstCorrection = 1 - beta1 ** options.step;
      const secondCorrection = 1 - beta2 ** options.step;
      return Float32Array.from(parameters, (value, index) => {
        const firstHat = firstMoment[index]! / firstCorrection;
        const secondHat = secondMoment[index]! / secondCorrection;
        return (
          value * (1 - options.learningRate * (options.weightDecay ?? 0.01)) -
          (options.learningRate * firstHat) / (Math.sqrt(secondHat) + (options.epsilon ?? 1e-8))
        );
      });
    },
  };

  await optimizer.stepWebGPU([{ name: 'weight', tensor: parameter }], backend);
  assert.equal(calls, 1);
  assert.equal(optimizer.stepNumber, 1);
  const state = optimizer.getState().parameters[0]!;
  assert.ok(Math.abs(state.firstMoment[0]! - 0.02) < 1e-8);
  assert.ok(Math.abs(state.firstMoment[1]! + 0.03) < 2e-8);
  assert.ok(Math.abs(state.secondMoment[0]! - 0.00004) < 1e-9);
  assert.ok(Math.abs(state.secondMoment[1]! - 0.00009) < 2e-9);
  assert.ok(parameter.data[0]! < 1);
  assert.ok(parameter.data[1]! > -2);
});

test('WebGPU AdamW parameter-only path does not commit moments or parameters on failed readback', async () => {
  const parameter = new Tensor([1], [1], { requiresGrad: true });
  parameter.grad = Float32Array.of(0.5);
  const optimizer = new AdamW({ learningRate: 0.001, weightDecay: 0 });
  const before = optimizer.getState();
  const backend = {
    async adamw() {
      throw new Error('unexpected fallback');
    },
    async adamwApply() {
      return Float32Array.of(Number.NaN);
    },
  };

  await assert.rejects(
    optimizer.stepWebGPU([{ name: 'weight', tensor: parameter }], backend),
    /non-finite parameter/,
  );
  assert.equal(parameter.data[0], 1);
  assert.deepEqual(optimizer.getState(), before);
});

test('WebGPU training keeps AdamW host-resident when model parameters and gradients are host arrays', async () => {
  const config = {
    learningRate: 0.002,
    beta1: 0.85,
    beta2: 0.97,
    epsilon: 1e-7,
    weightDecay: 0.03,
    maxGradientNorm: 0.75,
  };
  const actualParameter = new Tensor([0.8, -1.2, 0.4], [3], { requiresGrad: true });
  const referenceParameter = new Tensor([0.8, -1.2, 0.4], [3], { requiresGrad: true });
  const actual = new AdamW(config);
  const reference = new AdamW(config);
  let backendCalls = 0;
  const backend = {
    optimizerStateLocation: 'host' as const,
    async adamw() {
      backendCalls += 1;
      throw new Error('host-resident optimizer must not dispatch the GPU AdamW kernel');
    },
    async adamwApply() {
      backendCalls += 1;
      throw new Error('host-resident optimizer must not upload moments or parameters');
    },
  };

  for (const gradient of [
    Float32Array.of(0.4, -0.2, 0.1),
    Float32Array.of(-0.1, 0.3, 0.25),
    Float32Array.of(0.2, 0.05, -0.4),
  ]) {
    actualParameter.grad = gradient.slice();
    referenceParameter.grad = gradient.slice();
    const actualResult = await actual.stepWebGPU([{ name: 'weight', tensor: actualParameter }], backend);
    const referenceResult = reference.step([{ name: 'weight', tensor: referenceParameter }]);

    assert.deepEqual(actualResult, referenceResult);
    assert.deepEqual(actualParameter.data, referenceParameter.data);
    assert.deepEqual(actual.getState(), reference.getState());
  }

  assert.equal(backendCalls, 0);
});

test('host-resident WebGPU AdamW preserves atomic failure behavior', async () => {
  const parameter = new Tensor([1, -2], [2], { requiresGrad: true });
  parameter.grad = Float32Array.of(0.2, Number.NaN);
  const optimizer = new AdamW({ learningRate: 0.001 });
  const beforeParameters = parameter.data.slice();
  const beforeState = optimizer.getState();
  const backend = {
    optimizerStateLocation: 'host' as const,
    async adamw() {
      throw new Error('unexpected backend call');
    },
    async adamwApply() {
      throw new Error('unexpected backend call');
    },
  };

  await assert.rejects(
    optimizer.stepWebGPU([{ name: 'weight', tensor: parameter }], backend),
    /non-finite gradient/i,
  );
  assert.deepEqual(parameter.data, beforeParameters);
  assert.deepEqual(optimizer.getState(), beforeState);
});

test('AdamW matches an independent two-step reference calculation', () => {
  const initial = [1.25, -0.75];
  const gradients = [
    [0.4, -0.2],
    [-0.1, 0.3],
  ];
  const config = {
    learningRate: 0.003,
    beta1: 0.8,
    beta2: 0.95,
    epsilon: 1e-7,
    weightDecay: 0.04,
  };
  const parameter = new Tensor(initial, [2], { requiresGrad: true });
  const optimizer = new AdamW(config);
  const expected = [...initial];
  const first = [0, 0];
  const second = [0, 0];

  for (let step = 1; step <= gradients.length; step += 1) {
    parameter.grad = Float32Array.from(gradients[step - 1]!);
    optimizer.step([{ name: 'weight', tensor: parameter }]);

    for (let index = 0; index < expected.length; index += 1) {
      const gradient = gradients[step - 1]![index]!;
      first[index] = config.beta1 * first[index]! + (1 - config.beta1) * gradient;
      second[index] = config.beta2 * second[index]! + (1 - config.beta2) * gradient * gradient;
      const firstHat = first[index]! / (1 - config.beta1 ** step);
      const secondHat = second[index]! / (1 - config.beta2 ** step);
      expected[index] =
        expected[index]! * (1 - config.learningRate * config.weightDecay) -
        (config.learningRate * firstHat) / (Math.sqrt(secondHat) + config.epsilon);
    }
  }

  for (let index = 0; index < expected.length; index += 1) {
    assert.ok(Math.abs(parameter.data[index]! - expected[index]!) < 2e-6);
  }
  assert.equal(optimizer.stepNumber, 2);
});

test('AdamW computes the global gradient norm and clipping scale across parameters', () => {
  const first = new Tensor([1], [1], { requiresGrad: true });
  const second = new Tensor([2], [1], { requiresGrad: true });
  first.grad = Float32Array.of(3);
  second.grad = Float32Array.of(4);
  const optimizer = new AdamW({
    learningRate: 0.01,
    weightDecay: 0,
    maxGradientNorm: 1,
  });

  const result = optimizer.step([
    { name: 'first', tensor: first },
    { name: 'second', tensor: second },
  ]);

  assert.equal(result.gradientNorm, 5);
  assert.ok(Math.abs(result.clipScale - 0.2) < 1e-12);
});

test('AdamW rejects a malformed later parameter without partially committing earlier updates', () => {
  const first = new Tensor([1], [1], { requiresGrad: true });
  const second = new Tensor([2], [1], { requiresGrad: true });
  first.grad = Float32Array.of(0.5);
  second.grad = Float32Array.of(0.25);
  const optimizer = new AdamW({ learningRate: 0.01 });
  const originalFirst = first.data[0];
  const originalSecond = second.data[0];
  const originalStep = optimizer.stepNumber;

  // Mutating the exposed gradient after construction simulates a corrupted
  // gradient buffer arriving from an upstream operation.
  second.grad[0] = Number.POSITIVE_INFINITY;
  assert.throws(
    () =>
      optimizer.step([
        { name: 'first', tensor: first },
        { name: 'second', tensor: second },
      ]),
    /non-finite gradient/i,
  );

  assert.equal(first.data[0], originalFirst);
  assert.equal(second.data[0], originalSecond);
  assert.equal(optimizer.stepNumber, originalStep);
});

test('AdamW checkpoint restore produces the same subsequent update', () => {
  const config = { learningRate: 0.002, beta1: 0.85, beta2: 0.97, weightDecay: 0.03 };
  const uninterruptedParameter = new Tensor([0.8, -1.2], [2], { requiresGrad: true });
  const uninterrupted = new AdamW(config);
  uninterruptedParameter.grad = Float32Array.of(0.3, -0.4);
  uninterrupted.step([{ name: 'weight', tensor: uninterruptedParameter }]);

  const resumedParameter = new Tensor(uninterruptedParameter.data.slice(), [2], { requiresGrad: true });
  const resumed = new AdamW(config);
  resumed.loadState(uninterrupted.getState(), [{ name: 'weight', tensor: resumedParameter }]);

  const nextGradient = Float32Array.of(-0.15, 0.25);
  uninterruptedParameter.grad = nextGradient.slice();
  resumedParameter.grad = nextGradient.slice();
  uninterrupted.step([{ name: 'weight', tensor: uninterruptedParameter }]);
  resumed.step([{ name: 'weight', tensor: resumedParameter }]);

  assert.deepEqual([...resumedParameter.data], [...uninterruptedParameter.data]);
  assert.deepEqual(
    resumed.getState().parameters[0]!.firstMoment,
    uninterrupted.getState().parameters[0]!.firstMoment,
  );
  assert.equal(resumed.stepNumber, uninterrupted.stepNumber);
});

test('AdamW rejects invalid checkpoint moments without replacing current state', () => {
  const parameter = new Tensor([1], [1], { requiresGrad: true });
  parameter.grad = Float32Array.of(0.5);
  const optimizer = new AdamW({ learningRate: 0.01 });
  optimizer.step([{ name: 'weight', tensor: parameter }]);
  const before = optimizer.getState();
  const invalid = optimizer.getState();
  invalid.parameters[0]!.firstMoment[0] = Number.NaN;

  assert.throws(
    () => optimizer.loadState(invalid, [{ name: 'weight', tensor: parameter }]),
    /non-finite optimizer state/i,
  );
  assert.deepEqual(optimizer.getState(), before);
});

test('device AdamW step preparation computes clipping and commits only sequential steps', () => {
  const optimizer = new AdamW({ learningRate: 0.001, maxGradientNorm: 2 });
  const prepared = optimizer.prepareDeviceStep(4);

  assert.equal(prepared.step, 1);
  assert.equal(prepared.gradientNorm, 4);
  assert.equal(prepared.clipScale, 0.5);
  assert.equal(optimizer.stepNumber, 0);
  assert.throws(() => optimizer.commitDeviceStep(2), /next sequential step/);
  optimizer.commitDeviceStep(1);
  assert.equal(optimizer.stepNumber, 1);
  assert.throws(() => optimizer.prepareDeviceStep(Number.NaN), /finite/);
});
