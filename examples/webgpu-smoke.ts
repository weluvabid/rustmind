import { WebGPUBackend } from '../src/backends/webgpu/webgpu-backend.js';
import { Tensor, gelu, layerNorm, softmax } from '../src/tensor/tensor.js';
import { AdamW } from '../src/optim/adamw.js';

function assertClose(actual: Float32Array, expected: Float32Array, tolerance = 2e-4): void {
  if (actual.length !== expected.length) {
    throw new Error(`Length mismatch: ${actual.length} !== ${expected.length}`);
  }

  for (let index = 0; index < actual.length; index += 1) {
    const difference = Math.abs(actual[index]! - expected[index]!);

    if (!Number.isFinite(actual[index]) || difference > tolerance) {
      throw new Error(`Numerical mismatch at ${index}: ${actual[index]} vs ${expected[index]}`);
    }
  }
}

export async function runWebGPUSmokeTest(): Promise<void> {
  const backend = await WebGPUBackend.create({
    onDeviceLost: (reason, message) => console.error('Device lost', reason, message),
    onUncapturedError: (message) => console.error('WebGPU error', message),
  });

  try {
    const left = Float32Array.from([1, 2, 3, 4, 5, 6]);
    const right = Float32Array.from([7, 8, 9, 10, 11, 12]);
    const gpuProduct = await backend.matmul(left, right, 2, 3, 2);
    const cpuProduct = new Tensor(left, [2, 3]).matmul(new Tensor(right, [3, 2]));
    assertClose(gpuProduct, cpuProduct.data);

    const oddRows = 17;
    const oddInner = 19;
    const oddColumns = 11;
    const oddLeft = Float32Array.from({ length: oddRows * oddInner }, (_, index) => Math.sin(index * 0.13));
    const oddRight = Float32Array.from({ length: oddInner * oddColumns }, (_, index) => Math.cos(index * 0.07));
    const oddExpected = new Tensor(oddLeft, [oddRows, oddInner])
      .matmul(new Tensor(oddRight, [oddInner, oddColumns]));
    assertClose(
      await backend.matmul(oddLeft, oddRight, oddRows, oddInner, oddColumns),
      oddExpected.data,
      5e-4,
    );

    const batchCount = 2;
    const batchRows = 3;
    const batchInner = 4;
    const batchColumns = 2;
    const batchLeft = Float32Array.from({ length: batchCount * batchRows * batchInner }, (_, index) => Math.sin(index * 0.09));
    const batchRight = Float32Array.from({ length: batchCount * batchInner * batchColumns }, (_, index) => Math.cos(index * 0.11));
    const batchExpected = new Tensor(batchLeft, [batchCount, batchRows, batchInner])
      .matmul(new Tensor(batchRight, [batchCount, batchInner, batchColumns]));
    assertClose(
      await backend.batchedMatmul(batchLeft, batchRight, batchCount, batchRows, batchInner, batchColumns),
      batchExpected.data,
      5e-4,
    );

    const logits = Float32Array.from([1000, 1001, 999, -4, 0, 4]);
    assertClose(await backend.softmax(logits, 2, 3), softmax(new Tensor(logits, [2, 3])).data);

    const wideLogits = Float32Array.from({ length: 2 * 513 }, (_, index) => Math.sin(index * 0.01) * 20);
    assertClose(
      await backend.softmax(wideLogits, 2, 513),
      softmax(new Tensor(wideLogits, [2, 513])).data,
      5e-4,
    );

    const values = Float32Array.from([-3, -1, 0, 1, 3]);
    assertClose(await backend.gelu(values), gelu(new Tensor(values, [5])).data);

    const normInput = Float32Array.from([1, 2, 3, 4, 5, 6]);
    const gamma = Float32Array.from([1, 1, 1]);
    const beta = Float32Array.from([0, 0, 0]);
    assertClose(
      await backend.layerNorm(normInput, gamma, beta, 2, 3),
      layerNorm(new Tensor(normInput, [2, 3]), new Tensor(gamma, [3]), new Tensor(beta, [3])).data,
    );

    const wideWidth = 257;
    const wideInput = Float32Array.from({ length: 2 * wideWidth }, (_, index) => Math.cos(index * 0.03));
    const wideGamma = Float32Array.from({ length: wideWidth }, (_, index) => 0.8 + index / 1000);
    const wideBeta = Float32Array.from({ length: wideWidth }, (_, index) => (index % 7) / 100);
    assertClose(
      await backend.layerNorm(wideInput, wideGamma, wideBeta, 2, wideWidth),
      layerNorm(
        new Tensor(wideInput, [2, wideWidth]),
        new Tensor(wideGamma, [wideWidth]),
        new Tensor(wideBeta, [wideWidth]),
      ).data,
      5e-4,
    );

    const parameterValues = Float32Array.from([1, -2, 0.5, 3]);
    const gradientValues = Float32Array.from([0.2, -0.4, 0.1, 0.3]);
    const firstMoment = new Float32Array(4);
    const secondMoment = new Float32Array(4);
    const gpuUpdate = await backend.adamw(
      parameterValues, gradientValues, firstMoment, secondMoment,
      { step: 1, learningRate: 0.001, weightDecay: 0.01 },
    );
    const referenceParameter = new Tensor(parameterValues, [4], { requiresGrad: true });
    referenceParameter.grad = gradientValues.slice();
    const referenceOptimizer = new AdamW({ learningRate: 0.001, weightDecay: 0.01 });
    referenceOptimizer.step([{ name: 'weight', tensor: referenceParameter }]);
    assertClose(gpuUpdate.parameters, referenceParameter.data, 2e-5);
    assertClose(gpuUpdate.firstMoment, referenceOptimizer.getState().parameters[0]!.firstMoment, 2e-5);
    assertClose(gpuUpdate.secondMoment, referenceOptimizer.getState().parameters[0]!.secondMoment, 2e-5);
  } finally {
    await backend.dispose();
  }
}

if (typeof navigator !== 'undefined' && navigator.gpu !== undefined) {
  void runWebGPUSmokeTest();
}
