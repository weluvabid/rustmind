import assert from 'node:assert/strict';
import test from 'node:test';
import { Tensor } from '../../src/tensor/tensor.js';
import type { AsyncMathBackend } from '../../src/tensor/tensor.js';
import { Transformer } from '../../src/nn/transformer.js';
import { TokenDataset } from '../../src/dataset/token-dataset.js';
import { Trainer } from '../../src/training/trainer.js';
import { Generator } from '../../src/inference/generator.js';
import type { AdamWBackend } from '../../src/optim/adamw.js';

class CpuAsyncBackend implements AsyncMathBackend, AdamWBackend {
  readonly optimizerStateLocation = 'host' as const;
  async matmul(left: Float32Array, right: Float32Array, rows: number, inner: number, columns: number) {
    return new Tensor(left, [rows, inner]).matmul(new Tensor(right, [inner, columns])).data;
  }

  async batchedMatmul(
    left: Float32Array,
    right: Float32Array,
    batchCount: number,
    rows: number,
    inner: number,
    columns: number,
  ) {
    return new Tensor(left, [batchCount, rows, inner]).matmul(new Tensor(right, [batchCount, inner, columns]))
      .data;
  }

  async softmax(input: Float32Array, rows: number, width: number) {
    return new Tensor(input, [rows, width]).softmax().data;
  }

  async gelu(input: Float32Array) {
    return new Tensor(input, [input.length]).gelu().data;
  }

  async layerNorm(
    input: Float32Array,
    gamma: Float32Array,
    beta: Float32Array,
    rows: number,
    width: number,
    epsilon = 1e-5,
  ) {
    return new Tensor(input, [rows, width]).layerNorm(
      new Tensor(gamma, [width]),
      new Tensor(beta, [width]),
      epsilon,
    ).data;
  }

  async adamw(
    parameters: Float32Array,
    gradients: Float32Array,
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
    const beta1 = options.beta1 ?? 0.9;
    const beta2 = options.beta2 ?? 0.999;
    const epsilon = options.epsilon ?? 1e-8;
    const weightDecay = options.weightDecay ?? 0.01;
    const nextParameters = new Float32Array(parameters.length);
    const nextFirst = new Float32Array(parameters.length);
    const nextSecond = new Float32Array(parameters.length);
    const firstCorrection = 1 - beta1 ** options.step;
    const secondCorrection = 1 - beta2 ** options.step;

    for (let index = 0; index < parameters.length; index += 1) {
      const first = beta1 * firstMoment[index]! + (1 - beta1) * gradients[index]!;
      const second = beta2 * secondMoment[index]! + (1 - beta2) * gradients[index]! ** 2;
      const update = first / firstCorrection / (Math.sqrt(second / secondCorrection) + epsilon);
      nextFirst[index] = first;
      nextSecond[index] = second;
      nextParameters[index] =
        parameters[index]! * (1 - options.learningRate * weightDecay) - options.learningRate * update;
    }

    return { parameters: nextParameters, firstMoment: nextFirst, secondMoment: nextSecond };
  }
}

test('asynchronous matmul records and executes GPU-compatible backward operations', async () => {
  const backend = new CpuAsyncBackend();
  const leftValues = [0.2, -0.4, 0.7, 1.1];
  const rightValues = [0.3, 0.8, -0.2, 0.5];
  const left = new Tensor(leftValues, [2, 2], { requiresGrad: true });
  const right = new Tensor(rightValues, [2, 2], { requiresGrad: true });
  const output = await left.matmulAsync(right, backend);
  const loss = output.mul(output).sum();
  await loss.backwardAsync();

  const referenceLeft = new Tensor(leftValues, [2, 2], { requiresGrad: true });
  const referenceRight = new Tensor(rightValues, [2, 2], { requiresGrad: true });
  referenceLeft.matmul(referenceRight).mul(referenceLeft.matmul(referenceRight)).sum().backward();

  for (let index = 0; index < left.size; index += 1) {
    assert.ok(Math.abs(left.grad![index]! - referenceLeft.grad![index]!) < 1e-6);
  }

  for (let index = 0; index < right.size; index += 1) {
    assert.ok(Math.abs(right.grad![index]! - referenceRight.grad![index]!) < 1e-6);
  }
  assert.throws(() => loss.backward(), /backwardAsync/);
});

test('asynchronous batched matmul handles attention-shaped tensors and gradients', async () => {
  const backend = new CpuAsyncBackend();
  const leftValues = Float32Array.from({ length: 2 * 2 * 3 * 4 }, (_, index) => Math.sin(index * 0.1));
  const rightValues = Float32Array.from({ length: 2 * 2 * 4 * 3 }, (_, index) => Math.cos(index * 0.07));
  const left = new Tensor(leftValues, [2, 2, 3, 4], { requiresGrad: true });
  const right = new Tensor(rightValues, [2, 2, 4, 3], { requiresGrad: true });
  const output = await left.matmulAsync(right, backend);
  await output.sum().backwardAsync();

  assert.deepEqual(output.shape, [2, 2, 3, 3]);
  assert.equal(left.grad?.length, leftValues.length);
  assert.equal(right.grad?.length, rightValues.length);
  assert.ok([...left.grad!].every(Number.isFinite));
  assert.ok([...right.grad!].every(Number.isFinite));

  const referenceLeft = new Tensor(leftValues, [2, 2, 3, 4], { requiresGrad: true });
  const referenceRight = new Tensor(rightValues, [2, 2, 4, 3], { requiresGrad: true });
  referenceLeft.matmul(referenceRight).sum().backward();

  for (let index = 0; index < leftValues.length; index += 1) {
    assert.ok(Math.abs(left.grad![index]! - referenceLeft.grad![index]!) < 1e-5);
  }

  for (let index = 0; index < rightValues.length; index += 1) {
    assert.ok(Math.abs(right.grad![index]! - referenceRight.grad![index]!) < 1e-5);
  }
});

test('Transformer and Trainer can run the asynchronous backend path end to end', async () => {
  const backend = new CpuAsyncBackend();
  const config = {
    vocabSize: 260,
    dModel: 8,
    numLayers: 1,
    numHeads: 2,
    contextLength: 12,
    ffnDim: 16,
    layerNormEpsilon: 1e-5,
  };
  const model = new Transformer(config, 71);
  const tokens = Int32Array.of(256, 97, 98, 99);
  const cpuLogits = model.forward(tokens, { batchSize: 1, sequenceLength: 4 });
  const asyncLogits = await model.forwardAsync(tokens, { batchSize: 1, sequenceLength: 4 }, backend);
  const inferenceLogits = await model.forwardAsync(
    tokens,
    {
      batchSize: 1,
      sequenceLength: 4,
      trackGradients: false,
    },
    backend,
  );
  assert.equal(inferenceLogits.requiresGrad, false);

  for (let index = 0; index < cpuLogits.size; index += 1) {
    assert.ok(Math.abs(cpuLogits.data[index]! - asyncLogits.data[index]!) < 1e-5);
  }

  const dataset = new TokenDataset([
    'A Future represents an asynchronous computation.',
    'Poll Pending means the future cannot progress yet.',
  ]);
  const trainer = new Trainer(model, {
    batchSize: 1,
    sequenceLength: 6,
    optimizer: { learningRate: 0.005, weightDecay: 0, maxGradientNorm: 1 },
    seed: 19,
  });
  const batch = dataset.sampleBatch(1, 6, trainer.random);
  const initial = await trainer.trainBatchWebGPU(batch, backend);
  let final = initial;

  for (let step = 0; step < 7; step += 1) {
    final = await trainer.trainBatchWebGPU(batch, backend);
  }

  assert.equal(initial.step, 1);
  assert.equal(final.step, 8);
  assert.ok(Number.isFinite(initial.loss));
  assert.ok(final.loss < initial.loss);

  const run = await trainer.trainWebGPU(dataset, 2, backend);
  assert.equal(run.completedSteps, 2);
  assert.equal(run.lastStep?.step, 10);

  const generator = new Generator(model);
  const generated = await generator.generateWebGPU(
    'A Future',
    {
      maxNewTokens: 3,
      temperature: 0,
    },
    backend,
  );
  assert.equal(generated.generatedTokens, 3);
  assert.ok(generated.text.startsWith('A Future'));

  const generationOptions = {
    maxNewTokens: 5,
    temperature: 0,
    stopAtEos: false,
    seed: 20261129,
  };
  const referenceGeneration = await generator.generateWebGPU(
    'A Future longer than context',
    generationOptions,
    backend,
  );
  const cachedGeneration = await generator.generateWebGPUCached(
    'A Future longer than context',
    generationOptions,
    backend,
  );
  assert.deepEqual(cachedGeneration.tokenIds, referenceGeneration.tokenIds);
});

test('single-token cached generation does not allocate an unused resident GPU decoder', async () => {
  const model = new Transformer(
    {
      vocabSize: 260,
      dModel: 8,
      numLayers: 1,
      numHeads: 2,
      contextLength: 16,
      ffnDim: 16,
      layerNormEpsilon: 1e-5,
    },
    109,
  );
  const generator = new Generator(model);
  let residentAllocations = 0;
  const backend = Object.assign(new CpuAsyncBackend(), {
    createGpuTensor() {
      residentAllocations += 1;
      throw new Error('resident decoder should not be allocated for one token');
    },
    createCommandBatch() {
      residentAllocations += 1;
      throw new Error('resident decoder should not be allocated for one token');
    },
  });

  const result = await generator.generateWebGPUCached(
    'Future',
    {
      maxNewTokens: 1,
      temperature: 0,
      stopAtEos: false,
      seed: 11,
    },
    backend,
  );

  assert.equal(result.generatedTokens, 1);
  assert.equal(residentAllocations, 0);
});

test('asynchronous LayerNorm, softmax and GELU vector-Jacobian products match CPU reference', async () => {
  const backend = new CpuAsyncBackend();
  const values = [0.2, -0.4, 0.7, 1.1, -0.3, 0.9];
  const gammaValues = [0.8, 1.1, 0.9];
  const betaValues = [0.1, -0.2, 0.05];
  const upstream = new Tensor([0.5, -0.3, 0.8, -0.2, 0.4, 0.7], [2, 3]);
  const input = new Tensor(values, [2, 3], { requiresGrad: true });
  const gamma = new Tensor(gammaValues, [3], { requiresGrad: true });
  const beta = new Tensor(betaValues, [3], { requiresGrad: true });
  const normalized = await input.layerNormAsync(gamma, beta, backend);
  await normalized.mul(upstream).sum().backwardAsync();

  const referenceInput = new Tensor(values, [2, 3], { requiresGrad: true });
  const referenceGamma = new Tensor(gammaValues, [3], { requiresGrad: true });
  const referenceBeta = new Tensor(betaValues, [3], { requiresGrad: true });
  referenceInput.layerNorm(referenceGamma, referenceBeta).mul(upstream).sum().backward();

  for (let index = 0; index < input.size; index += 1) {
    assert.ok(Math.abs(input.grad![index]! - referenceInput.grad![index]!) < 1e-5);
  }

  for (let index = 0; index < gamma.size; index += 1) {
    assert.ok(Math.abs(gamma.grad![index]! - referenceGamma.grad![index]!) < 1e-5);
    assert.ok(Math.abs(beta.grad![index]! - referenceBeta.grad![index]!) < 1e-5);
  }

  const softmaxInput = new Tensor(values, [2, 3], { requiresGrad: true });
  const softmaxOutput = await softmaxInput.softmaxAsync(backend);
  await softmaxOutput.mul(upstream).sum().backwardAsync();
  const softmaxReference = new Tensor(values, [2, 3], { requiresGrad: true });
  softmaxReference.softmax().mul(upstream).sum().backward();

  for (let index = 0; index < softmaxInput.size; index += 1) {
    assert.ok(Math.abs(softmaxInput.grad![index]! - softmaxReference.grad![index]!) < 1e-6);
  }

  const geluInput = new Tensor(values, [6], { requiresGrad: true });
  const geluUpstream = new Tensor([0.2, -0.1, 0.4, 0.6, -0.3, 0.8], [6]);
  const geluOutput = await geluInput.geluAsync(backend);
  await geluOutput.mul(geluUpstream).sum().backwardAsync();
  const geluReference = new Tensor(values, [6], { requiresGrad: true });
  geluReference.gelu().mul(geluUpstream).sum().backward();

  for (let index = 0; index < geluInput.size; index += 1) {
    assert.ok(Math.abs(geluInput.grad![index]! - geluReference.grad![index]!) < 1e-6);
  }
});
