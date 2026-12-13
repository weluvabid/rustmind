import { WebGPUBackend } from '../src/backends/webgpu/webgpu-backend.js';
import { Tensor, crossEntropy, gelu, layerNorm, softmax } from '../src/tensor/tensor.js';
import { AdamW } from '../src/optim/adamw.js';
import { Transformer } from '../src/nn/transformer.js';
import { TokenDataset } from '../src/dataset/token-dataset.js';
import { Trainer } from '../src/training/trainer.js';
import { Generator } from '../src/inference/generator.js';
import { WebGPUResidentDecoder } from '../src/inference/webgpu-resident.js';
import { GpuAutogradGraph } from '../src/backends/webgpu/autograd.js';
import { computeTransformerGradientsWebGPU } from '../src/nn/gpu-transformer-training.js';
import { CheckpointStore } from '../src/persistence/checkpoint-store.js';
import { decodeCheckpoint, encodeCheckpoint, restoreCheckpoint } from '../src/persistence/checkpoint.js';

export interface WebGPUSmokeReport {
  readonly status: 'passed';
  readonly adapter: {
    readonly vendor: string;
    readonly architecture: string;
    readonly device: string;
    readonly description: string;
  };
  readonly limits: {
    readonly maxBufferSize: number | null;
    readonly maxStorageBufferBindingSize: number | null;
    readonly maxComputeWorkgroupsPerDimension: number | null;
    readonly maxComputeInvocationsPerWorkgroup: number | null;
  };
  readonly checks: readonly string[];
  readonly timingsMilliseconds: Readonly<Record<string, number>>;
  readonly bufferPool: {
    readonly leasedAfterRun: number;
    readonly cachedBytesBeforeDispose: number;
  };
  readonly training: {
    readonly step: number;
    readonly loss: number;
    readonly gradientNorm: number;
    readonly cpuGpuMaxAbsoluteError: number;
    readonly autogradLossAbsoluteError: number;
    readonly autogradMaxParameterGradientAbsoluteError: number;
  };
}

function assertClose(
  actual: Float32Array,
  expected: Float32Array,
  tolerance = 2e-4,
  label = 'output',
): number {
  if (actual.length !== expected.length) {
    throw new Error(`${label}: length mismatch ${actual.length} !== ${expected.length}`);
  }

  let maximumAbsoluteError = 0;

  for (let index = 0; index < actual.length; index += 1) {
    const actualValue = actual[index]!;
    const expectedValue = expected[index]!;
    const difference = Math.abs(actualValue - expectedValue);
    maximumAbsoluteError = Math.max(maximumAbsoluteError, difference);
    const allowed = tolerance * Math.max(1, Math.abs(expectedValue));

    if (!Number.isFinite(actualValue) || difference > allowed) {
      throw new Error(
        `${label}: mismatch at ${index}; GPU=${actualValue}, CPU=${expectedValue}, ` +
          `absoluteError=${difference}, allowed=${allowed}`,
      );
    }
  }

  return maximumAbsoluteError;
}

function timed<T>(timings: Record<string, number>, name: string, operation: () => Promise<T>): Promise<T> {
  const started = performance.now();
  return operation().finally(() => {
    timings[name] = performance.now() - started;
  });
}

function adapterDescription(adapter: GPUAdapter): WebGPUSmokeReport['adapter'] {
  const info = (
    adapter as GPUAdapter & {
      readonly info?: { vendor?: string; architecture?: string; device?: string; description?: string };
    }
  ).info;
  return {
    vendor: info?.vendor || 'not exposed',
    architecture: info?.architecture || 'not exposed',
    device: info?.device || 'not exposed',
    description: info?.description || 'not exposed',
  };
}

export async function runWebGPUSmokeTest(): Promise<WebGPUSmokeReport> {
  const checks: string[] = [];
  const timings: Record<string, number> = {};
  const uncapturedErrors: string[] = [];
  const deviceLosses: string[] = [];
  const backend = await WebGPUBackend.create({
    onDeviceLost: (reason, message) => deviceLosses.push(`${reason}: ${message}`),
    onUncapturedError: (message) => uncapturedErrors.push(message),
  });

  try {
    const adapter = adapterDescription(backend.adapter);
    const runtimeLimits = (
      backend.device as GPUDevice & {
        readonly limits?: {
          maxBufferSize?: number;
          maxStorageBufferBindingSize?: number;
          maxComputeWorkgroupsPerDimension?: number;
          maxComputeInvocationsPerWorkgroup?: number;
        };
      }
    ).limits;
    const limits = {
      maxBufferSize: runtimeLimits?.maxBufferSize ?? null,
      maxStorageBufferBindingSize: runtimeLimits?.maxStorageBufferBindingSize ?? null,
      maxComputeWorkgroupsPerDimension: runtimeLimits?.maxComputeWorkgroupsPerDimension ?? null,
      maxComputeInvocationsPerWorkgroup: runtimeLimits?.maxComputeInvocationsPerWorkgroup ?? null,
    };

    // Trigger first-use pipeline creation for every kernel concurrently. Validation
    // error scopes are device-global, so the backend must serialize their lifetimes.
    const firstUse = await timed(timings, 'concurrentFirstUse', async () =>
      Promise.all([
        backend.matmul(Float32Array.of(1, 2, 3, 4), Float32Array.of(5, 6, 7, 8), 2, 2, 2),
        backend.softmax(Float32Array.of(1, 2, 3, 4, 5, 6), 2, 3),
        backend.gelu(Float32Array.of(-1, 0, 1, 2)),
        backend.layerNorm(
          Float32Array.of(1, 2, 3, 4, 5, 6),
          Float32Array.of(1, 1, 1),
          Float32Array.of(0, 0, 0),
          2,
          3,
        ),
        backend.adamw(
          Float32Array.of(1, -1),
          Float32Array.of(0.2, -0.3),
          new Float32Array(2),
          new Float32Array(2),
          { step: 1, learningRate: 0.001 },
        ),
        backend.adamwApply(
          Float32Array.of(1, -1),
          Float32Array.of(0.02, -0.03),
          Float32Array.of(0.00004, 0.00009),
          { step: 1, learningRate: 0.001 },
        ),
      ]),
    );
    assertClose(
      firstUse[0],
      new Tensor([1, 2, 3, 4], [2, 2]).matmul(new Tensor([5, 6, 7, 8], [2, 2])).data,
      2e-4,
      'first-use matmul',
    );
    assertClose(firstUse[1], softmax(new Tensor([1, 2, 3, 4, 5, 6], [2, 3])).data, 2e-4, 'first-use softmax');
    assertClose(firstUse[2], gelu(new Tensor([-1, 0, 1, 2], [4])).data, 2e-4, 'first-use GELU');
    assertClose(
      firstUse[3],
      layerNorm(
        new Tensor([1, 2, 3, 4, 5, 6], [2, 3]),
        new Tensor([1, 1, 1], [3]),
        new Tensor([0, 0, 0], [3]),
      ).data,
      2e-4,
      'first-use LayerNorm',
    );
    const firstUseReferenceParameter = new Tensor([1, -1], [2], { requiresGrad: true });
    firstUseReferenceParameter.grad = Float32Array.of(0.2, -0.3);
    const firstUseReferenceOptimizer = new AdamW({ learningRate: 0.001 });
    firstUseReferenceOptimizer.step([{ name: 'weight', tensor: firstUseReferenceParameter }]);
    assertClose(firstUse[4].parameters, firstUseReferenceParameter.data, 2e-5, 'first-use AdamW');
    assertClose(firstUse[5], firstUseReferenceParameter.data, 2e-5, 'first-use AdamW parameter-only apply');
    checks.push('concurrent first-use pipeline creation across all kernels');

    // Odd dimensions exercise tile and workgroup bounds rather than only aligned cases.
    const rows = 17;
    const inner = 19;
    const columns = 11;
    const left = Float32Array.from({ length: rows * inner }, (_, index) => Math.sin(index * 0.13));
    const right = Float32Array.from({ length: inner * columns }, (_, index) => Math.cos(index * 0.07));
    const expected = new Tensor(left, [rows, inner]).matmul(new Tensor(right, [inner, columns]));
    const product = await timed(timings, 'matmulOddDimensions', () =>
      backend.matmul(left, right, rows, inner, columns),
    );
    assertClose(product, expected.data, 5e-4, 'matmul odd dimensions');
    checks.push('tiled matmul with non-aligned dimensions');

    const batchCount = 2;
    const batchRows = 3;
    const batchInner = 4;
    const batchColumns = 2;
    const batchLeft = Float32Array.from({ length: batchCount * batchRows * batchInner }, (_, index) =>
      Math.sin(index * 0.09),
    );
    const batchRight = Float32Array.from({ length: batchCount * batchInner * batchColumns }, (_, index) =>
      Math.cos(index * 0.11),
    );
    const batchExpected = new Tensor(batchLeft, [batchCount, batchRows, batchInner]).matmul(
      new Tensor(batchRight, [batchCount, batchInner, batchColumns]),
    );
    const batchProduct = await timed(timings, 'batchedMatmul', () =>
      backend.batchedMatmul(batchLeft, batchRight, batchCount, batchRows, batchInner, batchColumns),
    );
    assertClose(batchProduct, batchExpected.data, 5e-4, 'batched matmul');
    checks.push('batched matmul');

    // Fixed-capacity KV storage uses padded row/batch strides. Verify that
    // inactive capacity slots are skipped by the same tiled GPU kernel.
    const stridedBatchCount = 2;
    const stridedRows = 2;
    const stridedInner = 3;
    const stridedColumns = 2;
    const stridedRowStride = 5;
    const stridedBatchStride = stridedInner * stridedRowStride;
    const stridedLeft = Float32Array.from(
      { length: stridedBatchCount * stridedRows * stridedInner },
      (_, index) => Math.sin(index * 0.17),
    );
    const stridedRight = new Float32Array(stridedBatchCount * stridedBatchStride);
    const compactRight = new Float32Array(stridedBatchCount * stridedInner * stridedColumns);
    for (let batch = 0; batch < stridedBatchCount; batch += 1) {
      for (let row = 0; row < stridedInner; row += 1) {
        for (let column = 0; column < stridedColumns; column += 1) {
          const value = Math.cos((batch * 13 + row * 3 + column) * 0.19);
          stridedRight[batch * stridedBatchStride + row * stridedRowStride + column] = value;
          compactRight[(batch * stridedInner + row) * stridedColumns + column] = value;
        }
      }
    }
    const stridedExpected = new Tensor(stridedLeft, [stridedBatchCount, stridedRows, stridedInner]).matmul(
      new Tensor(compactRight, [stridedBatchCount, stridedInner, stridedColumns]),
    );
    const stridedProduct = await timed(timings, 'stridedBatchedMatmul', () =>
      backend.batchedMatmulRightStrided(
        stridedLeft,
        stridedRight,
        stridedBatchCount,
        stridedRows,
        stridedInner,
        stridedColumns,
        stridedRowStride,
        stridedBatchStride,
      ),
    );
    assertClose(stridedProduct, stridedExpected.data, 5e-4, 'strided batched matmul');
    checks.push('strided batched matmul for fixed-capacity KV cache');

    // Widths around the 256-lane workgroup boundary catch reduction indexing errors.
    for (const width of [1, 255, 256, 257, 513]) {
      const values = Float32Array.from({ length: 2 * width }, (_, index) => Math.sin(index * 0.031) * 12);
      const expectedSoftmax = softmax(new Tensor(values, [2, width]));
      const actualSoftmax = await backend.softmax(values, 2, width);
      assertClose(actualSoftmax, expectedSoftmax.data, 6e-4, `softmax width ${width}`);

      const gamma = Float32Array.from({ length: width }, (_, index) => 0.8 + index / 1000);
      const beta = Float32Array.from({ length: width }, (_, index) => (index % 7) / 100);
      const expectedNorm = layerNorm(
        new Tensor(values, [2, width]),
        new Tensor(gamma, [width]),
        new Tensor(beta, [width]),
      );
      const actualNorm = await backend.layerNorm(values, gamma, beta, 2, width);
      assertClose(actualNorm, expectedNorm.data, 8e-4, `LayerNorm width ${width}`);
    }
    checks.push('softmax and LayerNorm widths 1, 255, 256, 257 and 513');

    const geluValues = Float32Array.from({ length: 513 }, (_, index) => (index - 256) / 32);
    assertClose(
      await backend.gelu(geluValues),
      gelu(new Tensor(geluValues, [geluValues.length])).data,
      3e-4,
      'GELU',
    );
    checks.push('GELU across multiple workgroups');

    // Two optimizer steps validate moment carry-over and bias correction, not just step one.
    const initialParameters = Float32Array.from([1, -2, 0.5, 3]);
    const gradients = [Float32Array.from([0.2, -0.4, 0.1, 0.3]), Float32Array.from([-0.1, 0.25, 0.05, -0.2])];
    // Keep the CPU reference and GPU input independent. Tensor normally aliases
    // Float32Array input unless copy: true is requested; sharing this array makes
    // the CPU optimizer mutate the GPU's next-step input before dispatch.
    const referenceParameter = new Tensor(initialParameters.slice(), [4], { requiresGrad: true });
    const referenceOptimizer = new AdamW({ learningRate: 0.001, weightDecay: 0.01 });
    let gpuParameters = initialParameters.slice();
    let gpuFirstMoment = new Float32Array(4);
    let gpuSecondMoment = new Float32Array(4);

    for (let index = 0; index < gradients.length; index += 1) {
      referenceParameter.grad = gradients[index]!.slice();
      referenceOptimizer.step([{ name: 'weight', tensor: referenceParameter }]);
      const update = await backend.adamw(gpuParameters, gradients[index]!, gpuFirstMoment, gpuSecondMoment, {
        step: index + 1,
        learningRate: 0.001,
        weightDecay: 0.01,
      });
      gpuParameters = update.parameters;
      gpuFirstMoment = update.firstMoment;
      gpuSecondMoment = update.secondMoment;
    }

    const referenceState = referenceOptimizer.getState().parameters[0]!;

    // Diagnostic snapshot: all values below are already in scope and represent
    // the final state after the same two updates on GPU and CPU.
    console.table(
      Array.from({ length: initialParameters.length }, (_, index) => ({
        index,
        initialParameter: initialParameters[index],
        step1Gradient: gradients[0]![index],
        step2Gradient: gradients[1]![index],
        gpuParameter: gpuParameters[index],
        cpuParameter: referenceParameter.data[index],
        parameterAbsoluteError: Math.abs(gpuParameters[index]! - referenceParameter.data[index]!),
        gpuFirstMoment: gpuFirstMoment[index],
        cpuFirstMoment: referenceState.firstMoment[index],
        firstMomentAbsoluteError: Math.abs(gpuFirstMoment[index]! - referenceState.firstMoment[index]!),
        gpuSecondMoment: gpuSecondMoment[index],
        cpuSecondMoment: referenceState.secondMoment[index],
        secondMomentAbsoluteError: Math.abs(gpuSecondMoment[index]! - referenceState.secondMoment[index]!),
      })),
    );

    assertClose(gpuParameters, referenceParameter.data, 3e-5, 'AdamW parameters');
    assertClose(gpuFirstMoment, referenceState.firstMoment, 3e-5, 'AdamW first moment');
    assertClose(gpuSecondMoment, referenceState.secondMoment, 3e-5, 'AdamW second moment');
    checks.push('AdamW two-step update and optimizer moments');

    // Concurrent first-use requests must share safely-created pipelines and isolated buffers.
    const concurrentCases = [
      { rows: 5, inner: 7, columns: 3 },
      { rows: 9, inner: 5, columns: 13 },
      { rows: 2, inner: 17, columns: 6 },
    ];
    await timed(timings, 'concurrentMatmul', async () => {
      await Promise.all(
        concurrentCases.map(async (shape, caseIndex) => {
          const a = Float32Array.from({ length: shape.rows * shape.inner }, (_, index) =>
            Math.sin((index + caseIndex) * 0.17),
          );
          const b = Float32Array.from({ length: shape.inner * shape.columns }, (_, index) =>
            Math.cos((index + caseIndex) * 0.11),
          );
          const cpu = new Tensor(a, [shape.rows, shape.inner]).matmul(
            new Tensor(b, [shape.inner, shape.columns]),
          );
          const gpu = await backend.matmul(a, b, shape.rows, shape.inner, shape.columns);
          assertClose(gpu, cpu.data, 5e-4, `concurrent matmul ${caseIndex}`);
        }),
      );
    });
    checks.push('concurrent dispatch and pipeline reuse');

    // Exercise actual Transformer forward, asynchronous backward and GPU optimizer update.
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
      20261129,
    );
    const tokens = Int32Array.of(256, 82, 117, 115);
    const cpuLogits = model.forward(tokens, {
      batchSize: 1,
      sequenceLength: tokens.length,
      trackGradients: false,
    });
    const gpuLogits = await model.forwardAsync(
      tokens,
      {
        batchSize: 1,
        sequenceLength: tokens.length,
        trackGradients: false,
      },
      backend,
    );
    const cpuGpuMaxAbsoluteError = assertClose(
      gpuLogits.data,
      cpuLogits.data,
      1e-3,
      'Transformer forward parity',
    );

    const dataset = new TokenDataset([
      'Rust futures are asynchronous computations. Poll returns Pending or Ready.',
    ]);
    const trainer = new Trainer(model, {
      batchSize: 1,
      sequenceLength: 4,
      optimizer: { learningRate: 0.001, weightDecay: 0.01, maxGradientNorm: 1 },
      seed: 20261129,
    });
    const batch = dataset.sampleBatch(1, 4, trainer.random);

    // Compare the complete GPU autograd graph against the eager CPU reference
    // before either optimizer mutates the shared model parameters.
    model.zeroGrad();
    const cpuTrainingLogits = model.forward(batch.inputs, {
      batchSize: batch.batchSize,
      sequenceLength: batch.sequenceLength,
    });
    const cpuTrainingLoss = crossEntropy(cpuTrainingLogits, batch.targets);
    cpuTrainingLoss.backward();
    const cpuParameterGradients = new Map(
      model.parameters.map((entry) => [entry.name, entry.tensor.grad!.slice()] as const),
    );
    const gpuAutograd = await timed(timings, 'transformerGpuAutogradForwardBackward', () =>
      computeTransformerGradientsWebGPU(
        model,
        batch.inputs,
        batch.targets,
        batch.batchSize,
        batch.sequenceLength,
        backend,
      ),
    );
    assertClose(
      Float32Array.of(gpuAutograd.loss),
      cpuTrainingLoss.data,
      3e-3,
      'GPU Transformer cross-entropy loss',
    );
    let maximumGradientError = 0;
    for (const entry of model.parameters) {
      const reference = cpuParameterGradients.get(entry.name);
      const actual = gpuAutograd.gradients.get(entry.name);
      if (reference === undefined || actual === undefined) {
        throw new Error(`Missing CPU/GPU Transformer gradient for ${entry.name}`);
      }
      maximumGradientError = Math.max(
        maximumGradientError,
        assertClose(actual, reference, 5e-3, `GPU Transformer gradient ${entry.name}`),
      );
    }
    model.zeroGrad();

    // Batch > 1 exercises the batch/head interleave in QKV splitting, head
    // merging, position-embedding reduction and tied-embedding accumulation.
    const multiBatchInputs = Int32Array.of(256, 82, 117, 256, 80, 111);
    const multiBatchTargets = Int32Array.of(82, 117, 115, 80, 111, 99);
    const multiBatchCpuLogits = model.forward(multiBatchInputs, {
      batchSize: 2,
      sequenceLength: 3,
    });
    const multiBatchCpuLoss = crossEntropy(multiBatchCpuLogits, multiBatchTargets);
    multiBatchCpuLoss.backward();
    const multiBatchCpuGradients = new Map(
      model.parameters.map((entry) => [entry.name, entry.tensor.grad!.slice()] as const),
    );
    const multiBatchGpu = await timed(timings, 'transformerGpuAutogradBatch2', () =>
      computeTransformerGradientsWebGPU(model, multiBatchInputs, multiBatchTargets, 2, 3, backend),
    );
    assertClose(
      Float32Array.of(multiBatchGpu.loss),
      multiBatchCpuLoss.data,
      3e-3,
      'Batch-2 GPU Transformer loss',
    );
    for (const entry of model.parameters) {
      const reference = multiBatchCpuGradients.get(entry.name);
      const actual = multiBatchGpu.gradients.get(entry.name);
      if (reference === undefined || actual === undefined) {
        throw new Error(`Missing batch-2 CPU/GPU Transformer gradient for ${entry.name}`);
      }
      maximumGradientError = Math.max(
        maximumGradientError,
        assertClose(actual, reference, 5e-3, `Batch-2 GPU Transformer gradient ${entry.name}`),
      );
    }
    model.zeroGrad();

    const referenceModel = new Transformer(model.config, 1);
    referenceModel.loadParameterState(model.getParameterState());
    const referenceTrainer = new Trainer(referenceModel, trainer.config);
    const referenceTraining = referenceTrainer.trainBatch(batch);
    const training = await timed(timings, 'transformerGpuTrainingStep', () =>
      trainer.trainBatchWebGPU(batch, backend),
    );

    if (!Number.isFinite(training.loss) || !Number.isFinite(training.gradientNorm)) {
      throw new Error('GPU training produced a non-finite loss or gradient norm');
    }
    if (Math.abs(training.loss - gpuAutograd.loss) > 3e-3) {
      throw new Error(
        `GPU Trainer loss changed before the first optimizer update: ${training.loss} vs ${gpuAutograd.loss}`,
      );
    }
    if (Math.abs(training.loss - referenceTraining.loss) > 3e-3) {
      throw new Error(
        `GPU optimizer training loss differs from CPU reference: ${training.loss} vs ${referenceTraining.loss}`,
      );
    }
    assertClose(
      Float32Array.of(training.gradientNorm, training.clipScale),
      Float32Array.of(referenceTraining.gradientNorm, referenceTraining.clipScale),
      5e-3,
      'GPU global gradient norm and clipping scale',
    );
    for (const parameter of model.parameters) {
      const reference = referenceModel.parameters.find((entry) => entry.name === parameter.name);
      if (reference === undefined) throw new Error(`Missing CPU optimizer parameter ${parameter.name}`);
      assertClose(
        parameter.tensor.data,
        reference.tensor.data,
        5e-3,
        `GPU AdamW parameter ${parameter.name}`,
      );
    }
    const gpuMoments = trainer.getState().optimizer.parameters;
    const cpuMoments = referenceTrainer.getState().optimizer.parameters;
    if (gpuMoments.length !== cpuMoments.length)
      throw new Error('GPU AdamW moment count differs from CPU reference');
    for (let index = 0; index < gpuMoments.length; index += 1) {
      assertClose(
        gpuMoments[index]!.firstMoment,
        cpuMoments[index]!.firstMoment,
        5e-3,
        `GPU AdamW first moment ${gpuMoments[index]!.name}`,
      );
      assertClose(
        gpuMoments[index]!.secondMoment,
        cpuMoments[index]!.secondMoment,
        5e-3,
        `GPU AdamW second moment ${gpuMoments[index]!.name}`,
      );
    }
    checks.push(
      'Full Transformer GPU autograd matches CPU loss and every parameter gradient at batch sizes 1 and 2',
    );
    checks.push('Device-resident AdamW parameters and moments match the CPU reference update');
    checks.push('Transformer CPU/GPU forward parity and one GPU-resident-graph training step');

    const multiStepRun = await trainer.trainWebGPU(dataset, 3, backend);
    if (multiStepRun.completedSteps !== 3 || trainer.getState().step !== 4) {
      throw new Error('Persistent GPU training did not complete the expected optimizer steps');
    }
    checks.push('Multi-step training reuses resident model parameters and AdamW moments');

    let resumedTrainer: Trainer | undefined;
    const checkpointStore = new CheckpointStore();
    const checkpointId = 'webgpu-smoke-resume';
    try {
      const checkpointBytes = encodeCheckpoint(model, trainer);
      await checkpointStore.save(checkpointId, checkpointBytes);
      await checkpointStore.close();
      const reopenedStore = new CheckpointStore();
      try {
        const persistedBytes = await reopenedStore.load(checkpointId);
        if (persistedBytes === undefined)
          throw new Error('IndexedDB checkpoint was not found after reopening the store');
        const resumedModel = new Transformer(model.config, 1);
        resumedTrainer = new Trainer(resumedModel, trainer.config);
        restoreCheckpoint(decodeCheckpoint(persistedBytes), resumedModel, resumedTrainer);
        await trainer.trainWebGPU(dataset, 1, backend);
        await resumedTrainer.trainWebGPU(dataset, 1, backend);
        const expectedParameters = model.getParameterState();
        const actualParameters = resumedModel.getParameterState();
        for (let index = 0; index < expectedParameters.length; index += 1) {
          assertClose(
            actualParameters[index]!.values,
            expectedParameters[index]!.values,
            1e-5,
            `IndexedDB resume parameter ${expectedParameters[index]!.name}`,
          );
        }
        const resumedOptimizer = resumedTrainer.getState().optimizer;
        const expectedOptimizer = trainer.getState().optimizer;
        if (
          resumedOptimizer.step !== expectedOptimizer.step ||
          resumedOptimizer.parameters.length !== expectedOptimizer.parameters.length
        ) {
          throw new Error('IndexedDB resume restored a different optimizer state');
        }
        for (let index = 0; index < expectedOptimizer.parameters.length; index += 1) {
          assertClose(
            resumedOptimizer.parameters[index]!.firstMoment,
            expectedOptimizer.parameters[index]!.firstMoment,
            1e-5,
            `IndexedDB resumed first moment ${expectedOptimizer.parameters[index]!.name}`,
          );
          assertClose(
            resumedOptimizer.parameters[index]!.secondMoment,
            expectedOptimizer.parameters[index]!.secondMoment,
            1e-5,
            `IndexedDB resumed second moment ${expectedOptimizer.parameters[index]!.name}`,
          );
        }
        checks.push(
          'IndexedDB checkpoint survives store reopening and resumes GPU training deterministically',
        );
      } finally {
        await reopenedStore.delete(checkpointId).catch(() => undefined);
        await reopenedStore.close();
      }
    } finally {
      await checkpointStore.close();
    }

    // Validate the full resident prompt-prefill and incremental decode logits,
    // not merely their sampled token IDs. This covers the new embedding,
    // causal-softmax, QKV cache-write, head-merge and last-row kernels.
    const residentDecoder = await WebGPUResidentDecoder.create(model, backend);
    try {
      const residentPrefillLogits = await timed(timings, 'transformerGpuResidentPrefill', () =>
        residentDecoder.prefill(tokens),
      );
      const promptReference = await model.forwardAsync(
        tokens,
        {
          batchSize: 1,
          sequenceLength: tokens.length,
          trackGradients: false,
        },
        backend,
      );
      const promptReferenceLogits = promptReference.data.subarray(
        promptReference.data.length - model.config.vocabSize,
      );
      assertClose(residentPrefillLogits, promptReferenceLogits, 2e-3, 'GPU-resident prompt prefill logits');

      const nextToken = 91;
      const residentDecodeLogits = await timed(timings, 'transformerGpuResidentDecode', () =>
        residentDecoder.decode(nextToken, tokens.length),
      );
      const extendedTokens = Int32Array.from([...tokens, nextToken]);
      const extendedReference = await model.forwardAsync(
        extendedTokens,
        {
          batchSize: 1,
          sequenceLength: extendedTokens.length,
          trackGradients: false,
        },
        backend,
      );
      const expectedDecodeLogits = extendedReference.data.subarray(
        extendedReference.data.length - model.config.vocabSize,
      );
      assertClose(residentDecodeLogits, expectedDecodeLogits, 2e-3, 'GPU-resident incremental decode logits');
    } finally {
      await residentDecoder.dispose();
    }
    checks.push('GPU-resident prefill and incremental decode logits match full-context WebGPU reference');

    // Measure steady-state incremental inference before the context window
    // fills. The uncached WebGPU generator is the token-for-token reference.
    const generator = new Generator(model);
    const generationOptions = {
      maxNewTokens: 4,
      temperature: 0,
      stopAtEos: false,
      seed: 20261129,
    };
    const referenceGeneration = await timed(timings, 'transformerWebGPUGenerationReference', () =>
      generator.generateWebGPU('Rust async', generationOptions, backend),
    );
    const cachedGeneration = await timed(timings, 'transformerWebGPUGenerationCached', () =>
      generator.generateWebGPUCached('Rust async', generationOptions, backend),
    );

    if (
      referenceGeneration.tokenIds.length !== cachedGeneration.tokenIds.length ||
      referenceGeneration.tokenIds.some((token, index) => token !== cachedGeneration.tokenIds[index])
    ) {
      throw new Error('Cached WebGPU generation diverged from the uncached reference');
    }
    checks.push('GPU-resident incremental KV-cache generation parity without context rollover');

    // Keep rollover correctness separate from the steady-state performance
    // measurement: learned absolute positions require cache reconstruction
    // when the sliding window advances.
    const rolloverOptions = { ...generationOptions, maxNewTokens: 8 };
    const rolloverReference = await generator.generateWebGPU('Rust async', rolloverOptions, backend);
    const rolloverCached = await generator.generateWebGPUCached('Rust async', rolloverOptions, backend);
    if (
      rolloverReference.tokenIds.length !== rolloverCached.tokenIds.length ||
      rolloverReference.tokenIds.some((token, index) => token !== rolloverCached.tokenIds[index])
    ) {
      throw new Error('Cached WebGPU generation diverged after context-window rollover');
    }
    checks.push('GPU-resident KV-cache parity across context rollover');

    // GPU-resident execution foundation: upload once, encode dependent operations
    // into one command buffer, and read back only the final result.
    const residentA = backend.createGpuTensor(
      new Float32Array([1, 2, 3, 4, 5, 6]),
      [2, 3],
      'smoke-resident-a',
    );
    const residentB = backend.createGpuTensor(
      new Float32Array([1, 2, 3, 4, 5, 6]),
      [3, 2],
      'smoke-resident-b',
    );
    let residentProduct: import('../src/backends/webgpu/gpu-tensor.js').GpuTensor | undefined;
    let residentOutput: import('../src/backends/webgpu/gpu-tensor.js').GpuTensor | undefined;
    try {
      const commandBatch = backend.createCommandBatch();
      try {
        residentProduct = await commandBatch.matmul(residentA, residentB);
        residentOutput = await commandBatch.gelu(residentProduct);
        commandBatch.commit('resident-matmul-gelu-smoke');
      } catch (error) {
        await commandBatch.dispose();
        throw error;
      }
      const actual = await backend.readGpuTensor(residentOutput);
      const expected = new Float32Array([22, 28, 49, 64]).map((value) => {
        const inner = 0.7978845608 * (value + 0.044715 * value * value * value);
        return 0.5 * value * (1 + Math.tanh(inner));
      });
      assertClose(actual, expected, 1e-4, 'GPU-resident batched matmul/GELU');
    } finally {
      await Promise.all([
        residentOutput?.dispose(),
        residentProduct?.dispose(),
        residentA.dispose(),
        residentB.dispose(),
      ]);
    }
    checks.push('GPU-resident tensors and single-submit dependent command batch');

    // Validate device-resident reverse-mode differentiation independently.
    // The graph is submitted once; only the scalar objective and final parameter
    // gradients are read back for comparison with the CPU reference.
    const graph = new GpuAutogradGraph(backend);
    try {
      const xValues = Float32Array.of(0.2, -0.4, 0.7, 1.1, -0.3, 0.5);
      const weightValues = Float32Array.of(0.3, 0.8, -0.2, 0.5, 0.9, -0.6);
      const gammaValues = Float32Array.of(1.1, 0.9);
      const betaValues = Float32Array.of(0.05, -0.1);
      const gpuX = await graph.upload(xValues, [2, 3], true, 'autograd-input');
      const gpuWeight = await graph.upload(weightValues, [3, 2], true, 'autograd-weight');
      const gpuGamma = await graph.upload(gammaValues, [2], true, 'autograd-gamma');
      const gpuBeta = await graph.upload(betaValues, [2], true, 'autograd-beta');
      const projected = await graph.matmul(gpuX, gpuWeight);
      const activated = await graph.gelu(projected);
      const normalized = await graph.layerNorm(activated, gpuGamma, gpuBeta);
      const squared = await graph.multiply(normalized, normalized);
      const loss = await graph.sum(squared);
      await graph.backward(loss);
      graph.commit('device-autograd-forward-backward');

      const gpuLoss = await graph.read(loss);
      const gpuXGradient = await graph.readGradient(gpuX);
      const gpuWeightGradient = await graph.readGradient(gpuWeight);
      const gpuGammaGradient = await graph.readGradient(gpuGamma);
      const gpuBetaGradient = await graph.readGradient(gpuBeta);

      const cpuX = new Tensor(xValues.slice(), [2, 3], { requiresGrad: true });
      const cpuWeight = new Tensor(weightValues.slice(), [3, 2], { requiresGrad: true });
      const cpuGamma = new Tensor(gammaValues.slice(), [2], { requiresGrad: true });
      const cpuBeta = new Tensor(betaValues.slice(), [2], { requiresGrad: true });
      const cpuNormalized = cpuX.matmul(cpuWeight).gelu().layerNorm(cpuGamma, cpuBeta);
      const cpuLoss = cpuNormalized.mul(cpuNormalized).sum();
      cpuLoss.backward();

      assertClose(gpuLoss, cpuLoss.data, 3e-4, 'GPU autograd loss');
      assertClose(gpuXGradient, cpuX.grad!, 5e-4, 'GPU input gradient');
      assertClose(gpuWeightGradient, cpuWeight.grad!, 5e-4, 'GPU weight gradient');
      assertClose(gpuGammaGradient, cpuGamma.grad!, 5e-4, 'GPU LayerNorm gamma gradient');
      assertClose(gpuBetaGradient, cpuBeta.grad!, 5e-4, 'GPU LayerNorm beta gradient');
    } finally {
      await graph.dispose();
    }
    checks.push(
      'GPU-resident reverse-mode autograd: matmul, GELU, LayerNorm, gradient accumulation and scalar loss',
    );

    await trainer.disposeWebGPUState(backend);
    if (resumedTrainer !== undefined) await resumedTrainer.disposeWebGPUState(backend);
    if (backend.bufferPool.leasedCount !== 0) {
      throw new Error(`GPU buffer leak: ${backend.bufferPool.leasedCount} buffers remain leased`);
    }
    if (uncapturedErrors.length > 0) {
      throw new Error(`Uncaptured WebGPU errors: ${uncapturedErrors.join('; ')}`);
    }
    if (deviceLosses.length > 0) {
      throw new Error(`WebGPU device was lost: ${deviceLosses.join('; ')}`);
    }

    return {
      status: 'passed',
      adapter,
      limits,
      checks,
      timingsMilliseconds: timings,
      bufferPool: {
        leasedAfterRun: backend.bufferPool.leasedCount,
        cachedBytesBeforeDispose: backend.bufferPool.cachedByteLength,
      },
      training: {
        step: training.step,
        loss: training.loss,
        gradientNorm: training.gradientNorm,
        cpuGpuMaxAbsoluteError,
        autogradLossAbsoluteError: Math.abs(gpuAutograd.loss - cpuTrainingLoss.data[0]!),
        autogradMaxParameterGradientAbsoluteError: maximumGradientError,
      },
    };
  } finally {
    await backend.dispose();
  }
}
