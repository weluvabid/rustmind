import { Random } from '../core/random.js';
import { TokenDataset, TrainingBatch } from '../dataset/token-dataset.js';
import type { AsyncMathBackend } from '../tensor/tensor.js';
import { crossEntropy } from '../tensor/tensor.js';
import { AdamW } from '../optim/adamw.js';
import type { AdamWBackend, AdamWConfig } from '../optim/adamw.js';
import { Transformer } from '../nn/transformer.js';
import type { GpuAutogradBackend, GpuTrainingBackend } from '../backends/webgpu/autograd.js';
import type { GpuTensor } from '../backends/webgpu/gpu-tensor.js';
import { computeTransformerGradientsWebGPU } from '../nn/gpu-transformer-training.js';

export interface TrainerConfig {
  readonly batchSize: number;
  readonly sequenceLength: number;
  readonly optimizer: AdamWConfig;
  readonly seed?: number;
}

export interface TrainingStepResult {
  readonly step: number;
  readonly loss: number;
  readonly gradientNorm: number;
  readonly clipScale: number;
}

export interface TrainingCallbacks {
  readonly onStep?: (result: TrainingStepResult) => void;
  readonly onStepTiming?: (result: TrainingStepResult, elapsedMilliseconds: number) => void;
  readonly signal?: AbortSignal;
}

export interface TrainingRunResult {
  readonly completedSteps: number;
  readonly stopped: boolean;
  readonly lastStep: TrainingStepResult | null;
}

function supportsGpuAutogradBackend(
  backend: AsyncMathBackend & AdamWBackend,
): backend is AsyncMathBackend & AdamWBackend & GpuAutogradBackend {
  const candidate = backend as Partial<GpuAutogradBackend>;
  return (
    typeof candidate.createCommandBatch === 'function' &&
    typeof candidate.createGpuTensor === 'function' &&
    typeof candidate.readGpuTensor === 'function'
  );
}

interface GpuTrainingState {
  readonly generation: number;
  readonly parameters: Map<string, GpuTensor>;
  readonly moments: Map<string, { readonly first: GpuTensor; readonly second: GpuTensor }>;
  step: number;
}

function supportsGpuTrainingBackend(
  backend: AsyncMathBackend & AdamWBackend,
): backend is AsyncMathBackend & AdamWBackend & GpuTrainingBackend {
  const candidate = backend as Partial<GpuTrainingBackend>;
  return (
    supportsGpuAutogradBackend(backend) &&
    typeof candidate.adamwStepDevice === 'function' &&
    typeof candidate.globalGradientNormDevice === 'function'
  );
}

export class Trainer {
  readonly model: Transformer;
  readonly optimizer: AdamW;
  readonly config: TrainerConfig;
  readonly random: Random;
  private readonly evaluationRandom: Random;
  private steps = 0;
  private gpuStateGeneration = 0;
  private gpuStateDirty = false;
  private gpuTrainingActive = false;
  private readonly gpuTrainingStates = new Map<GpuTrainingBackend, GpuTrainingState>();

  constructor(model: Transformer, config: TrainerConfig) {
    if (!Number.isSafeInteger(config.batchSize) || config.batchSize <= 0) {
      throw new RangeError('batchSize must be a positive integer');
    }

    if (
      !Number.isSafeInteger(config.sequenceLength) ||
      config.sequenceLength <= 0 ||
      config.sequenceLength > model.config.contextLength
    ) {
      throw new RangeError(`sequenceLength must be in [1, ${model.config.contextLength}]`);
    }

    this.model = model;
    this.config = Object.freeze({ ...config });
    this.optimizer = new AdamW(config.optimizer);
    this.random = new Random(config.seed ?? 0x54524149);
    this.evaluationRandom = new Random((config.seed ?? 0x54524149) ^ 0x4556414c);
  }

  trainBatch(batch: TrainingBatch): TrainingStepResult {
    if (this.gpuTrainingActive || this.gpuStateDirty)
      throw new Error('Synchronize or restore WebGPU state before running CPU training');
    if (batch.batchSize !== this.config.batchSize || batch.sequenceLength !== this.config.sequenceLength) {
      throw new RangeError('Training batch dimensions do not match trainer configuration');
    }

    if (
      batch.inputs.length !== batch.batchSize * batch.sequenceLength ||
      batch.targets.length !== batch.inputs.length
    ) {
      throw new RangeError('Training batch arrays do not match batch dimensions');
    }

    if (batch.sequenceLength > this.model.config.contextLength) {
      throw new RangeError('Training batch exceeds model context length');
    }

    this.model.zeroGrad();
    const logits = this.model.forward(batch.inputs, {
      batchSize: batch.batchSize,
      sequenceLength: batch.sequenceLength,
    });
    const loss = crossEntropy(logits, batch.targets);

    if (!Number.isFinite(loss.data[0])) {
      throw new RangeError('Training loss is non-finite');
    }

    loss.backward();
    const update = this.optimizer.step(this.model.parameters);
    this.steps += 1;

    return {
      step: this.steps,
      loss: loss.data[0]!,
      gradientNorm: update.gradientNorm,
      clipScale: update.clipScale,
    };
  }

  async trainBatchWebGPU(
    batch: TrainingBatch,
    backend: AsyncMathBackend & AdamWBackend,
  ): Promise<TrainingStepResult> {
    if (this.gpuTrainingActive)
      throw new Error('A WebGPU training operation is already active for this trainer');
    this.gpuTrainingActive = true;
    try {
      const result = await this.trainBatchWebGPUInternal(batch, backend);
      if (supportsGpuTrainingBackend(backend)) await this.syncWebGPUStateInternal(backend);
      return result;
    } finally {
      this.gpuTrainingActive = false;
    }
  }

  private async trainBatchWebGPUInternal(
    batch: TrainingBatch,
    backend: AsyncMathBackend & AdamWBackend,
  ): Promise<TrainingStepResult> {
    if (supportsGpuTrainingBackend(backend)) {
      return this.trainBatchGpuDevice(batch, backend);
    }
    if (supportsGpuAutogradBackend(backend)) {
      return this.trainBatchGpuAutograd(batch, backend);
    }

    if (batch.batchSize !== this.config.batchSize || batch.sequenceLength !== this.config.sequenceLength) {
      throw new RangeError('Training batch dimensions do not match trainer configuration');
    }

    if (
      batch.inputs.length !== batch.batchSize * batch.sequenceLength ||
      batch.targets.length !== batch.inputs.length
    ) {
      throw new RangeError('Training batch arrays do not match batch dimensions');
    }

    if (batch.sequenceLength > this.model.config.contextLength) {
      throw new RangeError('Training batch exceeds model context length');
    }

    this.model.zeroGrad();
    const logits = await this.model.forwardAsync(
      batch.inputs,
      {
        batchSize: batch.batchSize,
        sequenceLength: batch.sequenceLength,
      },
      backend,
    );
    const loss = crossEntropy(logits, batch.targets);

    if (!Number.isFinite(loss.data[0])) {
      throw new RangeError('Training loss is non-finite');
    }

    await loss.backwardAsync();
    const update = await this.optimizer.stepWebGPU(this.model.parameters, backend);
    this.steps += 1;

    return {
      step: this.steps,
      loss: loss.data[0]!,
      gradientNorm: update.gradientNorm,
      clipScale: update.clipScale,
    };
  }

  private async trainBatchGpuDevice(
    batch: TrainingBatch,
    backend: GpuTrainingBackend,
  ): Promise<TrainingStepResult> {
    this.validateTrainingBatch(batch);
    const state = await this.ensureGpuTrainingState(backend);
    const result = await computeTransformerGradientsWebGPU(
      this.model,
      batch.inputs,
      batch.targets,
      batch.batchSize,
      batch.sequenceLength,
      backend,
      { parameterTensors: state.parameters, retainGradientTensors: true },
    );
    if (!Number.isFinite(result.loss) || result.gradientTensors === undefined) {
      await Promise.all(
        [...(result.gradientTensors?.values() ?? [])].map(async (tensor) => {
          if (!tensor.isDisposed) await tensor.dispose().catch(() => undefined);
        }),
      );
      throw new RangeError('GPU training did not produce finite loss and resident gradients');
    }

    try {
      const update = this.optimizer.prepareDeviceStep(result.gradientNorm);
      const entries = this.model.parameters.map((parameter) => {
        const deviceParameter = state.parameters.get(parameter.name);
        const moments = state.moments.get(parameter.name);
        const gradient = result.gradientTensors!.get(parameter.name);
        if (deviceParameter === undefined || moments === undefined || gradient === undefined) {
          throw new Error(`GPU optimizer state is incomplete for ${parameter.name}`);
        }
        return {
          name: parameter.name,
          parameter: deviceParameter,
          gradient,
          firstMoment: moments.first,
          secondMoment: moments.second,
        };
      });

      const optimizerConfig = this.optimizer.getState().config;
      await backend.adamwStepDevice(entries, {
        step: update.step,
        learningRate: optimizerConfig.learningRate,
        beta1: optimizerConfig.beta1,
        beta2: optimizerConfig.beta2,
        epsilon: optimizerConfig.epsilon,
        weightDecay: optimizerConfig.weightDecay,
        clipScale: update.clipScale,
      });
      this.optimizer.commitDeviceStep(update.step);
      state.step = update.step;
      this.steps += 1;
      this.gpuStateDirty = true;

      return {
        step: this.steps,
        loss: result.loss,
        gradientNorm: update.gradientNorm,
        clipScale: update.clipScale,
      };
    } finally {
      await Promise.all(
        [...result.gradientTensors.values()].map(async (tensor) => {
          if (!tensor.isDisposed) await tensor.dispose();
        }),
      );
    }
  }

  private validateTrainingBatch(batch: TrainingBatch): void {
    if (batch.batchSize !== this.config.batchSize || batch.sequenceLength !== this.config.sequenceLength) {
      throw new RangeError('Training batch dimensions do not match trainer configuration');
    }
    const expectedSize = batch.batchSize * batch.sequenceLength;
    if (batch.inputs.length !== expectedSize || batch.targets.length !== expectedSize) {
      throw new RangeError('Training batch arrays do not match batch dimensions');
    }
    if (batch.sequenceLength > this.model.config.contextLength) {
      throw new RangeError('Training batch exceeds model context length');
    }
  }

  private async ensureGpuTrainingState(backend: GpuTrainingBackend): Promise<GpuTrainingState> {
    const existing = this.gpuTrainingStates.get(backend);
    if (existing !== undefined && existing.generation === this.gpuStateGeneration) return existing;
    if (existing !== undefined) await this.disposeGpuTrainingState(existing);

    const optimizerState = this.optimizer.getState();
    const savedMoments = new Map(optimizerState.parameters.map((entry) => [entry.name, entry] as const));
    const parameters = new Map<string, GpuTensor>();
    const moments = new Map<string, { first: GpuTensor; second: GpuTensor }>();
    try {
      for (const parameter of this.model.parameters) {
        const saved = savedMoments.get(parameter.name);
        parameters.set(
          parameter.name,
          backend.createGpuTensor(
            parameter.tensor.data,
            parameter.tensor.shape,
            `training-parameter:${parameter.name}`,
          ),
        );
        moments.set(parameter.name, {
          first: backend.createGpuTensor(
            saved?.firstMoment ?? new Float32Array(parameter.tensor.size),
            parameter.tensor.shape,
            `adamw-first-moment:${parameter.name}`,
          ),
          second: backend.createGpuTensor(
            saved?.secondMoment ?? new Float32Array(parameter.tensor.size),
            parameter.tensor.shape,
            `adamw-second-moment:${parameter.name}`,
          ),
        });
      }
    } catch (error) {
      await Promise.all(
        [
          ...parameters.values(),
          ...[...moments.values()].flatMap((entry) => [entry.first, entry.second]),
        ].map(async (tensor) => {
          if (!tensor.isDisposed) await tensor.dispose().catch(() => undefined);
        }),
      );
      throw error;
    }

    const state: GpuTrainingState = {
      generation: this.gpuStateGeneration,
      parameters,
      moments,
      step: this.steps,
    };
    this.gpuTrainingStates.set(backend, state);
    return state;
  }

  private invalidateGpuTrainingStates(): void {
    if (this.gpuTrainingStates.size === 0) return;
    this.gpuStateGeneration += 1;
    for (const [backend, state] of this.gpuTrainingStates) {
      this.gpuTrainingStates.delete(backend);
      void this.disposeGpuTrainingState(state);
    }
  }

  private async disposeGpuTrainingState(state: GpuTrainingState): Promise<void> {
    const tensors = [
      ...state.parameters.values(),
      ...[...state.moments.values()].flatMap((entry) => [entry.first, entry.second]),
    ];
    await Promise.all(
      tensors.map(async (tensor) => {
        if (!tensor.isDisposed) await tensor.dispose().catch(() => undefined);
      }),
    );
  }

  /** Releases this trainer's resident parameters and AdamW moments after syncing any pending step. */
  async disposeWebGPUState(backend: GpuTrainingBackend): Promise<void> {
    if (this.gpuTrainingActive) throw new Error('Cannot dispose GPU training state while training is active');
    const state = this.gpuTrainingStates.get(backend);
    if (state === undefined) return;
    try {
      if (this.gpuStateDirty) await this.syncWebGPUStateInternal(backend);
    } finally {
      // Disposal is a resource-lifecycle guarantee, not contingent on successful
      // readback. If synchronization fails, the caller still receives that error,
      // but the resident allocations must not remain leased indefinitely.
      this.gpuTrainingStates.delete(backend);
      await this.disposeGpuTrainingState(state);
    }
  }

  /** Copies the resident parameters and AdamW moments to the checkpointable host state. */
  async syncWebGPUState(backend: GpuTrainingBackend): Promise<void> {
    if (this.gpuTrainingActive) throw new Error('Cannot synchronize WebGPU state while training is active');
    await this.syncWebGPUStateInternal(backend);
  }

  private async syncWebGPUStateInternal(backend: GpuTrainingBackend): Promise<void> {
    const state = this.gpuTrainingStates.get(backend);
    if (state === undefined) return;
    const parameterValues = await Promise.all(
      this.model.parameters.map(async (parameter) => {
        const tensor = state.parameters.get(parameter.name);
        if (tensor === undefined) throw new Error(`Missing resident GPU parameter ${parameter.name}`);
        return backend.readGpuTensor(tensor);
      }),
    );
    const momentValues = await Promise.all(
      this.model.parameters.map(async (parameter) => {
        const moments = state.moments.get(parameter.name);
        if (moments === undefined) throw new Error(`Missing resident GPU optimizer state ${parameter.name}`);
        const [firstMoment, secondMoment] = await Promise.all([
          backend.readGpuTensor(moments.first),
          backend.readGpuTensor(moments.second),
        ]);
        return { name: parameter.name, firstMoment, secondMoment };
      }),
    );

    for (let index = 0; index < this.model.parameters.length; index += 1) {
      this.model.parameters[index]!.tensor.data.set(parameterValues[index]!);
    }
    const current = this.optimizer.getState();
    this.optimizer.loadState(
      {
        step: state.step,
        config: current.config,
        parameters: momentValues,
      },
      this.model.parameters,
    );
    this.gpuStateDirty = false;
  }

  private async trainBatchGpuAutograd(
    batch: TrainingBatch,
    backend: GpuAutogradBackend,
  ): Promise<TrainingStepResult> {
    if (batch.batchSize !== this.config.batchSize || batch.sequenceLength !== this.config.sequenceLength) {
      throw new RangeError('Training batch dimensions do not match trainer configuration');
    }
    const expectedSize = batch.batchSize * batch.sequenceLength;
    if (batch.inputs.length !== expectedSize || batch.targets.length !== expectedSize) {
      throw new RangeError('Training batch arrays do not match batch dimensions');
    }
    if (batch.sequenceLength > this.model.config.contextLength) {
      throw new RangeError('Training batch exceeds model context length');
    }

    const result = await computeTransformerGradientsWebGPU(
      this.model,
      batch.inputs,
      batch.targets,
      batch.batchSize,
      batch.sequenceLength,
      backend,
    );
    if (!Number.isFinite(result.loss)) {
      throw new RangeError('GPU training loss is non-finite');
    }

    // Publish the complete gradient set only after every GPU readback succeeds.
    // AdamW stages all parameter/moment updates before mutating canonical state.
    this.model.zeroGrad();
    for (const parameter of this.model.parameters) {
      const gradient = result.gradients.get(parameter.name);
      if (gradient === undefined || gradient.length !== parameter.tensor.size) {
        throw new Error(`GPU training did not produce a valid gradient for ${parameter.name}`);
      }
      parameter.tensor.grad = gradient;
    }

    const update = this.optimizer.step(this.model.parameters);
    this.steps += 1;
    return {
      step: this.steps,
      loss: result.loss,
      gradientNorm: update.gradientNorm,
      clipScale: update.clipScale,
    };
  }

  async trainWebGPU(
    dataset: TokenDataset,
    numberOfSteps: number,
    backend: AsyncMathBackend & AdamWBackend,
    callbacks: TrainingCallbacks = {},
  ): Promise<TrainingRunResult> {
    if (!Number.isSafeInteger(numberOfSteps) || numberOfSteps < 0) {
      throw new RangeError('numberOfSteps must be a non-negative safe integer');
    }
    if (this.gpuTrainingActive)
      throw new Error('A WebGPU training operation is already active for this trainer');
    this.gpuTrainingActive = true;

    let completedSteps = 0;
    let lastStep: TrainingStepResult | null = null;
    let stopped = false;

    try {
      for (let index = 0; index < numberOfSteps; index += 1) {
        if (callbacks.signal?.aborted === true) {
          stopped = true;
          break;
        }

        const batch = dataset.sampleBatch(this.config.batchSize, this.config.sequenceLength, this.random);
        const stepStarted = performance.now();
        const result = await this.trainBatchWebGPUInternal(batch, backend);
        const elapsedMilliseconds = performance.now() - stepStarted;
        completedSteps += 1;
        lastStep = result;
        callbacks.onStep?.(result);
        callbacks.onStepTiming?.(result, elapsedMilliseconds);
        await new Promise<void>((resolve) => setTimeout(resolve, 0));
      }
    } finally {
      try {
        if (supportsGpuTrainingBackend(backend)) await this.syncWebGPUStateInternal(backend);
      } finally {
        this.gpuTrainingActive = false;
      }
    }

    return { completedSteps, stopped, lastStep };
  }

  async train(
    dataset: TokenDataset,
    numberOfSteps: number,
    callbacks: TrainingCallbacks = {},
  ): Promise<TrainingRunResult> {
    if (this.gpuTrainingActive || this.gpuStateDirty)
      throw new Error('Synchronize or restore WebGPU state before running CPU training');
    if (!Number.isSafeInteger(numberOfSteps) || numberOfSteps < 0) {
      throw new RangeError('numberOfSteps must be a non-negative safe integer');
    }
    this.invalidateGpuTrainingStates();

    let completedSteps = 0;
    let lastStep: TrainingStepResult | null = null;
    let stopped = false;

    for (let index = 0; index < numberOfSteps; index += 1) {
      if (callbacks.signal?.aborted === true) {
        stopped = true;
        break;
      }

      const batch = dataset.sampleBatch(this.config.batchSize, this.config.sequenceLength, this.random);
      const stepStarted = performance.now();
      const result = this.trainBatch(batch);
      const elapsedMilliseconds = performance.now() - stepStarted;
      completedSteps += 1;
      lastStep = result;
      callbacks.onStep?.(result);
      callbacks.onStepTiming?.(result, elapsedMilliseconds);

      // Yield to the event loop so browser workers can process cancellation and messages.
      await new Promise<void>((resolve) => setTimeout(resolve, 0));
    }

    return { completedSteps, stopped, lastStep };
  }

  evaluate(dataset: TokenDataset, batches: number): { loss: number; perplexity: number } {
    if (this.gpuStateDirty) {
      throw new Error('Wait for WebGPU training to finish and synchronize state before evaluation');
    }
    if (!Number.isSafeInteger(batches) || batches <= 0) {
      throw new RangeError('batches must be a positive integer');
    }

    let totalLoss = 0;
    // Evaluate against the same deterministic windows on every call. This makes
    // before/after measurements comparable and keeps evaluation independent of
    // training-batch sampling and checkpoint-resume order.
    const evaluationRandom = new Random(this.evaluationRandom.getState());

    for (let index = 0; index < batches; index += 1) {
      const batch = dataset.sampleBatch(this.config.batchSize, this.config.sequenceLength, evaluationRandom);
      const logits = this.model.forward(batch.inputs, {
        batchSize: batch.batchSize,
        sequenceLength: batch.sequenceLength,
        trackGradients: false,
      });
      totalLoss += crossEntropy(logits, batch.targets).data[0]!;
    }

    const loss = totalLoss / batches;

    const perplexity = Math.exp(loss);

    if (!Number.isFinite(perplexity)) {
      throw new RangeError('Validation perplexity overflowed; inspect model loss and numerical stability');
    }

    return { loss, perplexity };
  }

  getState(): {
    step: number;
    randomState: number;
    evaluationRandomState: number;
    batchSize: number;
    sequenceLength: number;
    optimizer: ReturnType<AdamW['getState']>;
  } {
    if (this.gpuStateDirty) {
      throw new Error(
        'Wait for WebGPU training to finish and synchronize state before reading trainer state',
      );
    }
    return {
      step: this.steps,
      randomState: this.random.getState(),
      evaluationRandomState: this.evaluationRandom.getState(),
      batchSize: this.config.batchSize,
      sequenceLength: this.config.sequenceLength,
      optimizer: this.optimizer.getState(),
    };
  }

  loadState(state: ReturnType<Trainer['getState']>): void {
    if (this.gpuTrainingActive)
      throw new Error('Cannot restore trainer state while WebGPU training is active');
    if (!Number.isSafeInteger(state.step) || state.step < 0) {
      throw new RangeError('Trainer step must be a non-negative safe integer');
    }

    if (state.step !== state.optimizer.step) {
      throw new RangeError('Trainer and optimizer step counters do not match');
    }

    if (state.batchSize !== this.config.batchSize || state.sequenceLength !== this.config.sequenceLength) {
      throw new Error('Checkpoint batch configuration does not match the active trainer');
    }

    const validatedRandom = new Random(0);
    validatedRandom.setState(state.randomState);
    const validatedEvaluationRandom = new Random(0);
    validatedEvaluationRandom.setState(state.evaluationRandomState);
    this.optimizer.loadState(state.optimizer, this.model.parameters);
    this.gpuStateDirty = false;
    this.invalidateGpuTrainingStates();
    this.random.setState(state.randomState);
    this.evaluationRandom.setState(state.evaluationRandomState);
    this.steps = state.step;
  }
}
