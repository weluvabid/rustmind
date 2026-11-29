import { Random } from '../core/random.js';
import { TokenDataset, TrainingBatch } from '../dataset/token-dataset.js';
import type { AsyncMathBackend } from '../tensor/tensor.js';
import { crossEntropy } from '../tensor/tensor.js';
import { AdamW } from '../optim/adamw.js';
import type { AdamWBackend, AdamWConfig } from '../optim/adamw.js';
import { Transformer } from '../nn/transformer.js';
import type { GpuAutogradBackend } from '../backends/webgpu/autograd.js';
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
  return typeof candidate.createCommandBatch === 'function'
    && typeof candidate.createGpuTensor === 'function'
    && typeof candidate.readGpuTensor === 'function';
}

export class Trainer {
  readonly model: Transformer;
  readonly optimizer: AdamW;
  readonly config: TrainerConfig;
  readonly random: Random;
  private readonly evaluationRandom: Random;
  private steps = 0;

  constructor(model: Transformer, config: TrainerConfig) {
    if (!Number.isSafeInteger(config.batchSize) || config.batchSize <= 0) {
      throw new RangeError('batchSize must be a positive integer');
    }

    if (!Number.isSafeInteger(config.sequenceLength)
      || config.sequenceLength <= 0
      || config.sequenceLength > model.config.contextLength) {
      throw new RangeError(`sequenceLength must be in [1, ${model.config.contextLength}]`);
    }

    this.model = model;
    this.config = Object.freeze({ ...config });
    this.optimizer = new AdamW(config.optimizer);
    this.random = new Random(config.seed ?? 0x54524149);
    this.evaluationRandom = new Random((config.seed ?? 0x54524149) ^ 0x4556414c);
  }

  trainBatch(batch: TrainingBatch): TrainingStepResult {
    if (batch.batchSize !== this.config.batchSize || batch.sequenceLength !== this.config.sequenceLength) {
      throw new RangeError('Training batch dimensions do not match trainer configuration');
    }

    if (batch.inputs.length !== batch.batchSize * batch.sequenceLength
      || batch.targets.length !== batch.inputs.length) {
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
    if (supportsGpuAutogradBackend(backend)) {
      return this.trainBatchGpuAutograd(batch, backend);
    }

    if (batch.batchSize !== this.config.batchSize || batch.sequenceLength !== this.config.sequenceLength) {
      throw new RangeError('Training batch dimensions do not match trainer configuration');
    }

    if (batch.inputs.length !== batch.batchSize * batch.sequenceLength
      || batch.targets.length !== batch.inputs.length) {
      throw new RangeError('Training batch arrays do not match batch dimensions');
    }

    if (batch.sequenceLength > this.model.config.contextLength) {
      throw new RangeError('Training batch exceeds model context length');
    }

    this.model.zeroGrad();
    const logits = await this.model.forwardAsync(batch.inputs, {
      batchSize: batch.batchSize,
      sequenceLength: batch.sequenceLength,
    }, backend);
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

    let completedSteps = 0;
    let lastStep: TrainingStepResult | null = null;
    let stopped = false;

    for (let index = 0; index < numberOfSteps; index += 1) {
      if (callbacks.signal?.aborted === true) {
        stopped = true;
        break;
      }

      const batch = dataset.sampleBatch(
        this.config.batchSize,
        this.config.sequenceLength,
        this.random,
      );
      const result = await this.trainBatchWebGPU(batch, backend);
      completedSteps += 1;
      lastStep = result;
      callbacks.onStep?.(result);
      await new Promise<void>((resolve) => setTimeout(resolve, 0));
    }

    return { completedSteps, stopped, lastStep };
  }

  async train(
    dataset: TokenDataset,
    numberOfSteps: number,
    callbacks: TrainingCallbacks = {},
  ): Promise<TrainingRunResult> {
    if (!Number.isSafeInteger(numberOfSteps) || numberOfSteps < 0) {
      throw new RangeError('numberOfSteps must be a non-negative safe integer');
    }

    let completedSteps = 0;
    let lastStep: TrainingStepResult | null = null;
    let stopped = false;

    for (let index = 0; index < numberOfSteps; index += 1) {
      if (callbacks.signal?.aborted === true) {
        stopped = true;
        break;
      }

      const batch = dataset.sampleBatch(
        this.config.batchSize,
        this.config.sequenceLength,
        this.random,
      );
      const result = this.trainBatch(batch);
      completedSteps += 1;
      lastStep = result;
      callbacks.onStep?.(result);

      // Yield to the event loop so browser workers can process cancellation and messages.
      await new Promise<void>((resolve) => setTimeout(resolve, 0));
    }

    return { completedSteps, stopped, lastStep };
  }

  evaluate(dataset: TokenDataset, batches: number): { loss: number; perplexity: number } {
    if (!Number.isSafeInteger(batches) || batches <= 0) {
      throw new RangeError('batches must be a positive integer');
    }

    let totalLoss = 0;

    for (let index = 0; index < batches; index += 1) {
      const batch = dataset.sampleBatch(
        this.config.batchSize,
        this.config.sequenceLength,
        this.evaluationRandom,
      );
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
    this.random.setState(state.randomState);
    this.evaluationRandom.setState(state.evaluationRandomState);
    this.steps = state.step;
  }
}
