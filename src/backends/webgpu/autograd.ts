import { GpuTensor } from './gpu-tensor.js';
import type { WebGPUCommandBatch } from './command-batch.js';

export interface GpuAutogradBackend {
  createCommandBatch(): WebGPUCommandBatch;
  createGpuTensor(data: Float32Array, shape: readonly number[], label?: string): GpuTensor;
  readGpuTensor(tensor: GpuTensor): Promise<Float32Array>;
  globalGradientNormDevice?(gradients: readonly GpuTensor[]): Promise<number>;
}

export interface GpuAdamWDeviceEntry {
  readonly name: string;
  readonly parameter: GpuTensor;
  readonly gradient: GpuTensor;
  readonly firstMoment: GpuTensor;
  readonly secondMoment: GpuTensor;
}

export interface GpuAdamWDeviceOptions {
  readonly step: number;
  readonly learningRate: number;
  readonly beta1: number;
  readonly beta2: number;
  readonly epsilon: number;
  readonly weightDecay: number;
  readonly clipScale: number;
}

export interface GpuTrainingBackend extends GpuAutogradBackend {
  globalGradientNormDevice(gradients: readonly GpuTensor[]): Promise<number>;
  adamwStepDevice(entries: readonly GpuAdamWDeviceEntry[], options: GpuAdamWDeviceOptions): Promise<void>;
}

type BackwardOperation = (gradient: GpuTensor) => Promise<void>;

/** A value in a device-resident reverse-mode graph. Its data and gradient stay on the GPU. */
export class GpuValue {
  grad: GpuTensor | undefined;

  constructor(
    readonly data: GpuTensor,
    readonly shape: readonly number[],
    readonly requiresGrad: boolean,
    readonly graph: GpuAutogradGraph,
    readonly backward: BackwardOperation | undefined,
  ) {
    this.shape = Object.freeze([...shape]);
  }
}

/**
 * Reverse-mode autograd for device-resident FP32 tensors.
 *
 * All forward and backward operations are encoded into one WebGPU command batch.
 * No intermediate activation or gradient is read back. The caller explicitly
 * commits the graph and chooses which values, usually only the scalar loss and
 * selected diagnostics, cross back to the CPU.
 */
export class GpuAutogradGraph {
  private readonly batch: WebGPUCommandBatch;
  private readonly values: GpuValue[] = [];
  private readonly ownedTensors = new Set<GpuTensor>();
  private state: 'building' | 'committed' | 'disposed' = 'building';
  private backwardStarted = false;

  constructor(private readonly backend: GpuAutogradBackend) {
    this.batch = backend.createCommandBatch();
  }

  async upload(
    data: Float32Array,
    shape: readonly number[],
    requiresGrad = false,
    label = 'gpu-autograd-input',
  ): Promise<GpuValue> {
    this.assertBuilding();
    const tensor = await this.batch.upload(data, shape, label);
    return this.createValue(tensor, shape, requiresGrad, undefined, true);
  }

  /** Wraps an existing persistent device tensor without taking ownership of it. */
  variable(tensor: GpuTensor, requiresGrad = true): GpuValue {
    this.assertBuilding();
    return this.createValue(tensor, tensor.shape, requiresGrad, undefined, false);
  }

  async matmul(left: GpuValue, right: GpuValue): Promise<GpuValue> {
    this.assertOperands(left, right);
    if (left.shape.length !== 2 || right.shape.length !== 2 || left.shape[1] !== right.shape[0]) {
      throw new RangeError('GPU autograd matmul requires compatible rank-2 tensors');
    }
    const output = await this.batch.matmul(left.data, right.data);
    const requiresGrad = left.requiresGrad || right.requiresGrad;
    const backward: BackwardOperation | undefined = requiresGrad
      ? async (gradient) => {
          if (left.requiresGrad) {
            // The transpose is an intermediate command-batch output, not a graph
            // value. Own it explicitly so graph.dispose() releases its GPU buffer.
            const rightTranspose = this.own(await this.batch.transpose(right.data));
            await this.accumulate(left, await this.batch.matmul(gradient, rightTranspose));
          }
          if (right.requiresGrad) {
            const leftTranspose = this.own(await this.batch.transpose(left.data));
            await this.accumulate(right, await this.batch.matmul(leftTranspose, gradient));
          }
        }
      : undefined;
    return this.createValue(output, [left.shape[0]!, right.shape[1]!], requiresGrad, backward, true);
  }

  async add(left: GpuValue, right: GpuValue): Promise<GpuValue> {
    this.assertOperands(left, right);
    this.assertSameShape(left, right, 'add');
    const output = await this.batch.add(left.data, right.data);
    const requiresGrad = left.requiresGrad || right.requiresGrad;
    const backward: BackwardOperation | undefined = requiresGrad
      ? async (gradient) => {
          if (left.requiresGrad) await this.accumulate(left, gradient);
          if (right.requiresGrad) await this.accumulate(right, gradient);
        }
      : undefined;
    return this.createValue(output, left.shape, requiresGrad, backward, true);
  }

  async transpose(input: GpuValue): Promise<GpuValue> {
    this.assertValue(input);
    if (input.shape.length !== 2) throw new RangeError('GPU autograd transpose requires a rank-2 tensor');
    const output = await this.batch.transpose(input.data);
    const backward: BackwardOperation | undefined = input.requiresGrad
      ? async (gradient) => this.accumulate(input, await this.batch.transpose(gradient))
      : undefined;
    return this.createValue(output, [input.shape[1]!, input.shape[0]!], input.requiresGrad, backward, true);
  }

  async biasAdd(input: GpuValue, bias: GpuValue): Promise<GpuValue> {
    this.assertOperands(input, bias);
    if (input.shape.length !== 2 || bias.shape.length !== 1 || bias.shape[0] !== input.shape[1]) {
      throw new RangeError('GPU autograd bias add requires input [rows, width] and bias [width]');
    }
    const rows = input.shape[0]!;
    const width = input.shape[1]!;
    const output = await this.batch.addBias(input.data, bias.data, rows, width);
    const requiresGrad = input.requiresGrad || bias.requiresGrad;
    const backward: BackwardOperation | undefined = requiresGrad
      ? async (gradient) => {
          if (input.requiresGrad) await this.accumulate(input, gradient);
          if (bias.requiresGrad) {
            await this.accumulate(bias, await this.batch.biasAddBackward(gradient, rows, width));
          }
        }
      : undefined;
    return this.createValue(output, input.shape, requiresGrad, backward, true);
  }

  async embeddingSequence(
    tokenEmbedding: GpuValue,
    positionEmbedding: GpuValue,
    tokenIds: GpuValue,
    batchSize: number,
    sequenceLength: number,
    vocabSize: number,
    contextLength: number,
    dModel: number,
  ): Promise<GpuValue> {
    this.assertOperands(tokenEmbedding, positionEmbedding);
    this.assertOperands(tokenEmbedding, tokenIds);
    if (
      tokenEmbedding.shape.length !== 2 ||
      positionEmbedding.shape.length !== 2 ||
      tokenIds.shape.length !== 1 ||
      tokenEmbedding.shape[0] !== vocabSize ||
      tokenEmbedding.shape[1] !== dModel ||
      positionEmbedding.shape[0] !== contextLength ||
      positionEmbedding.shape[1] !== dModel ||
      tokenIds.data.size !== batchSize * sequenceLength ||
      tokenIds.requiresGrad
    ) {
      throw new RangeError('GPU autograd sequence embedding dimensions do not match');
    }
    const output = await this.batch.embeddingSequenceBatch(
      tokenEmbedding.data,
      positionEmbedding.data,
      tokenIds.data,
      batchSize,
      sequenceLength,
      vocabSize,
      contextLength,
      dModel,
    );
    const requiresGrad = tokenEmbedding.requiresGrad || positionEmbedding.requiresGrad;
    const backward: BackwardOperation | undefined = requiresGrad
      ? async (gradient) => {
          const result = await this.batch.embeddingBackward(
            tokenIds.data,
            gradient,
            batchSize,
            sequenceLength,
            vocabSize,
            contextLength,
            dModel,
          );
          if (tokenEmbedding.requiresGrad) await this.accumulate(tokenEmbedding, result.token);
          if (positionEmbedding.requiresGrad) await this.accumulate(positionEmbedding, result.position);
        }
      : undefined;
    return this.createValue(output, [batchSize * sequenceLength, dModel], requiresGrad, backward, true);
  }

  async causalAttention(
    qkv: GpuValue,
    batchSize: number,
    sequenceLength: number,
    dModel: number,
    heads: number,
  ): Promise<GpuValue> {
    this.assertValue(qkv);
    if (
      qkv.shape.length !== 2 ||
      qkv.shape[0] !== batchSize * sequenceLength ||
      qkv.shape[1] !== 3 * dModel ||
      !Number.isSafeInteger(batchSize) ||
      batchSize <= 0 ||
      !Number.isSafeInteger(sequenceLength) ||
      sequenceLength <= 0 ||
      !Number.isSafeInteger(dModel) ||
      dModel <= 0 ||
      !Number.isSafeInteger(heads) ||
      heads <= 0 ||
      dModel % heads !== 0
    ) {
      throw new RangeError('GPU autograd causal attention dimensions do not match');
    }
    const headDimension = dModel / heads;
    const headCount = batchSize * heads;
    const split = await this.batch.splitQkv(
      qkv.data,
      batchSize,
      sequenceLength,
      dModel,
      heads,
      headDimension,
    );
    const query = this.own(split.query);
    const key = this.own(split.key);
    const value = this.own(split.value);
    const scores = this.own(
      await this.batch.matmulRightStrided(
        query,
        key,
        headCount,
        sequenceLength,
        headDimension,
        sequenceLength,
        sequenceLength,
        headDimension * sequenceLength,
        [headCount * sequenceLength, sequenceLength],
      ),
    );
    const scaledScores = this.own(await this.batch.scale(scores, 1 / Math.sqrt(headDimension)));
    const weights = this.own(await this.batch.causalSoftmax(scaledScores, headCount, sequenceLength));
    const attended = this.own(
      await this.batch.matmulRightStrided(
        weights,
        value,
        headCount,
        sequenceLength,
        sequenceLength,
        headDimension,
        headDimension,
        sequenceLength * headDimension,
        [headCount * sequenceLength, headDimension],
      ),
    );
    const output = await this.batch.mergeAttentionHeads(
      attended,
      batchSize,
      sequenceLength,
      dModel,
      heads,
      headDimension,
    );
    const backward: BackwardOperation | undefined = qkv.requiresGrad
      ? async (gradient) => {
          const headGradient = this.own(
            await this.batch.splitAttentionGradient(
              gradient,
              batchSize,
              sequenceLength,
              dModel,
              heads,
              headDimension,
            ),
          );
          const attentionGradients = await this.batch.batchedMatmulBackward(
            weights,
            value,
            headGradient,
            headCount,
            sequenceLength,
            sequenceLength,
            headDimension,
          );
          this.own(attentionGradients.left);
          this.own(attentionGradients.right);
          const scoreGradient = this.own(await this.batch.softmaxBackward(weights, attentionGradients.left));
          const scaledScoreGradient = this.own(
            await this.batch.scale(scoreGradient, 1 / Math.sqrt(headDimension)),
          );
          const qkGradients = await this.batch.batchedMatmulBackward(
            query,
            key,
            scaledScoreGradient,
            headCount,
            sequenceLength,
            headDimension,
            sequenceLength,
          );
          this.own(qkGradients.left);
          this.own(qkGradients.right);
          const qkvGradient = this.own(
            await this.batch.mergeQkvGradients(
              qkGradients.left,
              qkGradients.right,
              attentionGradients.right,
              batchSize,
              sequenceLength,
              dModel,
              heads,
              headDimension,
            ),
          );
          await this.accumulate(qkv, qkvGradient);
        }
      : undefined;
    return this.createValue(output, [batchSize * sequenceLength, dModel], qkv.requiresGrad, backward, true);
  }

  async crossEntropy(logits: GpuValue, targets: GpuValue): Promise<GpuValue> {
    this.assertOperands(logits, targets);
    if (
      logits.shape.length !== 2 ||
      targets.shape.length !== 1 ||
      logits.shape[0] !== targets.shape[0] ||
      targets.requiresGrad
    ) {
      throw new RangeError(
        'GPU autograd cross entropy requires logits [rows, vocabulary] and targets [rows]',
      );
    }
    const rows = logits.shape[0]!;
    const vocabulary = logits.shape[1]!;
    const { probabilities, rowLosses } = await this.batch.crossEntropyForward(logits.data, targets.data);
    this.own(probabilities);
    const rowLossValue = this.createValue(
      rowLosses,
      [rows],
      logits.requiresGrad,
      logits.requiresGrad
        ? async (gradient) => {
            await this.accumulate(
              logits,
              await this.batch.crossEntropyBackward(probabilities, targets.data, gradient, rows, vocabulary),
            );
          }
        : undefined,
      true,
    );
    const totalLoss = await this.sum(rowLossValue);
    return this.scale(totalLoss, 1 / rows);
  }

  async multiply(left: GpuValue, right: GpuValue): Promise<GpuValue> {
    this.assertOperands(left, right);
    this.assertSameShape(left, right, 'multiply');
    const output = await this.batch.multiply(left.data, right.data);
    const requiresGrad = left.requiresGrad || right.requiresGrad;
    const backward: BackwardOperation | undefined = requiresGrad
      ? async (gradient) => {
          if (left.requiresGrad) await this.accumulate(left, await this.batch.multiply(gradient, right.data));
          if (right.requiresGrad)
            await this.accumulate(right, await this.batch.multiply(gradient, left.data));
        }
      : undefined;
    return this.createValue(output, left.shape, requiresGrad, backward, true);
  }

  async scale(input: GpuValue, factor: number): Promise<GpuValue> {
    this.assertValue(input);
    if (!Number.isFinite(factor)) throw new RangeError('GPU autograd scale factor must be finite');
    const output = await this.batch.scale(input.data, factor);
    const backward: BackwardOperation | undefined = input.requiresGrad
      ? async (gradient) => this.accumulate(input, await this.batch.scale(gradient, factor))
      : undefined;
    return this.createValue(output, input.shape, input.requiresGrad, backward, true);
  }

  async gelu(input: GpuValue): Promise<GpuValue> {
    this.assertValue(input);
    const output = await this.batch.gelu(input.data);
    const backward: BackwardOperation | undefined = input.requiresGrad
      ? async (gradient) => this.accumulate(input, await this.batch.geluBackward(input.data, gradient))
      : undefined;
    return this.createValue(output, input.shape, input.requiresGrad, backward, true);
  }

  async softmax(input: GpuValue): Promise<GpuValue> {
    this.assertValue(input);
    if (input.shape.length !== 2) throw new RangeError('GPU autograd softmax requires a rank-2 tensor');
    const output = await this.batch.softmax(input.data);
    const backward: BackwardOperation | undefined = input.requiresGrad
      ? async (gradient) => this.accumulate(input, await this.batch.softmaxBackward(output, gradient))
      : undefined;
    return this.createValue(output, input.shape, input.requiresGrad, backward, true);
  }

  async layerNorm(input: GpuValue, gamma: GpuValue, beta: GpuValue, epsilon = 1e-5): Promise<GpuValue> {
    this.assertOperands(input, gamma);
    this.assertOperands(input, beta);
    if (input.shape.length < 2)
      throw new RangeError('GPU autograd LayerNorm requires at least two dimensions');
    const width = input.shape[input.shape.length - 1]!;
    if (
      gamma.shape.length !== 1 ||
      beta.shape.length !== 1 ||
      gamma.shape[0] !== width ||
      beta.shape[0] !== width ||
      !Number.isFinite(epsilon) ||
      epsilon <= 0
    ) {
      throw new RangeError(
        `GPU autograd LayerNorm parameters must have shape [${width}] and positive epsilon`,
      );
    }
    const rows = input.data.size / width;
    const output = await this.batch.layerNorm(input.data, gamma.data, beta.data, rows, width, epsilon);
    const requiresGrad = input.requiresGrad || gamma.requiresGrad || beta.requiresGrad;
    const backward: BackwardOperation | undefined = requiresGrad
      ? async (gradient) => {
          const result = await this.batch.layerNormBackward(
            input.data,
            gamma.data,
            gradient,
            rows,
            width,
            epsilon,
          );
          if (input.requiresGrad) await this.accumulate(input, result.input);
          if (gamma.requiresGrad) await this.accumulate(gamma, result.gamma);
          if (beta.requiresGrad) await this.accumulate(beta, result.beta);
        }
      : undefined;
    return this.createValue(output, input.shape, requiresGrad, backward, true);
  }

  async sum(input: GpuValue): Promise<GpuValue> {
    this.assertValue(input);
    const output = await this.batch.sum(input.data);
    const backward: BackwardOperation | undefined = input.requiresGrad
      ? async (gradient) => this.accumulate(input, await this.batch.broadcastScalar(gradient, input.shape))
      : undefined;
    return this.createValue(output, [1], input.requiresGrad, backward, true);
  }

  async mean(input: GpuValue): Promise<GpuValue> {
    const total = await this.sum(input);
    return this.scale(total, 1 / input.data.size);
  }

  /** Builds the reverse graph without submitting or reading intermediate values. */
  async backward(loss: GpuValue): Promise<void> {
    this.assertBuilding();
    this.assertValue(loss);
    if (this.backwardStarted) throw new Error('GPU autograd backward can only run once per graph');
    if (loss.data.size !== 1) throw new RangeError('GPU autograd backward requires a scalar loss');
    if (!loss.requiresGrad)
      throw new Error('Cannot backpropagate from a value that does not require gradients');
    this.backwardStarted = true;
    const seed = await this.batch.upload(Float32Array.of(1), [1], 'gpu-autograd-loss-seed');
    loss.grad = seed;
    this.ownedTensors.add(seed);

    for (let index = this.values.length - 1; index >= 0; index -= 1) {
      const value = this.values[index]!;
      if (value.grad !== undefined && value.backward !== undefined) {
        await value.backward(value.grad);
      }
    }
  }

  /** Submits the complete forward/backward graph once. */
  commit(label = 'gpu-autograd-graph'): void {
    this.assertBuilding();
    this.batch.commit(label);
    this.state = 'committed';
  }

  /** Explicit host readback; no graph operation performs implicit readback. */
  async read(value: GpuValue): Promise<Float32Array> {
    this.assertBelongs(value);
    if (this.state !== 'committed') throw new Error('GPU autograd graph must be committed before readback');
    return this.backend.readGpuTensor(value.data);
  }

  async readGradient(value: GpuValue): Promise<Float32Array> {
    this.assertBelongs(value);
    if (value.grad === undefined) throw new Error('GPU value has no gradient');
    if (this.state !== 'committed') throw new Error('GPU autograd graph must be committed before readback');
    return this.backend.readGpuTensor(value.grad);
  }

  /** Transfers a gradient tensor out of this graph so a later GPU pass can consume it. */
  detachGradient(value: GpuValue): GpuTensor {
    this.assertBelongs(value);
    if (this.state !== 'committed')
      throw new Error('GPU autograd graph must be committed before detaching gradients');
    if (value.grad === undefined) throw new Error('GPU value has no gradient');
    this.ownedTensors.delete(value.grad);
    return value.grad;
  }

  async dispose(): Promise<void> {
    if (this.state === 'disposed') return;
    await this.batch.dispose();
    if (this.state === 'committed') {
      await Promise.all(
        [...this.ownedTensors].map(async (tensor) => {
          if (!tensor.isDisposed) await tensor.dispose().catch(() => undefined);
        }),
      );
    }
    this.state = 'disposed';
  }

  private async accumulate(value: GpuValue, gradient: GpuTensor): Promise<void> {
    if (!value.requiresGrad) return;
    if (
      gradient.size !== value.data.size ||
      gradient.shape.some((dimension, index) => dimension !== value.shape[index])
    ) {
      throw new RangeError('GPU autograd gradient shape does not match its target');
    }
    this.own(gradient);
    value.grad = value.grad === undefined ? gradient : this.own(await this.batch.add(value.grad, gradient));
  }

  private own<T extends GpuTensor>(tensor: T): T {
    this.ownedTensors.add(tensor);
    return tensor;
  }

  private createValue(
    data: GpuTensor,
    shape: readonly number[],
    requiresGrad: boolean,
    backward: BackwardOperation | undefined,
    owned: boolean,
  ): GpuValue {
    const value = new GpuValue(data, shape, requiresGrad, this, backward);
    this.values.push(value);
    if (owned) this.ownedTensors.add(data);
    return value;
  }

  private assertOperands(left: GpuValue, right: GpuValue): void {
    this.assertValue(left);
    this.assertValue(right);
  }

  private assertValue(value: GpuValue): void {
    this.assertBuilding();
    this.assertBelongs(value);
  }

  private assertBelongs(value: GpuValue): void {
    if (value.graph !== this) throw new Error('GPU autograd values must belong to the same graph');
  }

  private assertSameShape(left: GpuValue, right: GpuValue, operation: string): void {
    if (
      left.shape.length !== right.shape.length ||
      left.shape.some((dimension, index) => dimension !== right.shape[index])
    ) {
      throw new RangeError(`GPU autograd ${operation} requires equal tensor shapes`);
    }
  }

  private assertBuilding(): void {
    if (this.state !== 'building') throw new Error(`GPU autograd graph is ${this.state}`);
  }
}
