import { ModelConfig, DEFAULT_MODEL_CONFIG, validateModelConfig } from '../core/config.js';
import { Random } from '../core/random.js';
import type { AsyncMathBackend } from '../tensor/tensor.js';
import { Tensor } from '../tensor/tensor.js';
import { NamedParameter, countParameters, zeroGrad } from './parameter.js';

interface LinearParameters {
  readonly weight: Tensor;
  readonly bias: Tensor;
}

interface LayerNormParameters {
  readonly gamma: Tensor;
  readonly beta: Tensor;
}

interface TransformerBlockParameters {
  readonly attentionNorm: LayerNormParameters;
  readonly qkv: LinearParameters;
  readonly attentionOutput: LinearParameters;
  readonly feedForwardNorm: LayerNormParameters;
  readonly feedForwardIn: LinearParameters;
  readonly feedForwardOut: LinearParameters;
}

export interface ForwardOptions {
  readonly batchSize: number;
  readonly sequenceLength: number;
  readonly trackGradients?: boolean;
}

function initializeLinear(
  inputSize: number,
  outputSize: number,
  random: Random,
  outputScale = 1,
): LinearParameters {
  const standardDeviation = Math.sqrt(2 / (inputSize + outputSize)) * outputScale;

  return {
    weight: Tensor.randn([inputSize, outputSize], random, standardDeviation, true),
    bias: Tensor.zeros([outputSize], true),
  };
}

function initializeNorm(size: number): LayerNormParameters {
  return {
    gamma: Tensor.ones([size], true),
    beta: Tensor.zeros([size], true),
  };
}

function linear(input: Tensor, parameters: LinearParameters): Tensor {
  return input.matmul(parameters.weight).add(parameters.bias);
}

function layerNorm(input: Tensor, parameters: LayerNormParameters, epsilon: number): Tensor {
  return input.layerNorm(parameters.gamma, parameters.beta, epsilon);
}

async function linearAsync(
  input: Tensor,
  parameters: LinearParameters,
  backend: AsyncMathBackend,
  trackGradients = true,
): Promise<Tensor> {
  const projected = await input.matmulAsync(parameters.weight, backend, trackGradients);
  return trackGradients
    ? projected.add(parameters.bias)
    : Tensor.noGrad(() => projected.add(parameters.bias));
}


export class Transformer {
  readonly config: ModelConfig;
  readonly tokenEmbedding: Tensor;
  readonly positionEmbedding: Tensor;
  readonly blocks: readonly TransformerBlockParameters[];
  readonly finalNorm: LayerNormParameters;
  readonly parameters: readonly NamedParameter[];
  readonly parameterCount: number;
  private readonly causalMaskCache = new Map<number, Tensor>();

  constructor(config: ModelConfig = DEFAULT_MODEL_CONFIG, seed = 0x52555354) {
    validateModelConfig(config);
    this.config = Object.freeze({ ...config });
    const random = new Random(seed);
    const embeddingScale = 0.02;
    this.tokenEmbedding = Tensor.randn(
      [config.vocabSize, config.dModel], random, embeddingScale, true,
    );
    this.positionEmbedding = Tensor.randn(
      [config.contextLength, config.dModel], random, embeddingScale, true,
    );

    const blocks: TransformerBlockParameters[] = [];
    const named: NamedParameter[] = [
      { name: 'token_embedding.weight', tensor: this.tokenEmbedding },
      { name: 'position_embedding.weight', tensor: this.positionEmbedding },
    ];
    const residualScale = 1 / Math.sqrt(2 * config.numLayers);

    for (let layer = 0; layer < config.numLayers; layer += 1) {
      const prefix = `blocks.${layer}`;
      const block: TransformerBlockParameters = {
        attentionNorm: initializeNorm(config.dModel),
        qkv: initializeLinear(config.dModel, config.dModel * 3, random),
        attentionOutput: initializeLinear(config.dModel, config.dModel, random, residualScale),
        feedForwardNorm: initializeNorm(config.dModel),
        feedForwardIn: initializeLinear(config.dModel, config.ffnDim, random),
        feedForwardOut: initializeLinear(config.ffnDim, config.dModel, random, residualScale),
      };
      blocks.push(block);

      named.push(
        { name: `${prefix}.attention_norm.gamma`, tensor: block.attentionNorm.gamma },
        { name: `${prefix}.attention_norm.beta`, tensor: block.attentionNorm.beta },
        { name: `${prefix}.qkv.weight`, tensor: block.qkv.weight },
        { name: `${prefix}.qkv.bias`, tensor: block.qkv.bias },
        { name: `${prefix}.attention_output.weight`, tensor: block.attentionOutput.weight },
        { name: `${prefix}.attention_output.bias`, tensor: block.attentionOutput.bias },
        { name: `${prefix}.ffn_norm.gamma`, tensor: block.feedForwardNorm.gamma },
        { name: `${prefix}.ffn_norm.beta`, tensor: block.feedForwardNorm.beta },
        { name: `${prefix}.ffn_in.weight`, tensor: block.feedForwardIn.weight },
        { name: `${prefix}.ffn_in.bias`, tensor: block.feedForwardIn.bias },
        { name: `${prefix}.ffn_out.weight`, tensor: block.feedForwardOut.weight },
        { name: `${prefix}.ffn_out.bias`, tensor: block.feedForwardOut.bias },
      );
    }

    this.blocks = Object.freeze(blocks);
    this.finalNorm = initializeNorm(config.dModel);
    named.push(
      { name: 'final_norm.gamma', tensor: this.finalNorm.gamma },
      { name: 'final_norm.beta', tensor: this.finalNorm.beta },
    );
    this.parameters = Object.freeze(named);
    this.parameterCount = countParameters(this.parameters);
  }

  forward(tokenIds: Int32Array, options: ForwardOptions): Tensor {
    if (options.trackGradients === false) {
      return Tensor.noGrad(() => this.forwardInternal(tokenIds, options));
    }

    return this.forwardInternal(tokenIds, options);
  }

  private forwardInternal(tokenIds: Int32Array, options: ForwardOptions): Tensor {
    const { batchSize, sequenceLength } = options;
    const { vocabSize, dModel, numHeads, contextLength, layerNormEpsilon } = this.config;

    if (!Number.isSafeInteger(batchSize) || batchSize <= 0) {
      throw new RangeError('batchSize must be a positive safe integer');
    }

    if (tokenIds.length !== batchSize * sequenceLength) {
      throw new RangeError('Token count does not match batchSize * sequenceLength');
    }

    if (sequenceLength <= 0 || sequenceLength > contextLength) {
      throw new RangeError(`sequenceLength must be in [1, ${contextLength}]`);
    }

    for (const token of tokenIds) {
      if (!Number.isInteger(token) || token < 0 || token >= vocabSize) {
        throw new RangeError(`Token ID ${token} is outside vocabulary range [0, ${vocabSize})`);
      }
    }

    const tokens = Tensor.embedding(this.tokenEmbedding, tokenIds, [batchSize, sequenceLength]);
    const positions = new Int32Array(sequenceLength);

    for (let index = 0; index < sequenceLength; index += 1) {
      positions[index] = index;
    }

    const positionTensor = Tensor.embedding(this.positionEmbedding, positions, [1, sequenceLength]);
    let hidden = tokens.add(positionTensor);
    const headDimension = dModel / numHeads;
    const mask = this.getCausalMask(sequenceLength);

    for (const block of this.blocks) {
      const normalized = layerNorm(hidden, block.attentionNorm, layerNormEpsilon);
      const qkv = linear(normalized, block.qkv);
      const query = qkv.sliceLastDim(0, dModel)
        .reshape([batchSize, sequenceLength, numHeads, headDimension])
        .permute([0, 2, 1, 3]);
      const key = qkv.sliceLastDim(dModel, dModel * 2)
        .reshape([batchSize, sequenceLength, numHeads, headDimension])
        .permute([0, 2, 3, 1]);
      const value = qkv.sliceLastDim(dModel * 2, dModel * 3)
        .reshape([batchSize, sequenceLength, numHeads, headDimension])
        .permute([0, 2, 1, 3]);
      const scores = query.matmul(key).mul(1 / Math.sqrt(headDimension)).add(mask);
      const weights = scores.softmax();
      const attended = weights.matmul(value)
        .permute([0, 2, 1, 3])
        .reshape([batchSize, sequenceLength, dModel]);
      const attentionOutput = linear(attended, block.attentionOutput);
      hidden = hidden.add(attentionOutput);

      const feedForwardInput = layerNorm(hidden, block.feedForwardNorm, layerNormEpsilon);
      const feedForward = linear(feedForwardInput, block.feedForwardIn).gelu();
      hidden = hidden.add(linear(feedForward, block.feedForwardOut));
    }

    const normalizedOutput = layerNorm(hidden, this.finalNorm, layerNormEpsilon);
    return normalizedOutput.matmul(this.tokenEmbedding.transpose());
  }

  async forwardAsync(
    tokenIds: Int32Array,
    options: ForwardOptions,
    backend: AsyncMathBackend,
  ): Promise<Tensor> {
    const { batchSize, sequenceLength } = options;
    const trackGradients = options.trackGradients ?? true;
    const { vocabSize, dModel, numHeads, contextLength, layerNormEpsilon } = this.config;

    if (!Number.isSafeInteger(batchSize) || batchSize <= 0) {
      throw new RangeError('batchSize must be a positive safe integer');
    }

    if (tokenIds.length !== batchSize * sequenceLength) {
      throw new RangeError('Token count does not match batchSize * sequenceLength');
    }

    if (!Number.isSafeInteger(sequenceLength) || sequenceLength <= 0 || sequenceLength > contextLength) {
      throw new RangeError(`sequenceLength must be in [1, ${contextLength}]`);
    }

    for (const token of tokenIds) {
      if (!Number.isInteger(token) || token < 0 || token >= vocabSize) {
        throw new RangeError(`Token ID ${token} is outside vocabulary range [0, ${vocabSize})`);
      }
    }

    const embeddedTokens = Tensor.embedding(this.tokenEmbedding, tokenIds, [batchSize, sequenceLength]);
    const tokens = trackGradients ? embeddedTokens : embeddedTokens.detach();
    const positions = new Int32Array(sequenceLength);

    for (let index = 0; index < sequenceLength; index += 1) {
      positions[index] = index;
    }

    const embeddedPositions = Tensor.embedding(this.positionEmbedding, positions, [1, sequenceLength]);
    const positionTensor = trackGradients ? embeddedPositions : embeddedPositions.detach();
    let hidden = tokens.add(positionTensor);
    const headDimension = dModel / numHeads;
    const mask = this.getCausalMask(sequenceLength);

    for (const block of this.blocks) {
      const normalized = await hidden.layerNormAsync(
        block.attentionNorm.gamma,
        block.attentionNorm.beta,
        backend,
        layerNormEpsilon,
        trackGradients,
      );
      const qkv = await linearAsync(normalized, block.qkv, backend, trackGradients);
      const query = qkv.sliceLastDim(0, dModel)
        .reshape([batchSize, sequenceLength, numHeads, headDimension])
        .permute([0, 2, 1, 3]);
      const key = qkv.sliceLastDim(dModel, dModel * 2)
        .reshape([batchSize, sequenceLength, numHeads, headDimension])
        .permute([0, 2, 3, 1]);
      const value = qkv.sliceLastDim(dModel * 2, dModel * 3)
        .reshape([batchSize, sequenceLength, numHeads, headDimension])
        .permute([0, 2, 1, 3]);
      const scores = (await query.matmulAsync(key, backend, trackGradients))
        .mul(1 / Math.sqrt(headDimension))
        .add(mask);
      const weights = await scores.softmaxAsync(backend, trackGradients);
      const attended = (await weights.matmulAsync(value, backend, trackGradients))
        .permute([0, 2, 1, 3])
        .reshape([batchSize, sequenceLength, dModel]);
      const attentionOutput = await linearAsync(attended, block.attentionOutput, backend, trackGradients);
      hidden = hidden.add(attentionOutput);

      const feedForwardInput = await hidden.layerNormAsync(
        block.feedForwardNorm.gamma,
        block.feedForwardNorm.beta,
        backend,
        layerNormEpsilon,
        trackGradients,
      );
      const feedForward = await (await linearAsync(feedForwardInput, block.feedForwardIn, backend, trackGradients))
        .geluAsync(backend, trackGradients);
      hidden = hidden.add(await linearAsync(feedForward, block.feedForwardOut, backend, trackGradients));
    }

    const normalizedOutput = await hidden.layerNormAsync(
      this.finalNorm.gamma,
      this.finalNorm.beta,
      backend,
      layerNormEpsilon,
      trackGradients,
    );
    return normalizedOutput.matmulAsync(this.tokenEmbedding.transpose(), backend, trackGradients);
  }

  zeroGrad(): void {
    zeroGrad(this.parameters);
  }

  getParameterState(): readonly { name: string; shape: readonly number[]; values: Float32Array }[] {
    return this.parameters.map(({ name, tensor }) => ({
      name,
      shape: tensor.shape,
      values: tensor.data.slice(),
    }));
  }

  loadParameterState(
    state: readonly { name: string; shape: readonly number[]; values: Float32Array }[],
  ): void {
    if (state.length !== this.parameters.length) {
      throw new RangeError(`Expected ${this.parameters.length} parameter tensors, received ${state.length}`);
    }

    const expected = new Map(this.parameters.map((parameter) => [parameter.name, parameter.tensor]));
    const staged: { target: Tensor; values: Float32Array }[] = [];

    for (const entry of state) {
      const target = expected.get(entry.name);

      if (target === undefined) {
        throw new Error(`Unknown parameter: ${entry.name}`);
      }

      if (entry.shape.length !== target.shape.length
        || entry.shape.some((dimension, index) => dimension !== target.shape[index])
        || entry.values.length !== target.size) {
        throw new RangeError(`Checkpoint shape mismatch for ${entry.name}`);
      }

      for (let index = 0; index < entry.values.length; index += 1) {
        if (!Number.isFinite(entry.values[index])) {
          throw new RangeError(`Non-finite checkpoint value in ${entry.name} at ${index}`);
        }
      }

      staged.push({ target, values: entry.values.slice() });
      expected.delete(entry.name);
    }

    if (expected.size > 0) {
      throw new Error(`Checkpoint is missing parameters: ${[...expected.keys()].join(', ')}`);
    }

    for (const entry of staged) {
      entry.target.data.set(entry.values);
    }
  }

  private getCausalMask(sequenceLength: number): Tensor {
    const cached = this.causalMaskCache.get(sequenceLength);

    if (cached !== undefined) {
      return cached;
    }

    const values = new Float32Array(sequenceLength * sequenceLength);

    for (let row = 0; row < sequenceLength; row += 1) {
      for (let column = row + 1; column < sequenceLength; column += 1) {
        values[row * sequenceLength + column] = -1e9;
      }
    }

    const mask = new Tensor(values, [1, 1, sequenceLength, sequenceLength]);
    this.causalMaskCache.set(sequenceLength, mask);
    return mask;
  }
}
