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

/** Per-layer attention keys and values for single-token autoregressive inference. */
export interface TransformerKVCache {
  length: number;
  /** Capacity shared by every layer; storage uses this fixed stride. */
  capacity: number;
  readonly layers: { key: Float32Array; value: Float32Array }[];
}

interface KVCacheStorage {
  readonly capacity: number;
  readonly layers: { key: Float32Array; value: Float32Array }[];
}

function reserveKVCache(
  cache: TransformerKVCache,
  requiredLength: number,
  heads: number,
  headDimension: number,
  contextLength: number,
): KVCacheStorage {
  if (!Number.isSafeInteger(requiredLength) || requiredLength < 0 || requiredLength > contextLength) {
    throw new RangeError(`KV cache length must be in [0, ${contextLength}]`);
  }
  if (requiredLength <= cache.capacity) {
    return { capacity: cache.capacity, layers: cache.layers };
  }

  let capacity = Math.min(contextLength, Math.max(8, cache.capacity * 2));
  while (capacity < requiredLength) {
    capacity = Math.min(contextLength, capacity * 2);
  }

  const layers = cache.layers.map((previous) => {
    const key = new Float32Array(heads * headDimension * capacity);
    const value = new Float32Array(heads * capacity * headDimension);

    for (let head = 0; head < heads; head += 1) {
      for (let dimension = 0; dimension < headDimension; dimension += 1) {
        const sourceOffset = (head * headDimension + dimension) * cache.capacity;
        const targetOffset = (head * headDimension + dimension) * capacity;
        key.set(previous.key.subarray(sourceOffset, sourceOffset + cache.length), targetOffset);
      }

      const sourceOffset = head * cache.capacity * headDimension;
      const targetOffset = head * capacity * headDimension;
      value.set(
        previous.value.subarray(sourceOffset, sourceOffset + cache.length * headDimension),
        targetOffset,
      );
    }

    return { key, value };
  });

  return { capacity, layers };
}

function writeCurrentKV(
  layer: { key: Float32Array; value: Float32Array },
  keyValues: Float32Array,
  valueValues: Float32Array,
  heads: number,
  headDimension: number,
  capacity: number,
  position: number,
): void {
  for (let head = 0; head < heads; head += 1) {
    for (let dimension = 0; dimension < headDimension; dimension += 1) {
      layer.key[(head * headDimension + dimension) * capacity + position] =
        keyValues[head * headDimension + dimension]!;
    }

    layer.value.set(
      valueValues.subarray(head * headDimension, (head + 1) * headDimension),
      (head * capacity + position) * headDimension,
    );
  }
}

function writeCompactKV(
  layer: { key: Float32Array; value: Float32Array },
  keyValues: Float32Array,
  valueValues: Float32Array,
  heads: number,
  headDimension: number,
  sequenceLength: number,
  capacity: number,
): void {
  for (let head = 0; head < heads; head += 1) {
    for (let dimension = 0; dimension < headDimension; dimension += 1) {
      const sourceOffset = (head * headDimension + dimension) * sequenceLength;
      const targetOffset = (head * headDimension + dimension) * capacity;
      layer.key.set(keyValues.subarray(sourceOffset, sourceOffset + sequenceLength), targetOffset);
    }

    const sourceOffset = head * sequenceLength * headDimension;
    const targetOffset = head * capacity * headDimension;
    layer.value.set(
      valueValues.subarray(sourceOffset, sourceOffset + sequenceLength * headDimension),
      targetOffset,
    );
  }
}

function matmulRightStrided(
  left: Float32Array,
  right: Float32Array,
  batchCount: number,
  rows: number,
  inner: number,
  columns: number,
  rightRowStride: number,
  rightBatchStride: number,
): Float32Array {
  const output = new Float32Array(batchCount * rows * columns);
  for (let batch = 0; batch < batchCount; batch += 1) {
    const leftBatch = batch * rows * inner;
    const rightBatch = batch * rightBatchStride;
    const outputBatch = batch * rows * columns;
    for (let row = 0; row < rows; row += 1) {
      for (let column = 0; column < columns; column += 1) {
        let sum = 0;
        for (let index = 0; index < inner; index += 1) {
          sum +=
            left[leftBatch + row * inner + index]! * right[rightBatch + index * rightRowStride + column]!;
        }
        output[outputBatch + row * columns + column] = sum;
      }
    }
  }
  return output;
}

async function matmulRightStridedAsync(
  left: Float32Array,
  right: Float32Array,
  batchCount: number,
  rows: number,
  inner: number,
  columns: number,
  rightRowStride: number,
  rightBatchStride: number,
  backend: AsyncMathBackend,
): Promise<Float32Array> {
  if (backend.batchedMatmulRightStrided !== undefined) {
    return backend.batchedMatmulRightStrided(
      left,
      right,
      batchCount,
      rows,
      inner,
      columns,
      rightRowStride,
      rightBatchStride,
    );
  }
  return matmulRightStrided(left, right, batchCount, rows, inner, columns, rightRowStride, rightBatchStride);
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

function validateKVCache(
  cache: TransformerKVCache,
  layerCount: number,
  heads: number,
  headDimension: number,
  contextLength: number,
): void {
  if (
    !Number.isSafeInteger(cache.length) ||
    cache.length < 0 ||
    cache.length > contextLength ||
    !Number.isSafeInteger(cache.capacity) ||
    cache.capacity < cache.length ||
    cache.capacity > contextLength ||
    cache.layers.length !== layerCount
  ) {
    throw new RangeError('Invalid or full Transformer KV cache');
  }

  const expectedStorageLength = heads * headDimension * cache.capacity;

  for (const [index, layer] of cache.layers.entries()) {
    if (
      !(layer.key instanceof Float32Array) ||
      !(layer.value instanceof Float32Array) ||
      layer.key.length !== expectedStorageLength ||
      layer.value.length !== expectedStorageLength
    ) {
      throw new RangeError(`Invalid KV cache storage for layer ${index}`);
    }
  }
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
  private readonly kvCaches = new WeakSet<TransformerKVCache>();
  private readonly activeKVCacheUpdates = new WeakSet<TransformerKVCache>();

  constructor(config: ModelConfig = DEFAULT_MODEL_CONFIG, seed = 0x52555354) {
    validateModelConfig(config);
    this.config = Object.freeze({ ...config });
    const random = new Random(seed);
    const embeddingScale = 0.02;
    this.tokenEmbedding = Tensor.randn([config.vocabSize, config.dModel], random, embeddingScale, true);
    this.positionEmbedding = Tensor.randn(
      [config.contextLength, config.dModel],
      random,
      embeddingScale,
      true,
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
      const query = qkv
        .sliceLastDim(0, dModel)
        .reshape([batchSize, sequenceLength, numHeads, headDimension])
        .permute([0, 2, 1, 3]);
      const key = qkv
        .sliceLastDim(dModel, dModel * 2)
        .reshape([batchSize, sequenceLength, numHeads, headDimension])
        .permute([0, 2, 3, 1]);
      const value = qkv
        .sliceLastDim(dModel * 2, dModel * 3)
        .reshape([batchSize, sequenceLength, numHeads, headDimension])
        .permute([0, 2, 1, 3]);
      const scores = query
        .matmul(key)
        .mul(1 / Math.sqrt(headDimension))
        .add(mask);
      const weights = scores.softmax();
      const attended = weights
        .matmul(value)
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
      const query = qkv
        .sliceLastDim(0, dModel)
        .reshape([batchSize, sequenceLength, numHeads, headDimension])
        .permute([0, 2, 1, 3]);
      const key = qkv
        .sliceLastDim(dModel, dModel * 2)
        .reshape([batchSize, sequenceLength, numHeads, headDimension])
        .permute([0, 2, 3, 1]);
      const value = qkv
        .sliceLastDim(dModel * 2, dModel * 3)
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
      const feedForward = await (
        await linearAsync(feedForwardInput, block.feedForwardIn, backend, trackGradients)
      ).geluAsync(backend, trackGradients);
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

  /** Creates an empty cache owned by this model's inference configuration. */
  createKVCache(): TransformerKVCache {
    const cache: TransformerKVCache = {
      length: 0,
      capacity: 0,
      layers: this.blocks.map(() => ({ key: new Float32Array(0), value: new Float32Array(0) })),
    };
    this.kvCaches.add(cache);
    return cache;
  }

  /**
   * Prefills an empty KV cache with a complete prompt in one sequence pass.
   * Cache state is committed only after every asynchronous backend operation succeeds.
   */
  async prefillKVCacheAsync(
    tokenIds: Int32Array,
    cache: TransformerKVCache,
    backend: AsyncMathBackend,
  ): Promise<Tensor> {
    const { vocabSize, dModel, numHeads, contextLength, layerNormEpsilon } = this.config;
    const sequenceLength = tokenIds.length;

    if (!this.kvCaches.has(cache)) {
      throw new Error('KV cache was not created by this Transformer');
    }
    if (this.activeKVCacheUpdates.has(cache)) {
      throw new Error('Concurrent updates to the same Transformer KV cache are not supported');
    }
    validateKVCache(cache, this.blocks.length, numHeads, dModel / numHeads, contextLength);
    if (cache.length !== 0) {
      throw new Error('KV cache prefill requires an empty cache');
    }
    if (!Number.isSafeInteger(sequenceLength) || sequenceLength <= 0 || sequenceLength > contextLength) {
      throw new RangeError(`Prompt length must be in [1, ${contextLength}]`);
    }
    for (const token of tokenIds) {
      if (!Number.isInteger(token) || token < 0 || token >= vocabSize) {
        throw new RangeError(`Token ID ${token} is outside vocabulary range [0, ${vocabSize})`);
      }
    }

    const reserved = reserveKVCache(cache, sequenceLength, numHeads, dModel / numHeads, contextLength);
    this.activeKVCacheUpdates.add(cache);
    try {
      const embeddedTokens = Tensor.embedding(this.tokenEmbedding, tokenIds, [1, sequenceLength]).detach();
      const positions = Int32Array.from({ length: sequenceLength }, (_, index) => index);
      const embeddedPositions = Tensor.embedding(this.positionEmbedding, positions, [
        1,
        sequenceLength,
      ]).detach();
      let hidden = embeddedTokens.add(embeddedPositions);
      const headDimension = dModel / numHeads;
      const mask = this.getCausalMask(sequenceLength);
      for (let layer = 0; layer < this.blocks.length; layer += 1) {
        const block = this.blocks[layer]!;
        const normalized = await hidden.layerNormAsync(
          block.attentionNorm.gamma,
          block.attentionNorm.beta,
          backend,
          layerNormEpsilon,
          false,
        );
        const qkv = await linearAsync(normalized, block.qkv, backend, false);
        const query = qkv
          .sliceLastDim(0, dModel)
          .reshape([1, sequenceLength, numHeads, headDimension])
          .permute([0, 2, 1, 3]);
        const key = qkv
          .sliceLastDim(dModel, dModel * 2)
          .reshape([1, sequenceLength, numHeads, headDimension])
          .permute([0, 2, 3, 1]);
        const value = qkv
          .sliceLastDim(dModel * 2, dModel * 3)
          .reshape([1, sequenceLength, numHeads, headDimension])
          .permute([0, 2, 1, 3]);
        const scores = (await query.matmulAsync(key, backend, false))
          .mul(1 / Math.sqrt(headDimension))
          .add(mask);
        const weights = await scores.softmaxAsync(backend, false);
        const attended = (await weights.matmulAsync(value, backend, false))
          .permute([0, 2, 1, 3])
          .reshape([1, sequenceLength, dModel]);
        hidden = hidden.add(await linearAsync(attended, block.attentionOutput, backend, false));

        const feedForwardInput = await hidden.layerNormAsync(
          block.feedForwardNorm.gamma,
          block.feedForwardNorm.beta,
          backend,
          layerNormEpsilon,
          false,
        );
        const feedForward = await (
          await linearAsync(feedForwardInput, block.feedForwardIn, backend, false)
        ).geluAsync(backend, false);
        hidden = hidden.add(await linearAsync(feedForward, block.feedForwardOut, backend, false));
        writeCompactKV(
          reserved.layers[layer]!,
          key.data,
          value.data,
          numHeads,
          headDimension,
          sequenceLength,
          reserved.capacity,
        );
      }

      const normalizedOutput = await hidden.layerNormAsync(
        this.finalNorm.gamma,
        this.finalNorm.beta,
        backend,
        layerNormEpsilon,
        false,
      );
      const sequenceLogits = await normalizedOutput.matmulAsync(
        this.tokenEmbedding.transpose(),
        backend,
        false,
      );
      const finalLogitOffset = (sequenceLength - 1) * vocabSize;
      const logits = new Tensor(sequenceLogits.data.slice(finalLogitOffset, finalLogitOffset + vocabSize), [
        1,
        1,
        vocabSize,
      ]);

      if (reserved.capacity !== cache.capacity) {
        for (let index = 0; index < reserved.layers.length; index += 1) {
          cache.layers[index]!.key = reserved.layers[index]!.key;
          cache.layers[index]!.value = reserved.layers[index]!.value;
        }
        cache.capacity = reserved.capacity;
      }
      cache.length = sequenceLength;
      return logits;
    } finally {
      this.activeKVCacheUpdates.delete(cache);
    }
  }

  /** Runs one CPU inference token and atomically appends its per-layer K/V state. */
  forwardTokenWithCache(tokenId: number, cache: TransformerKVCache): Tensor {
    if (!Number.isInteger(tokenId) || tokenId < 0 || tokenId >= this.config.vocabSize) {
      throw new RangeError(`Token ID ${tokenId} is outside vocabulary range [0, ${this.config.vocabSize})`);
    }

    const { dModel, numHeads, layerNormEpsilon, contextLength } = this.config;
    const headDimension = dModel / numHeads;
    if (!this.kvCaches.has(cache)) {
      throw new Error('KV cache was not created by this Transformer');
    }
    if (this.activeKVCacheUpdates.has(cache)) {
      throw new Error('Concurrent updates to the same Transformer KV cache are not supported');
    }
    validateKVCache(cache, this.blocks.length, numHeads, headDimension, contextLength);
    if (cache.length >= contextLength) {
      throw new RangeError('Invalid or full Transformer KV cache');
    }
    const reserved = reserveKVCache(cache, cache.length + 1, numHeads, headDimension, contextLength);

    return Tensor.noGrad(() => {
      const position = Tensor.embedding(this.positionEmbedding, Int32Array.of(cache.length), [1, 1]);
      let hidden = Tensor.embedding(this.tokenEmbedding, Int32Array.of(tokenId), [1, 1]).add(position);

      for (let layer = 0; layer < this.blocks.length; layer += 1) {
        const block = this.blocks[layer]!;
        const cached = reserved.layers[layer]!;
        const normalized = layerNorm(hidden, block.attentionNorm, layerNormEpsilon);
        const qkv = linear(normalized, block.qkv);
        const query = qkv
          .sliceLastDim(0, dModel)
          .reshape([1, 1, numHeads, headDimension])
          .permute([0, 2, 1, 3]);
        const currentKey = qkv
          .sliceLastDim(dModel, dModel * 2)
          .reshape([1, 1, numHeads, headDimension])
          .permute([0, 2, 3, 1]);
        const currentValue = qkv
          .sliceLastDim(dModel * 2, dModel * 3)
          .reshape([1, 1, numHeads, headDimension])
          .permute([0, 2, 1, 3]);
        writeCurrentKV(
          cached,
          currentKey.data,
          currentValue.data,
          numHeads,
          headDimension,
          reserved.capacity,
          cache.length,
        );
        const nextLength = cache.length + 1;
        const scoreValues = matmulRightStrided(
          query.data,
          cached.key,
          numHeads,
          1,
          headDimension,
          nextLength,
          reserved.capacity,
          headDimension * reserved.capacity,
        );
        const scores = new Tensor(scoreValues, [1, numHeads, 1, nextLength]).mul(
          1 / Math.sqrt(headDimension),
        );
        const weights = scores.softmax();
        const attendedValues = matmulRightStrided(
          weights.data,
          cached.value,
          numHeads,
          1,
          nextLength,
          headDimension,
          headDimension,
          reserved.capacity * headDimension,
        );
        const attended = new Tensor(attendedValues, [1, 1, dModel]);
        hidden = hidden.add(linear(attended, block.attentionOutput));

        const feedForwardInput = layerNorm(hidden, block.feedForwardNorm, layerNormEpsilon);
        const feedForward = linear(feedForwardInput, block.feedForwardIn).gelu();
        hidden = hidden.add(linear(feedForward, block.feedForwardOut));
      }

      const normalizedOutput = layerNorm(hidden, this.finalNorm, layerNormEpsilon);
      const logits = normalizedOutput.matmul(this.tokenEmbedding.transpose());
      if (reserved.capacity !== cache.capacity) {
        for (let index = 0; index < reserved.layers.length; index += 1) {
          cache.layers[index]!.key = reserved.layers[index]!.key;
          cache.layers[index]!.value = reserved.layers[index]!.value;
        }
        cache.capacity = reserved.capacity;
      }
      cache.length += 1;
      return logits;
    });
  }

  /** Runs one asynchronous-backend inference token and appends K/V state after success. */
  async forwardTokenWithCacheAsync(
    tokenId: number,
    cache: TransformerKVCache,
    backend: AsyncMathBackend,
  ): Promise<Tensor> {
    if (!Number.isInteger(tokenId) || tokenId < 0 || tokenId >= this.config.vocabSize) {
      throw new RangeError(`Token ID ${tokenId} is outside vocabulary range [0, ${this.config.vocabSize})`);
    }

    const { dModel, numHeads, layerNormEpsilon, contextLength } = this.config;
    const headDimension = dModel / numHeads;
    if (!this.kvCaches.has(cache)) {
      throw new Error('KV cache was not created by this Transformer');
    }
    if (this.activeKVCacheUpdates.has(cache)) {
      throw new Error('Concurrent updates to the same Transformer KV cache are not supported');
    }
    validateKVCache(cache, this.blocks.length, numHeads, headDimension, contextLength);
    if (cache.length >= contextLength) {
      throw new RangeError('Invalid or full Transformer KV cache');
    }
    const reserved = reserveKVCache(cache, cache.length + 1, numHeads, headDimension, contextLength);
    this.activeKVCacheUpdates.add(cache);

    try {
      const position = Tensor.embedding(this.positionEmbedding, Int32Array.of(cache.length), [1, 1]).detach();
      let hidden = Tensor.embedding(this.tokenEmbedding, Int32Array.of(tokenId), [1, 1])
        .detach()
        .add(position);

      for (let layer = 0; layer < this.blocks.length; layer += 1) {
        const block = this.blocks[layer]!;
        const cached = reserved.layers[layer]!;
        const normalized = await hidden.layerNormAsync(
          block.attentionNorm.gamma,
          block.attentionNorm.beta,
          backend,
          layerNormEpsilon,
          false,
        );
        const qkv = await linearAsync(normalized, block.qkv, backend, false);
        const query = qkv
          .sliceLastDim(0, dModel)
          .reshape([1, 1, numHeads, headDimension])
          .permute([0, 2, 1, 3]);
        const currentKey = qkv
          .sliceLastDim(dModel, dModel * 2)
          .reshape([1, 1, numHeads, headDimension])
          .permute([0, 2, 3, 1]);
        const currentValue = qkv
          .sliceLastDim(dModel * 2, dModel * 3)
          .reshape([1, 1, numHeads, headDimension])
          .permute([0, 2, 1, 3]);
        writeCurrentKV(
          cached,
          currentKey.data,
          currentValue.data,
          numHeads,
          headDimension,
          reserved.capacity,
          cache.length,
        );
        const nextLength = cache.length + 1;
        const scoreValues = await matmulRightStridedAsync(
          query.data,
          cached.key,
          numHeads,
          1,
          headDimension,
          nextLength,
          reserved.capacity,
          headDimension * reserved.capacity,
          backend,
        );
        const scores = new Tensor(scoreValues, [1, numHeads, 1, nextLength]).mul(
          1 / Math.sqrt(headDimension),
        );
        const weights = await scores.softmaxAsync(backend, false);
        const attendedValues = await matmulRightStridedAsync(
          weights.data,
          cached.value,
          numHeads,
          1,
          nextLength,
          headDimension,
          headDimension,
          reserved.capacity * headDimension,
          backend,
        );
        const attended = new Tensor(attendedValues, [1, 1, dModel]);
        hidden = hidden.add(await linearAsync(attended, block.attentionOutput, backend, false));

        const feedForwardInput = await hidden.layerNormAsync(
          block.feedForwardNorm.gamma,
          block.feedForwardNorm.beta,
          backend,
          layerNormEpsilon,
          false,
        );
        const feedForward = await (
          await linearAsync(feedForwardInput, block.feedForwardIn, backend, false)
        ).geluAsync(backend, false);
        hidden = hidden.add(await linearAsync(feedForward, block.feedForwardOut, backend, false));
      }

      const normalizedOutput = await hidden.layerNormAsync(
        this.finalNorm.gamma,
        this.finalNorm.beta,
        backend,
        layerNormEpsilon,
        false,
      );
      const logits = await normalizedOutput.matmulAsync(this.tokenEmbedding.transpose(), backend, false);

      if (reserved.capacity !== cache.capacity) {
        for (let index = 0; index < reserved.layers.length; index += 1) {
          cache.layers[index]!.key = reserved.layers[index]!.key;
          cache.layers[index]!.value = reserved.layers[index]!.value;
        }
        cache.capacity = reserved.capacity;
      }
      cache.length += 1;
      return logits;
    } finally {
      this.activeKVCacheUpdates.delete(cache);
    }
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

      if (
        entry.shape.length !== target.shape.length ||
        entry.shape.some((dimension, index) => dimension !== target.shape[index]) ||
        entry.values.length !== target.size
      ) {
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
