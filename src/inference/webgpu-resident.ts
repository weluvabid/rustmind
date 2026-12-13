import type { Transformer } from '../nn/transformer.js';
import type { GpuTensor } from '../backends/webgpu/gpu-tensor.js';
import type { WebGPUCommandBatch } from '../backends/webgpu/command-batch.js';

export interface GpuResidentBackend {
  createGpuTensor(data: Float32Array, shape: readonly number[], label?: string): GpuTensor;
  createCommandBatch(): WebGPUCommandBatch;
}

interface ResidentLinear {
  readonly weight: GpuTensor;
  readonly bias: GpuTensor;
}

interface ResidentNorm {
  readonly gamma: GpuTensor;
  readonly beta: GpuTensor;
}

interface ResidentBlock {
  readonly attentionNorm: ResidentNorm;
  readonly qkv: ResidentLinear;
  readonly attentionOutput: ResidentLinear;
  readonly feedForwardNorm: ResidentNorm;
  readonly feedForwardIn: ResidentLinear;
  readonly feedForwardOut: ResidentLinear;
}

interface ResidentCacheLayer {
  readonly key: GpuTensor;
  readonly value: GpuTensor;
}

function transpose(data: Float32Array, rows: number, columns: number): Float32Array {
  const result = new Float32Array(data.length);
  for (let row = 0; row < rows; row += 1) {
    for (let column = 0; column < columns; column += 1) {
      result[column * rows + row] = data[row * columns + column]!;
    }
  }
  return result;
}

/**
 * Device-resident one-token Transformer execution. Model weights and KV storage
 * remain on the GPU; each decode step submits one command buffer and reads back
 * only the vocabulary logits required by the sampler.
 */
export class WebGPUResidentDecoder {
  private readonly resources: GpuTensor[] = [];
  private readonly blocks: ResidentBlock[];
  private readonly tokenEmbedding: GpuTensor;
  private readonly positionEmbedding: GpuTensor;
  private readonly tokenEmbeddingTranspose: GpuTensor;
  private readonly cacheLayers: ResidentCacheLayer[] = [];
  private cacheLength = 0;
  private disposed = false;

  private constructor(
    private readonly model: Transformer,
    private readonly backend: GpuResidentBackend,
    tokenEmbedding: GpuTensor,
    positionEmbedding: GpuTensor,
    tokenEmbeddingTranspose: GpuTensor,
    blocks: ResidentBlock[],
    finalNorm: ResidentNorm,
  ) {
    this.tokenEmbedding = tokenEmbedding;
    this.positionEmbedding = positionEmbedding;
    this.tokenEmbeddingTranspose = tokenEmbeddingTranspose;
    this.blocks = blocks;
    this.finalNorm = finalNorm;
  }

  private readonly finalNorm: ResidentNorm;

  static async create(model: Transformer, backend: GpuResidentBackend): Promise<WebGPUResidentDecoder> {
    const resources: GpuTensor[] = [];
    const upload = (data: Float32Array, shape: readonly number[], label: string): GpuTensor => {
      const tensor = backend.createGpuTensor(data, shape, label);
      resources.push(tensor);
      return tensor;
    };
    try {
      const { vocabSize, dModel } = model.config;
      const tokenEmbedding = upload(
        model.tokenEmbedding.data,
        [vocabSize, dModel],
        'resident-token-embedding',
      );
      const positionEmbedding = upload(
        model.positionEmbedding.data,
        [model.config.contextLength, dModel],
        'resident-position-embedding',
      );
      const tokenEmbeddingTranspose = upload(
        transpose(model.tokenEmbedding.data, vocabSize, dModel),
        [dModel, vocabSize],
        'resident-token-embedding-transpose',
      );
      const blocks = model.blocks.map(
        (block, index): ResidentBlock => ({
          attentionNorm: {
            gamma: upload(block.attentionNorm.gamma.data, [dModel], `resident-${index}-attention-gamma`),
            beta: upload(block.attentionNorm.beta.data, [dModel], `resident-${index}-attention-beta`),
          },
          qkv: {
            weight: upload(block.qkv.weight.data, [dModel, dModel * 3], `resident-${index}-qkv-weight`),
            bias: upload(block.qkv.bias.data, [dModel * 3], `resident-${index}-qkv-bias`),
          },
          attentionOutput: {
            weight: upload(
              block.attentionOutput.weight.data,
              [dModel, dModel],
              `resident-${index}-attention-output-weight`,
            ),
            bias: upload(
              block.attentionOutput.bias.data,
              [dModel],
              `resident-${index}-attention-output-bias`,
            ),
          },
          feedForwardNorm: {
            gamma: upload(block.feedForwardNorm.gamma.data, [dModel], `resident-${index}-ffn-gamma`),
            beta: upload(block.feedForwardNorm.beta.data, [dModel], `resident-${index}-ffn-beta`),
          },
          feedForwardIn: {
            weight: upload(
              block.feedForwardIn.weight.data,
              [dModel, model.config.ffnDim],
              `resident-${index}-ffn-in-weight`,
            ),
            bias: upload(
              block.feedForwardIn.bias.data,
              [model.config.ffnDim],
              `resident-${index}-ffn-in-bias`,
            ),
          },
          feedForwardOut: {
            weight: upload(
              block.feedForwardOut.weight.data,
              [model.config.ffnDim, dModel],
              `resident-${index}-ffn-out-weight`,
            ),
            bias: upload(block.feedForwardOut.bias.data, [dModel], `resident-${index}-ffn-out-bias`),
          },
        }),
      );
      const finalNorm = {
        gamma: upload(model.finalNorm.gamma.data, [dModel], 'resident-final-gamma'),
        beta: upload(model.finalNorm.beta.data, [dModel], 'resident-final-beta'),
      };
      const decoder = new WebGPUResidentDecoder(
        model,
        backend,
        tokenEmbedding,
        positionEmbedding,
        tokenEmbeddingTranspose,
        blocks,
        finalNorm,
      );
      decoder.resources.push(...resources);
      return decoder;
    } catch (error) {
      await Promise.all(resources.map((tensor) => tensor.dispose().catch(() => undefined)));
      throw error;
    }
  }

  async prefill(tokenIds: Int32Array): Promise<Float32Array> {
    this.assertUsable();
    const { vocabSize, dModel, numHeads, ffnDim, layerNormEpsilon, contextLength } = this.model.config;
    const sequenceLength = tokenIds.length;
    if (sequenceLength === 0 || sequenceLength > contextLength) {
      throw new RangeError(`Prompt length must be in [1, ${contextLength}]`);
    }
    for (let index = 0; index < tokenIds.length; index += 1) {
      const token = tokenIds[index]!;
      if (!Number.isInteger(token) || token < 0 || token >= vocabSize) {
        throw new RangeError(`Token ID ${token} is outside vocabulary range [0, ${vocabSize})`);
      }
    }

    const heads = numHeads;
    const headDimension = dModel / heads;
    const nextLayers: ResidentCacheLayer[] = [];
    let cacheCommitted = false;
    const batch = this.backend.createCommandBatch();
    try {
      for (let layerIndex = 0; layerIndex < this.blocks.length; layerIndex += 1) {
        const key = this.backend.createGpuTensor(
          new Float32Array(dModel * contextLength),
          [dModel * contextLength],
          `resident-prefill-kv-${layerIndex}-key`,
        );
        try {
          const value = this.backend.createGpuTensor(
            new Float32Array(dModel * contextLength),
            [dModel * contextLength],
            `resident-prefill-kv-${layerIndex}-value`,
          );
          nextLayers.push({ key, value });
        } catch (error) {
          await key.dispose();
          throw error;
        }
      }

      const gpuTokenIds = await batch.upload(
        Float32Array.from(tokenIds),
        [sequenceLength],
        'resident-prefill-token-ids',
      );
      let hidden = await batch.embedSequence(
        this.tokenEmbedding,
        this.positionEmbedding,
        gpuTokenIds,
        sequenceLength,
        vocabSize,
        contextLength,
        dModel,
      );

      for (let layerIndex = 0; layerIndex < this.blocks.length; layerIndex += 1) {
        const block = this.blocks[layerIndex]!;
        const cache = nextLayers[layerIndex]!;
        const normalized = await batch.layerNorm(
          hidden,
          block.attentionNorm.gamma,
          block.attentionNorm.beta,
          sequenceLength,
          dModel,
          layerNormEpsilon,
        );
        const qkvProjection = await batch.matmul(normalized, block.qkv.weight);
        const qkv = await batch.addBias(qkvProjection, block.qkv.bias, sequenceLength, dModel * 3);
        const query = await batch.splitQkvAndAppend(
          qkv,
          cache.key,
          cache.value,
          sequenceLength,
          dModel,
          heads,
          headDimension,
          contextLength,
        );
        const scores = await batch.matmulRightStrided(
          query,
          cache.key,
          heads,
          sequenceLength,
          headDimension,
          sequenceLength,
          contextLength,
          headDimension * contextLength,
          [heads, sequenceLength, sequenceLength],
        );
        const scaledScores = await batch.scale(scores, 1 / Math.sqrt(headDimension));
        const attentionWeights = await batch.causalSoftmax(scaledScores, heads, sequenceLength);
        const attended = await batch.matmulRightStrided(
          attentionWeights,
          cache.value,
          heads,
          sequenceLength,
          sequenceLength,
          headDimension,
          headDimension,
          contextLength * headDimension,
          [heads, sequenceLength, headDimension],
        );
        const mergedHeads = await batch.mergeHeads(attended, sequenceLength, heads, headDimension);
        const attentionProjection = await batch.matmul(mergedHeads, block.attentionOutput.weight);
        const attentionWithBias = await batch.addBias(
          attentionProjection,
          block.attentionOutput.bias,
          sequenceLength,
          dModel,
        );
        const attentionResidual = await batch.add(hidden, attentionWithBias);

        const feedForwardInput = await batch.layerNorm(
          attentionResidual,
          block.feedForwardNorm.gamma,
          block.feedForwardNorm.beta,
          sequenceLength,
          dModel,
          layerNormEpsilon,
        );
        const feedForwardProjection = await batch.matmul(feedForwardInput, block.feedForwardIn.weight);
        const feedForwardWithBias = await batch.addBias(
          feedForwardProjection,
          block.feedForwardIn.bias,
          sequenceLength,
          ffnDim,
        );
        const feedForwardActivated = await batch.gelu(feedForwardWithBias);
        const feedForwardOutput = await batch.matmul(feedForwardActivated, block.feedForwardOut.weight);
        const feedForwardWithOutputBias = await batch.addBias(
          feedForwardOutput,
          block.feedForwardOut.bias,
          sequenceLength,
          dModel,
        );
        hidden = await batch.add(attentionResidual, feedForwardWithOutputBias);
      }

      const finalNormalized = await batch.layerNorm(
        hidden,
        this.finalNorm.gamma,
        this.finalNorm.beta,
        sequenceLength,
        dModel,
        layerNormEpsilon,
      );
      const finalToken = await batch.lastRow(finalNormalized, sequenceLength, dModel);
      const logits = await batch.matmul(finalToken, this.tokenEmbeddingTranspose);
      const result = await batch.commitAndRead(logits, 'resident-transformer-prefill');

      const previous = this.cacheLayers.splice(0);
      this.cacheLayers.push(...nextLayers);
      this.cacheLength = sequenceLength;
      cacheCommitted = true;
      const retired = await Promise.allSettled(
        previous.flatMap((layer) => [layer.key.dispose(), layer.value.dispose()]),
      );
      const retirementErrors = retired.flatMap((entry) =>
        entry.status === 'rejected' ? [entry.reason] : [],
      );
      if (retirementErrors.length > 0) {
        throw new AggregateError(retirementErrors, 'Failed to retire the previous resident KV cache');
      }
      return result;
    } catch (error) {
      await batch.dispose();
      if (!cacheCommitted) {
        const cleanup = await Promise.allSettled(
          nextLayers.flatMap((layer) => [layer.key.dispose(), layer.value.dispose()]),
        );
        const cleanupErrors = cleanup.flatMap((entry) => (entry.status === 'rejected' ? [entry.reason] : []));
        if (cleanupErrors.length > 0) {
          throw new AggregateError(
            [error, ...cleanupErrors],
            'Resident prefill failed and cache cleanup was incomplete',
          );
        }
      }
      throw error;
    }
  }

  async decode(tokenId: number, position: number): Promise<Float32Array> {
    this.assertUsable();
    const { vocabSize, dModel, numHeads, ffnDim, layerNormEpsilon, contextLength } = this.model.config;
    if (!Number.isInteger(tokenId) || tokenId < 0 || tokenId >= vocabSize) {
      throw new RangeError(`Token ID ${tokenId} is outside vocabulary range [0, ${vocabSize})`);
    }
    if (!Number.isSafeInteger(position) || position !== this.cacheLength || position >= contextLength) {
      throw new RangeError('Resident KV cache position is invalid');
    }
    if (this.cacheLayers.length !== this.blocks.length) {
      throw new Error('Resident KV cache has not been initialized');
    }

    const { numHeads: heads } = this.model.config;
    const headDimension = dModel / heads;
    const nextLength = position + 1;
    const batch = this.backend.createCommandBatch();
    try {
      let hidden = await batch.embedding(
        this.tokenEmbedding,
        this.positionEmbedding,
        tokenId,
        position,
        vocabSize,
        contextLength,
        dModel,
      );

      for (let layerIndex = 0; layerIndex < this.blocks.length; layerIndex += 1) {
        const block = this.blocks[layerIndex]!;
        const cache = this.cacheLayers[layerIndex]!;
        const normalized = await batch.layerNorm(
          hidden,
          block.attentionNorm.gamma,
          block.attentionNorm.beta,
          1,
          dModel,
          layerNormEpsilon,
        );
        const qkvProjection = await batch.matmul(normalized, block.qkv.weight);
        const qkv = await batch.addBias(qkvProjection, block.qkv.bias, 1, dModel * 3);
        const query = await batch.appendKV(
          qkv,
          cache.key,
          cache.value,
          position,
          dModel,
          heads,
          headDimension,
          contextLength,
        );
        const scores = await batch.matmulRightStrided(
          query,
          cache.key,
          heads,
          1,
          headDimension,
          nextLength,
          contextLength,
          headDimension * contextLength,
          [heads, nextLength],
        );
        const scaledScores = await batch.scale(scores, 1 / Math.sqrt(headDimension));
        const attentionWeights = await batch.softmax(scaledScores);
        const attended = await batch.matmulRightStrided(
          attentionWeights,
          cache.value,
          heads,
          1,
          nextLength,
          headDimension,
          headDimension,
          contextLength * headDimension,
          [1, dModel],
        );
        const attentionProjection = await batch.matmul(attended, block.attentionOutput.weight);
        const attentionWithBias = await batch.addBias(
          attentionProjection,
          block.attentionOutput.bias,
          1,
          dModel,
        );
        const attentionResidual = await batch.add(hidden, attentionWithBias);

        const feedForwardInput = await batch.layerNorm(
          attentionResidual,
          block.feedForwardNorm.gamma,
          block.feedForwardNorm.beta,
          1,
          dModel,
          layerNormEpsilon,
        );
        const feedForwardProjection = await batch.matmul(feedForwardInput, block.feedForwardIn.weight);
        const feedForwardWithBias = await batch.addBias(
          feedForwardProjection,
          block.feedForwardIn.bias,
          1,
          ffnDim,
        );
        const feedForwardActivated = await batch.gelu(feedForwardWithBias);
        const feedForwardOutput = await batch.matmul(feedForwardActivated, block.feedForwardOut.weight);
        const feedForwardWithOutputBias = await batch.addBias(
          feedForwardOutput,
          block.feedForwardOut.bias,
          1,
          dModel,
        );
        hidden = await batch.add(attentionResidual, feedForwardWithOutputBias);
      }

      const finalNormalized = await batch.layerNorm(
        hidden,
        this.finalNorm.gamma,
        this.finalNorm.beta,
        1,
        dModel,
        layerNormEpsilon,
      );
      const logits = await batch.matmul(finalNormalized, this.tokenEmbeddingTranspose);
      const result = await batch.commitAndRead(logits, 'resident-transformer-decode');
      this.cacheLength = nextLength;
      return result;
    } catch (error) {
      await batch.dispose();
      throw error;
    }
  }

  async dispose(): Promise<void> {
    if (this.disposed) return;
    this.disposed = true;
    const tensors = [
      ...this.cacheLayers.splice(0).flatMap((layer) => [layer.key, layer.value]),
      ...this.resources.splice(0),
    ];
    const results = await Promise.allSettled(tensors.map((tensor) => tensor.dispose()));
    const errors = results.flatMap((result) => (result.status === 'rejected' ? [result.reason] : []));
    if (errors.length > 0)
      throw new AggregateError(errors, 'Failed to dispose resident decoder GPU resources');
  }

  private assertUsable(): void {
    if (this.disposed) throw new Error('Resident decoder has been disposed');
  }
}
