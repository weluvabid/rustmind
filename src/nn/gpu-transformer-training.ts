import type { GpuAutogradBackend } from '../backends/webgpu/autograd.js';
import { GpuAutogradGraph, GpuValue } from '../backends/webgpu/autograd.js';
import type { GpuTensor } from '../backends/webgpu/gpu-tensor.js';
import type { Transformer } from './transformer.js';

export interface GpuTransformerTrainingResult {
  readonly loss: number;
  readonly gradients: ReadonlyMap<string, Float32Array>;
}

/**
 * Executes a complete decoder-only Transformer forward/backward pass using a
 * single device-resident autograd graph. Parameters are uploaded once per step;
 * activations and gradients remain on the GPU until the final parameter-gradient
 * readback required by the current host-canonical AdamW/checkpoint implementation.
 */
export async function computeTransformerGradientsWebGPU(
  model: Transformer,
  tokenIds: Int32Array,
  targets: Int32Array,
  batchSize: number,
  sequenceLength: number,
  backend: GpuAutogradBackend,
): Promise<GpuTransformerTrainingResult> {
  const { vocabSize, dModel, numHeads, contextLength, ffnDim, layerNormEpsilon } = model.config;
  const expectedTokenCount = batchSize * sequenceLength;

  if (!Number.isSafeInteger(batchSize) || batchSize <= 0
    || !Number.isSafeInteger(sequenceLength) || sequenceLength <= 0 || sequenceLength > contextLength
    || tokenIds.length !== expectedTokenCount || targets.length !== expectedTokenCount) {
    throw new RangeError('GPU Transformer training token dimensions do not match the model configuration');
  }
  for (let index = 0; index < expectedTokenCount; index += 1) {
    const token = tokenIds[index]!;
    const target = targets[index]!;
    if (!Number.isInteger(token) || token < 0 || token >= vocabSize) {
      throw new RangeError(`GPU Transformer input token ${token} at index ${index} is outside vocabulary range`);
    }
    if (!Number.isInteger(target) || target < 0 || target >= vocabSize) {
      throw new RangeError(`GPU Transformer target ${target} at index ${index} is outside vocabulary range`);
    }
  }

  const graph = new GpuAutogradGraph(backend);
  const parameterTensors: GpuTensor[] = [];
  const parameterValues = new Map<string, GpuValue>();

  try {
    for (const parameter of model.parameters) {
      const deviceTensor = backend.createGpuTensor(
        parameter.tensor.data,
        parameter.tensor.shape,
        `training-parameter:${parameter.name}`,
      );
      parameterTensors.push(deviceTensor);
      parameterValues.set(parameter.name, graph.variable(deviceTensor, true));
    }

    const parameter = (name: string): GpuValue => {
      const value = parameterValues.get(name);
      if (value === undefined) throw new Error(`Missing GPU Transformer parameter: ${name}`);
      return value;
    };

    const tokenIndices = await graph.upload(
      Float32Array.from(tokenIds, (token) => token),
      [expectedTokenCount],
      false,
      'training-token-indices',
    );
    const targetIndices = await graph.upload(
      Float32Array.from(targets, (token) => token),
      [expectedTokenCount],
      false,
      'training-target-indices',
    );

    let hidden = await graph.embeddingSequence(
      parameter('token_embedding.weight'),
      parameter('position_embedding.weight'),
      tokenIndices,
      batchSize,
      sequenceLength,
      vocabSize,
      contextLength,
      dModel,
    );

    const linear = async (
      input: GpuValue,
      weight: GpuValue,
      bias: GpuValue,
    ): Promise<GpuValue> => graph.biasAdd(await graph.matmul(input, weight), bias);

    for (let layer = 0; layer < model.blocks.length; layer += 1) {
      const block = model.blocks[layer]!;
      const prefix = `blocks.${layer}`;

      const attentionNormalized = await graph.layerNorm(
        hidden,
        parameter(`${prefix}.attention_norm.gamma`),
        parameter(`${prefix}.attention_norm.beta`),
        layerNormEpsilon,
      );
      const qkv = await linear(
        attentionNormalized,
        parameter(`${prefix}.qkv.weight`),
        parameter(`${prefix}.qkv.bias`),
      );
      const attended = await graph.causalAttention(qkv, batchSize, sequenceLength, dModel, numHeads);
      const attentionOutput = await linear(
        attended,
        parameter(`${prefix}.attention_output.weight`),
        parameter(`${prefix}.attention_output.bias`),
      );
      hidden = await graph.add(hidden, attentionOutput);

      const feedForwardNormalized = await graph.layerNorm(
        hidden,
        parameter(`${prefix}.ffn_norm.gamma`),
        parameter(`${prefix}.ffn_norm.beta`),
        layerNormEpsilon,
      );
      const feedForwardProjected = await linear(
        feedForwardNormalized,
        parameter(`${prefix}.ffn_in.weight`),
        parameter(`${prefix}.ffn_in.bias`),
      );
      if (feedForwardProjected.shape[1] !== ffnDim) {
        throw new Error(`Unexpected feed-forward width in Transformer layer ${layer}`);
      }
      const feedForwardActivated = await graph.gelu(feedForwardProjected);
      const feedForwardOutput = await linear(
        feedForwardActivated,
        parameter(`${prefix}.ffn_out.weight`),
        parameter(`${prefix}.ffn_out.bias`),
      );
      hidden = await graph.add(hidden, feedForwardOutput);
    }

    const normalizedOutput = await graph.layerNorm(
      hidden,
      parameter('final_norm.gamma'),
      parameter('final_norm.beta'),
      layerNormEpsilon,
    );
    const tiedEmbeddingTranspose = await graph.transpose(parameter('token_embedding.weight'));
    const logits = await graph.matmul(normalizedOutput, tiedEmbeddingTranspose);
    const loss = await graph.crossEntropy(logits, targetIndices);

    await graph.backward(loss);
    graph.commit('gpu-transformer-training-forward-backward');

    const [lossValues, ...gradientArrays] = await Promise.all([
      graph.read(loss),
      ...model.parameters.map((entry) => {
        const value = parameterValues.get(entry.name);
        if (value === undefined) throw new Error(`Missing GPU gradient target: ${entry.name}`);
        return graph.readGradient(value);
      }),
    ]);

    const lossValue = lossValues[0];
    if (lossValues.length !== 1 || lossValue === undefined || !Number.isFinite(lossValue)) {
      throw new RangeError('GPU Transformer training produced a non-finite scalar loss');
    }

    const gradients = new Map<string, Float32Array>();
    for (let index = 0; index < model.parameters.length; index += 1) {
      const entry = model.parameters[index]!;
      const gradient = gradientArrays[index]!;
      if (gradient.length !== entry.tensor.size) {
        throw new RangeError(`GPU gradient shape mismatch for ${entry.name}`);
      }
      gradients.set(entry.name, gradient);
    }

    return { loss: lossValue, gradients };
  } finally {
    await graph.dispose();
    await Promise.all(parameterTensors.map(async (tensor) => {
      if (!tensor.isDisposed) await tensor.dispose();
    }));
  }
}
