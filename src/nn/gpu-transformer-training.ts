import type { GpuAutogradBackend } from '../backends/webgpu/autograd.js';
import { GpuAutogradGraph, GpuValue } from '../backends/webgpu/autograd.js';
import type { GpuTensor } from '../backends/webgpu/gpu-tensor.js';
import type { Transformer } from './transformer.js';

export interface GpuTransformerTrainingResult {
  readonly loss: number;
  readonly gradientNorm: number;
  readonly gradients: ReadonlyMap<string, Float32Array>;
  readonly gradientTensors?: ReadonlyMap<string, GpuTensor>;
}

export interface GpuTransformerTrainingOptions {
  readonly parameterTensors?: ReadonlyMap<string, GpuTensor>;
  readonly retainGradientTensors?: boolean;
}

async function computeGradientNormFromReadback(
  graph: GpuAutogradGraph,
  model: Transformer,
  parameterValues: ReadonlyMap<string, GpuValue>,
): Promise<number> {
  const gradients = await Promise.all(
    model.parameters.map((entry) => {
      const value = parameterValues.get(entry.name);
      if (value === undefined) throw new Error(`Missing GPU gradient target: ${entry.name}`);
      return graph.readGradient(value);
    }),
  );
  let squaredNorm = 0;
  for (let index = 0; index < model.parameters.length; index += 1) {
    const parameter = model.parameters[index]!;
    const gradient = gradients[index]!;
    if (gradient.length !== parameter.tensor.size) {
      throw new RangeError(`GPU gradient shape mismatch for ${parameter.name}`);
    }
    for (let gradientIndex = 0; gradientIndex < gradient.length; gradientIndex += 1) {
      const value = gradient[gradientIndex]!;
      if (!Number.isFinite(value)) {
        throw new RangeError(`GPU gradient for ${parameter.name} is non-finite at ${gradientIndex}`);
      }
      squaredNorm += value * value;
    }
  }
  return Math.sqrt(squaredNorm);
}

/**
 * Executes a complete decoder-only Transformer forward/backward pass using a
 * single device-resident autograd graph. Callers may supply persistent parameter
 * tensors; final gradients can be detached for a device-side optimizer pass, with
 * global norm reduction performed on the GPU and only the scalar read back.
 */
export async function computeTransformerGradientsWebGPU(
  model: Transformer,
  tokenIds: Int32Array,
  targets: Int32Array,
  batchSize: number,
  sequenceLength: number,
  backend: GpuAutogradBackend,
  options: GpuTransformerTrainingOptions = {},
): Promise<GpuTransformerTrainingResult> {
  const { vocabSize, dModel, numHeads, contextLength, ffnDim, layerNormEpsilon } = model.config;
  const expectedTokenCount = batchSize * sequenceLength;

  if (
    !Number.isSafeInteger(batchSize) ||
    batchSize <= 0 ||
    !Number.isSafeInteger(sequenceLength) ||
    sequenceLength <= 0 ||
    sequenceLength > contextLength ||
    tokenIds.length !== expectedTokenCount ||
    targets.length !== expectedTokenCount
  ) {
    throw new RangeError('GPU Transformer training token dimensions do not match the model configuration');
  }
  for (let index = 0; index < expectedTokenCount; index += 1) {
    const token = tokenIds[index]!;
    const target = targets[index]!;
    if (!Number.isInteger(token) || token < 0 || token >= vocabSize) {
      throw new RangeError(
        `GPU Transformer input token ${token} at index ${index} is outside vocabulary range`,
      );
    }
    if (!Number.isInteger(target) || target < 0 || target >= vocabSize) {
      throw new RangeError(`GPU Transformer target ${target} at index ${index} is outside vocabulary range`);
    }
  }

  const graph = new GpuAutogradGraph(backend);
  const ownedParameterTensors: GpuTensor[] = [];
  const parameterValues = new Map<string, GpuValue>();
  const detachedGradients: GpuTensor[] = [];

  try {
    for (const parameter of model.parameters) {
      const resident = options.parameterTensors?.get(parameter.name);
      const deviceTensor =
        resident ??
        backend.createGpuTensor(
          parameter.tensor.data,
          parameter.tensor.shape,
          `training-parameter:${parameter.name}`,
        );
      if (resident === undefined) ownedParameterTensors.push(deviceTensor);
      if (
        deviceTensor.size !== parameter.tensor.size ||
        deviceTensor.shape.some((dimension, index) => dimension !== parameter.tensor.shape[index])
      ) {
        throw new RangeError(`Resident GPU parameter shape mismatch for ${parameter.name}`);
      }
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

    const linear = async (input: GpuValue, weight: GpuValue, bias: GpuValue): Promise<GpuValue> =>
      graph.biasAdd(await graph.matmul(input, weight), bias);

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

    const lossValues = await graph.read(loss);
    const lossValue = lossValues[0];
    if (lossValues.length !== 1 || lossValue === undefined || !Number.isFinite(lossValue)) {
      throw new RangeError('GPU Transformer training produced a non-finite scalar loss');
    }

    if (options.retainGradientTensors === true) {
      const gradientTensors = new Map<string, GpuTensor>();
      for (const entry of model.parameters) {
        const value = parameterValues.get(entry.name);
        if (value === undefined || value.grad === undefined) {
          throw new Error(`Missing GPU gradient target: ${entry.name}`);
        }
        const tensor = graph.detachGradient(value);
        gradientTensors.set(entry.name, tensor);
        detachedGradients.push(tensor);
      }

      const gradientNorm =
        backend.globalGradientNormDevice === undefined
          ? await computeGradientNormFromReadback(graph, model, parameterValues)
          : await backend.globalGradientNormDevice([...gradientTensors.values()]);
      if (!Number.isFinite(gradientNorm) || gradientNorm < 0) {
        throw new RangeError('GPU global gradient norm is non-finite');
      }
      return { loss: lossValue, gradientNorm, gradients: new Map(), gradientTensors };
    }

    const gradientArrays = await Promise.all(
      model.parameters.map((entry) => {
        const value = parameterValues.get(entry.name);
        if (value === undefined) throw new Error(`Missing GPU gradient target: ${entry.name}`);
        return graph.readGradient(value);
      }),
    );
    const gradients = new Map<string, Float32Array>();
    let squaredNorm = 0;
    for (let index = 0; index < model.parameters.length; index += 1) {
      const entry = model.parameters[index]!;
      const gradient = gradientArrays[index]!;
      if (gradient.length !== entry.tensor.size) {
        throw new RangeError(`GPU gradient shape mismatch for ${entry.name}`);
      }
      for (let gradientIndex = 0; gradientIndex < gradient.length; gradientIndex += 1) {
        const value = gradient[gradientIndex]!;
        if (!Number.isFinite(value)) {
          throw new RangeError(`GPU gradient for ${entry.name} is non-finite at ${gradientIndex}`);
        }
        squaredNorm += value * value;
      }
      gradients.set(entry.name, gradient);
    }
    const gradientNorm = Math.sqrt(squaredNorm);
    if (!Number.isFinite(gradientNorm)) throw new RangeError('GPU global gradient norm is non-finite');
    return { loss: lossValue, gradientNorm, gradients };
  } catch (error) {
    await Promise.all(
      detachedGradients.map(async (tensor) => {
        if (!tensor.isDisposed) await tensor.dispose().catch(() => undefined);
      }),
    );
    throw error;
  } finally {
    await graph.dispose();
    await Promise.all(
      ownedParameterTensors.map(async (tensor) => {
        if (!tensor.isDisposed) await tensor.dispose();
      }),
    );
  }
}
