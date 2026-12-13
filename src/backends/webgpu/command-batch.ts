import { GpuBufferPool } from './buffer-pool.js';
import { GpuTensor } from './gpu-tensor.js';
import {
  ADD_SHADER,
  BROADCAST_SCALAR_SHADER,
  BIAS_ADD_SHADER,
  EMBEDDING_SHADER,
  EMBEDDING_SEQUENCE_SHADER,
  GELU_SHADER,
  GELU_BACKWARD_SHADER,
  KV_APPEND_SHADER,
  KV_PREFILL_SHADER,
  MERGE_HEADS_SHADER,
  LAST_ROW_SHADER,
  CAUSAL_SOFTMAX_SHADER,
  LAYER_NORM_SHADER,
  LAYER_NORM_BACKWARD_INPUT_SHADER,
  LAYER_NORM_BACKWARD_PARAMETERS_SHADER,
  MATMUL_SHADER,
  MULTIPLY_SHADER,
  SCALE_SHADER,
  SOFTMAX_SHADER,
  SOFTMAX_BACKWARD_SHADER,
  SUM_SHADER,
  TRANSPOSE_SHADER,
  ATTENTION_MERGE_HEADS_SHADER,
  ATTENTION_SPLIT_GRADIENT_SHADER,
  BATCHED_MATMUL_BACKWARD_SHADER,
  BIAS_ADD_BACKWARD_SHADER,
  CROSS_ENTROPY_BACKWARD_SHADER,
  CROSS_ENTROPY_FORWARD_SHADER,
  EMBEDDING_BACKWARD_SHADER,
  EMBEDDING_SEQUENCE_BATCH_SHADER,
  QKV_GRADIENT_MERGE_SHADER,
  QKV_SPLIT_SHADER,
} from './shaders.js';

type PipelineProvider = (name: string, shader: string) => Promise<GPUComputePipeline>;
type ProfileEvent = {
  readonly kind: 'upload' | 'readback-copy' | 'map-wait';
  readonly label: string;
  readonly durationMilliseconds: number;
  readonly bytes?: number;
};

function dimensionsBuffer(device: GPUDevice, pool: GpuBufferPool, values: ArrayBufferView): GPUBuffer {
  const bytes = values.buffer.slice(values.byteOffset, values.byteOffset + values.byteLength) as ArrayBuffer;
  const buffer = pool.acquire(
    values.byteLength,
    GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    'command-batch-uniform',
  );
  try {
    device.queue.writeBuffer(buffer, 0, bytes);
    return buffer;
  } catch (error) {
    pool.release(buffer);
    throw error;
  }
}

/**
 * Encodes multiple dependent compute operations into one command buffer.
 * Methods are async only for pipeline readiness; they do not submit or read back.
 */
export class WebGPUCommandBatch {
  private readonly encoder: GPUCommandEncoder;
  private readonly outputs: GpuTensor[] = [];
  private readonly retainedInputs = new Set<GpuTensor>();
  private readonly uniforms: GPUBuffer[] = [];
  private state: 'open' | 'committed' | 'aborted' = 'open';
  private completion: Promise<void> | undefined;

  constructor(
    private readonly device: GPUDevice,
    private readonly pool: GpuBufferPool,
    private readonly owner: object,
    private readonly getPipeline: PipelineProvider,
    private readonly releaseTensorBuffer: (buffer: GPUBuffer) => Promise<void>,
    private readonly assertBackendUsable: () => void,
    private readonly submit: (commandBuffer: GPUCommandBuffer, label: string) => void,
    private readonly registerTensor: (tensor: GpuTensor) => void,
    private readonly onClose: (batch: WebGPUCommandBatch) => void,
    private readonly emitProfile?: (event: ProfileEvent) => void,
  ) {
    this.encoder = device.createCommandEncoder({ label: 'rustmind-command-batch' });
  }

  async upload(
    data: Float32Array,
    shape: readonly number[],
    label = 'gpu-tensor-upload',
  ): Promise<GpuTensor> {
    this.assertOpen();
    this.assertBackendUsable();
    const size = this.validateShape(shape);
    if (data.length !== size) throw new RangeError('GPU tensor data length does not match its shape');
    for (let i = 0; i < data.length; i += 1) {
      if (!Number.isFinite(data[i])) throw new RangeError(`GPU tensor input is non-finite at index ${i}`);
    }
    const buffer = this.pool.acquire(
      Math.max(4, data.byteLength),
      GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
      label,
    );
    try {
      const bytes = data.buffer.slice(data.byteOffset, data.byteOffset + data.byteLength) as ArrayBuffer;
      const started = this.emitProfile === undefined ? 0 : performance.now();
      this.device.queue.writeBuffer(buffer, 0, bytes);
      if (this.emitProfile !== undefined)
        this.emitProfile({
          kind: 'upload',
          label,
          durationMilliseconds: performance.now() - started,
          bytes: data.byteLength,
        });
      const tensor = new GpuTensor(buffer, shape, this.owner, this.releaseTensorBuffer);
      this.outputs.push(tensor);
      this.registerTensor(tensor);
      return tensor;
    } catch (error) {
      this.pool.release(buffer);
      throw error;
    }
  }

  async embedding(
    tokenEmbedding: GpuTensor,
    positionEmbedding: GpuTensor,
    tokenId: number,
    position: number,
    vocabSize: number,
    contextLength: number,
    dModel: number,
  ): Promise<GpuTensor> {
    this.assertOpen();
    this.assertBackendUsable();
    this.assertTensor(tokenEmbedding);
    this.assertTensor(positionEmbedding);
    if (
      !Number.isSafeInteger(tokenId) ||
      tokenId < 0 ||
      tokenId >= vocabSize ||
      !Number.isSafeInteger(position) ||
      position < 0 ||
      position >= contextLength ||
      !Number.isSafeInteger(vocabSize) ||
      vocabSize <= 0 ||
      !Number.isSafeInteger(contextLength) ||
      contextLength <= 0 ||
      !Number.isSafeInteger(dModel) ||
      dModel <= 0 ||
      tokenEmbedding.size !== vocabSize * dModel ||
      positionEmbedding.size !== contextLength * dModel
    ) {
      throw new RangeError('Invalid GPU embedding dimensions or indices');
    }
    const pipeline = await this.getPipeline('embedding', EMBEDDING_SHADER);
    this.assertOpen();
    const output = this.allocate([1, dModel], 'gpu-embedding-output');
    const dimensionBytes = new ArrayBuffer(32);
    const dimensions = new DataView(dimensionBytes);
    dimensions.setUint32(0, tokenId, true);
    dimensions.setUint32(4, position, true);
    dimensions.setUint32(8, vocabSize, true);
    dimensions.setUint32(12, contextLength, true);
    dimensions.setUint32(16, dModel, true);
    const uniform = this.uniform(new Uint8Array(dimensionBytes));
    const bindGroup = this.device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: tokenEmbedding.buffer } },
        { binding: 1, resource: { buffer: positionEmbedding.buffer } },
        { binding: 2, resource: { buffer: output.buffer } },
        { binding: 3, resource: { buffer: uniform } },
      ],
    });
    const pass = this.encoder.beginComputePass({ label: 'gpu-token-position-embedding' });
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, bindGroup);
    pass.dispatchWorkgroups(Math.ceil(dModel / 256));
    pass.end();
    return output;
  }

  async embedSequence(
    tokenEmbedding: GpuTensor,
    positionEmbedding: GpuTensor,
    tokenIds: GpuTensor,
    sequenceLength: number,
    vocabSize: number,
    contextLength: number,
    dModel: number,
  ): Promise<GpuTensor> {
    this.assertOpen();
    this.assertBackendUsable();
    this.assertTensor(tokenEmbedding);
    this.assertTensor(positionEmbedding);
    this.assertTensor(tokenIds);
    if (
      !Number.isSafeInteger(sequenceLength) ||
      sequenceLength <= 0 ||
      sequenceLength > contextLength ||
      !Number.isSafeInteger(vocabSize) ||
      vocabSize <= 0 ||
      !Number.isSafeInteger(contextLength) ||
      contextLength <= 0 ||
      !Number.isSafeInteger(dModel) ||
      dModel <= 0 ||
      tokenIds.size !== sequenceLength ||
      tokenEmbedding.size !== vocabSize * dModel ||
      positionEmbedding.size !== contextLength * dModel
    ) {
      throw new RangeError('Invalid GPU sequence embedding dimensions');
    }
    const pipeline = await this.getPipeline('embeddingSequence', EMBEDDING_SEQUENCE_SHADER);
    this.assertOpen();
    const output = this.allocate([sequenceLength, dModel], 'gpu-sequence-embedding-output');
    const dimensions = this.uniform(new Uint32Array([sequenceLength, vocabSize, contextLength, dModel]));
    const bindGroup = this.device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: tokenEmbedding.buffer } },
        { binding: 1, resource: { buffer: positionEmbedding.buffer } },
        { binding: 2, resource: { buffer: tokenIds.buffer } },
        { binding: 3, resource: { buffer: output.buffer } },
        { binding: 4, resource: { buffer: dimensions } },
      ],
    });
    const pass = this.encoder.beginComputePass({ label: 'gpu-sequence-embedding' });
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, bindGroup);
    pass.dispatchWorkgroups(Math.ceil((sequenceLength * dModel) / 256));
    pass.end();
    return output;
  }

  async splitQkvAndAppend(
    qkv: GpuTensor,
    keyCache: GpuTensor,
    valueCache: GpuTensor,
    sequenceLength: number,
    dModel: number,
    heads: number,
    headDimension: number,
    capacity: number,
  ): Promise<GpuTensor> {
    this.assertOpen();
    this.assertBackendUsable();
    this.assertTensor(qkv);
    this.assertTensor(keyCache);
    this.assertTensor(valueCache);
    if (
      !Number.isSafeInteger(sequenceLength) ||
      sequenceLength <= 0 ||
      sequenceLength > capacity ||
      !Number.isSafeInteger(dModel) ||
      dModel <= 0 ||
      !Number.isSafeInteger(heads) ||
      heads <= 0 ||
      !Number.isSafeInteger(headDimension) ||
      headDimension <= 0 ||
      heads * headDimension !== dModel ||
      qkv.size !== sequenceLength * dModel * 3 ||
      keyCache.size !== dModel * capacity ||
      valueCache.size !== dModel * capacity
    ) {
      throw new RangeError('Invalid GPU QKV prefill dimensions');
    }
    const pipeline = await this.getPipeline('kvPrefill', KV_PREFILL_SHADER);
    this.assertOpen();
    const query = this.allocate([heads, sequenceLength, headDimension], 'gpu-prefill-query-output');
    const dimensions = this.uniform(
      new Uint32Array([sequenceLength, dModel, heads, headDimension, capacity, 0, 0, 0]),
    );
    const bindGroup = this.device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: qkv.buffer } },
        { binding: 1, resource: { buffer: query.buffer } },
        { binding: 2, resource: { buffer: keyCache.buffer } },
        { binding: 3, resource: { buffer: valueCache.buffer } },
        { binding: 4, resource: { buffer: dimensions } },
      ],
    });
    const pass = this.encoder.beginComputePass({ label: 'gpu-kv-prefill' });
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, bindGroup);
    pass.dispatchWorkgroups(Math.ceil((sequenceLength * dModel) / 256));
    pass.end();
    return query;
  }

  async causalSoftmax(input: GpuTensor, heads: number, sequenceLength: number): Promise<GpuTensor> {
    this.assertOpen();
    this.assertBackendUsable();
    this.assertTensor(input);
    if (
      !Number.isSafeInteger(heads) ||
      heads <= 0 ||
      !Number.isSafeInteger(sequenceLength) ||
      sequenceLength <= 0 ||
      input.size !== heads * sequenceLength * sequenceLength
    ) {
      throw new RangeError('Invalid causal softmax dimensions');
    }
    const pipeline = await this.getPipeline('causalSoftmax', CAUSAL_SOFTMAX_SHADER);
    this.assertOpen();
    const output = this.allocate(input.shape, 'gpu-causal-softmax-output');
    const dimensions = this.uniform(
      new Uint32Array([heads * sequenceLength, sequenceLength, sequenceLength, 0]),
    );
    const bindGroup = this.device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: input.buffer } },
        { binding: 1, resource: { buffer: output.buffer } },
        { binding: 2, resource: { buffer: dimensions } },
      ],
    });
    const pass = this.encoder.beginComputePass({ label: 'gpu-causal-softmax' });
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, bindGroup);
    pass.dispatchWorkgroups(heads * sequenceLength);
    pass.end();
    return output;
  }

  async mergeHeads(
    input: GpuTensor,
    sequenceLength: number,
    heads: number,
    headDimension: number,
  ): Promise<GpuTensor> {
    this.assertOpen();
    this.assertBackendUsable();
    this.assertTensor(input);
    const dModel = heads * headDimension;
    if (
      !Number.isSafeInteger(sequenceLength) ||
      sequenceLength <= 0 ||
      !Number.isSafeInteger(heads) ||
      heads <= 0 ||
      !Number.isSafeInteger(headDimension) ||
      headDimension <= 0 ||
      input.size !== sequenceLength * dModel
    ) {
      throw new RangeError('Invalid GPU attention head merge dimensions');
    }
    const pipeline = await this.getPipeline('mergeHeads', MERGE_HEADS_SHADER);
    this.assertOpen();
    const output = this.allocate([sequenceLength, dModel], 'gpu-merged-heads-output');
    const dimensions = this.uniform(new Uint32Array([sequenceLength, heads, headDimension, dModel]));
    const bindGroup = this.device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: input.buffer } },
        { binding: 1, resource: { buffer: output.buffer } },
        { binding: 2, resource: { buffer: dimensions } },
      ],
    });
    const pass = this.encoder.beginComputePass({ label: 'gpu-merge-attention-heads' });
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, bindGroup);
    pass.dispatchWorkgroups(Math.ceil((sequenceLength * dModel) / 256));
    pass.end();
    return output;
  }

  async lastRow(input: GpuTensor, rows: number, width: number): Promise<GpuTensor> {
    this.assertOpen();
    this.assertBackendUsable();
    this.assertTensor(input);
    if (
      !Number.isSafeInteger(rows) ||
      rows <= 0 ||
      !Number.isSafeInteger(width) ||
      width <= 0 ||
      input.size !== rows * width
    ) {
      throw new RangeError('Invalid GPU last-row selection dimensions');
    }
    const pipeline = await this.getPipeline('lastRow', LAST_ROW_SHADER);
    this.assertOpen();
    const output = this.allocate([1, width], 'gpu-last-row-output');
    const dimensions = this.uniform(new Uint32Array([rows, width, 0, 0]));
    const bindGroup = this.device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: input.buffer } },
        { binding: 1, resource: { buffer: output.buffer } },
        { binding: 2, resource: { buffer: dimensions } },
      ],
    });
    const pass = this.encoder.beginComputePass({ label: 'gpu-select-last-row' });
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, bindGroup);
    pass.dispatchWorkgroups(Math.ceil(width / 256));
    pass.end();
    return output;
  }

  async matmul(left: GpuTensor, right: GpuTensor): Promise<GpuTensor> {
    this.assertOpen();
    this.assertBackendUsable();
    this.assertTensor(left);
    this.assertTensor(right);
    if (left.shape.length !== 2 || right.shape.length !== 2 || left.shape[1] !== right.shape[0]) {
      throw new RangeError('GPU matmul requires compatible rank-2 tensors');
    }
    const [rows, inner] = left.shape;
    const columns = right.shape[1]!;
    const pipeline = await this.getPipeline('matmul', MATMUL_SHADER);
    this.assertOpen();
    const output = this.allocate([rows!, columns!], 'gpu-matmul-output');
    const dims = this.uniform(new Uint32Array([rows!, inner!, columns!, 1, columns!, inner! * columns!]));
    const bindGroup = this.device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: left.buffer } },
        { binding: 1, resource: { buffer: right.buffer } },
        { binding: 2, resource: { buffer: output.buffer } },
        { binding: 3, resource: { buffer: dims } },
      ],
    });
    const pass = this.encoder.beginComputePass({ label: 'gpu-matmul' });
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, bindGroup);
    pass.dispatchWorkgroups(Math.ceil(columns! / 16), Math.ceil(rows! / 16), 1);
    pass.end();
    return output;
  }

  async matmulRightStrided(
    left: GpuTensor,
    right: GpuTensor,
    batchCount: number,
    rows: number,
    inner: number,
    columns: number,
    rightRowStride: number,
    rightBatchStride: number,
    outputShape: readonly number[] = [batchCount, rows, columns],
  ): Promise<GpuTensor> {
    this.assertOpen();
    this.assertBackendUsable();
    this.assertTensor(left);
    this.assertTensor(right);
    for (const [name, value] of Object.entries({
      batchCount,
      rows,
      inner,
      columns,
      rightRowStride,
      rightBatchStride,
    })) {
      if (!Number.isSafeInteger(value) || value <= 0)
        throw new RangeError(`${name} must be a positive safe integer`);
    }
    if (
      left.size !== batchCount * rows * inner ||
      right.size < batchCount * rightBatchStride ||
      rightRowStride < columns ||
      rightBatchStride < inner * rightRowStride ||
      outputShape.reduce((size, dimension) => size * dimension, 1) !== batchCount * rows * columns
    ) {
      throw new RangeError('Invalid dimensions for strided GPU matmul');
    }
    const pipeline = await this.getPipeline('matmul', MATMUL_SHADER);
    this.assertOpen();
    const output = this.allocate(outputShape, 'gpu-strided-matmul-output');
    const dims = this.uniform(
      new Uint32Array([rows, inner, columns, batchCount, rightRowStride, rightBatchStride]),
    );
    const bindGroup = this.device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: left.buffer } },
        { binding: 1, resource: { buffer: right.buffer } },
        { binding: 2, resource: { buffer: output.buffer } },
        { binding: 3, resource: { buffer: dims } },
      ],
    });
    const pass = this.encoder.beginComputePass({ label: 'gpu-strided-matmul' });
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, bindGroup);
    pass.dispatchWorkgroups(Math.ceil(columns / 16), Math.ceil(rows / 16), batchCount);
    pass.end();
    return output;
  }

  async add(left: GpuTensor, right: GpuTensor): Promise<GpuTensor> {
    this.assertOpen();
    this.assertBackendUsable();
    this.assertTensor(left);
    this.assertTensor(right);
    if (left.size !== right.size) throw new RangeError('GPU add requires equal tensor sizes');
    const pipeline = await this.getPipeline('add', ADD_SHADER);
    this.assertOpen();
    const output = this.allocate(left.shape, 'gpu-add-output');
    const dims = this.uniform(new Uint32Array([left.size, 0, 0, 0]));
    const bindGroup = this.device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: left.buffer } },
        { binding: 1, resource: { buffer: right.buffer } },
        { binding: 2, resource: { buffer: output.buffer } },
        { binding: 3, resource: { buffer: dims } },
      ],
    });
    const pass = this.encoder.beginComputePass({ label: 'gpu-add' });
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, bindGroup);
    pass.dispatchWorkgroups(Math.ceil(left.size / 256));
    pass.end();
    return output;
  }

  async addBias(input: GpuTensor, bias: GpuTensor, rows: number, width: number): Promise<GpuTensor> {
    this.assertOpen();
    this.assertBackendUsable();
    this.assertTensor(input);
    this.assertTensor(bias);
    if (
      !Number.isSafeInteger(rows) ||
      rows <= 0 ||
      !Number.isSafeInteger(width) ||
      width <= 0 ||
      input.size !== rows * width ||
      bias.size !== width
    ) {
      throw new RangeError('Invalid GPU bias-add dimensions');
    }
    const pipeline = await this.getPipeline('biasAdd', BIAS_ADD_SHADER);
    this.assertOpen();
    const output = this.allocate(input.shape, 'gpu-bias-add-output');
    const dims = this.uniform(new Uint32Array([rows, width, 0, 0]));
    const bindGroup = this.device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: input.buffer } },
        { binding: 1, resource: { buffer: bias.buffer } },
        { binding: 2, resource: { buffer: output.buffer } },
        { binding: 3, resource: { buffer: dims } },
      ],
    });
    const pass = this.encoder.beginComputePass({ label: 'gpu-bias-add' });
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, bindGroup);
    pass.dispatchWorkgroups(Math.ceil(input.size / 256));
    pass.end();
    return output;
  }

  async scale(input: GpuTensor, factor: number): Promise<GpuTensor> {
    this.assertOpen();
    this.assertBackendUsable();
    this.assertTensor(input);
    if (!Number.isFinite(factor)) throw new RangeError('GPU scale factor must be finite');
    const pipeline = await this.getPipeline('scale', SCALE_SHADER);
    this.assertOpen();
    const output = this.allocate(input.shape, 'gpu-scale-output');
    const dimensionBytes = new ArrayBuffer(16);
    const dimensionView = new DataView(dimensionBytes);
    dimensionView.setUint32(0, input.size, true);
    dimensionView.setFloat32(4, factor, true);
    const dims = this.uniform(new Uint8Array(dimensionBytes));
    const bindGroup = this.device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: input.buffer } },
        { binding: 1, resource: { buffer: output.buffer } },
        { binding: 2, resource: { buffer: dims } },
      ],
    });
    const pass = this.encoder.beginComputePass({ label: 'gpu-scale' });
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, bindGroup);
    pass.dispatchWorkgroups(Math.ceil(input.size / 256));
    pass.end();
    return output;
  }

  async appendKV(
    qkv: GpuTensor,
    keyCache: GpuTensor,
    valueCache: GpuTensor,
    position: number,
    dModel: number,
    heads: number,
    headDimension: number,
    capacity: number,
  ): Promise<GpuTensor> {
    this.assertOpen();
    this.assertBackendUsable();
    this.assertTensor(qkv);
    this.assertTensor(keyCache);
    this.assertTensor(valueCache);
    if (
      !Number.isSafeInteger(position) ||
      position < 0 ||
      position >= capacity ||
      !Number.isSafeInteger(dModel) ||
      dModel <= 0 ||
      !Number.isSafeInteger(heads) ||
      heads <= 0 ||
      !Number.isSafeInteger(headDimension) ||
      headDimension <= 0 ||
      heads * headDimension !== dModel ||
      keyCache.size !== dModel * capacity ||
      valueCache.size !== dModel * capacity
    ) {
      throw new RangeError('Invalid GPU KV append dimensions');
    }
    if (qkv.size !== dModel * 3) throw new RangeError('QKV tensor has an invalid size');
    const pipeline = await this.getPipeline('kvAppend', KV_APPEND_SHADER);
    this.assertOpen();
    const query = this.allocate([heads, headDimension], 'gpu-query-output');
    const dims = this.uniform(new Uint32Array([position, dModel, heads, headDimension, capacity, 0, 0, 0]));
    const bindGroup = this.device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: qkv.buffer } },
        { binding: 1, resource: { buffer: query.buffer } },
        { binding: 2, resource: { buffer: keyCache.buffer } },
        { binding: 3, resource: { buffer: valueCache.buffer } },
        { binding: 4, resource: { buffer: dims } },
      ],
    });
    const pass = this.encoder.beginComputePass({ label: 'gpu-kv-append' });
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, bindGroup);
    pass.dispatchWorkgroups(Math.ceil(dModel / 256));
    pass.end();
    return query;
  }

  async softmax(input: GpuTensor): Promise<GpuTensor> {
    this.assertOpen();
    this.assertBackendUsable();
    this.assertTensor(input);
    if (input.shape.length !== 2 || input.shape[1]! > 0xffff_ffff) {
      throw new RangeError('GPU softmax requires a rank-2 tensor');
    }
    const [rows, width] = input.shape;
    const pipeline = await this.getPipeline('softmax', SOFTMAX_SHADER);
    this.assertOpen();
    const output = this.allocate(input.shape, 'gpu-softmax-output');
    const dims = this.uniform(new Uint32Array([rows!, width!, 0, 0]));
    const bindGroup = this.device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: input.buffer } },
        { binding: 1, resource: { buffer: output.buffer } },
        { binding: 2, resource: { buffer: dims } },
      ],
    });
    const pass = this.encoder.beginComputePass({ label: 'gpu-softmax' });
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, bindGroup);
    pass.dispatchWorkgroups(rows!);
    pass.end();
    return output;
  }

  async gelu(input: GpuTensor): Promise<GpuTensor> {
    this.assertOpen();
    this.assertBackendUsable();
    this.assertTensor(input);
    const pipeline = await this.getPipeline('gelu', GELU_SHADER);
    this.assertOpen();
    const output = this.allocate(input.shape, 'gpu-gelu-output');
    const dims = this.uniform(new Uint32Array([input.size, 0, 0, 0]));
    const bindGroup = this.device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: input.buffer } },
        { binding: 1, resource: { buffer: output.buffer } },
        { binding: 2, resource: { buffer: dims } },
      ],
    });
    const pass = this.encoder.beginComputePass({ label: 'gpu-gelu' });
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, bindGroup);
    pass.dispatchWorkgroups(Math.ceil(input.size / 256));
    pass.end();
    return output;
  }

  async layerNorm(
    input: GpuTensor,
    gamma: GpuTensor,
    beta: GpuTensor,
    rows: number,
    width: number,
    epsilon = 1e-5,
  ): Promise<GpuTensor> {
    this.assertOpen();
    this.assertBackendUsable();
    this.assertTensor(input);
    this.assertTensor(gamma);
    this.assertTensor(beta);
    if (
      !Number.isSafeInteger(rows) ||
      rows <= 0 ||
      !Number.isSafeInteger(width) ||
      width <= 0 ||
      input.size !== rows * width ||
      gamma.size !== width ||
      beta.size !== width ||
      !Number.isFinite(epsilon) ||
      epsilon <= 0
    ) {
      throw new RangeError('Invalid GPU LayerNorm dimensions or epsilon');
    }
    const pipeline = await this.getPipeline('layerNorm', LAYER_NORM_SHADER);
    this.assertOpen();
    const output = this.allocate(input.shape, 'gpu-layer-norm-output');
    const dimensionBytes = new ArrayBuffer(16);
    const dimensionView = new DataView(dimensionBytes);
    dimensionView.setUint32(0, rows, true);
    dimensionView.setUint32(4, width, true);
    dimensionView.setFloat32(8, epsilon, true);
    const dims = this.uniform(new Uint8Array(dimensionBytes));
    const bindGroup = this.device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: input.buffer } },
        { binding: 1, resource: { buffer: gamma.buffer } },
        { binding: 2, resource: { buffer: beta.buffer } },
        { binding: 3, resource: { buffer: output.buffer } },
        { binding: 4, resource: { buffer: dims } },
      ],
    });
    const pass = this.encoder.beginComputePass({ label: 'gpu-layer-norm' });
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, bindGroup);
    pass.dispatchWorkgroups(rows);
    pass.end();
    return output;
  }

  async multiply(left: GpuTensor, right: GpuTensor): Promise<GpuTensor> {
    this.assertOpen();
    this.assertBackendUsable();
    this.assertTensor(left);
    this.assertTensor(right);
    if (left.size !== right.size || left.shape.some((dimension, index) => dimension !== right.shape[index])) {
      throw new RangeError('GPU multiply requires equal tensor shapes');
    }
    const pipeline = await this.getPipeline('multiply', MULTIPLY_SHADER);
    this.assertOpen();
    const output = this.allocate(left.shape, 'gpu-multiply-output');
    const dims = this.uniform(new Uint32Array([left.size, 0, 0, 0]));
    const bindGroup = this.device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: left.buffer } },
        { binding: 1, resource: { buffer: right.buffer } },
        { binding: 2, resource: { buffer: output.buffer } },
        { binding: 3, resource: { buffer: dims } },
      ],
    });
    const pass = this.encoder.beginComputePass({ label: 'gpu-multiply' });
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, bindGroup);
    pass.dispatchWorkgroups(Math.ceil(left.size / 256));
    pass.end();
    return output;
  }

  async embeddingSequenceBatch(
    tokenEmbedding: GpuTensor,
    positionEmbedding: GpuTensor,
    tokenIds: GpuTensor,
    batchSize: number,
    sequenceLength: number,
    vocabSize: number,
    contextLength: number,
    dModel: number,
  ): Promise<GpuTensor> {
    this.assertOpen();
    this.assertBackendUsable();
    this.assertTensor(tokenEmbedding);
    this.assertTensor(positionEmbedding);
    this.assertTensor(tokenIds);
    for (const [name, value] of Object.entries({
      batchSize,
      sequenceLength,
      vocabSize,
      contextLength,
      dModel,
    })) {
      if (!Number.isSafeInteger(value) || value <= 0)
        throw new RangeError(`${name} must be a positive safe integer`);
    }
    if (
      sequenceLength > contextLength ||
      tokenIds.size !== batchSize * sequenceLength ||
      tokenEmbedding.size !== vocabSize * dModel ||
      positionEmbedding.size !== contextLength * dModel
    ) {
      throw new RangeError('Invalid batched GPU embedding dimensions');
    }
    const pipeline = await this.getPipeline('embeddingSequenceBatch', EMBEDDING_SEQUENCE_BATCH_SHADER);
    this.assertOpen();
    const output = this.allocate([batchSize * sequenceLength, dModel], 'gpu-batched-embedding-output');
    const dims = this.uniform(
      new Uint32Array([batchSize, sequenceLength, vocabSize, contextLength, dModel, 0, 0, 0]),
    );
    const bindGroup = this.device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: tokenEmbedding.buffer } },
        { binding: 1, resource: { buffer: positionEmbedding.buffer } },
        { binding: 2, resource: { buffer: tokenIds.buffer } },
        { binding: 3, resource: { buffer: output.buffer } },
        { binding: 4, resource: { buffer: dims } },
      ],
    });
    const pass = this.encoder.beginComputePass({ label: 'gpu-batched-token-position-embedding' });
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, bindGroup);
    pass.dispatchWorkgroups(Math.ceil(output.size / 256));
    pass.end();
    return output;
  }

  async embeddingBackward(
    tokenIds: GpuTensor,
    upstream: GpuTensor,
    batchSize: number,
    sequenceLength: number,
    vocabSize: number,
    contextLength: number,
    dModel: number,
  ): Promise<{ token: GpuTensor; position: GpuTensor }> {
    this.assertOpen();
    this.assertBackendUsable();
    this.assertTensor(tokenIds);
    this.assertTensor(upstream);
    if (
      tokenIds.size !== batchSize * sequenceLength ||
      upstream.size !== batchSize * sequenceLength * dModel ||
      !Number.isSafeInteger(batchSize) ||
      batchSize <= 0 ||
      !Number.isSafeInteger(sequenceLength) ||
      sequenceLength <= 0 ||
      sequenceLength > contextLength ||
      !Number.isSafeInteger(vocabSize) ||
      vocabSize <= 0 ||
      !Number.isSafeInteger(contextLength) ||
      contextLength <= 0 ||
      !Number.isSafeInteger(dModel) ||
      dModel <= 0
    ) {
      throw new RangeError('Invalid batched GPU embedding backward dimensions');
    }
    const pipeline = await this.getPipeline('embeddingBackward', EMBEDDING_BACKWARD_SHADER);
    this.assertOpen();
    const tokenGradient = this.allocate([vocabSize, dModel], 'gpu-token-embedding-gradient');
    const positionGradient = this.allocate([contextLength, dModel], 'gpu-position-embedding-gradient');
    const dims = this.uniform(
      new Uint32Array([batchSize, sequenceLength, vocabSize, contextLength, dModel, 0, 0, 0]),
    );
    const bindGroup = this.device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: tokenIds.buffer } },
        { binding: 1, resource: { buffer: upstream.buffer } },
        { binding: 2, resource: { buffer: tokenGradient.buffer } },
        { binding: 3, resource: { buffer: positionGradient.buffer } },
        { binding: 4, resource: { buffer: dims } },
      ],
    });
    const pass = this.encoder.beginComputePass({ label: 'gpu-batched-embedding-backward' });
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, bindGroup);
    pass.dispatchWorkgroups(Math.ceil(Math.max(tokenGradient.size, positionGradient.size) / 256));
    pass.end();
    return { token: tokenGradient, position: positionGradient };
  }

  async splitQkv(
    input: GpuTensor,
    batchSize: number,
    sequenceLength: number,
    dModel: number,
    heads: number,
    headDimension: number,
  ): Promise<{ query: GpuTensor; key: GpuTensor; value: GpuTensor }> {
    this.assertOpen();
    this.assertBackendUsable();
    this.assertTensor(input);
    if (
      !Number.isSafeInteger(batchSize) ||
      batchSize <= 0 ||
      !Number.isSafeInteger(sequenceLength) ||
      sequenceLength <= 0 ||
      !Number.isSafeInteger(dModel) ||
      dModel <= 0 ||
      !Number.isSafeInteger(heads) ||
      heads <= 0 ||
      !Number.isSafeInteger(headDimension) ||
      headDimension <= 0 ||
      heads * headDimension !== dModel ||
      input.size !== batchSize * sequenceLength * dModel * 3
    ) {
      throw new RangeError('Invalid GPU QKV split dimensions');
    }
    const pipeline = await this.getPipeline('qkvSplit', QKV_SPLIT_SHADER);
    this.assertOpen();
    const headCount = batchSize * heads;
    const headSize = headCount * sequenceLength * headDimension;
    const query = this.allocate([headCount * sequenceLength, headDimension], 'gpu-qkv-query');
    const key = this.allocate([headCount * headDimension, sequenceLength], 'gpu-qkv-key-transposed');
    const value = this.allocate([headCount * sequenceLength, headDimension], 'gpu-qkv-value');
    const dims = this.uniform(
      new Uint32Array([batchSize, sequenceLength, dModel, heads, headDimension, 0, 0, 0]),
    );
    const bindGroup = this.device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: input.buffer } },
        { binding: 1, resource: { buffer: query.buffer } },
        { binding: 2, resource: { buffer: key.buffer } },
        { binding: 3, resource: { buffer: value.buffer } },
        { binding: 4, resource: { buffer: dims } },
      ],
    });
    const pass = this.encoder.beginComputePass({ label: 'gpu-qkv-split' });
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, bindGroup);
    pass.dispatchWorkgroups(Math.ceil(headSize / 256));
    pass.end();
    return { query, key, value };
  }

  async mergeAttentionHeads(
    input: GpuTensor,
    batchSize: number,
    sequenceLength: number,
    dModel: number,
    heads: number,
    headDimension: number,
  ): Promise<GpuTensor> {
    this.assertOpen();
    this.assertBackendUsable();
    this.assertTensor(input);
    if (
      !Number.isSafeInteger(batchSize) ||
      batchSize <= 0 ||
      !Number.isSafeInteger(sequenceLength) ||
      sequenceLength <= 0 ||
      !Number.isSafeInteger(dModel) ||
      dModel <= 0 ||
      !Number.isSafeInteger(heads) ||
      heads <= 0 ||
      !Number.isSafeInteger(headDimension) ||
      headDimension <= 0 ||
      heads * headDimension !== dModel ||
      input.size !== batchSize * heads * sequenceLength * headDimension
    ) {
      throw new RangeError('Invalid GPU attention head merge dimensions');
    }
    const pipeline = await this.getPipeline('attentionMergeHeads', ATTENTION_MERGE_HEADS_SHADER);
    this.assertOpen();
    const output = this.allocate([batchSize * sequenceLength, dModel], 'gpu-attention-merged-output');
    const dims = this.uniform(
      new Uint32Array([batchSize, sequenceLength, dModel, heads, headDimension, 0, 0, 0]),
    );
    const bindGroup = this.device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: input.buffer } },
        { binding: 1, resource: { buffer: output.buffer } },
        { binding: 2, resource: { buffer: dims } },
      ],
    });
    const pass = this.encoder.beginComputePass({ label: 'gpu-attention-merge-heads' });
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, bindGroup);
    pass.dispatchWorkgroups(Math.ceil(output.size / 256));
    pass.end();
    return output;
  }

  async splitAttentionGradient(
    upstream: GpuTensor,
    batchSize: number,
    sequenceLength: number,
    dModel: number,
    heads: number,
    headDimension: number,
  ): Promise<GpuTensor> {
    this.assertOpen();
    this.assertBackendUsable();
    this.assertTensor(upstream);
    if (
      !Number.isSafeInteger(batchSize) ||
      batchSize <= 0 ||
      !Number.isSafeInteger(sequenceLength) ||
      sequenceLength <= 0 ||
      !Number.isSafeInteger(dModel) ||
      dModel <= 0 ||
      !Number.isSafeInteger(heads) ||
      heads <= 0 ||
      !Number.isSafeInteger(headDimension) ||
      headDimension <= 0 ||
      heads * headDimension !== dModel ||
      upstream.size !== batchSize * sequenceLength * dModel
    ) {
      throw new RangeError('Invalid GPU attention gradient split dimensions');
    }
    const pipeline = await this.getPipeline('attentionSplitGradient', ATTENTION_SPLIT_GRADIENT_SHADER);
    this.assertOpen();
    const output = this.allocate(
      [batchSize * heads * sequenceLength, headDimension],
      'gpu-attention-head-gradient',
    );
    const dims = this.uniform(
      new Uint32Array([batchSize, sequenceLength, dModel, heads, headDimension, 0, 0, 0]),
    );
    const bindGroup = this.device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: upstream.buffer } },
        { binding: 1, resource: { buffer: output.buffer } },
        { binding: 2, resource: { buffer: dims } },
      ],
    });
    const pass = this.encoder.beginComputePass({ label: 'gpu-attention-split-gradient' });
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, bindGroup);
    pass.dispatchWorkgroups(Math.ceil(output.size / 256));
    pass.end();
    return output;
  }

  async mergeQkvGradients(
    queryGradient: GpuTensor,
    keyGradient: GpuTensor,
    valueGradient: GpuTensor,
    batchSize: number,
    sequenceLength: number,
    dModel: number,
    heads: number,
    headDimension: number,
  ): Promise<GpuTensor> {
    this.assertOpen();
    this.assertBackendUsable();
    this.assertTensor(queryGradient);
    this.assertTensor(keyGradient);
    this.assertTensor(valueGradient);
    const headCount = batchSize * heads;
    const headSize = headCount * sequenceLength * headDimension;
    if (
      !Number.isSafeInteger(batchSize) ||
      batchSize <= 0 ||
      !Number.isSafeInteger(sequenceLength) ||
      sequenceLength <= 0 ||
      !Number.isSafeInteger(dModel) ||
      dModel <= 0 ||
      !Number.isSafeInteger(heads) ||
      heads <= 0 ||
      !Number.isSafeInteger(headDimension) ||
      headDimension <= 0 ||
      heads * headDimension !== dModel ||
      queryGradient.size !== headSize ||
      keyGradient.size !== headSize ||
      valueGradient.size !== headSize
    ) {
      throw new RangeError('Invalid GPU QKV gradient merge dimensions');
    }
    const pipeline = await this.getPipeline('qkvGradientMerge', QKV_GRADIENT_MERGE_SHADER);
    this.assertOpen();
    const output = this.allocate([batchSize * sequenceLength, 3 * dModel], 'gpu-qkv-gradient-merged');
    const dims = this.uniform(
      new Uint32Array([batchSize, sequenceLength, dModel, heads, headDimension, 0, 0, 0]),
    );
    const bindGroup = this.device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: queryGradient.buffer } },
        { binding: 1, resource: { buffer: keyGradient.buffer } },
        { binding: 2, resource: { buffer: valueGradient.buffer } },
        { binding: 3, resource: { buffer: output.buffer } },
        { binding: 4, resource: { buffer: dims } },
      ],
    });
    const pass = this.encoder.beginComputePass({ label: 'gpu-qkv-gradient-merge' });
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, bindGroup);
    pass.dispatchWorkgroups(Math.ceil(output.size / 256));
    pass.end();
    return output;
  }

  async batchedMatmulBackward(
    left: GpuTensor,
    right: GpuTensor,
    upstream: GpuTensor,
    batchCount: number,
    rows: number,
    inner: number,
    columns: number,
  ): Promise<{ left: GpuTensor; right: GpuTensor }> {
    this.assertOpen();
    this.assertBackendUsable();
    this.assertTensor(left);
    this.assertTensor(right);
    this.assertTensor(upstream);
    if (
      !Number.isSafeInteger(batchCount) ||
      batchCount <= 0 ||
      !Number.isSafeInteger(rows) ||
      rows <= 0 ||
      !Number.isSafeInteger(inner) ||
      inner <= 0 ||
      !Number.isSafeInteger(columns) ||
      columns <= 0 ||
      left.size !== batchCount * rows * inner ||
      right.size !== batchCount * inner * columns ||
      upstream.size !== batchCount * rows * columns
    ) {
      throw new RangeError('Invalid batched GPU matmul backward dimensions');
    }
    const pipeline = await this.getPipeline('batchedMatmulBackward', BATCHED_MATMUL_BACKWARD_SHADER);
    this.assertOpen();
    const leftGradient = this.allocate([batchCount * rows, inner], 'gpu-batched-matmul-left-gradient');
    const rightGradient = this.allocate([batchCount * inner, columns], 'gpu-batched-matmul-right-gradient');
    const dims = this.uniform(new Uint32Array([batchCount, rows, inner, columns]));
    const bindGroup = this.device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: left.buffer } },
        { binding: 1, resource: { buffer: right.buffer } },
        { binding: 2, resource: { buffer: upstream.buffer } },
        { binding: 3, resource: { buffer: leftGradient.buffer } },
        { binding: 4, resource: { buffer: rightGradient.buffer } },
        { binding: 5, resource: { buffer: dims } },
      ],
    });
    const pass = this.encoder.beginComputePass({ label: 'gpu-batched-matmul-backward' });
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, bindGroup);
    pass.dispatchWorkgroups(Math.ceil(Math.max(leftGradient.size, rightGradient.size) / 256));
    pass.end();
    return { left: leftGradient, right: rightGradient };
  }

  async biasAddBackward(upstream: GpuTensor, rows: number, width: number): Promise<GpuTensor> {
    this.assertOpen();
    this.assertBackendUsable();
    this.assertTensor(upstream);
    if (
      !Number.isSafeInteger(rows) ||
      rows <= 0 ||
      !Number.isSafeInteger(width) ||
      width <= 0 ||
      upstream.size !== rows * width
    ) {
      throw new RangeError('Invalid GPU bias-add backward dimensions');
    }
    const pipeline = await this.getPipeline('biasAddBackward', BIAS_ADD_BACKWARD_SHADER);
    this.assertOpen();
    const output = this.allocate([width], 'gpu-bias-gradient');
    const dims = this.uniform(new Uint32Array([rows, width, 0, 0]));
    const bindGroup = this.device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: upstream.buffer } },
        { binding: 1, resource: { buffer: output.buffer } },
        { binding: 2, resource: { buffer: dims } },
      ],
    });
    const pass = this.encoder.beginComputePass({ label: 'gpu-bias-add-backward' });
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, bindGroup);
    pass.dispatchWorkgroups(Math.ceil(width / 256));
    pass.end();
    return output;
  }

  async crossEntropyForward(
    logits: GpuTensor,
    targets: GpuTensor,
  ): Promise<{ probabilities: GpuTensor; rowLosses: GpuTensor }> {
    this.assertOpen();
    this.assertBackendUsable();
    this.assertTensor(logits);
    this.assertTensor(targets);
    if (logits.shape.length !== 2 || targets.size !== logits.shape[0]) {
      throw new RangeError('GPU cross entropy requires logits [rows, vocabulary] and targets [rows]');
    }
    const [rows, vocabulary] = logits.shape;
    const pipeline = await this.getPipeline('crossEntropyForward', CROSS_ENTROPY_FORWARD_SHADER);
    this.assertOpen();
    const probabilities = this.allocate(logits.shape, 'gpu-cross-entropy-probabilities');
    const rowLosses = this.allocate([rows!], 'gpu-cross-entropy-row-losses');
    const dims = this.uniform(new Uint32Array([rows!, vocabulary!, 0, 0]));
    const bindGroup = this.device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: logits.buffer } },
        { binding: 1, resource: { buffer: targets.buffer } },
        { binding: 2, resource: { buffer: probabilities.buffer } },
        { binding: 3, resource: { buffer: rowLosses.buffer } },
        { binding: 4, resource: { buffer: dims } },
      ],
    });
    const pass = this.encoder.beginComputePass({ label: 'gpu-cross-entropy-forward' });
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, bindGroup);
    pass.dispatchWorkgroups(rows!);
    pass.end();
    return { probabilities, rowLosses };
  }

  async crossEntropyBackward(
    probabilities: GpuTensor,
    targets: GpuTensor,
    upstream: GpuTensor,
    rows: number,
    vocabulary: number,
  ): Promise<GpuTensor> {
    this.assertOpen();
    this.assertBackendUsable();
    this.assertTensor(probabilities);
    this.assertTensor(targets);
    this.assertTensor(upstream);
    if (probabilities.size !== rows * vocabulary || targets.size !== rows || upstream.size !== rows) {
      throw new RangeError('Invalid GPU cross entropy backward dimensions');
    }
    const pipeline = await this.getPipeline('crossEntropyBackward', CROSS_ENTROPY_BACKWARD_SHADER);
    this.assertOpen();
    const output = this.allocate([rows, vocabulary], 'gpu-cross-entropy-gradient');
    const dims = this.uniform(new Uint32Array([rows, vocabulary, 0, 0]));
    const bindGroup = this.device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: probabilities.buffer } },
        { binding: 1, resource: { buffer: targets.buffer } },
        { binding: 2, resource: { buffer: upstream.buffer } },
        { binding: 3, resource: { buffer: output.buffer } },
        { binding: 4, resource: { buffer: dims } },
      ],
    });
    const pass = this.encoder.beginComputePass({ label: 'gpu-cross-entropy-backward' });
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, bindGroup);
    pass.dispatchWorkgroups(Math.ceil(output.size / 256));
    pass.end();
    return output;
  }

  async transpose(input: GpuTensor): Promise<GpuTensor> {
    this.assertOpen();
    this.assertBackendUsable();
    this.assertTensor(input);
    if (input.shape.length !== 2) throw new RangeError('GPU transpose requires a rank-2 tensor');
    const [rows, columns] = input.shape;
    const pipeline = await this.getPipeline('transpose', TRANSPOSE_SHADER);
    this.assertOpen();
    const output = this.allocate([columns!, rows!], 'gpu-transpose-output');
    const dims = this.uniform(new Uint32Array([rows!, columns!, 0, 0]));
    const bindGroup = this.device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: input.buffer } },
        { binding: 1, resource: { buffer: output.buffer } },
        { binding: 2, resource: { buffer: dims } },
      ],
    });
    const pass = this.encoder.beginComputePass({ label: 'gpu-transpose' });
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, bindGroup);
    pass.dispatchWorkgroups(Math.ceil(input.size / 256));
    pass.end();
    return output;
  }

  async sum(input: GpuTensor): Promise<GpuTensor> {
    this.assertOpen();
    this.assertBackendUsable();
    this.assertTensor(input);
    const pipeline = await this.getPipeline('sum', SUM_SHADER);
    this.assertOpen();
    const output = this.allocate([1], 'gpu-sum-output');
    const dims = this.uniform(new Uint32Array([input.size, 0, 0, 0]));
    const bindGroup = this.device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: input.buffer } },
        { binding: 1, resource: { buffer: output.buffer } },
        { binding: 2, resource: { buffer: dims } },
      ],
    });
    const pass = this.encoder.beginComputePass({ label: 'gpu-sum' });
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, bindGroup);
    pass.dispatchWorkgroups(1);
    pass.end();
    return output;
  }

  async broadcastScalar(input: GpuTensor, shape: readonly number[]): Promise<GpuTensor> {
    this.assertOpen();
    this.assertBackendUsable();
    this.assertTensor(input);
    if (input.size !== 1) throw new RangeError('GPU scalar broadcast requires a single-element input');
    const size = this.validateShape(shape);
    const pipeline = await this.getPipeline('broadcastScalar', BROADCAST_SCALAR_SHADER);
    this.assertOpen();
    const output = this.allocate(shape, 'gpu-scalar-broadcast-output');
    const dims = this.uniform(new Uint32Array([size, 0, 0, 0]));
    const bindGroup = this.device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: input.buffer } },
        { binding: 1, resource: { buffer: output.buffer } },
        { binding: 2, resource: { buffer: dims } },
      ],
    });
    const pass = this.encoder.beginComputePass({ label: 'gpu-scalar-broadcast' });
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, bindGroup);
    pass.dispatchWorkgroups(Math.ceil(size / 256));
    pass.end();
    return output;
  }

  async geluBackward(input: GpuTensor, upstream: GpuTensor): Promise<GpuTensor> {
    this.assertOpen();
    this.assertBackendUsable();
    this.assertTensor(input);
    this.assertTensor(upstream);
    if (
      input.size !== upstream.size ||
      input.shape.some((dimension, index) => dimension !== upstream.shape[index])
    ) {
      throw new RangeError('GPU GELU backward requires equal input and gradient shapes');
    }
    const pipeline = await this.getPipeline('geluBackward', GELU_BACKWARD_SHADER);
    this.assertOpen();
    const output = this.allocate(input.shape, 'gpu-gelu-backward-output');
    const dims = this.uniform(new Uint32Array([input.size, 0, 0, 0]));
    const bindGroup = this.device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: input.buffer } },
        { binding: 1, resource: { buffer: upstream.buffer } },
        { binding: 2, resource: { buffer: output.buffer } },
        { binding: 3, resource: { buffer: dims } },
      ],
    });
    const pass = this.encoder.beginComputePass({ label: 'gpu-gelu-backward' });
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, bindGroup);
    pass.dispatchWorkgroups(Math.ceil(input.size / 256));
    pass.end();
    return output;
  }

  async softmaxBackward(outputValue: GpuTensor, upstream: GpuTensor): Promise<GpuTensor> {
    this.assertOpen();
    this.assertBackendUsable();
    this.assertTensor(outputValue);
    this.assertTensor(upstream);
    if (
      outputValue.shape.length !== 2 ||
      outputValue.size !== upstream.size ||
      outputValue.shape.some((dimension, index) => dimension !== upstream.shape[index])
    ) {
      throw new RangeError('GPU softmax backward requires matching rank-2 tensors');
    }
    const [rows, width] = outputValue.shape;
    const pipeline = await this.getPipeline('softmaxBackward', SOFTMAX_BACKWARD_SHADER);
    this.assertOpen();
    const output = this.allocate(outputValue.shape, 'gpu-softmax-backward-output');
    const dims = this.uniform(new Uint32Array([rows!, width!, 0, 0]));
    const bindGroup = this.device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: outputValue.buffer } },
        { binding: 1, resource: { buffer: upstream.buffer } },
        { binding: 2, resource: { buffer: output.buffer } },
        { binding: 3, resource: { buffer: dims } },
      ],
    });
    const pass = this.encoder.beginComputePass({ label: 'gpu-softmax-backward' });
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, bindGroup);
    pass.dispatchWorkgroups(rows!);
    pass.end();
    return output;
  }

  async layerNormBackward(
    input: GpuTensor,
    gamma: GpuTensor,
    upstream: GpuTensor,
    rows: number,
    width: number,
    epsilon = 1e-5,
  ): Promise<{ input: GpuTensor; gamma: GpuTensor; beta: GpuTensor }> {
    this.assertOpen();
    this.assertBackendUsable();
    this.assertTensor(input);
    this.assertTensor(gamma);
    this.assertTensor(upstream);
    if (
      !Number.isSafeInteger(rows) ||
      rows <= 0 ||
      !Number.isSafeInteger(width) ||
      width <= 0 ||
      input.size !== rows * width ||
      upstream.size !== input.size ||
      gamma.size !== width ||
      !Number.isFinite(epsilon) ||
      epsilon <= 0
    ) {
      throw new RangeError('Invalid GPU LayerNorm backward dimensions or epsilon');
    }
    const inputPipeline = await this.getPipeline('layerNormBackwardInput', LAYER_NORM_BACKWARD_INPUT_SHADER);
    const parametersPipeline = await this.getPipeline(
      'layerNormBackwardParameters',
      LAYER_NORM_BACKWARD_PARAMETERS_SHADER,
    );
    this.assertOpen();
    const inputGradient = this.allocate(input.shape, 'gpu-layer-norm-input-gradient');
    const gammaGradient = this.allocate([width], 'gpu-layer-norm-gamma-gradient');
    const betaGradient = this.allocate([width], 'gpu-layer-norm-beta-gradient');
    const dimensionBytes = new ArrayBuffer(16);
    const dimensionView = new DataView(dimensionBytes);
    dimensionView.setUint32(0, rows, true);
    dimensionView.setUint32(4, width, true);
    dimensionView.setFloat32(8, epsilon, true);
    const dims = this.uniform(new Uint8Array(dimensionBytes));
    const inputBindGroup = this.device.createBindGroup({
      layout: inputPipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: input.buffer } },
        { binding: 1, resource: { buffer: gamma.buffer } },
        { binding: 2, resource: { buffer: upstream.buffer } },
        { binding: 3, resource: { buffer: inputGradient.buffer } },
        { binding: 4, resource: { buffer: dims } },
      ],
    });
    const parameterBindGroup = this.device.createBindGroup({
      layout: parametersPipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: input.buffer } },
        { binding: 1, resource: { buffer: upstream.buffer } },
        { binding: 2, resource: { buffer: gammaGradient.buffer } },
        { binding: 3, resource: { buffer: betaGradient.buffer } },
        { binding: 4, resource: { buffer: dims } },
      ],
    });
    const inputPass = this.encoder.beginComputePass({ label: 'gpu-layer-norm-backward-input' });
    inputPass.setPipeline(inputPipeline);
    inputPass.setBindGroup(0, inputBindGroup);
    inputPass.dispatchWorkgroups(rows);
    inputPass.end();
    const parametersPass = this.encoder.beginComputePass({ label: 'gpu-layer-norm-backward-parameters' });
    parametersPass.setPipeline(parametersPipeline);
    parametersPass.setBindGroup(0, parameterBindGroup);
    parametersPass.dispatchWorkgroups(Math.ceil(width / 256));
    parametersPass.end();
    return { input: inputGradient, gamma: gammaGradient, beta: betaGradient };
  }

  commit(label = 'gpu-command-batch'): void {
    this.assertOpen();
    this.assertBackendUsable();
    let commandBuffer: GPUCommandBuffer;
    try {
      commandBuffer = this.encoder.finish();
      this.submit(commandBuffer, label);
      this.state = 'committed';
      this.releaseInputs();
      this.outputs.length = 0;
    } catch (error) {
      this.abort();
      throw error;
    }
    const uniforms = this.uniforms.splice(0);
    const finish = this.beginCompletion();
    void this.device.queue
      .onSubmittedWorkDone()
      .catch(() => undefined)
      .then(() => {
        for (const buffer of uniforms) this.pool.release(buffer);
      })
      .finally(() => {
        this.onClose(this);
        finish();
      });
  }

  async commitAndRead(tensor: GpuTensor, label = 'gpu-command-batch-readback'): Promise<Float32Array> {
    this.assertOpen();
    this.assertBackendUsable();
    this.assertTensor(tensor);
    if (!this.outputs.includes(tensor)) {
      throw new Error('commitAndRead requires a tensor produced by this command batch');
    }
    const byteLength = tensor.size * Float32Array.BYTES_PER_ELEMENT;
    const staging = this.device.createBuffer({
      size: byteLength,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
      label: 'rustmind-command-batch-readback',
    });
    let submitted = false;
    let finishCompletion: (() => void) | undefined;
    try {
      const copyStarted = this.emitProfile === undefined ? 0 : performance.now();
      this.encoder.copyBufferToBuffer(tensor.buffer, 0, staging, 0, byteLength);
      const commandBuffer = this.encoder.finish();
      this.submit(commandBuffer, label);
      this.state = 'committed';
      submitted = true;
      this.releaseInputs();
      // Keep the batch registered until readback and every temporary resource
      // have been cleaned up. Backend disposal waits on this completion.
      finishCompletion = this.beginCompletion();
      if (this.emitProfile !== undefined)
        this.emitProfile({
          kind: 'readback-copy',
          label: 'resident-logits',
          durationMilliseconds: performance.now() - copyStarted,
          bytes: byteLength,
        });
      const mapStarted = this.emitProfile === undefined ? 0 : performance.now();
      await staging.mapAsync(GPUMapMode.READ);
      if (this.emitProfile !== undefined)
        this.emitProfile({
          kind: 'map-wait',
          label: 'resident-logits-mapAsync',
          durationMilliseconds: performance.now() - mapStarted,
          bytes: byteLength,
        });
      const values = new Float32Array(staging.getMappedRange().slice(0));
      for (let index = 0; index < values.length; index += 1) {
        if (!Number.isFinite(values[index]))
          throw new RangeError(`GPU readback contains a non-finite value at index ${index}`);
      }
      return values;
    } catch (error) {
      if (!submitted) this.abort();
      throw error;
    } finally {
      if (staging.mapState === 'mapped') staging.unmap();
      staging.destroy();
      if (submitted) {
        await this.device.queue.onSubmittedWorkDone().catch(() => undefined);
        const outputs = this.outputs.splice(0);
        await Promise.all(
          outputs.map(async (output) => {
            if (!output.isDisposed) await output.dispose().catch(() => undefined);
          }),
        );
        for (const uniform of this.uniforms.splice(0)) this.pool.release(uniform);
        this.onClose(this);
        finishCompletion?.();
      }
    }
  }

  async dispose(): Promise<void> {
    if (this.state === 'open') this.abort();
    await this.completion;
  }

  private allocate(shape: readonly number[], label: string): GpuTensor {
    const size = this.validateShape(shape);
    const buffer = this.pool.acquire(
      size * Float32Array.BYTES_PER_ELEMENT,
      GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
      label,
    );
    try {
      const tensor = new GpuTensor(buffer, shape, this.owner, this.releaseTensorBuffer);
      this.outputs.push(tensor);
      this.registerTensor(tensor);
      return tensor;
    } catch (error) {
      this.pool.release(buffer);
      throw error;
    }
  }

  private uniform(values: ArrayBufferView): GPUBuffer {
    const buffer = dimensionsBuffer(this.device, this.pool, values);
    this.uniforms.push(buffer);
    return buffer;
  }

  private validateShape(shape: readonly number[]): number {
    if (shape.length === 0) throw new RangeError('GPU tensor shape cannot be empty');
    let size = 1;
    for (const dimension of shape) {
      if (!Number.isSafeInteger(dimension) || dimension <= 0) {
        throw new RangeError('GPU tensor dimensions must be positive safe integers');
      }
      size *= dimension;
      if (!Number.isSafeInteger(size) || size * 4 > this.device.limits.maxBufferSize) {
        throw new RangeError('GPU tensor exceeds the device buffer limit');
      }
    }
    return size;
  }

  private assertTensor(tensor: GpuTensor): void {
    tensor.assertUsable(this.owner);
    if (!this.retainedInputs.has(tensor)) {
      tensor.retainForBatch(this.owner);
      this.retainedInputs.add(tensor);
    }
  }

  private releaseInputs(): void {
    for (const tensor of this.retainedInputs) tensor.releaseFromBatch();
    this.retainedInputs.clear();
  }

  private assertOpen(): void {
    if (this.state !== 'open') throw new Error(`GPU command batch is ${this.state}`);
  }

  private beginCompletion(): () => void {
    let resolve!: () => void;
    const completion = new Promise<void>((done) => {
      resolve = done;
    });
    this.completion = completion;
    return () => {
      resolve();
      if (this.completion === completion) this.completion = undefined;
    };
  }

  private abort(): void {
    if (this.state !== 'open') return;
    this.state = 'aborted';
    this.releaseInputs();
    const outputs = this.outputs.splice(0);
    const uniforms = this.uniforms.splice(0);
    const finish = this.beginCompletion();
    // queue.writeBuffer() uploads are ordered independently of the command
    // encoder. Retire destinations only after the queue has consumed them.
    void this.device.queue
      .onSubmittedWorkDone()
      .catch(() => undefined)
      .then(async () => {
        await Promise.all(
          outputs.map(async (tensor) => {
            if (!tensor.isDisposed) await tensor.dispose().catch(() => undefined);
          }),
        );
        for (const uniform of uniforms) this.pool.release(uniform);
      })
      .finally(() => {
        this.onClose(this);
        finish();
      });
  }
}
