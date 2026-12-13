import type { AdamWBackend } from '../../optim/adamw.js';
import type { GpuAdamWDeviceEntry, GpuAdamWDeviceOptions, GpuTrainingBackend } from './autograd.js';
import type { AsyncMathBackend } from '../../tensor/tensor.js';
import { GpuBufferPool } from './buffer-pool.js';
import { GpuTensor } from './gpu-tensor.js';
import { WebGPUCommandBatch } from './command-batch.js';
import {
  ADAMW_APPLY_SHADER,
  ADAMW_RESIDENT_SHADER,
  ADAMW_SHADER,
  GELU_SHADER,
  GRADIENT_NORM_PARTIAL_SHADER,
  GRADIENT_NORM_REDUCE_SHADER,
  LAYER_NORM_SHADER,
  MATMUL_SHADER,
  SOFTMAX_SHADER,
} from './shaders.js';

export interface WebGPUProfileEvent {
  readonly kind:
    | 'upload'
    | 'queue-submit'
    | 'readback-copy'
    | 'map-wait'
    | 'buffer-acquire'
    | 'buffer-release'
    | 'pipeline-create'
    | 'gpu-timestamp';
  readonly label: string;
  readonly durationMilliseconds: number;
  readonly bytes?: number;
  readonly reused?: boolean;
}

export interface WebGPUBackendOptions {
  /** Optional, bounded-by-caller diagnostic event sink. Omit for zero event collection. */
  readonly onProfileEvent?: (event: WebGPUProfileEvent) => void;
  readonly enableGpuTimestamps?: boolean;
  readonly powerPreference?: GPUPowerPreference;
  readonly forceFallbackAdapter?: boolean;
  readonly onDeviceLost?: (reason: GPUDeviceLostReason, message: string) => void;
  readonly onUncapturedError?: (message: string) => void;
}

export interface GpuAdamWOptions {
  readonly step: number;
  readonly learningRate: number;
  readonly beta1?: number;
  readonly beta2?: number;
  readonly epsilon?: number;
  readonly weightDecay?: number;
}

function assertPositiveInteger(name: string, value: number): void {
  if (!Number.isSafeInteger(value) || value <= 0) {
    throw new RangeError(`${name} must be a positive safe integer`);
  }
}

function assertFiniteArray(values: Float32Array, label: string): void {
  for (let index = 0; index < values.length; index += 1) {
    if (!Number.isFinite(values[index])) {
      throw new RangeError(`${label} contains a non-finite value at index ${index}`);
    }
  }
}

function toBytes(values: ArrayBufferView): ArrayBuffer {
  return values.buffer.slice(values.byteOffset, values.byteOffset + values.byteLength) as ArrayBuffer;
}

export class WebGPUBackend implements AsyncMathBackend, AdamWBackend, GpuTrainingBackend {
  /** Array-backed AdamW calls use host state; Trainer uses the device-tensor API for resident training. */
  readonly optimizerStateLocation = 'host' as const;
  readonly adapter: GPUAdapter;
  readonly device: GPUDevice;
  readonly bufferPool: GpuBufferPool;
  private readonly pipelines = new Map<string, Promise<GPUComputePipeline>>();
  private readonly gpuTensors = new Set<GpuTensor>();
  private readonly commandBatches = new Set<WebGPUCommandBatch>();
  private pipelineCreationQueue: Promise<void> = Promise.resolve();
  private lost = false;
  private disposed = false;
  private disposePromise: Promise<void> | undefined;
  private activePipelineCreations = 0;
  private readonly pipelineWaiters: (() => void)[] = [];
  private readonly pendingTimestampReads = new Map<
    GPUBuffer,
    { label: string; querySet: GPUQuerySet; resolveBuffer: GPUBuffer; readbackBuffer: GPUBuffer }
  >();

  private constructor(
    adapter: GPUAdapter,
    device: GPUDevice,
    private readonly onProfileEvent?: (event: WebGPUProfileEvent) => void,
    readonly gpuTimestampsEnabled = false,
  ) {
    this.adapter = adapter;
    this.device = device;
    this.bufferPool = new GpuBufferPool(device, 128 * 1024 * 1024, 4, onProfileEvent !== undefined);
  }

  static async create(options: WebGPUBackendOptions = {}): Promise<WebGPUBackend> {
    if (typeof navigator === 'undefined' || navigator.gpu === undefined) {
      throw new Error('WebGPU is unavailable in this environment');
    }

    const adapter = await navigator.gpu.requestAdapter({
      powerPreference: options.powerPreference ?? 'high-performance',
      forceFallbackAdapter: options.forceFallbackAdapter ?? false,
    });

    if (adapter === null) {
      throw new Error('No compatible WebGPU adapter was found');
    }

    let gpuTimestampsEnabled =
      options.enableGpuTimestamps === true &&
      options.onProfileEvent !== undefined &&
      adapter.features.has('timestamp-query');
    let device: GPUDevice;
    if (gpuTimestampsEnabled) {
      try {
        device = await adapter.requestDevice({ requiredFeatures: ['timestamp-query'] });
      } catch {
        gpuTimestampsEnabled = false;
        device = await adapter.requestDevice();
      }
    } else {
      device = await adapter.requestDevice();
    }
    const backend = new WebGPUBackend(adapter, device, options.onProfileEvent, gpuTimestampsEnabled);

    void device.lost.then((info) => {
      backend.lost = true;
      options.onDeviceLost?.(info.reason, info.message);
    });

    device.addEventListener('uncapturederror', (event) => {
      const gpuEvent = event as GPUUncapturedErrorEvent;
      options.onUncapturedError?.(gpuEvent.error.message);
    });

    return backend;
  }

  /**
   * Uploads a tensor once and keeps its storage buffer resident on this device.
   * No readback occurs until readGpuTensor is explicitly called.
   */
  createGpuTensor(data: Float32Array, shape: readonly number[], label = 'persistent-gpu-tensor'): GpuTensor {
    this.assertUsable();
    let size = 1;
    if (shape.length === 0) throw new RangeError('GPU tensor shape cannot be empty');
    for (const dimension of shape) {
      if (!Number.isSafeInteger(dimension) || dimension <= 0) {
        throw new RangeError('GPU tensor dimensions must be positive safe integers');
      }
      size *= dimension;
      if (
        !Number.isSafeInteger(size) ||
        size * Float32Array.BYTES_PER_ELEMENT > this.device.limits.maxBufferSize
      ) {
        throw new RangeError('GPU tensor shape exceeds the device buffer limit');
      }
    }
    if (data.length !== size) throw new RangeError('GPU tensor data length does not match its shape');
    assertFiniteArray(data, 'GPU tensor input');
    const buffer = this.acquireBuffer(
      Math.max(4, data.byteLength),
      GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
      label,
    );
    try {
      const uploadStarted = this.onProfileEvent === undefined ? 0 : performance.now();
      this.device.queue.writeBuffer(buffer, 0, toBytes(data));
      if (this.onProfileEvent !== undefined)
        this.emitProfile({
          kind: 'upload',
          label,
          durationMilliseconds: performance.now() - uploadStarted,
          bytes: data.byteLength,
        });
      let tensor: GpuTensor;
      tensor = new GpuTensor(buffer, shape, this, async (released) => {
        await this.device.queue.onSubmittedWorkDone().catch(() => undefined);
        this.release(released);
        this.gpuTensors.delete(tensor);
      });
      this.gpuTensors.add(tensor);
      return tensor;
    } catch (error) {
      this.release(buffer);
      throw error;
    }
  }

  /**
   * Creates a command batch. Operations append compute passes to one encoder;
   * commit submits them once. Inputs and outputs remain GPU-resident.
   */
  createCommandBatch(): WebGPUCommandBatch {
    this.assertUsable();
    let batch: WebGPUCommandBatch;
    batch = new WebGPUCommandBatch(
      this.device,
      this.bufferPool,
      this,
      (name, shader) => this.pipeline(name, shader),
      async (buffer) => {
        await this.device.queue.onSubmittedWorkDone().catch(() => undefined);
        this.release(buffer);
      },
      () => this.assertUsable(),
      (commandBuffer, label) => this.submit(commandBuffer, label),
      (tensor) => this.gpuTensors.add(tensor),
      (closedBatch) => this.commandBatches.delete(closedBatch),
      this.onProfileEvent === undefined ? undefined : (event) => this.emitProfile(event),
    );
    this.commandBatches.add(batch);
    return batch;
  }

  /** Explicitly crosses the GPU/CPU boundary for a resident tensor. */
  async readGpuTensor(tensor: GpuTensor): Promise<Float32Array> {
    this.assertUsable();
    tensor.retainForBatch(this);
    const byteLength = tensor.size * Float32Array.BYTES_PER_ELEMENT;
    let staging: GPUBuffer | undefined;
    try {
      staging = this.device.createBuffer({
        size: byteLength,
        usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
        label: 'rustmind-explicit-gpu-tensor-readback',
      });
      if (this.onProfileEvent !== undefined) {
        this.emitProfile({
          kind: 'buffer-acquire',
          label: 'explicit-gpu-tensor-readback',
          durationMilliseconds: 0,
          bytes: byteLength,
          reused: false,
        });
      }
      const encoder = this.device.createCommandEncoder({ label: 'rustmind-explicit-readback' });
      encoder.copyBufferToBuffer(tensor.buffer, 0, staging, 0, byteLength);
      const copyStarted = this.onProfileEvent === undefined ? 0 : performance.now();
      this.submit(encoder.finish(), 'explicit-readback');
      if (this.onProfileEvent !== undefined) {
        this.emitProfile({
          kind: 'readback-copy',
          label: 'explicit-gpu-tensor',
          durationMilliseconds: performance.now() - copyStarted,
          bytes: byteLength,
        });
      }
      const mapStarted = this.onProfileEvent === undefined ? 0 : performance.now();
      await staging.mapAsync(GPUMapMode.READ);
      if (this.onProfileEvent !== undefined) {
        this.emitProfile({
          kind: 'map-wait',
          label: 'explicit-gpu-tensor-mapAsync',
          durationMilliseconds: performance.now() - mapStarted,
          bytes: byteLength,
        });
      }
      const result = new Float32Array(staging.getMappedRange().slice(0));
      assertFiniteArray(result, 'GPU tensor readback');
      return result;
    } finally {
      tensor.releaseFromBatch();
      if (staging?.mapState === 'mapped') staging.unmap();
      staging?.destroy();
      if (staging !== undefined && this.onProfileEvent !== undefined) {
        this.emitProfile({
          kind: 'buffer-release',
          label: 'explicit-gpu-tensor-readback',
          durationMilliseconds: 0,
          bytes: byteLength,
        });
      }
    }
  }

  async matmul(
    left: Float32Array,
    right: Float32Array,
    rows: number,
    inner: number,
    columns: number,
  ): Promise<Float32Array> {
    return this.batchedMatmul(left, right, 1, rows, inner, columns);
  }

  async batchedMatmul(
    left: Float32Array,
    right: Float32Array,
    batchCount: number,
    rows: number,
    inner: number,
    columns: number,
  ): Promise<Float32Array> {
    this.assertUsable();
    assertPositiveInteger('batchCount', batchCount);
    assertPositiveInteger('rows', rows);
    assertPositiveInteger('inner', inner);
    assertPositiveInteger('columns', columns);

    if (left.length !== batchCount * rows * inner || right.length !== batchCount * inner * columns) {
      throw new RangeError('Batched matrix input lengths do not match the supplied dimensions');
    }

    assertFiniteArray(left, 'matmul left input');
    assertFiniteArray(right, 'matmul right input');
    const pipeline = await this.pipeline('matmul', MATMUL_SHADER);
    this.assertUsable();

    return this.withBuffers(async (track) => {
      const leftBuffer = track(this.upload(left, 'matmul-left'));
      const rightBuffer = track(this.upload(right, 'matmul-right'));
      const output = track(
        this.acquireBuffer(
          batchCount * rows * columns * Float32Array.BYTES_PER_ELEMENT,
          GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
          'matmul-output',
        ),
      );
      const dimensions = track(
        this.uniform(new Uint32Array([rows, inner, columns, batchCount, columns, inner * columns])),
      );
      const bindGroup = this.device.createBindGroup({
        layout: pipeline.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: leftBuffer } },
          { binding: 1, resource: { buffer: rightBuffer } },
          { binding: 2, resource: { buffer: output } },
          { binding: 3, resource: { buffer: dimensions } },
        ],
      });
      const encoder = this.device.createCommandEncoder({ label: 'matmul-encoder' });
      const compute = this.beginComputePass(encoder, 'matmul');
      const pass = compute.pass;
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, bindGroup);
      pass.dispatchWorkgroups(Math.ceil(columns / 16), Math.ceil(rows / 16), batchCount);
      this.finishComputePass(encoder, pass, 'matmul', compute, output);
      return this.read(output, batchCount * rows * columns);
    });
  }

  /**
   * Batched matmul with a padded/strided right operand. The left operand and
   * output are contiguous; the right operand uses fixed row and batch strides.
   * This is used by fixed-capacity KV caches so extending a sequence does not
   * require reallocating and repacking every previous key/value vector.
   */
  async batchedMatmulRightStrided(
    left: Float32Array,
    right: Float32Array,
    batchCount: number,
    rows: number,
    inner: number,
    columns: number,
    rightRowStride: number,
    rightBatchStride: number,
  ): Promise<Float32Array> {
    this.assertUsable();
    assertPositiveInteger('batchCount', batchCount);
    assertPositiveInteger('rows', rows);
    assertPositiveInteger('inner', inner);
    assertPositiveInteger('columns', columns);
    assertPositiveInteger('rightRowStride', rightRowStride);
    assertPositiveInteger('rightBatchStride', rightBatchStride);

    if (
      rightRowStride < columns ||
      rightBatchStride < inner * rightRowStride ||
      left.length !== batchCount * rows * inner ||
      right.length !== batchCount * rightBatchStride
    ) {
      throw new RangeError('Strided batched matmul input lengths or strides are inconsistent');
    }

    assertFiniteArray(left, 'strided matmul left input');
    assertFiniteArray(right, 'strided matmul right input');
    const pipeline = await this.pipeline('matmul', MATMUL_SHADER);
    this.assertUsable();

    return this.withBuffers(async (track) => {
      const leftBuffer = track(this.upload(left, 'strided-matmul-left'));
      const rightBuffer = track(this.upload(right, 'strided-matmul-right'));
      const output = track(
        this.acquireBuffer(
          batchCount * rows * columns * Float32Array.BYTES_PER_ELEMENT,
          GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
          'strided-matmul-output',
        ),
      );
      const dimensions = track(
        this.uniform(new Uint32Array([rows, inner, columns, batchCount, rightRowStride, rightBatchStride])),
      );
      const bindGroup = this.device.createBindGroup({
        layout: pipeline.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: leftBuffer } },
          { binding: 1, resource: { buffer: rightBuffer } },
          { binding: 2, resource: { buffer: output } },
          { binding: 3, resource: { buffer: dimensions } },
        ],
      });
      const encoder = this.device.createCommandEncoder({ label: 'strided-matmul-encoder' });
      const compute = this.beginComputePass(encoder, 'matmul');
      compute.pass.setPipeline(pipeline);
      compute.pass.setBindGroup(0, bindGroup);
      compute.pass.dispatchWorkgroups(Math.ceil(columns / 16), Math.ceil(rows / 16), batchCount);
      this.finishComputePass(encoder, compute.pass, 'matmul', compute, output);
      return this.read(output, batchCount * rows * columns);
    });
  }

  async softmax(input: Float32Array, rows: number, width: number): Promise<Float32Array> {
    this.assertUsable();
    assertPositiveInteger('rows', rows);
    assertPositiveInteger('width', width);

    if (input.length !== rows * width) {
      throw new RangeError('Softmax input length does not match rows * width');
    }

    assertFiniteArray(input, 'softmax input');

    const pipeline = await this.pipeline('softmax', SOFTMAX_SHADER);
    this.assertUsable();

    return this.withBuffers(async (track) => {
      const inputBuffer = track(this.upload(input, 'softmax-input'));
      const output = track(this.output(input.length, 'softmax-output'));
      const dimensions = track(this.uniform(new Uint32Array([rows, width, 0, 0])));
      const bindGroup = this.device.createBindGroup({
        layout: pipeline.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: inputBuffer } },
          { binding: 1, resource: { buffer: output } },
          { binding: 2, resource: { buffer: dimensions } },
        ],
      });
      const encoder = this.device.createCommandEncoder();
      const compute = this.beginComputePass(encoder, 'softmax');
      const pass = compute.pass;
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, bindGroup);
      pass.dispatchWorkgroups(rows);
      this.finishComputePass(encoder, pass, 'softmax', compute, output);
      return this.read(output, input.length);
    });
  }

  async gelu(input: Float32Array): Promise<Float32Array> {
    this.assertUsable();

    if (input.length === 0) {
      return new Float32Array();
    }

    assertFiniteArray(input, 'GELU input');

    const pipeline = await this.pipeline('gelu', GELU_SHADER);
    this.assertUsable();

    return this.withBuffers(async (track) => {
      const inputBuffer = track(this.upload(input, 'gelu-input'));
      const output = track(this.output(input.length, 'gelu-output'));
      const dimensions = track(this.uniform(new Uint32Array([input.length, 0, 0, 0])));
      const bindGroup = this.device.createBindGroup({
        layout: pipeline.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: inputBuffer } },
          { binding: 1, resource: { buffer: output } },
          { binding: 2, resource: { buffer: dimensions } },
        ],
      });
      const encoder = this.device.createCommandEncoder();
      const compute = this.beginComputePass(encoder, 'gelu');
      const pass = compute.pass;
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, bindGroup);
      pass.dispatchWorkgroups(Math.ceil(input.length / 256));
      this.finishComputePass(encoder, pass, 'gelu', compute, output);
      return this.read(output, input.length);
    });
  }

  async layerNorm(
    input: Float32Array,
    gamma: Float32Array,
    beta: Float32Array,
    rows: number,
    width: number,
    epsilon = 1e-5,
  ): Promise<Float32Array> {
    this.assertUsable();
    assertPositiveInteger('rows', rows);
    assertPositiveInteger('width', width);

    if (input.length !== rows * width || gamma.length !== width || beta.length !== width) {
      throw new RangeError('LayerNorm input or parameter dimensions are inconsistent');
    }

    assertFiniteArray(input, 'LayerNorm input');
    assertFiniteArray(gamma, 'LayerNorm gamma');
    assertFiniteArray(beta, 'LayerNorm beta');

    if (!Number.isFinite(epsilon) || epsilon <= 0) {
      throw new RangeError('LayerNorm epsilon must be positive and finite');
    }

    const pipeline = await this.pipeline('layerNorm', LAYER_NORM_SHADER);
    this.assertUsable();

    return this.withBuffers(async (track) => {
      const inputBuffer = track(this.upload(input, 'layer-norm-input'));
      const gammaBuffer = track(this.upload(gamma, 'layer-norm-gamma'));
      const betaBuffer = track(this.upload(beta, 'layer-norm-beta'));
      const output = track(this.output(input.length, 'layer-norm-output'));
      const dimensionBytes = new ArrayBuffer(16);
      const dimensionView = new DataView(dimensionBytes);
      dimensionView.setUint32(0, rows, true);
      dimensionView.setUint32(4, width, true);
      dimensionView.setFloat32(8, epsilon, true);
      dimensionView.setUint32(12, 0, true);
      const dimensions = track(this.uniform(new Uint8Array(dimensionBytes)));
      const bindGroup = this.device.createBindGroup({
        layout: pipeline.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: inputBuffer } },
          { binding: 1, resource: { buffer: gammaBuffer } },
          { binding: 2, resource: { buffer: betaBuffer } },
          { binding: 3, resource: { buffer: output } },
          { binding: 4, resource: { buffer: dimensions } },
        ],
      });
      const encoder = this.device.createCommandEncoder();
      const compute = this.beginComputePass(encoder, 'layerNorm');
      const pass = compute.pass;
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, bindGroup);
      pass.dispatchWorkgroups(rows);
      this.finishComputePass(encoder, pass, 'layerNorm', compute, output);
      return this.read(output, input.length);
    });
  }

  async adamw(
    parameters: Float32Array,
    gradients: Float32Array,
    firstMoment: Float32Array,
    secondMoment: Float32Array,
    options: GpuAdamWOptions,
  ): Promise<{ parameters: Float32Array; firstMoment: Float32Array; secondMoment: Float32Array }> {
    this.assertUsable();
    const length = parameters.length;

    if (
      length === 0 ||
      gradients.length !== length ||
      firstMoment.length !== length ||
      secondMoment.length !== length
    ) {
      throw new RangeError('AdamW arrays must have the same non-zero length');
    }

    if (!Number.isSafeInteger(options.step) || options.step <= 0) {
      throw new RangeError('AdamW step must be a positive integer');
    }

    const beta1 = options.beta1 ?? 0.9;
    const beta2 = options.beta2 ?? 0.999;
    const epsilon = options.epsilon ?? 1e-8;
    const weightDecay = options.weightDecay ?? 0.01;

    if (
      !Number.isFinite(options.learningRate) ||
      options.learningRate <= 0 ||
      !Number.isFinite(beta1) ||
      beta1 < 0 ||
      beta1 >= 1 ||
      !Number.isFinite(beta2) ||
      beta2 < 0 ||
      beta2 >= 1 ||
      !Number.isFinite(epsilon) ||
      epsilon <= 0 ||
      !Number.isFinite(weightDecay) ||
      weightDecay < 0 ||
      options.learningRate * weightDecay > 1
    ) {
      throw new RangeError('Invalid AdamW hyperparameters');
    }

    for (const [label, values] of [
      ['parameters', parameters],
      ['gradients', gradients],
      ['firstMoment', firstMoment],
      ['secondMoment', secondMoment],
    ] as const) {
      for (let index = 0; index < values.length; index += 1) {
        if (!Number.isFinite(values[index])) {
          throw new RangeError(`${label} contains a non-finite value at ${index}`);
        }
      }
    }

    const pipeline = await this.pipeline('adamw', ADAMW_SHADER);
    this.assertUsable();

    return this.withBuffers(async (track) => {
      const parameterBuffer = track(
        this.upload(parameters, 'adamw-parameters', GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC),
      );
      const gradientBuffer = track(this.upload(gradients, 'adamw-gradients'));
      const firstBuffer = track(
        this.upload(firstMoment, 'adamw-first-moment', GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC),
      );
      const secondBuffer = track(
        this.upload(secondMoment, 'adamw-second-moment', GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC),
      );
      const dimensionBytes = new ArrayBuffer(32);
      const dimensionView = new DataView(dimensionBytes);
      dimensionView.setUint32(0, length, true);
      dimensionView.setUint32(4, options.step, true);
      dimensionView.setFloat32(8, options.learningRate, true);
      dimensionView.setFloat32(12, beta1, true);
      dimensionView.setFloat32(16, beta2, true);
      dimensionView.setFloat32(20, epsilon, true);
      dimensionView.setFloat32(24, weightDecay, true);
      dimensionView.setFloat32(28, 0, true);
      const dimensions = track(this.uniform(new Uint8Array(dimensionBytes)));
      const bindGroup = this.device.createBindGroup({
        layout: pipeline.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: parameterBuffer } },
          { binding: 1, resource: { buffer: gradientBuffer } },
          { binding: 2, resource: { buffer: firstBuffer } },
          { binding: 3, resource: { buffer: secondBuffer } },
          { binding: 4, resource: { buffer: dimensions } },
        ],
      });
      const encoder = this.device.createCommandEncoder();
      const compute = this.beginComputePass(encoder, 'adamw');
      const pass = compute.pass;
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, bindGroup);
      pass.dispatchWorkgroups(Math.ceil(length / 256));
      this.finishComputePass(encoder, pass, 'adamw', compute, parameterBuffer);
      const [updatedParameters, updatedFirst, updatedSecond] = await Promise.all([
        this.read(parameterBuffer, length),
        this.read(firstBuffer, length),
        this.read(secondBuffer, length),
      ]);

      return {
        parameters: updatedParameters,
        firstMoment: updatedFirst,
        secondMoment: updatedSecond,
      };
    });
  }

  /**
   * Applies parameter updates from already-computed next moments. Keeping the
   * optimizer moments CPU-canonical avoids reading two full model-sized arrays
   * back from the GPU after every step; only updated parameters cross back.
   */
  async adamwApply(
    parameters: Float32Array,
    firstMoment: Float32Array,
    secondMoment: Float32Array,
    options: GpuAdamWOptions,
  ): Promise<Float32Array> {
    this.assertUsable();
    const length = parameters.length;
    if (length === 0 || firstMoment.length !== length || secondMoment.length !== length) {
      throw new RangeError('AdamW parameter and moment arrays must have the same non-zero length');
    }
    if (!Number.isSafeInteger(options.step) || options.step <= 0) {
      throw new RangeError('AdamW step must be a positive integer');
    }

    const beta1 = options.beta1 ?? 0.9;
    const beta2 = options.beta2 ?? 0.999;
    const epsilon = options.epsilon ?? 1e-8;
    const weightDecay = options.weightDecay ?? 0.01;
    if (
      !Number.isFinite(options.learningRate) ||
      options.learningRate <= 0 ||
      !Number.isFinite(beta1) ||
      beta1 < 0 ||
      beta1 >= 1 ||
      !Number.isFinite(beta2) ||
      beta2 < 0 ||
      beta2 >= 1 ||
      !Number.isFinite(epsilon) ||
      epsilon <= 0 ||
      !Number.isFinite(weightDecay) ||
      weightDecay < 0 ||
      options.learningRate * weightDecay > 1
    ) {
      throw new RangeError('Invalid AdamW hyperparameters');
    }
    assertFiniteArray(parameters, 'AdamW parameters');
    assertFiniteArray(firstMoment, 'AdamW first moments');
    assertFiniteArray(secondMoment, 'AdamW second moments');

    const pipeline = await this.pipeline('adamwApply', ADAMW_APPLY_SHADER);
    this.assertUsable();
    return this.withBuffers(async (track) => {
      const parameterBuffer = track(
        this.upload(parameters, 'adamw-apply-parameters', GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC),
      );
      const firstBuffer = track(this.upload(firstMoment, 'adamw-apply-first-moment'));
      const secondBuffer = track(this.upload(secondMoment, 'adamw-apply-second-moment'));
      const dimensionBytes = new ArrayBuffer(32);
      const dimensions = new DataView(dimensionBytes);
      dimensions.setUint32(0, length, true);
      dimensions.setUint32(4, options.step, true);
      dimensions.setFloat32(8, options.learningRate, true);
      dimensions.setFloat32(12, beta1, true);
      dimensions.setFloat32(16, beta2, true);
      dimensions.setFloat32(20, epsilon, true);
      dimensions.setFloat32(24, weightDecay, true);
      dimensions.setFloat32(28, 0, true);
      const uniform = track(this.uniform(new Uint8Array(dimensionBytes)));
      const bindGroup = this.device.createBindGroup({
        layout: pipeline.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: parameterBuffer } },
          { binding: 1, resource: { buffer: firstBuffer } },
          { binding: 2, resource: { buffer: secondBuffer } },
          { binding: 3, resource: { buffer: uniform } },
        ],
      });
      const encoder = this.device.createCommandEncoder({ label: 'adamw-apply-encoder' });
      const compute = this.beginComputePass(encoder, 'adamwApply');
      compute.pass.setPipeline(pipeline);
      compute.pass.setBindGroup(0, bindGroup);
      compute.pass.dispatchWorkgroups(Math.ceil(length / 256));
      this.finishComputePass(encoder, compute.pass, 'adamwApply', compute, parameterBuffer);
      return this.read(parameterBuffer, length);
    });
  }

  async globalGradientNormDevice(gradients: readonly GpuTensor[]): Promise<number> {
    this.assertUsable();
    if (gradients.length === 0) throw new RangeError('Global gradient norm requires at least one tensor');
    let totalWorkgroups = 0;
    const workgroups: number[] = [];
    for (const gradient of gradients) {
      gradient.assertUsable(this);
      if (gradient.size <= 0) throw new RangeError('Gradient tensors must not be empty');
      const count = Math.ceil(gradient.size / 256);
      if (count > this.device.limits.maxComputeWorkgroupsPerDimension) {
        throw new RangeError('Gradient tensor exceeds the device workgroup dispatch limit');
      }
      workgroups.push(count);
      totalWorkgroups += count;
      if (!Number.isSafeInteger(totalWorkgroups))
        throw new RangeError('Gradient reduction workgroup count overflowed');
    }

    const partialBytes = totalWorkgroups * Float32Array.BYTES_PER_ELEMENT;
    if (
      partialBytes > this.device.limits.maxStorageBufferBindingSize ||
      partialBytes > this.device.limits.maxBufferSize
    ) {
      throw new RangeError('Gradient norm partial buffer exceeds device storage limits');
    }

    const partialPipeline = await this.pipeline('gradientNormPartial', GRADIENT_NORM_PARTIAL_SHADER);
    const reducePipeline = await this.pipeline('gradientNormReduce', GRADIENT_NORM_REDUCE_SHADER);
    this.assertUsable();
    const retained: GpuTensor[] = [];
    const staging = this.device.createBuffer({
      size: Float32Array.BYTES_PER_ELEMENT,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
      label: 'gradient-norm-readback',
    });
    if (this.onProfileEvent !== undefined) {
      this.emitProfile({
        kind: 'buffer-acquire',
        label: 'gradient-norm-readback',
        durationMilliseconds: 0,
        bytes: 4,
        reused: false,
      });
    }
    try {
      for (const gradient of gradients) {
        gradient.retainForBatch(this);
        retained.push(gradient);
      }

      const squaredNorm = await this.withBuffers(async (track) => {
        const partials = track(
          this.acquireBuffer(
            totalWorkgroups * Float32Array.BYTES_PER_ELEMENT,
            GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
            'gradient-norm-partials',
          ),
        );
        const output = track(
          this.acquireBuffer(
            Float32Array.BYTES_PER_ELEMENT,
            GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
            'gradient-norm-output',
          ),
        );
        const encoder = this.device.createCommandEncoder({ label: 'gradient-norm-encoder' });
        const partialPass = encoder.beginComputePass({ label: 'gradient-norm-partials' });
        partialPass.setPipeline(partialPipeline);
        let partialOffset = 0;
        for (let index = 0; index < gradients.length; index += 1) {
          const gradient = gradients[index]!;
          const dimensions = track(this.uniform(new Uint32Array([gradient.size, partialOffset, 0, 0])));
          const bindGroup = this.device.createBindGroup({
            layout: partialPipeline.getBindGroupLayout(0),
            entries: [
              { binding: 0, resource: { buffer: gradient.buffer } },
              { binding: 1, resource: { buffer: partials } },
              { binding: 2, resource: { buffer: dimensions } },
            ],
          });
          partialPass.setBindGroup(0, bindGroup);
          partialPass.dispatchWorkgroups(workgroups[index]!);
          partialOffset += workgroups[index]!;
        }
        partialPass.end();

        const reduceDimensions = track(this.uniform(new Uint32Array([totalWorkgroups, 0, 0, 0])));
        const reduceBindGroup = this.device.createBindGroup({
          layout: reducePipeline.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: partials } },
            { binding: 1, resource: { buffer: output } },
            { binding: 2, resource: { buffer: reduceDimensions } },
          ],
        });
        const reducePass = encoder.beginComputePass({ label: 'gradient-norm-reduce' });
        reducePass.setPipeline(reducePipeline);
        reducePass.setBindGroup(0, reduceBindGroup);
        reducePass.dispatchWorkgroups(1);
        reducePass.end();
        encoder.copyBufferToBuffer(output, 0, staging, 0, Float32Array.BYTES_PER_ELEMENT);
        const copyStarted = this.onProfileEvent === undefined ? 0 : performance.now();
        this.submit(encoder.finish(), 'gradient-norm-reduction');
        if (this.onProfileEvent !== undefined)
          this.emitProfile({
            kind: 'readback-copy',
            label: 'gradient-norm',
            durationMilliseconds: performance.now() - copyStarted,
            bytes: 4,
          });
        const mapStarted = this.onProfileEvent === undefined ? 0 : performance.now();
        await staging.mapAsync(GPUMapMode.READ);
        if (this.onProfileEvent !== undefined)
          this.emitProfile({
            kind: 'map-wait',
            label: 'gradient-norm-mapAsync',
            durationMilliseconds: performance.now() - mapStarted,
            bytes: 4,
          });
        const value = new Float32Array(staging.getMappedRange().slice(0))[0]!;
        if (!Number.isFinite(value) || value < 0) {
          throw new RangeError('GPU gradient norm reduction produced an invalid squared norm');
        }
        return value;
      });
      return Math.sqrt(squaredNorm);
    } finally {
      if (staging.mapState === 'mapped') staging.unmap();
      staging.destroy();
      if (this.onProfileEvent !== undefined) {
        this.emitProfile({
          kind: 'buffer-release',
          label: 'gradient-norm-readback',
          durationMilliseconds: 0,
          bytes: 4,
        });
      }
      for (const gradient of retained) gradient.releaseFromBatch();
    }
  }

  async adamwStepDevice(
    entries: readonly GpuAdamWDeviceEntry[],
    options: GpuAdamWDeviceOptions,
  ): Promise<void> {
    this.assertUsable();
    if (entries.length === 0) throw new RangeError('Device AdamW requires at least one parameter');
    if (
      !Number.isSafeInteger(options.step) ||
      options.step <= 0 ||
      options.step > 0xffff_ffff ||
      !Number.isFinite(options.learningRate) ||
      options.learningRate <= 0 ||
      !Number.isFinite(options.beta1) ||
      options.beta1 < 0 ||
      options.beta1 >= 1 ||
      !Number.isFinite(options.beta2) ||
      options.beta2 < 0 ||
      options.beta2 >= 1 ||
      !Number.isFinite(options.epsilon) ||
      options.epsilon <= 0 ||
      !Number.isFinite(options.weightDecay) ||
      options.weightDecay < 0 ||
      options.learningRate * options.weightDecay > 1 ||
      !Number.isFinite(options.clipScale) ||
      options.clipScale <= 0 ||
      options.clipScale > 1
    ) {
      throw new RangeError('Invalid device AdamW hyperparameters');
    }

    const names = new Set<string>();
    for (const entry of entries) {
      if (names.has(entry.name)) throw new Error(`Duplicate device optimizer parameter: ${entry.name}`);
      names.add(entry.name);
      for (const tensor of [entry.parameter, entry.gradient, entry.firstMoment, entry.secondMoment]) {
        tensor.assertUsable(this);
      }
      const size = entry.parameter.size;
      if (
        Math.ceil(size / 256) > this.device.limits.maxComputeWorkgroupsPerDimension ||
        size * Float32Array.BYTES_PER_ELEMENT > this.device.limits.maxStorageBufferBindingSize
      ) {
        throw new RangeError(`Device AdamW parameter exceeds storage or dispatch limits for ${entry.name}`);
      }
      if (
        size === 0 ||
        entry.gradient.size !== size ||
        entry.firstMoment.size !== size ||
        entry.secondMoment.size !== size
      ) {
        throw new RangeError(`Device AdamW tensor sizes do not match for ${entry.name}`);
      }
      if (
        entry.parameter.shape.some(
          (dimension, index) =>
            dimension !== entry.gradient.shape[index] ||
            dimension !== entry.firstMoment.shape[index] ||
            dimension !== entry.secondMoment.shape[index],
        )
      ) {
        throw new RangeError(`Device AdamW tensor shapes do not match for ${entry.name}`);
      }
    }

    const pipeline = await this.pipeline('adamwResident', ADAMW_RESIDENT_SHADER);
    this.assertUsable();
    const retained: GpuTensor[] = [];
    try {
      for (const entry of entries) {
        for (const tensor of [entry.parameter, entry.gradient, entry.firstMoment, entry.secondMoment]) {
          tensor.retainForBatch(this);
          retained.push(tensor);
        }
      }

      await this.withBuffers(async (track) => {
        const encoder = this.device.createCommandEncoder({ label: 'adamw-resident-encoder' });
        const pass = encoder.beginComputePass({ label: 'adamw-resident-update' });
        pass.setPipeline(pipeline);
        for (const entry of entries) {
          const bytes = new ArrayBuffer(32);
          const view = new DataView(bytes);
          view.setUint32(0, entry.parameter.size, true);
          view.setUint32(4, options.step, true);
          view.setFloat32(8, options.learningRate, true);
          view.setFloat32(12, options.beta1, true);
          view.setFloat32(16, options.beta2, true);
          view.setFloat32(20, options.epsilon, true);
          view.setFloat32(24, options.weightDecay, true);
          view.setFloat32(28, options.clipScale, true);
          const dimensions = track(this.uniform(new Uint8Array(bytes)));
          const bindGroup = this.device.createBindGroup({
            layout: pipeline.getBindGroupLayout(0),
            entries: [
              { binding: 0, resource: { buffer: entry.parameter.buffer } },
              { binding: 1, resource: { buffer: entry.gradient.buffer } },
              { binding: 2, resource: { buffer: entry.firstMoment.buffer } },
              { binding: 3, resource: { buffer: entry.secondMoment.buffer } },
              { binding: 4, resource: { buffer: dimensions } },
            ],
          });
          pass.setBindGroup(0, bindGroup);
          pass.dispatchWorkgroups(Math.ceil(entry.parameter.size / 256));
        }
        pass.end();
        this.submit(encoder.finish(), 'adamw-resident');
        await this.device.queue.onSubmittedWorkDone();
      });
    } finally {
      for (const tensor of retained) tensor.releaseFromBatch();
    }
  }

  async dispose(): Promise<void> {
    if (this.disposePromise !== undefined) {
      return this.disposePromise;
    }

    this.disposed = true;
    this.disposePromise = (async () => {
      if (this.activePipelineCreations > 0) {
        await new Promise<void>((resolve) => this.pipelineWaiters.push(resolve));
      }

      await Promise.all([...this.commandBatches].map((batch) => batch.dispose()));
      await Promise.all([...this.gpuTensors].map((tensor) => tensor.dispose()));
      await this.bufferPool.dispose();
      await this.device.queue.onSubmittedWorkDone().catch(() => undefined);
      this.device.destroy();
      this.pipelines.clear();
    })();

    return this.disposePromise;
  }

  private pipeline(name: string, code: string): Promise<GPUComputePipeline> {
    const cached = this.pipelines.get(name);

    if (cached !== undefined) {
      return cached;
    }

    if (this.disposed) {
      return Promise.reject(new Error('WebGPU backend has been disposed'));
    }

    this.activePipelineCreations += 1;
    const creation = this.pipelineCreationQueue.then(async () => {
      this.assertUsable();
      await this.device.pushErrorScope('validation');
      let pipeline: GPUComputePipeline | undefined;
      let creationError: unknown;

      const pipelineStarted = this.onProfileEvent === undefined ? 0 : performance.now();
      try {
        const module = this.device.createShaderModule({ code, label: `${name}-shader` });
        const compilationInfo = await module.getCompilationInfo();
        const compilationErrors = compilationInfo.messages.filter((message) => message.type === 'error');
        if (compilationErrors.length > 0) {
          const diagnostics = compilationErrors
            .map((message) => {
              const location =
                message.lineNum > 0
                  ? `line ${message.lineNum}, column ${message.linePos}`
                  : 'unknown location';
              return `${location}: ${message.message}`;
            })
            .join('\n');
          throw new Error(`${name} WGSL compilation failed:\n${diagnostics}`);
        }
        pipeline = await this.device.createComputePipelineAsync({
          layout: 'auto',
          compute: { module, entryPoint: 'main' },
          label: `${name}-pipeline`,
        });
      } catch (error) {
        creationError = error;
      }

      const validationError = await this.device.popErrorScope();

      if (creationError !== undefined) {
        const detail = creationError instanceof Error ? creationError.message : String(creationError);
        throw new Error(`Failed to create ${name} pipeline: ${detail}`, { cause: creationError });
      }

      if (validationError !== null) {
        throw new Error(`Failed to create ${name} pipeline: ${validationError.message}`);
      }

      if (pipeline === undefined) {
        throw new Error(`Failed to create ${name} pipeline: no pipeline was returned`);
      }

      this.assertUsable();
      if (this.onProfileEvent !== undefined)
        this.emitProfile({
          kind: 'pipeline-create',
          label: name,
          durationMilliseconds: performance.now() - pipelineStarted,
        });
      return pipeline;
    });

    this.pipelineCreationQueue = creation.then(
      () => undefined,
      () => undefined,
    );
    const tracked = creation.finally(() => {
      this.activePipelineCreations -= 1;

      if (this.activePipelineCreations === 0) {
        for (const resolve of this.pipelineWaiters.splice(0)) {
          resolve();
        }
      }
    });
    this.pipelines.set(name, tracked);
    void tracked.catch(() => {
      if (this.pipelines.get(name) === tracked) {
        this.pipelines.delete(name);
      }
    });
    return tracked;
  }

  private upload(values: Float32Array, label: string, usage = GPUBufferUsage.STORAGE): GPUBuffer {
    const buffer = this.acquireBuffer(values.byteLength, usage | GPUBufferUsage.COPY_DST, label);
    const started = this.onProfileEvent === undefined ? 0 : performance.now();
    try {
      this.device.queue.writeBuffer(buffer, 0, toBytes(values));
      if (this.onProfileEvent !== undefined)
        this.emitProfile({
          kind: 'upload',
          label,
          durationMilliseconds: performance.now() - started,
          bytes: values.byteLength,
        });
      return buffer;
    } catch (error) {
      this.release(buffer);
      throw error;
    }
  }

  private uniform(values: ArrayBufferView): GPUBuffer {
    const buffer = this.acquireBuffer(
      values.byteLength,
      GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
      'uniform',
    );
    const started = this.onProfileEvent === undefined ? 0 : performance.now();
    try {
      this.device.queue.writeBuffer(buffer, 0, toBytes(values));
      if (this.onProfileEvent !== undefined)
        this.emitProfile({
          kind: 'upload',
          label: 'uniform',
          durationMilliseconds: performance.now() - started,
          bytes: values.byteLength,
        });
      return buffer;
    } catch (error) {
      this.release(buffer);
      throw error;
    }
  }

  private output(length: number, label: string): GPUBuffer {
    return this.acquireBuffer(
      length * Float32Array.BYTES_PER_ELEMENT,
      GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
      label,
    );
  }

  private async read(buffer: GPUBuffer, length: number): Promise<Float32Array> {
    const byteLength = length * Float32Array.BYTES_PER_ELEMENT;
    const readback = this.device.createBuffer({
      size: byteLength,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
      label: 'rustmind-readback',
    });
    if (this.onProfileEvent !== undefined)
      this.emitProfile({
        kind: 'buffer-acquire',
        label: 'readback',
        durationMilliseconds: 0,
        bytes: byteLength,
        reused: false,
      });
    const timestamp = this.gpuTimestampsEnabled ? this.pendingTimestampReads.get(buffer) : undefined;
    if (timestamp !== undefined) this.pendingTimestampReads.delete(buffer);

    try {
      const encoder = this.device.createCommandEncoder();
      encoder.copyBufferToBuffer(buffer, 0, readback, 0, byteLength);
      const copyStarted = this.onProfileEvent === undefined ? 0 : performance.now();
      this.submit(encoder.finish(), 'readback-copy');
      if (this.onProfileEvent !== undefined)
        this.emitProfile({
          kind: 'readback-copy',
          label: 'readback',
          durationMilliseconds: performance.now() - copyStarted,
          bytes: byteLength,
        });
      const mapStarted = this.onProfileEvent === undefined ? 0 : performance.now();
      await Promise.all([
        readback.mapAsync(GPUMapMode.READ),
        ...(timestamp === undefined ? [] : [timestamp.readbackBuffer.mapAsync(GPUMapMode.READ)]),
      ]);
      if (this.onProfileEvent !== undefined)
        this.emitProfile({
          kind: 'map-wait',
          label: 'readback-mapAsync',
          durationMilliseconds: performance.now() - mapStarted,
          bytes: byteLength,
        });
      if (timestamp !== undefined) {
        const ticks = new BigUint64Array(timestamp.readbackBuffer.getMappedRange().slice(0));
        const elapsedNanoseconds = ticks[1]! - ticks[0]!;
        if (this.onProfileEvent !== undefined)
          this.emitProfile({
            kind: 'gpu-timestamp',
            label: timestamp.label,
            durationMilliseconds: Number(elapsedNanoseconds) / 1_000_000,
          });
      }
      const values = new Float32Array(readback.getMappedRange().slice(0));
      assertFiniteArray(values, 'GPU output');
      return values;
    } finally {
      if (readback.mapState === 'mapped') {
        readback.unmap();
      }

      readback.destroy();
      if (this.onProfileEvent !== undefined)
        this.emitProfile({
          kind: 'buffer-release',
          label: 'readback',
          durationMilliseconds: 0,
          bytes: byteLength,
        });
      if (timestamp !== undefined) {
        if (timestamp.readbackBuffer.mapState === 'mapped') timestamp.readbackBuffer.unmap();
        timestamp.readbackBuffer.destroy();
        timestamp.resolveBuffer.destroy();
        timestamp.querySet.destroy();
        if (this.onProfileEvent !== undefined)
          this.emitProfile({
            kind: 'buffer-release',
            label: 'timestamp-readback',
            durationMilliseconds: 0,
            bytes: 16,
          });
        if (this.onProfileEvent !== undefined)
          this.emitProfile({
            kind: 'buffer-release',
            label: 'timestamp-resolve',
            durationMilliseconds: 0,
            bytes: 16,
          });
      }
    }
  }

  private acquireBuffer(size: number, usage: GPUBufferUsageFlags, label: string): GPUBuffer {
    const previousReuseCount = this.onProfileEvent === undefined ? 0 : this.bufferPool.reuseCount;
    const buffer = this.bufferPool.acquire(size, usage, label);
    if (this.onProfileEvent !== undefined)
      this.emitProfile({
        kind: 'buffer-acquire',
        label,
        durationMilliseconds: 0,
        bytes: buffer.size,
        reused: this.bufferPool.reuseCount > previousReuseCount,
      });
    return buffer;
  }

  private async withBuffers<T>(
    operation: (track: (buffer: GPUBuffer) => GPUBuffer) => Promise<T>,
  ): Promise<T> {
    const buffers: GPUBuffer[] = [];
    const track = (buffer: GPUBuffer): GPUBuffer => {
      buffers.push(buffer);
      return buffer;
    };

    try {
      return await operation(track);
    } finally {
      if (buffers.length > 0) {
        this.release(...buffers);
      }
    }
  }

  private release(...buffers: GPUBuffer[]): void {
    for (const buffer of buffers) {
      const pendingTimestamp = this.gpuTimestampsEnabled ? this.pendingTimestampReads.get(buffer) : undefined;
      if (pendingTimestamp !== undefined) {
        this.pendingTimestampReads.delete(buffer);
        pendingTimestamp.resolveBuffer.destroy();
        pendingTimestamp.readbackBuffer.destroy();
        pendingTimestamp.querySet.destroy();
        if (this.onProfileEvent !== undefined)
          this.emitProfile({
            kind: 'buffer-release',
            label: 'timestamp-readback',
            durationMilliseconds: 0,
            bytes: 16,
          });
        if (this.onProfileEvent !== undefined)
          this.emitProfile({
            kind: 'buffer-release',
            label: 'timestamp-resolve',
            durationMilliseconds: 0,
            bytes: 16,
          });
      }
      if (this.onProfileEvent !== undefined) {
        const bytes = buffer.size;
        this.bufferPool.release(buffer);
        this.emitProfile({
          kind: 'buffer-release',
          label: buffer.label || 'buffer',
          durationMilliseconds: 0,
          bytes,
        });
      } else {
        this.bufferPool.release(buffer);
      }
    }
  }

  private beginComputePass(
    encoder: GPUCommandEncoder,
    label: string,
  ): {
    pass: GPUComputePassEncoder;
    timestamp?: { label: string; querySet: GPUQuerySet; resolveBuffer: GPUBuffer; readbackBuffer: GPUBuffer };
  } {
    if (!this.gpuTimestampsEnabled) return { pass: encoder.beginComputePass() };
    const querySet = this.device.createQuerySet({ type: 'timestamp', count: 2 });
    let resolveBuffer: GPUBuffer | undefined;
    let readbackBuffer: GPUBuffer | undefined;
    try {
      resolveBuffer = this.device.createBuffer({
        size: 16,
        usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC,
        label: 'rustmind-timestamp-resolve',
      });
      readbackBuffer = this.device.createBuffer({
        size: 16,
        usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
        label: 'rustmind-timestamp-readback',
      });
      return {
        pass: encoder.beginComputePass({
          timestampWrites: {
            querySet,
            beginningOfPassWriteIndex: 0,
            endOfPassWriteIndex: 1,
          },
        }),
        timestamp: { label, querySet, resolveBuffer, readbackBuffer },
      };
    } catch (error) {
      resolveBuffer?.destroy();
      readbackBuffer?.destroy();
      querySet.destroy();
      throw error;
    }
  }

  private finishComputePass(
    encoder: GPUCommandEncoder,
    pass: GPUComputePassEncoder,
    label: string,
    compute: ReturnType<WebGPUBackend['beginComputePass']>,
    timestampTarget: GPUBuffer,
  ): void {
    pass.end();
    if (compute.timestamp !== undefined) {
      try {
        encoder.resolveQuerySet(compute.timestamp.querySet, 0, 2, compute.timestamp.resolveBuffer, 0);
        encoder.copyBufferToBuffer(
          compute.timestamp.resolveBuffer,
          0,
          compute.timestamp.readbackBuffer,
          0,
          16,
        );
        this.pendingTimestampReads.set(timestampTarget, compute.timestamp);
        if (this.onProfileEvent !== undefined)
          this.emitProfile({
            kind: 'buffer-acquire',
            label: 'timestamp-readback',
            durationMilliseconds: 0,
            bytes: 16,
            reused: false,
          });
        if (this.onProfileEvent !== undefined)
          this.emitProfile({
            kind: 'buffer-acquire',
            label: 'timestamp-resolve',
            durationMilliseconds: 0,
            bytes: 16,
            reused: false,
          });
        this.submit(encoder.finish(), label);
      } catch (error) {
        this.pendingTimestampReads.delete(timestampTarget);
        compute.timestamp.resolveBuffer.destroy();
        compute.timestamp.readbackBuffer.destroy();
        compute.timestamp.querySet.destroy();
        if (this.onProfileEvent !== undefined)
          this.emitProfile({
            kind: 'buffer-release',
            label: 'timestamp-readback',
            durationMilliseconds: 0,
            bytes: 16,
          });
        if (this.onProfileEvent !== undefined)
          this.emitProfile({
            kind: 'buffer-release',
            label: 'timestamp-resolve',
            durationMilliseconds: 0,
            bytes: 16,
          });
        throw error;
      }
      return;
    }
    this.submit(encoder.finish(), label);
  }

  private submit(commandBuffer: GPUCommandBuffer, label: string): void {
    const started = this.onProfileEvent === undefined ? 0 : performance.now();
    this.device.queue.submit([commandBuffer]);
    if (this.onProfileEvent !== undefined)
      this.emitProfile({ kind: 'queue-submit', label, durationMilliseconds: performance.now() - started });
  }

  private emitProfile(event: WebGPUProfileEvent): void {
    try {
      this.onProfileEvent?.(event);
    } catch {
      // Diagnostic callbacks must never alter backend execution semantics.
    }
  }

  private assertUsable(): void {
    if (this.disposed) {
      throw new Error('WebGPU backend has been disposed');
    }

    if (this.lost) {
      throw new Error('WebGPU device was lost; recreate the backend before continuing');
    }
  }
}
