import type { AdamWBackend } from '../../optim/adamw.js';
import type { AsyncMathBackend } from '../../tensor/tensor.js';
import { GpuBufferPool } from './buffer-pool.js';
import {
  ADAMW_SHADER,
  GELU_SHADER,
  LAYER_NORM_SHADER,
  MATMUL_SHADER,
  SOFTMAX_SHADER,
} from './shaders.js';

export interface WebGPUBackendOptions {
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
  return values.buffer.slice(
    values.byteOffset,
    values.byteOffset + values.byteLength,
  ) as ArrayBuffer;
}

export class WebGPUBackend implements AsyncMathBackend, AdamWBackend {
  readonly adapter: GPUAdapter;
  readonly device: GPUDevice;
  readonly bufferPool: GpuBufferPool;
  private readonly pipelines = new Map<string, Promise<GPUComputePipeline>>();
  private pipelineCreationQueue: Promise<void> = Promise.resolve();
  private lost = false;
  private disposed = false;
  private disposePromise: Promise<void> | undefined;
  private activePipelineCreations = 0;
  private readonly pipelineWaiters: (() => void)[] = [];

  private constructor(adapter: GPUAdapter, device: GPUDevice) {
    this.adapter = adapter;
    this.device = device;
    this.bufferPool = new GpuBufferPool(device);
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

    const device = await adapter.requestDevice();
    const backend = new WebGPUBackend(adapter, device);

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

    if (left.length !== batchCount * rows * inner
      || right.length !== batchCount * inner * columns) {
      throw new RangeError('Batched matrix input lengths do not match the supplied dimensions');
    }

    assertFiniteArray(left, 'matmul left input');
    assertFiniteArray(right, 'matmul right input');
    const pipeline = await this.pipeline('matmul', MATMUL_SHADER);
    this.assertUsable();

    return this.withBuffers(async (track) => {
      const leftBuffer = track(this.upload(left, 'matmul-left'));
      const rightBuffer = track(this.upload(right, 'matmul-right'));
      const output = track(this.bufferPool.acquire(
        batchCount * rows * columns * Float32Array.BYTES_PER_ELEMENT,
        GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
        'matmul-output',
      ));
      const dimensions = track(this.uniform(new Uint32Array([rows, inner, columns, batchCount])));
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
      const pass = encoder.beginComputePass();
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, bindGroup);
      pass.dispatchWorkgroups(Math.ceil(columns / 16), Math.ceil(rows / 16), batchCount);
      pass.end();
      this.device.queue.submit([encoder.finish()]);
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
      const pass = encoder.beginComputePass();
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, bindGroup);
      pass.dispatchWorkgroups(rows);
      pass.end();
      this.device.queue.submit([encoder.finish()]);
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
      const pass = encoder.beginComputePass();
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, bindGroup);
      pass.dispatchWorkgroups(Math.ceil(input.length / 256));
      pass.end();
      this.device.queue.submit([encoder.finish()]);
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
      const pass = encoder.beginComputePass();
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, bindGroup);
      pass.dispatchWorkgroups(rows);
      pass.end();
      this.device.queue.submit([encoder.finish()]);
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

    if (length === 0 || gradients.length !== length
      || firstMoment.length !== length || secondMoment.length !== length) {
      throw new RangeError('AdamW arrays must have the same non-zero length');
    }

    if (!Number.isSafeInteger(options.step) || options.step <= 0) {
      throw new RangeError('AdamW step must be a positive integer');
    }

    const beta1 = options.beta1 ?? 0.9;
    const beta2 = options.beta2 ?? 0.999;
    const epsilon = options.epsilon ?? 1e-8;
    const weightDecay = options.weightDecay ?? 0.01;

    if (!Number.isFinite(options.learningRate) || options.learningRate <= 0
      || !Number.isFinite(beta1) || beta1 < 0 || beta1 >= 1
      || !Number.isFinite(beta2) || beta2 < 0 || beta2 >= 1
      || !Number.isFinite(epsilon) || epsilon <= 0
      || !Number.isFinite(weightDecay) || weightDecay < 0
      || options.learningRate * weightDecay > 1) {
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
      const parameterBuffer = track(this.upload(parameters, 'adamw-parameters', GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC));
      const gradientBuffer = track(this.upload(gradients, 'adamw-gradients'));
      const firstBuffer = track(this.upload(firstMoment, 'adamw-first-moment', GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC));
      const secondBuffer = track(this.upload(secondMoment, 'adamw-second-moment', GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC));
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
      const pass = encoder.beginComputePass();
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, bindGroup);
      pass.dispatchWorkgroups(Math.ceil(length / 256));
      pass.end();
      this.device.queue.submit([encoder.finish()]);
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

  async dispose(): Promise<void> {
    if (this.disposePromise !== undefined) {
      return this.disposePromise;
    }

    this.disposed = true;
    this.disposePromise = (async () => {
      if (this.activePipelineCreations > 0) {
        await new Promise<void>((resolve) => this.pipelineWaiters.push(resolve));
      }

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

      try {
        const module = this.device.createShaderModule({ code, label: `${name}-shader` });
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
        throw new Error(`Failed to create ${name} pipeline`, { cause: creationError });
      }

      if (validationError !== null) {
        throw new Error(`Failed to create ${name} pipeline: ${validationError.message}`);
      }

      if (pipeline === undefined) {
        throw new Error(`Failed to create ${name} pipeline: no pipeline was returned`);
      }

      this.assertUsable();
      return pipeline;
    });

    this.pipelineCreationQueue = creation.then(() => undefined, () => undefined);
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

  private upload(
    values: Float32Array,
    label: string,
    usage = GPUBufferUsage.STORAGE,
  ): GPUBuffer {
    const buffer = this.bufferPool.acquire(values.byteLength, usage | GPUBufferUsage.COPY_DST, label);

    try {
      this.device.queue.writeBuffer(buffer, 0, toBytes(values));
      return buffer;
    } catch (error) {
      this.bufferPool.release(buffer);
      throw error;
    }
  }

  private uniform(values: ArrayBufferView): GPUBuffer {
    const buffer = this.bufferPool.acquire(values.byteLength, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST);

    try {
      this.device.queue.writeBuffer(buffer, 0, toBytes(values));
      return buffer;
    } catch (error) {
      this.bufferPool.release(buffer);
      throw error;
    }
  }

  private output(length: number, label: string): GPUBuffer {
    return this.bufferPool.acquire(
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

    try {
      const encoder = this.device.createCommandEncoder();
      encoder.copyBufferToBuffer(buffer, 0, readback, 0, byteLength);
      this.device.queue.submit([encoder.finish()]);
      await readback.mapAsync(GPUMapMode.READ);
      const values = new Float32Array(readback.getMappedRange().slice(0));
      assertFiniteArray(values, 'GPU output');
      return values;
    } finally {
      if (readback.mapState === 'mapped') {
        readback.unmap();
      }

      readback.destroy();
    }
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
      this.bufferPool.release(buffer);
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
