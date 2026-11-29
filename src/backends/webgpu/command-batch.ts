import { GpuBufferPool } from './buffer-pool.js';
import { GpuTensor } from './gpu-tensor.js';
import {
  GELU_SHADER,
  LAYER_NORM_SHADER,
  MATMUL_SHADER,
  SOFTMAX_SHADER,
} from './shaders.js';

type PipelineProvider = (name: string, shader: string) => Promise<GPUComputePipeline>;

function dimensionsBuffer(
  device: GPUDevice,
  pool: GpuBufferPool,
  values: ArrayBufferView,
): GPUBuffer {
  const bytes = values.buffer.slice(
    values.byteOffset,
    values.byteOffset + values.byteLength,
  ) as ArrayBuffer;
  const buffer = pool.acquire(values.byteLength, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST, 'command-batch-uniform');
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
  ) {
    this.encoder = device.createCommandEncoder({ label: 'rustmind-command-batch' });
  }

  async upload(data: Float32Array, shape: readonly number[], label = 'gpu-tensor-upload'): Promise<GpuTensor> {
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
      this.device.queue.writeBuffer(buffer, 0, bytes);
      const tensor = new GpuTensor(buffer, shape, this.owner, this.releaseTensorBuffer);
      this.outputs.push(tensor);
      this.registerTensor(tensor);
      return tensor;
    } catch (error) {
      this.pool.release(buffer);
      throw error;
    }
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
    const dims = this.uniform(new Uint32Array([rows!, inner!, columns!, 1]));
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
    if (!Number.isSafeInteger(rows) || rows <= 0
      || !Number.isSafeInteger(width) || width <= 0
      || input.size !== rows * width
      || gamma.size !== width || beta.size !== width
      || !Number.isFinite(epsilon) || epsilon <= 0) {
      throw new RangeError('Invalid GPU LayerNorm dimensions or epsilon');
    }
    const pipeline = await this.getPipeline('layerNorm', LAYER_NORM_SHADER);
    this.assertOpen();
    const output = this.allocate(input.shape, 'gpu-layer-norm-output');
    const dims = this.uniform(new Float32Array([rows, width, epsilon, 0]));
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
      this.onClose(this);
    } catch (error) {
      this.abort();
      throw error;
    }
    const uniforms = this.uniforms.splice(0);
    if (uniforms.length > 0) {
      void this.device.queue.onSubmittedWorkDone().then(
        () => { for (const buffer of uniforms) this.pool.release(buffer); },
        () => { for (const buffer of uniforms) this.pool.release(buffer); },
      );
    }
  }

  async dispose(): Promise<void> {
    if (this.state === 'open') this.abort();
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

  private abort(): void {
    if (this.state !== 'open') return;
    this.state = 'aborted';
    this.releaseInputs();
    this.onClose(this);
    for (const tensor of this.outputs.splice(0)) {
      // No commands were submitted, so immediate pool release is safe.
      tensor.invalidate();
      this.pool.release(tensor.buffer);
    }
    for (const uniform of this.uniforms.splice(0)) this.pool.release(uniform);
  }
}
