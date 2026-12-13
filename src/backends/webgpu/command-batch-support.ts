import { GpuBufferPool } from './buffer-pool.js';

export type PipelineProvider = (name: string, shader: string) => Promise<GPUComputePipeline>;

export type ProfileEvent = {
  readonly kind: 'upload' | 'readback-copy' | 'map-wait';
  readonly label: string;
  readonly durationMilliseconds: number;
  readonly bytes?: number;
};

export function createDimensionsBuffer(
  device: GPUDevice,
  pool: GpuBufferPool,
  values: ArrayBufferView,
): GPUBuffer {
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
