/**
 * A device-resident FP32 tensor.
 *
 * GPU tensors own WebGPU buffers independently of the eager CPU Tensor/autograd
 * representation. Readback occurs only through explicit backend operations.
 */
export class GpuTensor {
  readonly size: number;
  readonly shape: readonly number[];
  private disposed = false;
  private activeBatchUses = 0;

  constructor(
    readonly buffer: GPUBuffer,
    shape: readonly number[],
    private readonly owner: object,
    private readonly releaseBuffer: (buffer: GPUBuffer) => Promise<void>,
  ) {
    let size = 1;
    if (shape.length === 0) throw new RangeError('GPU tensor shape cannot be empty');
    for (const dimension of shape) {
      if (!Number.isSafeInteger(dimension) || dimension <= 0) {
        throw new RangeError('GPU tensor dimensions must be positive safe integers');
      }
      size *= dimension;
      if (!Number.isSafeInteger(size)) throw new RangeError('GPU tensor size exceeds the safe integer range');
    }
    if (size * Float32Array.BYTES_PER_ELEMENT > buffer.size) {
      throw new RangeError('GPU tensor shape exceeds its buffer capacity');
    }
    this.size = size;
    this.shape = Object.freeze([...shape]);
  }

  assertUsable(owner: object): void {
    if (this.disposed) throw new Error('GPU tensor has been disposed');
    if (this.owner !== owner) throw new Error('GPU tensor belongs to a different WebGPU backend');
  }

  retainForBatch(owner: object): void {
    this.assertUsable(owner);
    this.activeBatchUses += 1;
  }

  releaseFromBatch(): void {
    if (this.activeBatchUses <= 0) throw new Error('GPU tensor batch-use accounting underflow');
    this.activeBatchUses -= 1;
  }

  invalidate(): void {
    this.disposed = true;
  }

  async dispose(): Promise<void> {
    if (this.disposed) return;
    if (this.activeBatchUses > 0)
      throw new Error('Cannot dispose a GPU tensor while an uncommitted command batch references it');
    this.disposed = true;
    await this.releaseBuffer(this.buffer);
  }

  get isDisposed(): boolean {
    return this.disposed;
  }
}
