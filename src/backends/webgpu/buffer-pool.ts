export class GpuBufferPool {
  private readonly available = new Map<string, GPUBuffer[]>();
  private readonly leased = new Set<GPUBuffer>();
  private disposed = false;
  private disposePromise: Promise<void> | undefined;
  private readonly idleWaiters: (() => void)[] = [];
  private cachedBytes = 0;
  private totalAcquireCount = 0;
  private totalReuseCount = 0;
  private totalCreatedCount = 0;
  private peakLeasedBytes = 0;
  private leasedBytes = 0;

  constructor(
    private readonly device: GPUDevice,
    private readonly maxCachedBytes = 128 * 1024 * 1024,
    private readonly maxBuffersPerBucket = 4,
    private readonly trackMetrics = false,
  ) {
    if (!Number.isSafeInteger(maxCachedBytes) || maxCachedBytes < 0) {
      throw new RangeError('maxCachedBytes must be a non-negative safe integer');
    }

    if (!Number.isSafeInteger(maxBuffersPerBucket) || maxBuffersPerBucket < 0) {
      throw new RangeError('maxBuffersPerBucket must be a non-negative safe integer');
    }
  }

  acquire(size: number, usage: GPUBufferUsageFlags, label?: string): GPUBuffer {
    if (this.disposed) {
      throw new Error('GPU buffer pool has been disposed');
    }

    if (!Number.isSafeInteger(size) || size <= 0) {
      throw new RangeError('GPU buffer size must be a positive safe integer');
    }

    const alignedSize = Math.max(4, Math.ceil(size / 4) * 4);
    const key = `${alignedSize}:${usage}`;
    const bucket = this.available.get(key);
    const reused = bucket?.pop();
    let buffer: GPUBuffer;
    if (reused !== undefined) {
      this.cachedBytes -= reused.size;
      if (this.trackMetrics) this.totalReuseCount += 1;
      buffer = reused;
    } else {
      buffer = this.device.createBuffer({
        size: alignedSize,
        usage,
        ...(label === undefined ? {} : { label }),
      });
      if (this.trackMetrics) this.totalCreatedCount += 1;
    }
    if (this.trackMetrics) this.totalAcquireCount += 1;
    this.leased.add(buffer);
    if (this.trackMetrics) {
      this.leasedBytes += buffer.size;
      this.peakLeasedBytes = Math.max(this.peakLeasedBytes, this.leasedBytes);
    }
    return buffer;
  }

  release(buffer: GPUBuffer): void {
    if (!this.leased.delete(buffer)) {
      throw new Error('Attempted to release a GPU buffer that is not leased by this pool');
    }
    if (this.trackMetrics) this.leasedBytes -= buffer.size;

    if (this.disposed) {
      buffer.destroy();
    } else {
      const key = `${buffer.size}:${buffer.usage}`;
      const bucket = this.available.get(key) ?? [];

      if (bucket.length >= this.maxBuffersPerBucket || this.cachedBytes + buffer.size > this.maxCachedBytes) {
        buffer.destroy();
      } else {
        bucket.push(buffer);
        this.available.set(key, bucket);
        this.cachedBytes += buffer.size;
      }
    }

    if (this.leased.size === 0) {
      for (const resolve of this.idleWaiters.splice(0)) {
        resolve();
      }
    }
  }

  async dispose(): Promise<void> {
    if (this.disposePromise !== undefined) {
      return this.disposePromise;
    }

    this.disposed = true;
    this.disposePromise = (async () => {
      if (this.leased.size > 0) {
        await new Promise<void>((resolve) => this.idleWaiters.push(resolve));
      }

      for (const bucket of this.available.values()) {
        for (const buffer of bucket) {
          buffer.destroy();
        }
      }

      this.available.clear();
      this.cachedBytes = 0;
    })();

    return this.disposePromise;
  }

  get leasedCount(): number {
    return this.leased.size;
  }

  get cachedByteLength(): number {
    return this.cachedBytes;
  }

  get acquireCount(): number {
    return this.totalAcquireCount;
  }
  get reuseCount(): number {
    return this.totalReuseCount;
  }
  get createdCount(): number {
    return this.totalCreatedCount;
  }
  get peakLeasedByteLength(): number {
    return this.peakLeasedBytes;
  }
  get leasedByteLength(): number {
    return this.leasedBytes;
  }
}
