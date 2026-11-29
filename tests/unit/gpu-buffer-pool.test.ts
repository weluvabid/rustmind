import assert from 'node:assert/strict';
import test from 'node:test';
import { GpuBufferPool } from '../../src/backends/webgpu/buffer-pool.js';

function createBufferMock(size: number, usage: number): GPUBuffer & { destroyed: boolean } {
  const buffer = {
    size,
    usage,
    mapState: 'unmapped',
    destroyed: false,
    destroy: () => {
      buffer.destroyed = true;
    },
  };

  return buffer as unknown as GPUBuffer & { destroyed: boolean };
}

test('GPU buffer pool reuses compatible buffers and rejects double release', () => {
  const created: (GPUBuffer & { destroyed: boolean })[] = [];
  const device = {
    createBuffer({ size, usage }: { size: number; usage: number }) {
      const buffer = createBufferMock(size, usage);
      created.push(buffer);
      return buffer;
    },
  } as unknown as GPUDevice;
  const pool = new GpuBufferPool(device);
  const first = pool.acquire(7, 1);
  pool.release(first);
  assert.throws(() => pool.release(first), /not leased/);
  const second = pool.acquire(7, 1);

  assert.equal(first, second);
  assert.equal(created.length, 1);
  pool.release(second);
});

test('GPU buffer pool waits for leased buffers before disposal completes', async () => {
  const created: (GPUBuffer & { destroyed: boolean })[] = [];
  const device = {
    createBuffer({ size, usage }: { size: number; usage: number }) {
      const buffer = createBufferMock(size, usage);
      created.push(buffer);
      return buffer;
    },
  } as unknown as GPUDevice;
  const pool = new GpuBufferPool(device);
  const buffer = pool.acquire(16, 3) as GPUBuffer & { destroyed: boolean };
  const disposal = pool.dispose();

  assert.equal(buffer.destroyed, false);
  pool.release(buffer);
  await disposal;
  assert.equal(buffer.destroyed, true);
  assert.throws(() => pool.acquire(16, 3), /disposed/);
});

test('GPU buffer pool enforces its idle-memory budget', async () => {
  const device = {
    createBuffer({ size, usage }: { size: number; usage: number }) {
      return createBufferMock(size, usage);
    },
  } as unknown as GPUDevice;
  const pool = new GpuBufferPool(device, 8, 1);
  const first = pool.acquire(8, 1) as GPUBuffer & { destroyed: boolean };
  pool.release(first);
  assert.equal(pool.cachedByteLength, 8);

  const second = pool.acquire(8, 1) as GPUBuffer & { destroyed: boolean };
  assert.equal(first, second);
  const other = pool.acquire(16, 1) as GPUBuffer & { destroyed: boolean };
  pool.release(second);
  pool.release(other);

  assert.equal(other.destroyed, true);
  assert.equal(pool.cachedByteLength, 8);
  await pool.dispose();
});

test('GPU buffer pool exposes allocation, reuse and peak lease accounting', () => {
  const device = {
    createBuffer({ size, usage }: { size: number; usage: number }) {
      return createBufferMock(size, usage);
    },
  } as unknown as GPUDevice;
  const pool = new GpuBufferPool(device, 128 * 1024 * 1024, 4, true);
  const first = pool.acquire(8, 1);
  const second = pool.acquire(12, 1);

  assert.equal(pool.acquireCount, 2);
  assert.equal(pool.createdCount, 2);
  assert.equal(pool.reuseCount, 0);
  assert.equal(pool.leasedByteLength, 20);
  assert.equal(pool.peakLeasedByteLength, 20);

  pool.release(first);
  pool.release(second);
  const reused = pool.acquire(8, 1);

  assert.equal(reused, first);
  assert.equal(pool.acquireCount, 3);
  assert.equal(pool.createdCount, 2);
  assert.equal(pool.reuseCount, 1);
  assert.equal(pool.leasedByteLength, 8);

  pool.release(reused);
  assert.equal(pool.leasedByteLength, 0);
  assert.equal(pool.peakLeasedByteLength, 20);
});
