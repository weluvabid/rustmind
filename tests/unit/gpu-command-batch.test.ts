import assert from 'node:assert/strict';
import test from 'node:test';
import { GpuBufferPool } from '../../src/backends/webgpu/buffer-pool.js';
import { WebGPUCommandBatch } from '../../src/backends/webgpu/command-batch.js';

function deferred<T>(): { promise: Promise<T>; resolve(value: T): void } {
  let resolve!: (value: T) => void;
  const promise = new Promise<T>((done) => {
    resolve = done;
  });
  return { promise, resolve };
}

function createBatch(queueCompletion: Promise<void>, onClose: () => void): WebGPUCommandBatch {
  const device = {
    queue: {
      onSubmittedWorkDone: () => queueCompletion,
    },
    createCommandEncoder: () => ({ finish: () => ({}) }),
  } as unknown as GPUDevice;
  const pool = new GpuBufferPool(device);
  return new WebGPUCommandBatch(
    device,
    pool,
    {},
    async () => ({}) as GPUComputePipeline,
    async () => undefined,
    () => undefined,
    () => undefined,
    () => undefined,
    onClose,
  );
}

test('command batch disposal waits for submitted GPU work before unregistering the batch', async () => {
  const completion = deferred<void>();
  let closeCount = 0;
  const batch = createBatch(completion.promise, () => {
    closeCount += 1;
  });

  batch.commit();
  let disposed = false;
  const dispose = batch.dispose().then(() => {
    disposed = true;
  });
  await Promise.resolve();

  assert.equal(disposed, false);
  assert.equal(closeCount, 0);
  completion.resolve();
  await dispose;

  assert.equal(disposed, true);
  assert.equal(closeCount, 1);
});

test('aborting a command batch waits for queued uploads before unregistering it', async () => {
  const completion = deferred<void>();
  let closeCount = 0;
  const batch = createBatch(completion.promise, () => {
    closeCount += 1;
  });

  let disposed = false;
  const dispose = batch.dispose().then(() => {
    disposed = true;
  });
  await Promise.resolve();

  assert.equal(disposed, false);
  assert.equal(closeCount, 0);
  completion.resolve();
  await dispose;

  assert.equal(disposed, true);
  assert.equal(closeCount, 1);
});
