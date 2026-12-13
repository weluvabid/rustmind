import assert from 'node:assert/strict';
import test from 'node:test';
import { GpuTensor } from '../../src/backends/webgpu/gpu-tensor.js';

function fakeBuffer(size: number): GPUBuffer {
  return { size } as GPUBuffer;
}

test('GPU tensor validates shape and backend ownership', () => {
  const owner = {};
  const tensor = new GpuTensor(fakeBuffer(16), [2, 2], owner, async () => undefined);

  assert.equal(tensor.size, 4);
  assert.deepEqual(tensor.shape, [2, 2]);
  assert.throws(() => tensor.assertUsable({}), /different WebGPU backend/);
});

test('GPU tensor cannot be disposed while a command batch retains it', async () => {
  let releases = 0;
  const owner = {};
  const tensor = new GpuTensor(fakeBuffer(16), [4], owner, async () => {
    releases += 1;
  });

  tensor.retainForBatch(owner);
  await assert.rejects(tensor.dispose(), /uncommitted command batch/);
  assert.equal(releases, 0);

  tensor.releaseFromBatch();
  await tensor.dispose();
  await tensor.dispose();

  assert.equal(releases, 1);
  assert.equal(tensor.isDisposed, true);
  assert.throws(() => tensor.assertUsable(owner), /disposed/);
});

test('GPU tensor rejects invalid dimensions and undersized buffers', () => {
  const owner = {};
  assert.throws(
    () => new GpuTensor(fakeBuffer(16), [2, 0], owner, async () => undefined),
    /positive safe integers/,
  );
  assert.throws(
    () => new GpuTensor(fakeBuffer(8), [4], owner, async () => undefined),
    /exceeds its buffer capacity/,
  );
});
