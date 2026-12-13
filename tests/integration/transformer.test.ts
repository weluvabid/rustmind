import assert from 'node:assert/strict';
import test from 'node:test';
import { Transformer } from '../../src/nn/transformer.js';
import { Tensor, crossEntropy, type AsyncMathBackend } from '../../src/tensor/tensor.js';
import { TokenDataset } from '../../src/dataset/token-dataset.js';
import { Trainer } from '../../src/training/trainer.js';
import { Generator } from '../../src/inference/generator.js';
import { encodeCheckpoint, decodeCheckpoint, restoreCheckpoint } from '../../src/persistence/checkpoint.js';

const cpuAsyncBackend: AsyncMathBackend = {
  async matmul(left, right, rows, inner, columns) {
    return new Tensor(left, [rows, inner]).matmul(new Tensor(right, [inner, columns])).data;
  },
  async batchedMatmul(left, right, batchCount, rows, inner, columns) {
    const output = new Float32Array(batchCount * rows * columns);
    const leftSize = rows * inner;
    const rightSize = inner * columns;
    const outputSize = rows * columns;
    for (let batch = 0; batch < batchCount; batch += 1) {
      const result = new Tensor(left.subarray(batch * leftSize, (batch + 1) * leftSize), [
        rows,
        inner,
      ]).matmul(new Tensor(right.subarray(batch * rightSize, (batch + 1) * rightSize), [inner, columns]));
      output.set(result.data, batch * outputSize);
    }
    return output;
  },
  async batchedMatmulRightStrided(
    left,
    right,
    batchCount,
    rows,
    inner,
    columns,
    rightRowStride,
    rightBatchStride,
  ) {
    const output = new Float32Array(batchCount * rows * columns);
    for (let batch = 0; batch < batchCount; batch += 1) {
      for (let row = 0; row < rows; row += 1) {
        for (let column = 0; column < columns; column += 1) {
          let sum = 0;
          for (let index = 0; index < inner; index += 1) {
            sum +=
              left[(batch * rows + row) * inner + index]! *
              right[batch * rightBatchStride + index * rightRowStride + column]!;
          }
          output[(batch * rows + row) * columns + column] = sum;
        }
      }
    }
    return output;
  },
  async softmax(input, rows, width) {
    return new Tensor(input, [rows, width]).softmax().data;
  },
  async gelu(input) {
    return new Tensor(input, [input.length]).gelu().data;
  },
  async layerNorm(input, gamma, beta, rows, width, epsilon) {
    return new Tensor(input, [rows, width]).layerNorm(
      new Tensor(gamma, [width]),
      new Tensor(beta, [width]),
      epsilon,
    ).data;
  },
};

const tinyConfig = {
  vocabSize: 260,
  dModel: 8,
  numLayers: 1,
  numHeads: 2,
  contextLength: 16,
  ffnDim: 16,
  layerNormEpsilon: 1e-5,
};

test('causal attention prevents future tokens from changing earlier logits', () => {
  const model = new Transformer(tinyConfig, 42);
  const first = model.forward(Int32Array.of(256, 97, 98), { batchSize: 1, sequenceLength: 3 });
  const second = model.forward(Int32Array.of(256, 97, 99), { batchSize: 1, sequenceLength: 3 });

  const vocabularySize = tinyConfig.vocabSize;

  for (let token = 0; token < 2; token += 1) {
    for (let vocabulary = 0; vocabulary < vocabularySize; vocabulary += 1) {
      assert.ok(
        Math.abs(
          first.data[token * vocabularySize + vocabulary]! -
            second.data[token * vocabularySize + vocabulary]!,
        ) < 1e-5,
      );
    }
  }
});

test('tiny Transformer trains, generates and restores a checkpoint', async () => {
  const model = new Transformer(tinyConfig, 7);
  const dataset = new TokenDataset([
    'A Future is a value representing an asynchronous computation.',
    'Poll::Pending means the future is not ready yet.',
    'A Waker notifies an executor that a task may make progress.',
  ]);
  const trainer = new Trainer(model, {
    batchSize: 2,
    sequenceLength: 8,
    optimizer: { learningRate: 0.01, weightDecay: 0, maxGradientNorm: 1 },
    seed: 11,
  });
  const batch = dataset.sampleBatch(2, 8, trainer.random);
  const losses: number[] = [];

  for (let step = 0; step < 8; step += 1) {
    losses.push(trainer.trainBatch(batch).loss);
  }

  assert.ok(losses[losses.length - 1]! < losses[0]!);

  const bytes = encodeCheckpoint(model, trainer);
  const decoded = decodeCheckpoint(bytes);
  const restoredModel = new Transformer(tinyConfig, 999);
  const restoredTrainer = new Trainer(restoredModel, {
    batchSize: 2,
    sequenceLength: 8,
    optimizer: { learningRate: 0.01, weightDecay: 0, maxGradientNorm: 1 },
    seed: 22,
  });
  restoreCheckpoint(decoded, restoredModel, restoredTrainer);

  assert.equal(restoredTrainer.getState().step, trainer.getState().step);
  assert.deepEqual([...restoredModel.parameters[0]!.tensor.data], [...model.parameters[0]!.tensor.data]);

  const generator = new Generator(restoredModel);
  const generated = generator.generate('A Future', {
    maxNewTokens: 4,
    temperature: 0,
  });
  assert.equal(generated.generatedTokens, 4);
  assert.ok(generated.text.startsWith('A Future'));
});

test('evaluation does not perturb the training sampler sequence', () => {
  const model = new Transformer(tinyConfig, 123);
  const trainer = new Trainer(model, {
    batchSize: 1,
    sequenceLength: 4,
    optimizer: { learningRate: 0.001, weightDecay: 0 },
    seed: 77,
  });
  const dataset = new TokenDataset(['A future can return Pending until it is ready.']);
  const before = trainer.getState().randomState;

  trainer.evaluate(dataset, 2);

  assert.equal(trainer.getState().randomState, before);
});

test('training loop yields and stops at an abort boundary without retaining all step results', async () => {
  const model = new Transformer(tinyConfig, 321);
  const trainer = new Trainer(model, {
    batchSize: 1,
    sequenceLength: 4,
    optimizer: { learningRate: 0.001, weightDecay: 0 },
    seed: 55,
  });
  const dataset = new TokenDataset(['A Future is polled by an executor.']);
  const controller = new AbortController();
  let callbacks = 0;
  const result = await trainer.train(dataset, 20, {
    signal: controller.signal,
    onStep: () => {
      callbacks += 1;
      if (callbacks === 2) {
        controller.abort();
      }
    },
  });

  assert.equal(result.completedSteps, 2);
  assert.equal(result.stopped, true);
  assert.equal(result.lastStep?.step, 2);
});

test('Transformer parameter gradients agree with finite differences across the model', () => {
  const model = new Transformer(tinyConfig, 123);
  const tokens = Int32Array.of(256, 97, 98);
  const targets = Int32Array.of(97, 98, 99);
  const loss = (trackGradients: boolean): number => {
    const logits = model.forward(tokens, {
      batchSize: 1,
      sequenceLength: tokens.length,
      trackGradients,
    });
    return crossEntropy(logits, targets).data[0]!;
  };

  const trainingLoss = model.forward(tokens, {
    batchSize: 1,
    sequenceLength: tokens.length,
  });
  crossEntropy(trainingLoss, targets).backward();

  for (const parameter of model.parameters) {
    assert.ok(parameter.tensor.grad, `Missing gradient for ${parameter.name}`);
    assert.ok([...parameter.tensor.grad].every(Number.isFinite), `Non-finite gradient in ${parameter.name}`);
  }

  const checks = [
    'token_embedding.weight',
    'position_embedding.weight',
    'blocks.0.qkv.weight',
    'blocks.0.attention_output.weight',
    'blocks.0.ffn_out.weight',
  ];
  const epsilon = 1e-3;

  for (const name of checks) {
    const parameter = model.parameters.find((entry) => entry.name === name);
    assert.ok(parameter, `Missing parameter ${name}`);
    // Position zero is close to a LayerNorm-sensitive point for this seed;
    // use a neighboring coordinate to keep Float32 finite-difference noise low.
    const index = name === 'position_embedding.weight' ? 1 : 0;
    const original = parameter.tensor.data[index]!;
    parameter.tensor.data[index] = original + epsilon;
    const plus = loss(false);
    parameter.tensor.data[index] = original - epsilon;
    const minus = loss(false);
    parameter.tensor.data[index] = original;

    const numerical = (plus - minus) / (2 * epsilon);
    const analytical = parameter.tensor.grad![index]!;
    assert.ok(
      Math.abs(analytical - numerical) <= 2e-3,
      `${name}[${index}] gradient mismatch: analytic=${analytical}, numerical=${numerical}`,
    );
  }
});

test('fixed-batch training overfits a tiny sample and lowers measured loss', () => {
  const model = new Transformer(tinyConfig, 7);
  const dataset = new TokenDataset(['Rust futures use Future, Poll, Context and Waker.']);
  const trainer = new Trainer(model, {
    batchSize: 1,
    sequenceLength: 8,
    optimizer: { learningRate: 0.01, weightDecay: 0, maxGradientNorm: 1 },
    seed: 11,
  });
  const batch = dataset.sampleBatch(1, 8, trainer.random);
  const evaluateFixedBatch = (): number =>
    crossEntropy(
      model.forward(batch.inputs, {
        batchSize: batch.batchSize,
        sequenceLength: batch.sequenceLength,
        trackGradients: false,
      }),
      batch.targets,
    ).data[0]!;
  const initialLoss = evaluateFixedBatch();

  for (let step = 0; step < 50; step += 1) {
    const result = trainer.trainBatch(batch);
    assert.ok(Number.isFinite(result.loss));
    assert.ok(Number.isFinite(result.gradientNorm));
  }

  const finalLoss = evaluateFixedBatch();
  assert.ok(finalLoss < initialLoss * 0.5, `Expected overfit loss ${finalLoss} < ${initialLoss * 0.5}`);
});

test('checkpoint resume reproduces uninterrupted training exactly', async () => {
  const documents = [
    'A Future is polled by an executor.',
    'Poll::Pending requires a wake notification.',
    'A Waker notifies the executor that a task may progress.',
  ];
  const dataset = new TokenDataset(documents);
  const optimizer = { learningRate: 0.003, weightDecay: 0, maxGradientNorm: 1 };
  const uninterruptedModel = new Transformer(tinyConfig, 81);
  const uninterruptedTrainer = new Trainer(uninterruptedModel, {
    batchSize: 1,
    sequenceLength: 6,
    optimizer,
    seed: 91,
  });

  await uninterruptedTrainer.train(dataset, 3);
  const checkpoint = decodeCheckpoint(encodeCheckpoint(uninterruptedModel, uninterruptedTrainer));

  const resumedModel = new Transformer(tinyConfig, 999);
  const resumedTrainer = new Trainer(resumedModel, {
    batchSize: 1,
    sequenceLength: 6,
    optimizer,
    seed: 1234,
  });
  restoreCheckpoint(checkpoint, resumedModel, resumedTrainer);

  await Promise.all([uninterruptedTrainer.train(dataset, 5), resumedTrainer.train(dataset, 5)]);

  assert.equal(resumedTrainer.getState().step, uninterruptedTrainer.getState().step);
  assert.deepEqual(resumedTrainer.getState(), uninterruptedTrainer.getState());

  for (let parameterIndex = 0; parameterIndex < uninterruptedModel.parameters.length; parameterIndex += 1) {
    assert.deepEqual(
      resumedModel.parameters[parameterIndex]!.tensor.data,
      uninterruptedModel.parameters[parameterIndex]!.tensor.data,
      `Parameter mismatch: ${uninterruptedModel.parameters[parameterIndex]!.name}`,
    );
  }
});

test('incremental KV cache logits match full-context reference at every position', () => {
  const model = new Transformer({ ...tinyConfig, contextLength: 8 }, 2026);
  const tokens = Int32Array.of(256, 82, 117, 115, 116, 32, 97, 115);
  const cache = model.createKVCache();

  for (let position = 0; position < tokens.length; position += 1) {
    const cachedLogits = model.forwardTokenWithCache(tokens[position]!, cache);
    const prefix = tokens.slice(0, position + 1);
    const reference = model.forward(prefix, {
      batchSize: 1,
      sequenceLength: prefix.length,
      trackGradients: false,
    });
    const vocabularySize = tinyConfig.vocabSize;
    const offset = (prefix.length - 1) * vocabularySize;

    assert.equal(cache.length, position + 1);
    assert.ok(cache.capacity >= cache.length);
    assert.equal(
      cache.layers[0]!.key.length,
      tinyConfig.numHeads * (tinyConfig.dModel / tinyConfig.numHeads) * cache.capacity,
    );
    assert.equal(cache.layers[0]!.value.length, cache.layers[0]!.key.length);
    for (let vocabulary = 0; vocabulary < vocabularySize; vocabulary += 1) {
      const difference = Math.abs(cachedLogits.data[vocabulary]! - reference.data[offset + vocabulary]!);
      assert.ok(
        difference <= 2e-5,
        `position=${position}, vocabulary=${vocabulary}, difference=${difference}`,
      );
    }
  }

  assert.throws(() => model.forwardTokenWithCache(97, cache), /Invalid or full Transformer KV cache/);
  assert.equal(cache.length, tokens.length);
});

test('KV cache grows geometrically without repacking on every token', () => {
  const config = { ...tinyConfig, contextLength: 64 };
  const model = new Transformer(config, 20261130);
  const cache = model.createKVCache();

  for (let position = 0; position < 40; position += 1) {
    const token = position === 0 ? 256 : 65 + (position % 26);
    const cachedLogits = model.forwardTokenWithCache(token, cache);
    const prefix = Int32Array.from(
      Array.from({ length: position + 1 }, (_, index) => (index === 0 ? 256 : 65 + (index % 26))),
    );
    const reference = model.forward(prefix, {
      batchSize: 1,
      sequenceLength: prefix.length,
      trackGradients: false,
    });
    const offset = (prefix.length - 1) * config.vocabSize;

    assert.equal(cache.length, position + 1);
    assert.ok(cache.capacity >= cache.length);
    assert.ok(
      cache.capacity === 8 || cache.capacity === 16 || cache.capacity === 32 || cache.capacity === 64,
    );
    for (let index = 0; index < config.vocabSize; index += 1) {
      assert.ok(Math.abs(cachedLogits.data[index]! - reference.data[offset + index]!) < 2e-5);
    }
  }
  assert.equal(cache.capacity, 64);
});

test('batched async KV prefill matches full-context logits and seeds incremental decoding', async () => {
  const model = new Transformer({ ...tinyConfig, contextLength: 8 }, 20261129);
  const prompt = Int32Array.of(256, 82, 117, 115, 116, 32);
  const cache = model.createKVCache();
  const prefetched = await model.prefillKVCacheAsync(prompt, cache, cpuAsyncBackend);
  const reference = model.forward(prompt, {
    batchSize: 1,
    sequenceLength: prompt.length,
    trackGradients: false,
  });
  const vocabularySize = tinyConfig.vocabSize;
  const finalOffset = (prompt.length - 1) * vocabularySize;

  assert.deepEqual(prefetched.shape, [1, 1, vocabularySize]);
  assert.equal(cache.length, prompt.length);
  for (let index = 0; index < vocabularySize; index += 1) {
    assert.ok(Math.abs(prefetched.data[index]! - reference.data[finalOffset + index]!) <= 2e-5);
  }

  const nextToken = 97;
  const incremental = await model.forwardTokenWithCacheAsync(nextToken, cache, cpuAsyncBackend);
  const extended = Int32Array.from([...prompt, nextToken]);
  const full = await model.forwardAsync(
    extended,
    {
      batchSize: 1,
      sequenceLength: extended.length,
      trackGradients: false,
    },
    cpuAsyncBackend,
  );
  const offset = (extended.length - 1) * vocabularySize;

  assert.equal(cache.length, extended.length);
  for (let index = 0; index < vocabularySize; index += 1) {
    assert.ok(Math.abs(incremental.data[index]! - full.data[offset + index]!) <= 2e-5);
  }

  await assert.rejects(model.prefillKVCacheAsync(prompt, cache, cpuAsyncBackend), /requires an empty cache/);

  const failedCache = model.createKVCache();
  const failingBackend: AsyncMathBackend = {
    ...cpuAsyncBackend,
    async matmul() {
      throw new Error('injected backend failure');
    },
  };
  await assert.rejects(
    model.prefillKVCacheAsync(prompt, failedCache, failingBackend),
    /injected backend failure/,
  );
  assert.equal(failedCache.length, 0);
  assert.ok(failedCache.layers.every((layer) => layer.key.length === 0 && layer.value.length === 0));
});

test('async KV cache preserves strided storage while growing across capacity boundaries', async () => {
  const config = { ...tinyConfig, contextLength: 32 };
  const model = new Transformer(config, 20261131);
  const tokens = Int32Array.from(
    Array.from({ length: 20 }, (_, index) => (index === 0 ? 256 : 65 + (index % 26))),
  );
  const cache = model.createKVCache();
  let cached = await model.prefillKVCacheAsync(tokens.slice(0, 6), cache, cpuAsyncBackend);

  for (let length = 7; length <= tokens.length; length += 1) {
    cached = await model.forwardTokenWithCacheAsync(tokens[length - 1]!, cache, cpuAsyncBackend);
    const full = await model.forwardAsync(
      tokens.slice(0, length),
      {
        batchSize: 1,
        sequenceLength: length,
        trackGradients: false,
      },
      cpuAsyncBackend,
    );
    const offset = (length - 1) * config.vocabSize;
    assert.equal(cache.length, length);
    assert.equal(cache.capacity, length <= 8 ? 8 : length <= 16 ? 16 : 32);
    for (let index = 0; index < config.vocabSize; index += 1) {
      assert.ok(Math.abs(cached.data[index]! - full.data[offset + index]!) < 2e-5);
    }
  }
});

test('cached generation matches reference generation across context-window rollover', () => {
  const model = new Transformer({ ...tinyConfig, contextLength: 8 }, 20261129);
  const generator = new Generator(model);
  const options = {
    maxNewTokens: 6,
    temperature: 0,
    stopAtEos: false,
    seed: 73,
  };
  const prompt = 'A prompt longer than the context window';

  const reference = generator.generate(prompt, options);
  const cached = generator.generateCached(prompt, options);

  assert.deepEqual(cached.tokenIds, reference.tokenIds);
  assert.equal(cached.generatedTokens, reference.generatedTokens);
  assert.equal(cached.text, reference.text);
});
