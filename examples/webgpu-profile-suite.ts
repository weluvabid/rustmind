import { WebGPUBackend, type WebGPUProfileEvent } from '../src/backends/webgpu/webgpu-backend.js';
import { Transformer } from '../src/nn/transformer.js';
import type { ModelConfig } from '../src/core/config.js';
import { Random } from '../src/core/random.js';
import { TokenDataset } from '../src/dataset/token-dataset.js';
import { Generator } from '../src/inference/generator.js';
import { WebGPUResidentDecoder } from '../src/inference/webgpu-resident.js';
import { AdamW, type AdamWBackend } from '../src/optim/adamw.js';
import { crossEntropy, type AsyncMathBackend } from '../src/tensor/tensor.js';
import { sampleNextToken } from '../src/inference/sampler.js';
import { Trainer } from '../src/training/trainer.js';
import type {
  GpuAdamWDeviceEntry,
  GpuAdamWDeviceOptions,
  GpuTrainingBackend,
} from '../src/backends/webgpu/autograd.js';

const SEED = 20261129;
const WARMUPS = 3;
const SAMPLES = 20;
const VOCAB_SIZE = 260;
const CONTEXT_LENGTH = 512;
const BASE_CONFIG: ModelConfig = {
  vocabSize: VOCAB_SIZE,
  dModel: 32,
  numLayers: 2,
  numHeads: 4,
  contextLength: CONTEXT_LENGTH,
  ffnDim: 128,
  layerNormEpsilon: 1e-5,
};
const MODEL_PROFILES: readonly { id: string; config: ModelConfig }[] = [
  { id: 'small', config: BASE_CONFIG },
  { id: 'medium', config: { ...BASE_CONFIG, dModel: 64, numLayers: 4, ffnDim: 256 } },
  { id: 'large', config: { ...BASE_CONFIG, dModel: 128, numLayers: 6, ffnDim: 512 } },
];

const TRAINING_BATCH_PROFILES = [1, 2, 4, 8].map((batchSize) => ({
  id: `training-batch-b${batchSize}-s64`,
  batchSize,
  sequenceLength: 64,
}));
const TRAINING_SEQUENCE_PROFILES = [16, 64, 128, 256].map((sequenceLength) => ({
  id: `training-sequence-b1-s${sequenceLength}`,
  batchSize: 1,
  sequenceLength,
}));
const PROFILE_IDS = [
  ...[16, 64, 128, 256].map((tokens) => `sequence-${tokens}`),
  ...MODEL_PROFILES.map((profile) => `model-${profile.id}`),
  ...TRAINING_BATCH_PROFILES.map((profile) => profile.id),
  ...TRAINING_SEQUENCE_PROFILES.map((profile) => profile.id),
  ...MODEL_PROFILES.slice(1).map((profile) => `training-model-${profile.id}`),
  ...MODEL_PROFILES.map((profile) => `device-training-${profile.id}`),
] as const;

export interface WebGPUProfileProgress {
  readonly profile: string;
  readonly completedProfiles: number;
  readonly totalProfiles: number;
  readonly status: 'running' | 'complete' | 'failed';
  readonly error?: string;
}

interface Distribution {
  readonly samples: number;
  readonly minMilliseconds: number;
  readonly maxMilliseconds: number;
  readonly meanMilliseconds: number;
  readonly medianMilliseconds: number;
  readonly p95Milliseconds: number;
  readonly standardDeviationMilliseconds: number;
}
interface Aggregate {
  calls: number;
  bytes: number;
  totalMilliseconds: number;
  readonly durations: number[];
}

function aggregate(): Aggregate {
  return { calls: 0, bytes: 0, totalMilliseconds: 0, durations: [] };
}
function pushBounded(values: number[], value: number, limit: number, seen: number): void {
  if (values.length < limit) {
    values.push(value);
    return;
  }
  const random = (Math.imul(seen, 1_664_525) + 1_013_904_223) >>> 0;
  const slot = Math.floor((random / 0x1_0000_0000) * seen);
  if (slot < limit) values[slot] = value;
}
function summarize(values: readonly number[]): Distribution {
  if (values.length === 0)
    return {
      samples: 0,
      minMilliseconds: 0,
      maxMilliseconds: 0,
      meanMilliseconds: 0,
      medianMilliseconds: 0,
      p95Milliseconds: 0,
      standardDeviationMilliseconds: 0,
    };
  const sorted = [...values].sort((a, b) => a - b);
  const mean = values.reduce((sum, value) => sum + value, 0) / values.length;
  const variance = values.reduce((sum, value) => sum + (value - mean) ** 2, 0) / values.length;
  const quantile = (q: number) => sorted[Math.min(sorted.length - 1, Math.ceil(q * sorted.length) - 1)]!;
  return {
    samples: values.length,
    minMilliseconds: sorted[0]!,
    maxMilliseconds: sorted[sorted.length - 1]!,
    meanMilliseconds: mean,
    medianMilliseconds: quantile(0.5),
    p95Milliseconds: quantile(0.95),
    standardDeviationMilliseconds: Math.sqrt(variance),
  };
}
function bytes(values: Float32Array): number {
  return values.byteLength;
}

class EventCollector {
  private readonly groups = new Map<string, Aggregate>();
  private phase = 'unassigned';
  setPhase(phase: string): void {
    this.phase = phase;
  }
  private totalUploadBytes = 0;
  private uploadCalls = 0;
  private uploadHostMilliseconds = 0;
  private totalReadbackBytes = 0;
  private totalQueueSubmitDuration = 0;
  private queueSubmissions = 0;
  private mapWaitMilliseconds = 0;
  private mapWaitCalls = 0;
  private readbackCopyMilliseconds = 0;
  private readbackCopyCalls = 0;
  private pipelineCreationMilliseconds = 0;
  private pipelineCreations = 0;
  private bufferAcquires = 0;
  private bufferReuses = 0;
  private bufferReleases = 0;

  onEvent = (event: WebGPUProfileEvent): void => {
    const key = `${this.phase}:${event.kind}:${event.label}`;
    const group = this.groups.get(key) ?? aggregate();
    group.calls += 1;
    group.bytes += event.bytes ?? 0;
    group.totalMilliseconds += event.durationMilliseconds;
    pushBounded(group.durations, event.durationMilliseconds, 128, group.calls);
    this.groups.set(key, group);
    if (event.kind === 'upload') {
      this.totalUploadBytes += event.bytes ?? 0;
      this.uploadCalls += 1;
      this.uploadHostMilliseconds += event.durationMilliseconds;
    }
    if (event.kind === 'readback-copy') {
      this.totalReadbackBytes += event.bytes ?? 0;
      this.readbackCopyMilliseconds += event.durationMilliseconds;
      this.readbackCopyCalls += 1;
    }
    if (event.kind === 'queue-submit') {
      this.totalQueueSubmitDuration += event.durationMilliseconds;
      this.queueSubmissions += 1;
    }
    if (event.kind === 'map-wait') {
      this.mapWaitMilliseconds += event.durationMilliseconds;
      this.mapWaitCalls += 1;
    }
    if (event.kind === 'pipeline-create') {
      this.pipelineCreationMilliseconds += event.durationMilliseconds;
      this.pipelineCreations += 1;
    }
    if (event.kind === 'buffer-acquire') {
      this.bufferAcquires += 1;
      if (event.reused) this.bufferReuses += 1;
    }
    if (event.kind === 'buffer-release') this.bufferReleases += 1;
  };

  reset(): void {
    this.phase = 'unassigned';
    this.groups.clear();
    this.totalUploadBytes = 0;
    this.uploadCalls = 0;
    this.uploadHostMilliseconds = 0;
    this.totalReadbackBytes = 0;
    this.totalQueueSubmitDuration = 0;
    this.queueSubmissions = 0;
    this.mapWaitMilliseconds = 0;
    this.mapWaitCalls = 0;
    this.readbackCopyMilliseconds = 0;
    this.readbackCopyCalls = 0;
    this.pipelineCreationMilliseconds = 0;
    this.pipelineCreations = 0;
    this.bufferAcquires = 0;
    this.bufferReuses = 0;
    this.bufferReleases = 0;
  }
  report() {
    return {
      totals: {
        uploadBytes: this.totalUploadBytes,
        uploadCalls: this.uploadCalls,
        uploadHostMilliseconds: this.uploadHostMilliseconds,
        readbackBytes: this.totalReadbackBytes,
        queueSubmissions: this.queueSubmissions,
        queueSubmitHostMilliseconds: this.totalQueueSubmitDuration,
        readbackCopies: this.readbackCopyCalls,
        readbackCopyHostMilliseconds: this.readbackCopyMilliseconds,
        mapWaitCalls: this.mapWaitCalls,
        mapWaitMilliseconds: this.mapWaitMilliseconds,
        pipelineCreations: this.pipelineCreations,
        pipelineCreationMilliseconds: this.pipelineCreationMilliseconds,
        bufferAcquires: this.bufferAcquires,
        bufferReuses: this.bufferReuses,
        bufferReleases: this.bufferReleases,
        gpuTimestampSamples: [...this.groups.entries()]
          .filter(([key]) => key.includes(':gpu-timestamp:'))
          .reduce((sum, [, value]) => sum + value.calls, 0),
        gpuExecutionMilliseconds: [...this.groups.entries()]
          .filter(([key]) => key.includes(':gpu-timestamp:'))
          .reduce((sum, [, value]) => sum + value.totalMilliseconds, 0),
      },
      byKindAndLabel: Object.fromEntries(
        [...this.groups].map(([key, value]) => [
          key,
          {
            calls: value.calls,
            bytes: value.bytes,
            totalHostMilliseconds: value.totalMilliseconds,
            meanHostMilliseconds: value.calls ? value.totalMilliseconds / value.calls : 0,
            durationSample: summarize(value.durations),
          },
        ]),
      ),
    };
  }
}

class ProfiledBackend implements AsyncMathBackend, AdamWBackend, GpuTrainingBackend {
  // The legacy array-based stepWebGPU path used by profileTraining keeps moments on the host.
  get optimizerStateLocation(): 'host' {
    return 'host';
  }
  private readonly operations = new Map<
    string,
    {
      calls: number;
      inputBytes: number;
      outputBytes: number;
      durations: number[];
      shapes: Map<string, number>;
    }
  >();
  constructor(private readonly inner: WebGPUBackend) {}
  reset(): void {
    this.operations.clear();
  }
  createGpuTensor(data: Float32Array, shape: readonly number[], label?: string) {
    return this.inner.createGpuTensor(data, shape, label);
  }
  createCommandBatch() {
    return this.inner.createCommandBatch();
  }
  readGpuTensor(tensor: Parameters<WebGPUBackend['readGpuTensor']>[0]) {
    return this.inner.readGpuTensor(tensor);
  }
  private shape(name: string, shape: string): void {
    const item = this.operations.get(name) ?? {
      calls: 0,
      inputBytes: 0,
      outputBytes: 0,
      durations: [],
      shapes: new Map<string, number>(),
    };
    item.shapes.set(shape, (item.shapes.get(shape) ?? 0) + 1);
    this.operations.set(name, item);
  }
  report() {
    return Object.fromEntries(
      [...this.operations].map(([name, item]) => [
        name,
        {
          calls: item.calls,
          inputBytes: item.inputBytes,
          outputBytes: item.outputBytes,
          shapeHistogram: Object.fromEntries(item.shapes),
          ...summarize(item.durations),
        },
      ]),
    );
  }
  private async measure<T>(
    name: string,
    inputBytes: number,
    run: () => Promise<T>,
    outputBytes: (value: T) => number,
  ): Promise<T> {
    const start = performance.now();
    try {
      const result = await run();
      const item = this.operations.get(name) ?? {
        calls: 0,
        inputBytes: 0,
        outputBytes: 0,
        durations: [],
        shapes: new Map<string, number>(),
      };
      item.calls += 1;
      item.inputBytes += inputBytes;
      item.outputBytes += outputBytes(result);
      pushBounded(item.durations, performance.now() - start, 4096, item.calls);
      this.operations.set(name, item);
      return result;
    } catch (error) {
      const item = this.operations.get(name) ?? {
        calls: 0,
        inputBytes: 0,
        outputBytes: 0,
        durations: [],
        shapes: new Map<string, number>(),
      };
      item.calls += 1;
      item.inputBytes += inputBytes;
      pushBounded(item.durations, performance.now() - start, 4096, item.calls);
      this.operations.set(name, item);
      throw error;
    }
  }
  matmul(a: Float32Array, b: Float32Array, r: number, k: number, c: number) {
    this.shape('matmul', `${r}x${k}*${k}x${c}`);
    return this.measure('matmul', bytes(a) + bytes(b), () => this.inner.matmul(a, b, r, k, c), bytes);
  }
  batchedMatmul(a: Float32Array, b: Float32Array, n: number, r: number, k: number, c: number) {
    this.shape('batchedMatmul', `b${n}:${r}x${k}*${k}x${c}`);
    return this.measure(
      'batchedMatmul',
      bytes(a) + bytes(b),
      () => this.inner.batchedMatmul(a, b, n, r, k, c),
      bytes,
    );
  }
  batchedMatmulRightStrided(
    a: Float32Array,
    b: Float32Array,
    n: number,
    r: number,
    k: number,
    c: number,
    rowStride: number,
    batchStride: number,
  ) {
    this.shape('batchedMatmulRightStrided', `b${n}:${r}x${k}*${k}x${c}:rs${rowStride}:bs${batchStride}`);
    return this.measure(
      'batchedMatmulRightStrided',
      bytes(a) + bytes(b),
      () => this.inner.batchedMatmulRightStrided(a, b, n, r, k, c, rowStride, batchStride),
      bytes,
    );
  }
  softmax(a: Float32Array, r: number, w: number) {
    this.shape('softmax', `${r}x${w}`);
    return this.measure('softmax', bytes(a), () => this.inner.softmax(a, r, w), bytes);
  }
  gelu(a: Float32Array) {
    this.shape('gelu', `n=${a.length}`);
    return this.measure('gelu', bytes(a), () => this.inner.gelu(a), bytes);
  }
  layerNorm(a: Float32Array, g: Float32Array, b: Float32Array, r: number, w: number, e?: number) {
    this.shape('layerNorm', `${r}x${w}`);
    return this.measure(
      'layerNorm',
      bytes(a) + bytes(g) + bytes(b),
      () => this.inner.layerNorm(a, g, b, r, w, e),
      bytes,
    );
  }
  adamw(
    p: Float32Array,
    g: Float32Array,
    m: Float32Array,
    v: Float32Array,
    options: Parameters<AdamWBackend['adamw']>[4],
  ) {
    this.shape('adamw', `n=${p.length}`);
    return this.measure(
      'adamw',
      bytes(p) + bytes(g) + bytes(m) + bytes(v),
      () => this.inner.adamw(p, g, m, v, options),
      (result) => bytes(result.parameters) + bytes(result.firstMoment) + bytes(result.secondMoment),
    );
  }
  adamwApply(
    p: Float32Array,
    m: Float32Array,
    v: Float32Array,
    options: Parameters<NonNullable<AdamWBackend['adamwApply']>>[3],
  ) {
    this.shape('adamwApply', `n=${p.length}`);
    return this.measure(
      'adamwApply',
      bytes(p) + bytes(m) + bytes(v),
      () => this.inner.adamwApply(p, m, v, options),
      bytes,
    );
  }
  globalGradientNormDevice(gradients: Parameters<WebGPUBackend['globalGradientNormDevice']>[0]) {
    return this.inner.globalGradientNormDevice(gradients);
  }
  adamwStepDevice(entries: readonly GpuAdamWDeviceEntry[], options: GpuAdamWDeviceOptions) {
    return this.inner.adamwStepDevice(entries, options);
  }
}

async function sample<T>(
  operation: () => Promise<T>,
  warmups = WARMUPS,
  samples = SAMPLES,
): Promise<{ distribution: Distribution; last: T }> {
  let last!: T;
  for (let index = 0; index < warmups; index += 1) last = await operation();
  const durations: number[] = [];
  for (let index = 0; index < samples; index += 1) {
    const started = performance.now();
    last = await operation();
    durations.push(performance.now() - started);
  }
  return { distribution: summarize(durations), last };
}
function makePrompt(tokenCount: number): string {
  return 'r'.repeat(Math.max(0, tokenCount - 1));
}
function topLogits(values: Float32Array, count = 5) {
  const indices = Array.from({ length: values.length }, (_, index) => index);
  indices.sort((left, right) => values[right]! - values[left]!);
  return indices.slice(0, count).map((token) => ({ token, logit: values[token]! }));
}
function sameTokens(left: Int32Array, right: Int32Array): boolean {
  if (left.length !== right.length) return false;
  for (let index = 0; index < left.length; index += 1) if (left[index] !== right[index]) return false;
  return true;
}
function modelMetadata(config: ModelConfig, model: Transformer) {
  return { ...config, parameters: model.parameterCount };
}

async function profileLatencyByPosition(
  id: string,
  model: Transformer,
  prompt: string,
  generatedTokens: number,
  backend: WebGPUBackend,
  collector: EventCollector,
  warmups = WARMUPS,
  samples = SAMPLES,
) {
  const promptIds = Int32Array.from([256, ...new TextEncoder().encode(prompt)]);
  const referenceBackend = new ProfiledBackend(backend);
  const referenceSamples = Array.from({ length: generatedTokens }, () => [] as number[]);
  const cachedSamples = Array.from({ length: generatedTokens }, () => [] as number[]);
  const runReference = async () => {
    collector.setPhase(`${id}:position-reference`);
    const random = new Random(SEED);
    const generated: number[] = [];
    const durations: number[] = [];
    const decisions: { token: number; top: ReturnType<typeof topLogits> }[] = [];
    const logitsByPosition: Float32Array[] = [];
    for (let position = 0; position < generatedTokens; position += 1) {
      const context = [...promptIds, ...generated].slice(-model.config.contextLength);
      const input = Int32Array.from(context);
      const started = performance.now();
      const logits = await model.forwardAsync(
        input,
        { batchSize: 1, sequenceLength: input.length, trackGradients: false },
        referenceBackend,
      );
      durations.push(performance.now() - started);
      const offset = (input.length - 1) * model.config.vocabSize;
      const vector = logits.data.subarray(offset, offset + model.config.vocabSize);
      const token = sampleNextToken(vector, random, { temperature: 0 });
      decisions.push({ token, top: topLogits(vector) });
      logitsByPosition.push(vector.slice());
      generated.push(token);
    }
    return { generated, durations, decisions, logits: logitsByPosition };
  };
  const runCached = async () => {
    collector.setPhase(`${id}:position-cached`);
    const random = new Random(SEED);
    const generated: number[] = [];
    const durations: number[] = [];
    const decisions: { token: number; top: ReturnType<typeof topLogits> }[] = [];
    const logitsByPosition: Float32Array[] = [];
    let resident: WebGPUResidentDecoder | undefined;
    try {
      const started = performance.now();
      resident = await WebGPUResidentDecoder.create(model, backend);
      let logits = await resident.prefill(promptIds);
      durations.push(performance.now() - started);
      for (let position = 0; position < generatedTokens; position += 1) {
        const vector = logits.subarray(logits.length - model.config.vocabSize);
        const next = sampleNextToken(vector, random, { temperature: 0 });
        decisions.push({ token: next, top: topLogits(vector) });
        logitsByPosition.push(vector.slice());
        generated.push(next);
        if (position + 1 < generatedTokens) {
          const started = performance.now();
          logits = await resident.decode(next, promptIds.length + position);
          durations.push(performance.now() - started);
        }
      }
      return { generated, durations, decisions, logits: logitsByPosition };
    } finally {
      await resident?.dispose();
    }
  };
  const mismatch = (
    reference: Awaited<ReturnType<typeof runReference>>,
    cached: Awaited<ReturnType<typeof runCached>>,
    sample: number | string,
  ) => {
    const position = reference.generated.findIndex((token, index) => token !== cached.generated[index]);
    if (position < 0) return;
    const ref = reference.decisions[position]!;
    const got = cached.decisions[position]!;
    throw new Error(
      JSON.stringify({
        kind: 'kv-cache-token-mismatch',
        profile: id,
        sample,
        position,
        referenceToken: ref.token,
        cachedToken: got.token,
        referenceTopLogits: ref.top,
        cachedTopLogits: got.top,
        referenceTopMargin: ref.top.length > 1 ? ref.top[0]!.logit - ref.top[1]!.logit : null,
        cachedTopMargin: got.top.length > 1 ? got.top[0]!.logit - got.top[1]!.logit : null,
        logitDifference: (() => {
          const referenceVector = reference.logits[position]!;
          const cachedVector = cached.logits[position]!;
          let maxAbsolute = 0;
          let maxIndex = -1;
          let sumSquared = 0;
          for (let index = 0; index < referenceVector.length; index += 1) {
            const difference = Math.abs(referenceVector[index]! - cachedVector[index]!);
            sumSquared += difference * difference;
            if (difference > maxAbsolute) {
              maxAbsolute = difference;
              maxIndex = index;
            }
          }
          return { maxAbsolute, maxIndex, rootMeanSquare: Math.sqrt(sumSquared / referenceVector.length) };
        })(),
        promptLength: promptIds.length,
        cacheLengthAtDecision: promptIds.length + position,
        seed: SEED,
      }),
    );
  };
  for (let index = 0; index < warmups; index += 1) {
    const reference = await runReference();
    const cached = await runCached();
    mismatch(reference, cached, `warmup-${index}`);
  }
  collector.reset();
  referenceBackend.reset();
  for (let index = 0; index < samples; index += 1) {
    let reference: Awaited<ReturnType<typeof runReference>>;
    let cached: Awaited<ReturnType<typeof runCached>>;
    if (index % 2 === 0) {
      reference = await runReference();
      cached = await runCached();
    } else {
      cached = await runCached();
      reference = await runReference();
    }
    for (let position = 0; position < generatedTokens; position += 1) {
      referenceSamples[position]!.push(reference.durations[position]!);
      cachedSamples[position]!.push(cached.durations[position]!);
    }
    mismatch(reference, cached, index);
  }
  return {
    samplesPerPosition: samples,
    reference: referenceSamples.map(summarize),
    cached: cachedSamples.map(summarize),
    speedupByPosition: referenceSamples.map(
      (values, index) =>
        summarize(values).medianMilliseconds / summarize(cachedSamples[index]!).medianMilliseconds,
    ),
    backendOperations: {
      reference: referenceBackend.report(),
      cached: { execution: 'GPU-resident command batch' },
    },
    backendEvents: collector.report(),
    note: 'Position 0 includes resident-weight upload and fully GPU-resident prompt prefill; subsequent cached positions measure one-token GPU-resident decode. Each cached position uses one command submission and one logits readback. Reference positions recompute the full current context.',
  };
}

async function profileInference(
  id: string,
  config: ModelConfig,
  promptTokens: number,
  generatedTokens: number,
  backend: WebGPUBackend,
  collector: EventCollector,
) {
  const model = new Transformer(config, SEED);
  const generator = new Generator(model);
  const prompt = makePrompt(promptTokens);
  const options = { maxNewTokens: generatedTokens, temperature: 0, stopAtEos: false, seed: SEED } as const;
  const cpuReferenceTimes: number[] = [];
  const cpuCachedTimes: number[] = [];
  let cpuTokensMatched = true;
  for (let index = 0; index < WARMUPS; index += 1) {
    generator.generate(prompt, options);
    generator.generateCached(prompt, options);
  }
  for (let index = 0; index < SAMPLES; index += 1) {
    let cpuReference: ReturnType<Generator['generate']>;
    let cpuCached: ReturnType<Generator['generateCached']>;
    let started = performance.now();
    if (index % 2 === 0) {
      cpuReference = generator.generate(prompt, options);
      cpuReferenceTimes.push(performance.now() - started);
      started = performance.now();
      cpuCached = generator.generateCached(prompt, options);
      cpuCachedTimes.push(performance.now() - started);
    } else {
      cpuCached = generator.generateCached(prompt, options);
      cpuCachedTimes.push(performance.now() - started);
      started = performance.now();
      cpuReference = generator.generate(prompt, options);
      cpuReferenceTimes.push(performance.now() - started);
    }
    cpuTokensMatched &&= sameTokens(cpuReference.tokenIds, cpuCached.tokenIds);
  }
  if (!cpuTokensMatched) throw new Error(`CPU generated tokens differ in inference profile ${id}`);

  const referenceBackend = new ProfiledBackend(backend);
  const cachedBackend = new ProfiledBackend(backend);
  const referenceTimes: number[] = [];
  const cachedTimes: number[] = [];
  const runReference = async (phase = `${id}:reference-generation`) => {
    collector.setPhase(phase);
    const start = performance.now();
    const result = await generator.generateWebGPU(prompt, options, referenceBackend);
    return { result, elapsed: performance.now() - start };
  };
  const runCached = async (phase = `${id}:cached-generation`) => {
    collector.setPhase(phase);
    const start = performance.now();
    const result = await generator.generateWebGPUCached(prompt, options, cachedBackend);
    return { result, elapsed: performance.now() - start };
  };
  collector.setPhase(`${id}:first-gpu-use-reference`);
  const firstReferenceStart = performance.now();
  const firstReference = await runReference(`${id}:first-gpu-use-reference`);
  const firstReferenceMilliseconds = performance.now() - firstReferenceStart;
  collector.setPhase(`${id}:first-gpu-use-cached`);
  const firstCachedStart = performance.now();
  const firstCached = await runCached(`${id}:first-gpu-use-cached`);
  const firstCachedMilliseconds = performance.now() - firstCachedStart;
  if (!sameTokens(firstReference.result.tokenIds, firstCached.result.tokenIds)) {
    throw new Error(`First-use generated tokens differ in inference profile ${id}`);
  }
  const firstUseEvents = collector.report();
  for (let i = 1; i < WARMUPS; i += 1) {
    await runReference();
    await runCached();
  }
  collector.reset();
  referenceBackend.reset();
  cachedBackend.reset();
  let matched = true;
  let firstMismatchSample: number | undefined;
  for (let i = 0; i < SAMPLES; i += 1) {
    let reference: Awaited<ReturnType<typeof runReference>>;
    let cached: Awaited<ReturnType<typeof runCached>>;
    if (i % 2 === 0) {
      reference = await runReference();
      cached = await runCached();
    } else {
      cached = await runCached();
      reference = await runReference();
    }
    const sampleMatched = sameTokens(reference.result.tokenIds, cached.result.tokenIds);
    if (!sampleMatched && firstMismatchSample === undefined) firstMismatchSample = i;
    matched &&= sampleMatched;
    referenceTimes.push(reference.elapsed);
    cachedTimes.push(cached.elapsed);
  }
  if (!matched) {
    try {
      // Re-run a single position-by-position comparison immediately. This reports
      // the first divergent token, top logits and numerical error instead of
      // discarding the evidence behind the aggregate token mismatch.
      await profileLatencyByPosition(id, model, prompt, generatedTokens, backend, collector, 0, 1);
    } catch (diagnosticError) {
      const diagnostic = diagnosticError instanceof Error ? diagnosticError.message : String(diagnosticError);
      throw new Error(
        `Generated tokens differ in inference profile ${id}; measuredSample=${firstMismatchSample}; ${diagnostic}`,
      );
    }
    throw new Error(
      JSON.stringify({
        kind: 'kv-cache-token-mismatch-not-reproduced',
        profile: id,
        measuredSample: firstMismatchSample,
        message:
          'The measured full-generation mismatch did not reproduce in the immediate position-by-position diagnostic run.',
        promptTokens,
        generatedTokens,
        seed: SEED,
      }),
    );
  }

  const promptIds = Int32Array.from([256, ...new TextEncoder().encode(prompt)]);
  const prefillBackend = new ProfiledBackend(backend);
  collector.setPhase(`${id}:prompt-prefill`);
  const prefill = await sample(async () => {
    const cache = model.createKVCache();
    await model.prefillKVCacheAsync(promptIds, cache, prefillBackend);
    return cache.length;
  });
  collector.setPhase(`${id}:resident-prefill`);
  const residentPrefill = await sample(async () => {
    const resident = await WebGPUResidentDecoder.create(model, backend);
    try {
      const started = performance.now();
      const logits = await resident.prefill(promptIds);
      return { elapsed: performance.now() - started, logitsLength: logits.length };
    } finally {
      await resident.dispose();
    }
  });
  const decodeDurations: number[] = [];
  for (let index = 0; index < WARMUPS + SAMPLES; index += 1) {
    const resident = await WebGPUResidentDecoder.create(model, backend);
    try {
      collector.setPhase(`${id}:decode-prefill`);
      await resident.prefill(promptIds);
      collector.setPhase(`${id}:single-token-decode`);
      const started = performance.now();
      await resident.decode(97, promptIds.length);
      const elapsed = performance.now() - started;
      if (index >= WARMUPS) decodeDurations.push(elapsed);
    } finally {
      await resident.dispose();
    }
  }
  const decode = summarize(decodeDurations);
  const generationBackendEvents = collector.report();
  const latencyByPosition = await profileLatencyByPosition(
    id,
    model,
    prompt,
    generatedTokens,
    backend,
    collector,
  );
  const referenceSummary = summarize(referenceTimes);
  const cachedSummary = summarize(cachedTimes);
  const promptLength = promptIds.length;
  const referenceAttentionPositions = Array.from(
    { length: generatedTokens },
    (_, index) => promptLength + index,
  );
  const referenceAttentionElements =
    referenceAttentionPositions.reduce((sum, length) => sum + length * length, 0) *
    config.numLayers *
    config.numHeads;
  const cachedAttentionElements =
    (promptLength * promptLength +
      Array.from({ length: Math.max(0, generatedTokens - 1) }, (_, index) => promptLength + index + 1).reduce(
        (sum, length) => sum + length,
        0,
      )) *
    config.numLayers *
    config.numHeads;
  const cacheBytesPerToken = 2 * config.numLayers * config.dModel * Float32Array.BYTES_PER_ELEMENT;
  const cacheFinalLength = promptLength + Math.max(0, generatedTokens - 1);
  return {
    id,
    model: modelMetadata(config, model),
    promptTokens: promptIds.length,
    generatedTokens,
    firstGpuRunForProfile: {
      referenceMilliseconds: firstReferenceMilliseconds,
      cachedMilliseconds: firstCachedMilliseconds,
      pipelineAndAllocationEvents: firstUseEvents,
    },
    cpu: {
      reference: summarize(cpuReferenceTimes),
      cached: summarize(cpuCachedTimes),
      speedup: summarize(cpuReferenceTimes).medianMilliseconds / summarize(cpuCachedTimes).medianMilliseconds,
      generatedTokensMatched: cpuTokensMatched,
    },
    webgpu: {
      reference: referenceSummary,
      cached: cachedSummary,
      speedup: referenceSummary.medianMilliseconds / cachedSummary.medianMilliseconds,
      generatedTokensMatched: matched,
    },
    reference: referenceSummary,
    cached: cachedSummary,
    speedup: referenceSummary.medianMilliseconds / cachedSummary.medianMilliseconds,
    generatedTokensMatched: matched,
    kvCache: {
      estimatedBytesAfterPrefill: cacheBytesPerToken * promptLength,
      estimatedBytesAtGenerationEnd: cacheBytesPerToken * cacheFinalLength,
      estimatedAllocatedBytes: cacheBytesPerToken * config.contextLength,
      bytesPerToken: cacheBytesPerToken,
      estimatedKWriteBytesPerGeneratedToken: cacheBytesPerToken,
      estimatedKVCopyBytesPerDecodeTokenAtEnd: 0,
      theoreticalAttentionScoreElements: {
        reference: referenceAttentionElements,
        cached: cachedAttentionElements,
        reductionRatio: referenceAttentionElements / cachedAttentionElements,
      },
      theoreticalQkvTokenPositions: {
        reference: referenceAttentionPositions.reduce((sum, length) => sum + length, 0),
        cached: promptLength + Math.max(0, generatedTokens - 1),
      },
      note: 'Active K/V bytes and allocated fixed-capacity GPU buffers are estimated separately. Incremental decode writes only the new K/V token and does not repack the cache; logical attention estimates are not hardware memory-traffic counters.',
    },
    prefill: {
      endToEnd: prefill.distribution,
      cacheLength: prefill.last,
      backendOperations: prefillBackend.report(),
    },
    gpuResidentPrefill: { endToEnd: residentPrefill.distribution, last: residentPrefill.last },
    singleTokenDecode: { endToEndDecodeMilliseconds: decode },
    latencyByGeneratedPosition: latencyByPosition,
    backendOperations: {
      reference: referenceBackend.report(),
      cached: { execution: 'GPU-resident command batches' },
    },
    backendEvents: generationBackendEvents,
    note: 'Token equality is asserted for complete generation and each per-position trace. GPU-resident prompt prefill and incremental single-token decode are measured separately.',
  };
}

async function profileTraining(
  id: string,
  config: ModelConfig,
  batchSize: number,
  sequenceLength: number,
  backend: WebGPUBackend,
  collector: EventCollector,
) {
  const source =
    'Rust futures poll a task with a context and waker. Executors schedule ready tasks and preserve ownership across suspension. '.repeat(
      40,
    );
  const dataset = new TokenDataset([source]);
  const random = new Random(SEED);
  const batch = dataset.sampleBatch(batchSize, sequenceLength, random);
  const cpuModel = new Transformer(config, SEED);
  const gpuModel = new Transformer(config, SEED);
  const cpuOptimizer = new AdamW({ learningRate: 1e-3, maxGradientNorm: 1 });
  const gpuOptimizer = new AdamW({ learningRate: 1e-3, maxGradientNorm: 1 });
  const cpuForward: number[] = [];
  const cpuBackward: number[] = [];
  const cpuUpdate: number[] = [];
  const cpuTotal: number[] = [];
  const gpuForward: number[] = [];
  const gpuBackward: number[] = [];
  const gpuUpdate: number[] = [];
  const gpuTotal: number[] = [];
  const cpuLosses: number[] = [];
  const gpuLosses: number[] = [];
  const cpuGradientNorms: number[] = [];
  const gpuGradientNorms: number[] = [];
  const profiled = new ProfiledBackend(backend);
  const cpuStep = () => {
    const totalStart = performance.now();
    cpuModel.zeroGrad();
    let start = performance.now();
    const logits = cpuModel.forward(batch.inputs, { batchSize, sequenceLength });
    cpuForward.push(performance.now() - start);
    const loss = crossEntropy(logits, batch.targets);
    if (!Number.isFinite(loss.data[0])) throw new Error(`Non-finite CPU training loss in ${id}`);
    cpuLosses.push(loss.data[0]!);
    start = performance.now();
    loss.backward();
    cpuBackward.push(performance.now() - start);
    start = performance.now();
    const update = cpuOptimizer.step(cpuModel.parameters);
    cpuUpdate.push(performance.now() - start);
    if (!Number.isFinite(update.gradientNorm)) throw new Error(`Non-finite CPU gradient norm in ${id}`);
    cpuGradientNorms.push(update.gradientNorm);
    cpuTotal.push(performance.now() - totalStart);
  };
  const gpuStep = async () => {
    const totalStart = performance.now();
    gpuModel.zeroGrad();
    let start = performance.now();
    const logits = await gpuModel.forwardAsync(batch.inputs, { batchSize, sequenceLength }, profiled);
    gpuForward.push(performance.now() - start);
    const loss = crossEntropy(logits, batch.targets);
    if (!Number.isFinite(loss.data[0])) throw new Error(`Non-finite GPU training loss in ${id}`);
    gpuLosses.push(loss.data[0]!);
    start = performance.now();
    await loss.backwardAsync();
    gpuBackward.push(performance.now() - start);
    start = performance.now();
    const update = await gpuOptimizer.stepWebGPU(gpuModel.parameters, profiled);
    gpuUpdate.push(performance.now() - start);
    if (!Number.isFinite(update.gradientNorm)) throw new Error(`Non-finite GPU gradient norm in ${id}`);
    gpuGradientNorms.push(update.gradientNorm);
    const elapsed = performance.now() - totalStart;
    gpuTotal.push(elapsed);
    return elapsed;
  };
  cpuStep();
  collector.setPhase(`${id}:first-gpu-training-step`);
  const firstGpuStepMilliseconds = await gpuStep();
  const firstGpuStepEvents = collector.report();
  for (let i = 1; i < WARMUPS; i += 1) {
    cpuStep();
    await gpuStep();
  }
  cpuForward.length = 0;
  cpuBackward.length = 0;
  cpuUpdate.length = 0;
  cpuTotal.length = 0;
  gpuForward.length = 0;
  gpuBackward.length = 0;
  gpuUpdate.length = 0;
  gpuTotal.length = 0;
  cpuLosses.length = 0;
  gpuLosses.length = 0;
  cpuGradientNorms.length = 0;
  gpuGradientNorms.length = 0;
  collector.reset();
  profiled.reset();
  collector.setPhase(`${id}:gpu-training`);
  for (let i = 0; i < SAMPLES; i += 1) {
    if (i % 2 === 0) {
      cpuStep();
      await gpuStep();
    } else {
      await gpuStep();
      cpuStep();
    }
  }
  const parameterBytes = gpuModel.parameters.reduce(
    (sum, parameter) => sum + parameter.tensor.data.byteLength,
    0,
  );
  const attentionScoreBytesPerLayer =
    batchSize * config.numHeads * sequenceLength * sequenceLength * Float32Array.BYTES_PER_ELEMENT;
  const cpu = {
    forward: summarize(cpuForward),
    backward: summarize(cpuBackward),
    optimizerUpdate: summarize(cpuUpdate),
    totalStep: summarize(cpuTotal),
    tokensPerSecond: (batchSize * sequenceLength) / (summarize(cpuTotal).medianMilliseconds / 1000),
    meanLoss: cpuLosses.reduce((sum, value) => sum + value, 0) / cpuLosses.length,
    meanGradientNorm: cpuGradientNorms.reduce((sum, value) => sum + value, 0) / cpuGradientNorms.length,
  };
  const gpu = {
    forward: summarize(gpuForward),
    backward: summarize(gpuBackward),
    optimizerUpdate: summarize(gpuUpdate),
    optimizerUpdateLocation: profiled.optimizerStateLocation ?? 'backend',
    totalStep: summarize(gpuTotal),
    tokensPerSecond: (batchSize * sequenceLength) / (summarize(gpuTotal).medianMilliseconds / 1000),
    meanLoss: gpuLosses.reduce((sum, value) => sum + value, 0) / gpuLosses.length,
    meanGradientNorm: gpuGradientNorms.reduce((sum, value) => sum + value, 0) / gpuGradientNorms.length,
    backendOperations: profiled.report(),
    backendEvents: collector.report(),
  };
  return {
    id,
    model: modelMetadata(config, gpuModel),
    batchSize,
    sequenceLength,
    firstGpuStep: { milliseconds: firstGpuStepMilliseconds, pipelineAndAllocationEvents: firstGpuStepEvents },
    cpu,
    gpu,
    memory: {
      kvCacheBytes: 0,
      parameterBytes,
      gradientBytes: parameterBytes,
      optimizerStateBytes: parameterBytes * 2,
      inputTokenBytes: batch.inputs.byteLength + batch.targets.byteLength,
      attentionScoreBytesPerLayer,
      estimatedAttentionScoreBytesAllLayers: attentionScoreBytesPerLayer * config.numLayers,
      activationMemory:
        'not directly observable from the current Tensor API; attention-score estimate is reported separately',
    },
  };
}

async function profileDeviceResidentTraining(
  id: string,
  config: ModelConfig,
  backend: ProfiledBackend,
  collector: EventCollector,
): Promise<Record<string, unknown>> {
  const model = new Transformer(config, SEED);
  const trainer = new Trainer(model, {
    batchSize: 1,
    sequenceLength: 64,
    optimizer: { learningRate: 1e-3, weightDecay: 0.01, maxGradientNorm: 1 },
    seed: SEED,
  });
  const dataset = new TokenDataset([
    'A Future represents a computation that may complete later.',
    'An executor polls tasks and schedules futures after wake notifications.',
    'A bounded channel applies backpressure when producers outpace consumers.',
    'Async tasks are scheduled independently from operating system threads.',
    'Cancellation drops a future and releases its owned state.',
  ]);
  const samples: number[] = [];
  const losses: number[] = [];
  const gradientNorms: number[] = [];
  const started = performance.now();
  backend.reset();
  collector.reset();
  collector.setPhase(`${id}:device-resident-training`);
  try {
    const run = await trainer.trainWebGPU(dataset, WARMUPS + SAMPLES, backend, {
      onStep: (result) => {
        losses.push(result.loss);
        gradientNorms.push(result.gradientNorm);
      },
      onStepTiming: (_result, elapsedMilliseconds) => samples.push(elapsedMilliseconds),
    });
    const elapsedMilliseconds = performance.now() - started;
    const measured = samples.slice(WARMUPS);
    const state = trainer.getState();
    if (
      run.completedSteps !== WARMUPS + SAMPLES ||
      state.step !== run.completedSteps ||
      state.optimizer.step !== run.completedSteps
    ) {
      throw new Error(`${id}: device-resident training completed ${run.completedSteps} steps`);
    }
    return {
      id,
      model: modelMetadata(config, model),
      batchSize: 1,
      sequenceLength: 64,
      warmupSteps: WARMUPS,
      measuredSteps: SAMPLES,
      elapsedMilliseconds,
      medianStepMilliseconds: summarize(measured).medianMilliseconds,
      p95StepMilliseconds: summarize(measured).p95Milliseconds,
      stepsPerSecond: SAMPLES / (measured.reduce((sum, value) => sum + value, 0) / 1000),
      meanLoss: losses.slice(WARMUPS).reduce((sum, value) => sum + value, 0) / SAMPLES,
      meanGradientNorm: gradientNorms.slice(WARMUPS).reduce((sum, value) => sum + value, 0) / SAMPLES,
      optimizerUpdateLocation: 'device',
      optimizerStep: state.optimizer.step,
      deviceDataFlow: {
        parameterTensors: model.parameters.length,
        persistentParameterBytes: model.parameterCount * Float32Array.BYTES_PER_ELEMENT,
        persistentAdamWStateBytes: model.parameterCount * Float32Array.BYTES_PER_ELEMENT * 2,
        initialParameterAndOptimizerUploadBytes: model.parameterCount * Float32Array.BYTES_PER_ELEMENT * 3,
        gradientReadbackBytesPerStep: 0,
        scalarReadbackBytesPerStep: 2 * Float32Array.BYTES_PER_ELEMENT,
        stateSyncReadbackBytes: model.parameterCount * Float32Array.BYTES_PER_ELEMENT * 3,
        optimizerDispatchesPerStep: model.parameters.length,
        gradientNormWorkgroupsPerStep: model.parameters.reduce(
          (sum, parameter) => sum + Math.ceil(parameter.tensor.size / 256),
          0,
        ),
      },
      backendEvents: collector.report(),
    };
  } finally {
    await trainer.disposeWebGPUState(backend);
  }
}

export async function runWebGPUProfileSuite(
  onProgress?: (progress: WebGPUProfileProgress) => void,
  selectedProfile?: string,
): Promise<Record<string, unknown>> {
  if (
    selectedProfile !== undefined &&
    !PROFILE_IDS.includes(selectedProfile as (typeof PROFILE_IDS)[number])
  ) {
    throw new Error(`Unknown profile "${selectedProfile}". Valid profiles: ${PROFILE_IDS.join(', ')}`);
  }
  const events = new EventCollector();
  const backend = await WebGPUBackend.create({ onProfileEvent: events.onEvent, enableGpuTimestamps: true });
  const profiled = new ProfiledBackend(backend);
  const started = performance.now();
  const inference: unknown[] = [];
  const training: unknown[] = [];
  const deviceTraining: unknown[] = [];
  const failures: { profile: string; error: string }[] = [];
  const totalProfiles = selectedProfile === undefined ? PROFILE_IDS.length : 1;
  const checkpoints: {
    profile: string;
    leasedBuffers: number;
    leasedBytes: number;
    deltaLeasedBuffers: number;
    deltaLeasedBytes: number;
  }[] = [];
  const recordPoolCheckpoint = (profile: string): void => {
    const pool = backend.bufferPool;
    const previous = checkpoints.at(-1);
    checkpoints.push({
      profile,
      leasedBuffers: pool.leasedCount,
      leasedBytes: pool.leasedByteLength,
      deltaLeasedBuffers: pool.leasedCount - (previous?.leasedBuffers ?? 0),
      deltaLeasedBytes: pool.leasedByteLength - (previous?.leasedBytes ?? 0),
    });
  };
  const shouldRun = (profile: string): boolean =>
    selectedProfile === undefined || selectedProfile === profile;
  let completedProfiles = 0;
  const profileStarted = (profile: string): void => {
    onProgress?.({ profile, completedProfiles, totalProfiles, status: 'running' });
  };
  const profileFinished = (profile: string, error?: string): void => {
    completedProfiles += 1;
    onProgress?.({
      profile,
      completedProfiles,
      totalProfiles,
      status: error === undefined ? 'complete' : 'failed',
      ...(error === undefined ? {} : { error }),
    });
  };
  try {
    // Sequence scaling: one fixed small model, increasing prompt lengths, fixed output length.
    for (const promptTokens of [16, 64, 128, 256]) {
      const id = `sequence-${promptTokens}`;
      if (!shouldRun(id)) continue;
      profileStarted(id);
      let errorMessage: string | undefined;
      try {
        inference.push(await profileInference(id, BASE_CONFIG, promptTokens, 16, backend, events));
      } catch (error) {
        errorMessage = error instanceof Error ? error.message : String(error);
        failures.push({ profile: id, error: errorMessage });
      }
      profileFinished(id, errorMessage);
      recordPoolCheckpoint(id);
    }
    // Model scaling: same 32-token prompt and 16-token generation across model sizes.
    for (const profile of MODEL_PROFILES) {
      const id = `model-${profile.id}`;
      if (!shouldRun(id)) continue;
      profileStarted(id);
      let errorMessage: string | undefined;
      try {
        inference.push(await profileInference(id, profile.config, 32, 16, backend, events));
      } catch (error) {
        errorMessage = error instanceof Error ? error.message : String(error);
        failures.push({ profile: id, error: errorMessage });
      }
      profileFinished(id, errorMessage);
      recordPoolCheckpoint(id);
    }
    // Independent batch, sequence, and model scaling sweeps; CPU and WebGPU use identical model seeds and sampled batch.
    for (const profile of [...TRAINING_BATCH_PROFILES, ...TRAINING_SEQUENCE_PROFILES]) {
      const { id, batchSize, sequenceLength } = profile;
      if (!shouldRun(id)) continue;
      profileStarted(id);
      let errorMessage: string | undefined;
      try {
        training.push(await profileTraining(id, BASE_CONFIG, batchSize, sequenceLength, backend, events));
      } catch (error) {
        errorMessage = error instanceof Error ? error.message : String(error);
        failures.push({ profile: id, error: errorMessage });
      }
      profileFinished(id, errorMessage);
      recordPoolCheckpoint(id);
    }
    for (const profile of MODEL_PROFILES.slice(1)) {
      const id = `training-model-${profile.id}`;
      if (!shouldRun(id)) continue;
      profileStarted(id);
      let errorMessage: string | undefined;
      try {
        training.push(await profileTraining(id, profile.config, 1, 64, backend, events));
      } catch (error) {
        errorMessage = error instanceof Error ? error.message : String(error);
        failures.push({ profile: id, error: errorMessage });
      }
      profileFinished(id, errorMessage);
      recordPoolCheckpoint(id);
    }
    for (const profile of MODEL_PROFILES) {
      const id = `device-training-${profile.id}`;
      if (!shouldRun(id)) continue;
      profileStarted(id);
      let errorMessage: string | undefined;
      try {
        deviceTraining.push(await profileDeviceResidentTraining(id, profile.config, profiled, events));
      } catch (error) {
        errorMessage = error instanceof Error ? error.message : String(error);
        failures.push({ profile: id, error: errorMessage });
      }
      profileFinished(id, errorMessage);
      recordPoolCheckpoint(id);
    }
    const pool = backend.bufferPool;
    if (pool.leasedCount !== 0 || pool.leasedByteLength !== 0) {
      failures.push({
        profile: 'resource-lifecycle',
        error: `GPU buffer pool retained ${pool.leasedCount} leases / ${pool.leasedByteLength} bytes after profiling`,
      });
    }
    const adapterInfo = (
      backend.adapter as GPUAdapter & {
        info?: { vendor?: string; architecture?: string; device?: string; description?: string };
      }
    ).info;
    const timestampQuery = backend.adapter.features.has('timestamp-query');
    return {
      schemaVersion: 1,
      selectedProfile: selectedProfile ?? null,
      availableProfiles: PROFILE_IDS,
      status: failures.length === 0 ? 'passed' : 'failed',
      environment: {
        userAgent: navigator.userAgent,
        platform: navigator.platform,
        hardwareConcurrency: navigator.hardwareConcurrency || null,
        adapter: {
          vendor: adapterInfo?.vendor ?? 'not exposed',
          architecture: adapterInfo?.architecture ?? 'not exposed',
          device: adapterInfo?.device ?? 'not exposed',
          description: adapterInfo?.description ?? 'not exposed',
        },
        limits: {
          maxBufferSize: backend.device.limits.maxBufferSize,
          maxStorageBufferBindingSize: backend.device.limits.maxStorageBufferBindingSize,
          maxComputeWorkgroupsPerDimension: backend.device.limits.maxComputeWorkgroupsPerDimension,
          maxComputeInvocationsPerWorkgroup: backend.device.limits.maxComputeInvocationsPerWorkgroup,
        },
        features: {
          timestampQueryAvailable: timestampQuery,
          timestampQueryEnabled: backend.gpuTimestampsEnabled,
          reason: backend.gpuTimestampsEnabled
            ? 'Timestamp queries enabled; compute-pass GPU durations are collected separately from host timings.'
            : timestampQuery
              ? 'The adapter advertises timestamp-query, but device creation with the feature failed; profiling continued without GPU timestamps.'
              : 'The adapter does not expose timestamp-query, so shader-only GPU durations are unavailable.',
        },
      },
      methodology: {
        seed: SEED,
        warmupSamples: WARMUPS,
        measuredSamples: SAMPLES,
        order:
          'CPU and GPU training alternate execution order; reference/cached inference alternates order; only the first small-model inference profile measures backend cold-start pipeline creation',
        timing:
          'performance.now host elapsed; backend events distinguish writeBuffer call, submit call, readback copy submit, mapAsync wait and optional GPU timestamps',
        outliers: 'No samples discarded',
        eventStorage:
          'Bounded deterministic reservoir: at most 128 duration samples per backend-event key and 4096 per operation; aggregate counts and byte totals remain exact',
        correctness:
          'Reference and cached generated token IDs compared exactly; training checks finite loss and gradient norms; device-resident training is measured separately with persistent parameters and AdamW moments',
      },
      workloadMatrix: {
        inferenceSequence: [16, 64, 128, 256].map((promptTokens) => ({
          promptTokens,
          generatedTokens: 16,
          model: 'small',
        })),
        inferenceModels: MODEL_PROFILES.map((profile) => ({
          id: profile.id,
          ...profile.config,
          promptTokens: 32,
          generatedTokens: 16,
        })),
        trainingBatchScaling: [1, 2, 4, 8].map((batchSize) => ({
          batchSize,
          sequenceLength: 64,
          model: 'small',
        })),
        trainingSequenceScaling: [16, 64, 128, 256].map((sequenceLength) => ({
          batchSize: 1,
          sequenceLength,
          model: 'small',
        })),
        trainingModelScaling: MODEL_PROFILES.map((profile) => ({
          model: profile.id,
          dModel: profile.config.dModel,
          layers: profile.config.numLayers,
          batchSize: 1,
          sequenceLength: 64,
        })),
        deviceResidentTraining: MODEL_PROFILES.map((profile) => ({
          model: profile.id,
          dModel: profile.config.dModel,
          layers: profile.config.numLayers,
          batchSize: 1,
          sequenceLength: 64,
          warmupSteps: WARMUPS,
          measuredSteps: SAMPLES,
        })),
      },
      inference,
      training,
      deviceTraining,
      memory: {
        poolAcquireCount: pool.acquireCount,
        poolReuseCount: pool.reuseCount,
        poolCreatedCount: pool.createdCount,
        leasedBuffers: pool.leasedCount,
        leasedBytes: pool.leasedByteLength,
        peakLeasedBytes: pool.peakLeasedByteLength,
        cachedBytes: pool.cachedByteLength,
        profileCheckpoints: checkpoints,
      },
      correctness: {
        finiteDeviceTrainingMetrics:
          selectedProfile === undefined
            ? deviceTraining.length === MODEL_PROFILES.length &&
              deviceTraining.every((item) => {
                const profile = item as {
                  elapsedMilliseconds?: number;
                  medianStepMilliseconds?: number;
                  meanLoss?: number;
                  meanGradientNorm?: number;
                  optimizerStep?: number;
                  optimizerUpdateLocation?: string;
                };
                return (
                  Number.isFinite(profile.elapsedMilliseconds) &&
                  Number.isFinite(profile.medianStepMilliseconds) &&
                  Number.isFinite(profile.meanLoss) &&
                  Number.isFinite(profile.meanGradientNorm) &&
                  profile.optimizerStep === WARMUPS + SAMPLES &&
                  profile.optimizerUpdateLocation === 'device'
                );
              })
            : null,
        allInferenceProfilesMatched:
          selectedProfile === undefined
            ? inference.length === 7 &&
              failures.every(
                (failure) =>
                  ![
                    'sequence-16',
                    'sequence-64',
                    'sequence-128',
                    'sequence-256',
                    'model-small',
                    'model-medium',
                    'model-large',
                  ].includes(failure.profile),
              ) &&
              inference.every(
                (item) =>
                  (item as { generatedTokensMatched?: boolean; cpu?: { generatedTokensMatched?: boolean } })
                    .generatedTokensMatched === true &&
                  (item as { cpu?: { generatedTokensMatched?: boolean } }).cpu?.generatedTokensMatched ===
                    true,
              )
            : null,
        attemptedInferenceProfiles: selectedProfile === undefined ? 7 : null,
        completedInferenceProfiles: inference.length,
        failedInferenceProfiles: failures
          .filter((failure) =>
            [
              'sequence-16',
              'sequence-64',
              'sequence-128',
              'sequence-256',
              'model-small',
              'model-medium',
              'model-large',
            ].includes(failure.profile),
          )
          .map((failure) => failure.profile),
        finiteTrainingMetrics: selectedProfile === undefined ? training.length === 10 : null,
        noOutstandingGpuBufferLeases: pool.leasedCount === 0 && pool.leasedByteLength === 0,
        scope: selectedProfile === undefined ? 'complete-suite' : 'single-profile',
      },
      failures,
      durationMilliseconds: performance.now() - started,
    };
  } finally {
    await backend.dispose();
  }
}
