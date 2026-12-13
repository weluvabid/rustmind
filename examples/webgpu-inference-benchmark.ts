import { WebGPUBackend } from '../src/backends/webgpu/webgpu-backend.js';
import { Transformer } from '../src/nn/transformer.js';
import type { AsyncMathBackend } from '../src/tensor/tensor.js';
import { Generator, type GenerationResult } from '../src/inference/generator.js';

type BackendOperation = 'matmul' | 'batchedMatmul' | 'softmax' | 'gelu' | 'layerNorm';

interface OperationSamples {
  readonly matmul: number[];
  readonly batchedMatmul: number[];
  readonly softmax: number[];
  readonly gelu: number[];
  readonly layerNorm: number[];
}

interface OperationProfile {
  readonly calls: number;
  readonly totalMilliseconds: number;
  readonly meanMilliseconds: number;
  readonly medianMilliseconds: number;
  readonly p95Milliseconds: number;
}

export interface InferenceScenarioProfile {
  readonly medianMilliseconds: number;
  readonly p95Milliseconds: number;
  readonly samples: number;
  readonly backendOperations: Readonly<Record<BackendOperation, OperationProfile>>;
}

export interface WebGPUInferenceBenchmarkReport {
  readonly status: 'passed';
  readonly userAgent: string;
  readonly adapter: {
    readonly vendor: string;
    readonly architecture: string;
    readonly device: string;
    readonly description: string;
  };
  readonly measurementNotes: readonly string[];
  readonly configuration: {
    readonly seed: number;
    readonly modelParameters: number;
    readonly dModel: number;
    readonly numLayers: number;
    readonly numHeads: number;
    readonly ffnDim: number;
    readonly contextLength: number;
    readonly promptTokens: number;
    readonly generatedTokens: number;
    readonly warmupSamples: number;
    readonly measuredSamples: number;
  };
  readonly scenarios: {
    readonly promptPrefill: InferenceScenarioProfile;
    readonly singleTokenDecode: InferenceScenarioProfile;
    readonly referenceGeneration: InferenceScenarioProfile;
    readonly cachedGeneration: InferenceScenarioProfile;
  };
  readonly comparison: {
    readonly referenceToCachedSpeedup: number;
    readonly generatedTokensMatched: boolean;
  };
}

const WARMUP_SAMPLES = 3;
const MEASURED_SAMPLES = 20;
const SEED = 20261129;
const PROMPT = 'Rust async';
const GENERATION_OPTIONS = {
  maxNewTokens: 8,
  temperature: 0,
  stopAtEos: false,
  seed: SEED,
} as const;

function percentile(values: readonly number[], quantile: number): number {
  if (values.length === 0) {
    return 0;
  }

  const sorted = [...values].sort((left, right) => left - right);
  return sorted[Math.min(sorted.length - 1, Math.floor((sorted.length - 1) * quantile))]!;
}

function summarizeOperations(
  samples: OperationSamples,
): Readonly<Record<BackendOperation, OperationProfile>> {
  return Object.fromEntries(
    (Object.keys(samples) as BackendOperation[]).map((operation) => {
      const values = samples[operation];
      const totalMilliseconds = values.reduce((sum, value) => sum + value, 0);
      return [
        operation,
        {
          calls: values.length,
          totalMilliseconds,
          meanMilliseconds: values.length === 0 ? 0 : totalMilliseconds / values.length,
          medianMilliseconds: percentile(values, 0.5),
          p95Milliseconds: percentile(values, 0.95),
        },
      ];
    }),
  ) as Record<BackendOperation, OperationProfile>;
}

class ProfilingBackend implements AsyncMathBackend {
  private samples: OperationSamples = this.createSamples();

  constructor(private readonly backend: AsyncMathBackend) {}

  reset(): void {
    this.samples = this.createSamples();
  }

  report(): Readonly<Record<BackendOperation, OperationProfile>> {
    return summarizeOperations(this.samples);
  }

  async matmul(
    left: Float32Array,
    right: Float32Array,
    rows: number,
    inner: number,
    columns: number,
  ): Promise<Float32Array> {
    return this.measure('matmul', () => this.backend.matmul(left, right, rows, inner, columns));
  }

  async batchedMatmul(
    left: Float32Array,
    right: Float32Array,
    batchCount: number,
    rows: number,
    inner: number,
    columns: number,
  ): Promise<Float32Array> {
    return this.measure('batchedMatmul', () =>
      this.backend.batchedMatmul(left, right, batchCount, rows, inner, columns),
    );
  }

  async softmax(input: Float32Array, rows: number, width: number): Promise<Float32Array> {
    return this.measure('softmax', () => this.backend.softmax(input, rows, width));
  }

  async gelu(input: Float32Array): Promise<Float32Array> {
    return this.measure('gelu', () => this.backend.gelu(input));
  }

  async layerNorm(
    input: Float32Array,
    gamma: Float32Array,
    beta: Float32Array,
    rows: number,
    width: number,
    epsilon?: number,
  ): Promise<Float32Array> {
    return this.measure('layerNorm', () => this.backend.layerNorm(input, gamma, beta, rows, width, epsilon));
  }

  private createSamples(): OperationSamples {
    return {
      matmul: [],
      batchedMatmul: [],
      softmax: [],
      gelu: [],
      layerNorm: [],
    };
  }

  private async measure<T>(operation: BackendOperation, run: () => Promise<T>): Promise<T> {
    const started = performance.now();
    try {
      return await run();
    } finally {
      this.samples[operation].push(performance.now() - started);
    }
  }
}

function adapterDescription(adapter: GPUAdapter): WebGPUInferenceBenchmarkReport['adapter'] {
  const info = (
    adapter as GPUAdapter & {
      readonly info?: { vendor?: string; architecture?: string; device?: string; description?: string };
    }
  ).info;
  return {
    vendor: info?.vendor || 'not exposed',
    architecture: info?.architecture || 'not exposed',
    device: info?.device || 'not exposed',
    description: info?.description || 'not exposed',
  };
}

async function measureScenario(
  samples: number,
  warmups: number,
  profile: ProfilingBackend,
  operation: () => Promise<unknown>,
): Promise<InferenceScenarioProfile> {
  for (let index = 0; index < warmups; index += 1) {
    await operation();
  }

  const durations: number[] = [];
  profile.reset();

  for (let index = 0; index < samples; index += 1) {
    const started = performance.now();
    await operation();
    durations.push(performance.now() - started);
  }

  return {
    medianMilliseconds: percentile(durations, 0.5),
    p95Milliseconds: percentile(durations, 0.95),
    samples: durations.length,
    backendOperations: profile.report(),
  };
}

async function measurePairedGeneration(
  generator: Generator,
  backend: AsyncMathBackend,
): Promise<{
  readonly reference: InferenceScenarioProfile;
  readonly cached: InferenceScenarioProfile;
}> {
  const referenceBackend = new ProfilingBackend(backend);
  const cachedBackend = new ProfilingBackend(backend);
  const referenceDurations: number[] = [];
  const cachedDurations: number[] = [];

  const runReference = async (): Promise<GenerationResult> => {
    const started = performance.now();
    const result = await generator.generateWebGPU(PROMPT, GENERATION_OPTIONS, referenceBackend);
    referenceDurations.push(performance.now() - started);
    return result;
  };
  const runCached = async (): Promise<GenerationResult> => {
    const started = performance.now();
    const result = await generator.generateWebGPUCached(PROMPT, GENERATION_OPTIONS, cachedBackend);
    cachedDurations.push(performance.now() - started);
    return result;
  };
  const assertSameTokens = (reference: GenerationResult, cached: GenerationResult): void => {
    if (
      reference.tokenIds.length !== cached.tokenIds.length ||
      reference.tokenIds.some((token, index) => token !== cached.tokenIds[index])
    ) {
      throw new Error('Cached WebGPU generation diverged from reference during paired profiling');
    }
  };

  for (let index = 0; index < WARMUP_SAMPLES; index += 1) {
    let reference: GenerationResult;
    let cached: GenerationResult;
    if (index % 2 === 0) {
      reference = await runReference();
      cached = await runCached();
    } else {
      cached = await runCached();
      reference = await runReference();
    }
    assertSameTokens(reference, cached);
  }

  referenceDurations.length = 0;
  cachedDurations.length = 0;
  referenceBackend.reset();
  cachedBackend.reset();

  for (let index = 0; index < MEASURED_SAMPLES; index += 1) {
    let reference: GenerationResult;
    let cached: GenerationResult;
    if (index % 2 === 0) {
      reference = await runReference();
      cached = await runCached();
    } else {
      cached = await runCached();
      reference = await runReference();
    }
    assertSameTokens(reference, cached);
  }

  return {
    reference: {
      medianMilliseconds: percentile(referenceDurations, 0.5),
      p95Milliseconds: percentile(referenceDurations, 0.95),
      samples: referenceDurations.length,
      backendOperations: referenceBackend.report(),
    },
    cached: {
      medianMilliseconds: percentile(cachedDurations, 0.5),
      p95Milliseconds: percentile(cachedDurations, 0.95),
      samples: cachedDurations.length,
      backendOperations: cachedBackend.report(),
    },
  };
}

export async function runWebGPUInferenceBenchmark(): Promise<WebGPUInferenceBenchmarkReport> {
  const backend = await WebGPUBackend.create();
  try {
    const config = {
      vocabSize: 260,
      dModel: 32,
      numLayers: 2,
      numHeads: 4,
      contextLength: 64,
      ffnDim: 128,
      layerNormEpsilon: 1e-5,
    };
    const model = new Transformer(config, SEED);
    const generator = new Generator(model);
    const encodedPrompt = new TextEncoder().encode(PROMPT);
    const promptTokens = encodedPrompt.length + 1;
    const tokenIds = Int32Array.from([256, ...encodedPrompt]);
    const profilingBackend = new ProfilingBackend(backend);

    const promptPrefill = await measureScenario(
      MEASURED_SAMPLES,
      WARMUP_SAMPLES,
      profilingBackend,
      async () => {
        const cache = model.createKVCache();
        await model.prefillKVCacheAsync(tokenIds, cache, profilingBackend);
      },
    );

    const decodeDurations: number[] = [];
    for (let index = 0; index < WARMUP_SAMPLES; index += 1) {
      const cache = model.createKVCache();
      await model.prefillKVCacheAsync(tokenIds, cache, backend);
      await model.forwardTokenWithCacheAsync(97, cache, backend);
    }
    profilingBackend.reset();
    for (let index = 0; index < MEASURED_SAMPLES; index += 1) {
      const cache = model.createKVCache();
      await model.prefillKVCacheAsync(tokenIds, cache, backend);
      const started = performance.now();
      await model.forwardTokenWithCacheAsync(97, cache, profilingBackend);
      decodeDurations.push(performance.now() - started);
    }
    const singleTokenDecode: InferenceScenarioProfile = {
      medianMilliseconds: percentile(decodeDurations, 0.5),
      p95Milliseconds: percentile(decodeDurations, 0.95),
      samples: decodeDurations.length,
      backendOperations: profilingBackend.report(),
    };

    const generationProfiles = await measurePairedGeneration(generator, backend);
    const referenceGeneration = generationProfiles.reference;
    const cachedGeneration = generationProfiles.cached;
    const generatedTokensMatched = true;

    return {
      status: 'passed',
      userAgent: navigator.userAgent,
      adapter: adapterDescription(backend.adapter),
      measurementNotes: [
        'Backend operation timings include host validation, input upload, queue submission and output readback/mapAsync.',
        'These are end-to-end backend-call timings, not GPU timestamp-query measurements.',
        'Reference and cached generation samples are run sequentially in alternating order to reduce ordering bias.',
        'Single-token decode timing excludes cache prefill; prefill is measured separately.',
      ],
      configuration: {
        seed: SEED,
        modelParameters: model.parameterCount,
        dModel: config.dModel,
        numLayers: config.numLayers,
        numHeads: config.numHeads,
        ffnDim: config.ffnDim,
        contextLength: config.contextLength,
        promptTokens,
        generatedTokens: GENERATION_OPTIONS.maxNewTokens,
        warmupSamples: WARMUP_SAMPLES,
        measuredSamples: MEASURED_SAMPLES,
      },
      scenarios: {
        promptPrefill,
        singleTokenDecode,
        referenceGeneration,
        cachedGeneration,
      },
      comparison: {
        referenceToCachedSpeedup:
          referenceGeneration.medianMilliseconds / cachedGeneration.medianMilliseconds,
        generatedTokensMatched,
      },
    };
  } finally {
    await backend.dispose();
  }
}
