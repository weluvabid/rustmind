import { DEFAULT_MODEL_CONFIG } from '../src/core/config.js';
import { parseCorpusJsonl, parseEvaluationJsonl } from '../src/dataset/corpus.js';
import { TokenDataset } from '../src/dataset/token-dataset.js';
import { Generator } from '../src/inference/generator.js';
import { Transformer } from '../src/nn/transformer.js';
import { WebGPUBackend } from '../src/backends/webgpu/webgpu-backend.js';
import { CheckpointStore } from '../src/persistence/checkpoint-store.js';
import { decodeCheckpoint, encodeCheckpoint, restoreCheckpoint } from '../src/persistence/checkpoint.js';
import { Trainer } from '../src/training/trainer.js';
import { evaluateQuestionSet, type GeneratedAnswer } from '../src/evaluation/question-set.js';
import type { TrainingCallbacks } from '../src/training/trainer.js';
import type {
  TrainingWorkerRequest,
  TrainingWorkerResponse,
  WorkerTrainingConfig,
  SerializedWorkerError,
} from './train-worker-protocol.js';

interface WorkerScope {
  onmessage: ((event: MessageEvent<TrainingWorkerRequest>) => void) | null;
  postMessage(message: TrainingWorkerResponse): void;
  close(): void;
}

interface Runtime {
  readonly model: Transformer;
  readonly trainer: Trainer;
  readonly training: TokenDataset;
  readonly validation: TokenDataset;
  readonly questions: ReturnType<typeof parseEvaluationJsonl>;
  readonly backend: WebGPUBackend;
  readonly checkpoints: CheckpointStore;
}

const scope = globalThis as unknown as WorkerScope;
const TRAINING_URL = new URL('../../corpus/train/foundations.jsonl', import.meta.url);
const VALIDATION_URL = new URL('../../corpus/validation/core-concepts.jsonl', import.meta.url);
const TEST_URL = new URL('../../corpus/test/questions.jsonl', import.meta.url);
const DEFAULT_CONFIG: WorkerTrainingConfig = Object.freeze({
  model: Object.freeze({
    ...DEFAULT_MODEL_CONFIG,
    dModel: 32,
    numLayers: 2,
    numHeads: 4,
    contextLength: 128,
    ffnDim: 128,
  }),
  batchSize: 2,
  sequenceLength: 96,
  optimizer: Object.freeze({ learningRate: 1e-3, weightDecay: 0.01, maxGradientNorm: 1 }),
  seed: 20261129,
});

let runtime: Runtime | undefined;
let initialization: Promise<Runtime> | undefined;
let activeRun: { readonly runId: string; readonly controller: AbortController } | undefined;
let activeOperation = false;
let backendFailure: Error | undefined;
const completedRunIds = new Set<string>();

function post(message: TrainingWorkerResponse): void {
  scope.postMessage(message);
}

function serializeError(value: unknown): SerializedWorkerError {
  if (!(value instanceof Error)) return { name: 'Error', message: String(value) };
  const cause = value.cause;
  return {
    name: value.name,
    message: value.message,
    ...(value.stack === undefined ? {} : { stack: value.stack }),
    ...(cause === undefined
      ? {}
      : { cause: cause instanceof Error ? `${cause.name}: ${cause.message}` : String(cause) }),
  };
}

function reportError(error: unknown, ids: { requestId?: string; runId?: string } = {}): void {
  post({ type: 'error', ...ids, error: serializeError(error) });
}

function assertRequestId(id: string, label: string): void {
  if (typeof id !== 'string' || id.trim().length === 0)
    throw new TypeError(`${label} must be a non-empty string`);
}

function assertIdle(): void {
  if (activeOperation || activeRun !== undefined) throw new Error('The training worker is busy');
}

function validateConfig(config: WorkerTrainingConfig): void {
  const model = config.model;
  const positive = [
    model.vocabSize,
    model.dModel,
    model.numLayers,
    model.numHeads,
    model.contextLength,
    model.ffnDim,
    config.batchSize,
    config.sequenceLength,
  ];
  if (positive.some((value) => !Number.isSafeInteger(value) || value <= 0))
    throw new RangeError('Model and trainer dimensions must be positive safe integers');
  if (model.dModel % model.numHeads !== 0 || config.sequenceLength > model.contextLength)
    throw new RangeError('Invalid model/trainer dimensions');
  if (!Number.isInteger(config.seed)) throw new RangeError('seed must be an integer');
}

async function initialize(config: WorkerTrainingConfig = DEFAULT_CONFIG): Promise<Runtime> {
  if (runtime !== undefined) {
    if (backendFailure !== undefined)
      throw new Error('The WebGPU device is no longer usable; reload the demo to create a fresh device', {
        cause: backendFailure,
      });
    return runtime;
  }
  if (initialization !== undefined) return initialization;
  validateConfig(config);
  initialization = (async () => {
    if (typeof navigator === 'undefined' || navigator.gpu === undefined)
      throw new Error(
        'WebGPU is unavailable. Open this demo in a WebGPU-capable browser over localhost or HTTPS.',
      );
    const [trainingResponse, validationResponse, testResponse] = await Promise.all([
      fetch(TRAINING_URL),
      fetch(VALIDATION_URL),
      fetch(TEST_URL),
    ]);
    if (!trainingResponse.ok || !validationResponse.ok || !testResponse.ok)
      throw new Error(
        `Unable to load corpus files (training ${trainingResponse.status}, validation ${validationResponse.status}, test ${testResponse.status})`,
      );
    const [trainingText, validationText, testText] = await Promise.all([
      trainingResponse.text(),
      validationResponse.text(),
      testResponse.text(),
    ]);
    const trainingDocuments = parseCorpusJsonl(trainingText);
    const validationDocuments = parseCorpusJsonl(validationText);
    const questions = parseEvaluationJsonl(testText);
    const training = new TokenDataset(
      trainingDocuments.map((document) => `${document.title}\n\n${document.content}`),
    );
    const validation = new TokenDataset(
      validationDocuments.map((document) => `${document.title}\n\n${document.content}`),
    );
    const model = new Transformer(config.model, config.seed);
    const trainer = new Trainer(model, {
      batchSize: config.batchSize,
      sequenceLength: config.sequenceLength,
      optimizer: config.optimizer,
      seed: config.seed,
    });
    backendFailure = undefined;
    const backend = await WebGPUBackend.create({
      onDeviceLost: (_reason, message) => {
        backendFailure = new Error(`WebGPU device lost: ${message || 'no reason supplied'}`);
        activeRun?.controller.abort(backendFailure);
      },
      onUncapturedError: (message) => {
        backendFailure = new Error(`Uncaptured WebGPU error: ${message}`);
        activeRun?.controller.abort(backendFailure);
      },
    });
    const created: Runtime = {
      model,
      trainer,
      training,
      validation,
      questions,
      backend,
      checkpoints: new CheckpointStore(),
    };
    runtime = created;
    return created;
  })();
  try {
    return await initialization;
  } catch (error) {
    initialization = undefined;
    throw error;
  }
}

async function withExclusiveOperation<T>(operation: () => Promise<T>): Promise<T> {
  assertIdle();
  activeOperation = true;
  try {
    return await operation();
  } catch (error) {
    if (backendFailure !== undefined) {
      const failure = backendFailure;
      await disposeRuntime().catch(() => undefined);
      throw failure;
    }
    throw error;
  } finally {
    activeOperation = false;
  }
}

async function disposeRuntime(): Promise<void> {
  const current = runtime;
  runtime = undefined;
  initialization = undefined;
  if (current === undefined) return;
  let failure: unknown;
  try {
    await current.trainer.disposeWebGPUState(current.backend);
  } catch (error) {
    failure = error;
  }
  try {
    await current.backend.dispose();
  } catch (error) {
    failure ??= error;
  }
  try {
    await current.checkpoints.close();
  } catch (error) {
    failure ??= error;
  }
  if (failure !== undefined) throw failure;
}

scope.onmessage = (event): void => {
  const data: unknown = event.data;
  if (typeof data !== 'object' || data === null) {
    reportError(new TypeError('Worker request must be an object'));
    return;
  }
  const request = data as TrainingWorkerRequest;
  void handleRequest(request).catch((error: unknown) => {
    const ids =
      'requestId' in request
        ? { requestId: request.requestId }
        : 'runId' in request
          ? { runId: request.runId }
          : {};
    reportError(error, ids);
  });
};

async function handleRequest(request: TrainingWorkerRequest): Promise<void> {
  switch (request.type) {
    case 'initialize': {
      assertRequestId(request.requestId, 'requestId');
      await withExclusiveOperation(async () => {
        const current = await initialize(request.config);
        const validation = current.trainer.evaluate(current.validation, 4);
        if (backendFailure !== undefined) throw backendFailure;
        post({
          type: 'initialized',
          requestId: request.requestId,
          step: current.trainer.getState().step,
          trainingTokens: current.training.textTokenCount,
          validationTokens: current.validation.textTokenCount,
          validation,
        });
      });
      return;
    }
    case 'train': {
      assertRequestId(request.runId, 'runId');
      if (!Number.isSafeInteger(request.steps) || request.steps <= 0)
        throw new RangeError('steps must be a positive safe integer');
      if (completedRunIds.has(request.runId))
        throw new Error(`Training run ID '${request.runId}' has already been used`);
      assertIdle();
      const current = runtime;
      if (current === undefined) throw new Error('Initialize the training worker before starting a run');
      completedRunIds.add(request.runId);
      if (completedRunIds.size > 128) {
        const oldest = completedRunIds.values().next().value as string | undefined;
        if (oldest !== undefined) completedRunIds.delete(oldest);
      }
      const controller = new AbortController();
      activeRun = { runId: request.runId, controller };
      let completedSteps = 0;
      const callbacks: TrainingCallbacks = {
        signal: controller.signal,
        onStepTiming: (step, elapsedMilliseconds) => {
          completedSteps += 1;
          post({
            type: 'progress',
            runId: request.runId,
            completedSteps,
            totalSteps: request.steps,
            step,
            elapsedMilliseconds,
          });
        },
      };
      try {
        const result = await current.trainer.trainWebGPU(
          current.training,
          request.steps,
          current.backend,
          callbacks,
        );
        if (backendFailure !== undefined) throw backendFailure;
        if (result.stopped || controller.signal.aborted) {
          post({ type: 'cancelled', runId: request.runId, completedSteps: result.completedSteps });
          return;
        }
        const validation = current.trainer.evaluate(current.validation, 4);
        post({ type: 'training-complete', runId: request.runId, result, validation });
      } catch (error) {
        if (backendFailure !== undefined) {
          const failure = backendFailure;
          await disposeRuntime().catch(() => undefined);
          throw failure;
        }
        throw error;
      } finally {
        activeRun = undefined;
      }
      return;
    }
    case 'cancel': {
      assertRequestId(request.runId, 'runId');
      if (activeRun?.runId !== request.runId) throw new Error(`No active training run '${request.runId}'`);
      activeRun.controller.abort();
      return;
    }
    case 'generate': {
      assertRequestId(request.requestId, 'requestId');
      await withExclusiveOperation(async () => {
        const current = runtime;
        if (current === undefined) throw new Error('Initialize the training worker before generation');
        const result = await new Generator(current.model).generateWebGPUCached(
          request.prompt,
          {
            maxNewTokens: request.maxNewTokens,
            ...(request.temperature === undefined ? {} : { temperature: request.temperature }),
            ...(request.topK === undefined ? {} : { topK: request.topK }),
          },
          current.backend,
        );
        post({ type: 'generated', requestId: request.requestId, result });
      });
      return;
    }
    case 'evaluate': {
      assertRequestId(request.requestId, 'requestId');
      if (!Number.isSafeInteger(request.maxNewTokens) || request.maxNewTokens <= 0)
        throw new RangeError('maxNewTokens must be a positive safe integer');
      await withExclusiveOperation(async () => {
        const current = runtime;
        if (current === undefined) throw new Error('Initialize the training worker before evaluation');
        const started = performance.now();
        const generator = new Generator(current.model);
        const answers: GeneratedAnswer[] = [];
        for (let index = 0; index < current.questions.length; index += 1) {
          const question = current.questions[index]!;
          const generated = await generator.generateWebGPUCached(
            question.question,
            {
              maxNewTokens: request.maxNewTokens,
              temperature: 0,
              topK: 1,
              stopAtEos: false,
              seed: 20261129 + index,
            },
            current.backend,
          );
          const answerText = generated.text.slice(question.question.length);
          // Empty or punctuation-only generations are valid model failures; score them as zero coverage.
          answers.push({
            questionId: question.id,
            text: /[a-z0-9]/iu.test(answerText) ? answerText : '[empty generation]',
          });
          post({
            type: 'evaluation-progress',
            requestId: request.requestId,
            completedQuestions: index + 1,
            totalQuestions: current.questions.length,
            questionId: question.id,
          });
        }
        const result = evaluateQuestionSet(current.questions, answers);
        post({
          type: 'evaluated',
          requestId: request.requestId,
          result,
          elapsedMilliseconds: performance.now() - started,
        });
      });
      return;
    }
    case 'checkpoint-save': {
      assertRequestId(request.requestId, 'requestId');
      await withExclusiveOperation(async () => {
        const current = runtime;
        if (current === undefined)
          throw new Error('Initialize the training worker before saving a checkpoint');
        await current.trainer.syncWebGPUState(current.backend);
        const bytes = encodeCheckpoint(current.model, current.trainer);
        await current.checkpoints.save(request.id, bytes);
        post({
          type: 'checkpoint-saved',
          requestId: request.requestId,
          id: request.id,
          byteLength: bytes.byteLength,
        });
      });
      return;
    }
    case 'checkpoint-export': {
      assertRequestId(request.requestId, 'requestId');
      await withExclusiveOperation(async () => {
        const current = runtime;
        if (current === undefined)
          throw new Error('Initialize the training worker before exporting a checkpoint');
        const bytes = await current.checkpoints.load(request.id);
        if (bytes === undefined) throw new Error(`Checkpoint '${request.id}' was not found`);
        // Return an owned copy so transferring/consuming it cannot affect IndexedDB data.
        post({
          type: 'checkpoint-exported',
          requestId: request.requestId,
          id: request.id,
          bytes: bytes.slice(),
        });
      });
      return;
    }
    case 'checkpoint-load': {
      assertRequestId(request.requestId, 'requestId');
      await withExclusiveOperation(async () => {
        const current = runtime;
        if (current === undefined)
          throw new Error('Initialize the training worker before loading a checkpoint');
        const bytes = await current.checkpoints.load(request.id);
        if (bytes === undefined) throw new Error(`Checkpoint '${request.id}' was not found`);
        restoreCheckpoint(decodeCheckpoint(bytes), current.model, current.trainer);
        post({
          type: 'checkpoint-loaded',
          requestId: request.requestId,
          id: request.id,
          step: current.trainer.getState().step,
        });
      });
      return;
    }
    case 'checkpoint-list': {
      assertRequestId(request.requestId, 'requestId');
      await withExclusiveOperation(async () =>
        post({
          type: 'checkpoint-list',
          requestId: request.requestId,
          checkpoints: await (await initialize()).checkpoints.list(),
        }),
      );
      return;
    }
    case 'checkpoint-delete': {
      assertRequestId(request.requestId, 'requestId');
      await withExclusiveOperation(async () => {
        const current = runtime;
        if (current === undefined)
          throw new Error('Initialize the training worker before deleting a checkpoint');
        await current.checkpoints.delete(request.id);
        post({ type: 'checkpoint-deleted', requestId: request.requestId, id: request.id });
      });
      return;
    }
    case 'dispose': {
      assertRequestId(request.requestId, 'requestId');
      if (activeRun !== undefined)
        throw new Error('Cancel and await the active training run before disposing the worker');
      await withExclusiveOperation(disposeRuntime);
      post({ type: 'disposed', requestId: request.requestId });
      scope.close();
      return;
    }
    default: {
      const exhaustive: never = request;
      throw new Error(`Unsupported worker request: ${String(exhaustive)}`);
    }
  }
}
