/// <reference types="@webgpu/types" />

export { DEFAULT_MODEL_CONFIG, MIN_BYTE_VOCAB_SIZE, validateModelConfig } from './core/config.js';
export type { ModelConfig } from './core/config.js';
export { Random } from './core/random.js';
export {
  Tensor,
  crossEntropy,
  gelu,
  geluAsync,
  layerNorm,
  layerNormAsync,
  matmul,
  matmulAsync,
  softmax,
  softmaxAsync,
} from './tensor/tensor.js';
export type { AsyncMathBackend, AsyncBackwardFunction, BackwardFunction } from './tensor/tensor.js';
export { ByteTokenizer, SPECIAL_TOKENS, VOCAB_SIZE } from './tokenizer/byte-tokenizer.js';
export { TokenDataset } from './dataset/token-dataset.js';
export { parseCorpusJsonl, parseEvaluationJsonl, createDatasetFromJsonl } from './dataset/corpus.js';
export type { CorpusDocument, EvaluationQuestion } from './dataset/corpus.js';
export type { DatasetMetadata, TrainingBatch } from './dataset/token-dataset.js';
export { Transformer } from './nn/transformer.js';
export type { ForwardOptions, TransformerKVCache } from './nn/transformer.js';
export { countParameters } from './nn/parameter.js';
export type { NamedParameter } from './nn/parameter.js';
export { AdamW } from './optim/adamw.js';
export type { AdamWBackend, AdamWConfig, AdamWState } from './optim/adamw.js';
export { Trainer } from './training/trainer.js';
export type {
  TrainerConfig,
  TrainingCallbacks,
  TrainingStepResult,
  TrainingRunResult,
} from './training/trainer.js';
export { CosineLearningRateSchedule } from './training/schedule.js';
export { Generator } from './inference/generator.js';
export type { GenerationOptions, GenerationResult } from './inference/generator.js';
export { sampleNextToken } from './inference/sampler.js';
export type { SamplingOptions } from './inference/sampler.js';
export { encodeCheckpoint, decodeCheckpoint, restoreCheckpoint } from './persistence/checkpoint.js';
export type { DecodedCheckpoint } from './persistence/checkpoint.js';
export { CheckpointStore } from './persistence/checkpoint-store.js';
export type { StoredCheckpoint } from './persistence/checkpoint-store.js';
export { WebGPUBackend } from './backends/webgpu/webgpu-backend.js';
export { GpuTensor } from './backends/webgpu/gpu-tensor.js';
export { WebGPUCommandBatch } from './backends/webgpu/command-batch.js';
export type {
  WebGPUBackendOptions,
  WebGPUProfileEvent,
  GpuAdamWOptions,
} from './backends/webgpu/webgpu-backend.js';

export { evaluateConceptCoverage } from './evaluation/concept-coverage.js';
export type { ConceptCoverageResult } from './evaluation/concept-coverage.js';

export { auditCorpusSplits } from './evaluation/corpus-audit.js';
export type { CorpusAuditReport, CorpusSplitOverlap, CorpusSplitSummary } from './evaluation/corpus-audit.js';
export { evaluateQuestionSet } from './evaluation/question-set.js';
export type { EvaluatedQuestion, GeneratedAnswer, QuestionSetEvaluation } from './evaluation/question-set.js';

export { GpuAutogradGraph, GpuValue } from './backends/webgpu/autograd.js';
export type {
  GpuAdamWDeviceEntry,
  GpuAdamWDeviceOptions,
  GpuAutogradBackend,
  GpuTrainingBackend,
} from './backends/webgpu/autograd.js';
