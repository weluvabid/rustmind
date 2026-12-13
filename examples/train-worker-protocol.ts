import type { ModelConfig } from '../src/core/config.js';
import type { AdamWConfig } from '../src/optim/adamw.js';

export interface WorkerTrainingConfig {
  readonly model: ModelConfig;
  readonly batchSize: number;
  readonly sequenceLength: number;
  readonly optimizer: AdamWConfig;
  readonly seed: number;
}

export interface TrainingStepSnapshot {
  readonly step: number;
  readonly loss: number;
  readonly gradientNorm: number;
  readonly clipScale: number;
}

export interface TrainingRunSnapshot {
  readonly completedSteps: number;
  readonly stopped: boolean;
  readonly lastStep: TrainingStepSnapshot | null;
}

export interface GenerationSnapshot {
  readonly tokenIds: Int32Array;
  readonly text: string;
  readonly generatedTokens: number;
}

export interface QuestionEvaluationSnapshot {
  readonly questionCount: number;
  readonly macroScore: number;
  readonly microScore: number;
  readonly matchedConcepts: number;
  readonly expectedConcepts: number;
  readonly perQuestion: readonly {
    readonly id: string;
    readonly topic: string;
    readonly score: number;
    readonly matched: readonly string[];
    readonly missing: readonly string[];
  }[];
}

export interface CheckpointSnapshot {
  readonly id: string;
  readonly createdAt: string;
  readonly byteLength: number;
}

export type TrainingWorkerRequest =
  | { readonly type: 'initialize'; readonly requestId: string; readonly config?: WorkerTrainingConfig }
  | { readonly type: 'train'; readonly runId: string; readonly steps: number }
  | { readonly type: 'cancel'; readonly runId: string }
  | {
      readonly type: 'generate';
      readonly requestId: string;
      readonly prompt: string;
      readonly maxNewTokens: number;
      readonly temperature?: number;
      readonly topK?: number;
    }
  | { readonly type: 'evaluate'; readonly requestId: string; readonly maxNewTokens: number }
  | { readonly type: 'checkpoint-save'; readonly requestId: string; readonly id: string }
  | { readonly type: 'checkpoint-load'; readonly requestId: string; readonly id: string }
  | { readonly type: 'checkpoint-export'; readonly requestId: string; readonly id: string }
  | { readonly type: 'checkpoint-list'; readonly requestId: string }
  | { readonly type: 'checkpoint-delete'; readonly requestId: string; readonly id: string }
  | { readonly type: 'dispose'; readonly requestId: string };

export type TrainingWorkerResponse =
  | {
      readonly type: 'initialized';
      readonly requestId: string;
      readonly step: number;
      readonly trainingTokens: number;
      readonly validationTokens: number;
      readonly validation: { readonly loss: number; readonly perplexity: number };
    }
  | {
      readonly type: 'progress';
      readonly runId: string;
      readonly completedSteps: number;
      readonly totalSteps: number;
      readonly step: TrainingStepSnapshot;
      readonly elapsedMilliseconds: number;
    }
  | {
      readonly type: 'training-complete';
      readonly runId: string;
      readonly result: TrainingRunSnapshot;
      readonly validation: { readonly loss: number; readonly perplexity: number };
    }
  | { readonly type: 'cancelled'; readonly runId: string; readonly completedSteps: number }
  | { readonly type: 'generated'; readonly requestId: string; readonly result: GenerationSnapshot }
  | {
      readonly type: 'evaluation-progress';
      readonly requestId: string;
      readonly completedQuestions: number;
      readonly totalQuestions: number;
      readonly questionId: string;
    }
  | {
      readonly type: 'evaluated';
      readonly requestId: string;
      readonly result: QuestionEvaluationSnapshot;
      readonly elapsedMilliseconds: number;
    }
  | {
      readonly type: 'checkpoint-saved';
      readonly requestId: string;
      readonly id: string;
      readonly byteLength: number;
    }
  | {
      readonly type: 'checkpoint-loaded';
      readonly requestId: string;
      readonly id: string;
      readonly step: number;
    }
  | {
      readonly type: 'checkpoint-exported';
      readonly requestId: string;
      readonly id: string;
      readonly bytes: Uint8Array;
    }
  | {
      readonly type: 'checkpoint-list';
      readonly requestId: string;
      readonly checkpoints: readonly CheckpointSnapshot[];
    }
  | { readonly type: 'checkpoint-deleted'; readonly requestId: string; readonly id: string }
  | { readonly type: 'disposed'; readonly requestId: string }
  | {
      readonly type: 'error';
      readonly requestId?: string;
      readonly runId?: string;
      readonly error: SerializedWorkerError;
    };

export interface SerializedWorkerError {
  readonly name: string;
  readonly message: string;
  readonly stack?: string;
  readonly cause?: string;
}
