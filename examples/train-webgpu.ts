import { parseCorpusJsonl } from '../src/dataset/corpus.js';
import { TokenDataset } from '../src/dataset/token-dataset.js';
import { WebGPUBackend } from '../src/backends/webgpu/webgpu-backend.js';
import { Transformer } from '../src/nn/transformer.js';
import { Trainer } from '../src/training/trainer.js';
import { encodeCheckpoint } from '../src/persistence/checkpoint.js';
import type { TrainingCallbacks } from '../src/training/trainer.js';

export interface RustMindWebGPUExperiment {
  readonly model: Transformer;
  readonly trainer: Trainer;
  readonly training: Awaited<ReturnType<Trainer['trainWebGPU']>>;
  readonly validationBefore: ReturnType<Trainer['evaluate']>;
  readonly validationAfter: ReturnType<Trainer['evaluate']>;
  readonly checkpoint: Uint8Array;
  readonly dispose: () => Promise<void>;
}

export async function trainRustAsyncInBrowser(
  trainingJsonl: string,
  validationJsonl: string,
  steps: number,
  callbacks: TrainingCallbacks = {},
): Promise<RustMindWebGPUExperiment> {
  const trainingDocuments = parseCorpusJsonl(trainingJsonl);
  const validationDocuments = parseCorpusJsonl(validationJsonl);
  const trainingDataset = new TokenDataset(
    trainingDocuments.map((document) => `${document.title}\n\n${document.content}`),
  );
  const validationDataset = new TokenDataset(
    validationDocuments.map((document) => `${document.title}\n\n${document.content}`),
  );
  // A reduced profile keeps the first browser experiment practical.
  const model = new Transformer(
    {
      vocabSize: 260,
      dModel: 32,
      numLayers: 2,
      numHeads: 4,
      contextLength: 64,
      ffnDim: 128,
      layerNormEpsilon: 1e-5,
    },
    20261129,
  );
  const trainer = new Trainer(model, {
    batchSize: 2,
    sequenceLength: 48,
    optimizer: {
      learningRate: 1e-3,
      weightDecay: 0.01,
      maxGradientNorm: 1,
    },
    seed: 20261129,
  });
  const backend = await WebGPUBackend.create();

  try {
    const validationBefore = trainer.evaluate(validationDataset, 4);
    const training = await trainer.trainWebGPU(trainingDataset, steps, backend, callbacks);
    const validationAfter = trainer.evaluate(validationDataset, 4);
    const checkpoint = encodeCheckpoint(model, trainer);

    return {
      model,
      trainer,
      training,
      validationBefore,
      validationAfter,
      checkpoint,
      dispose: async () => {
        await trainer.disposeWebGPUState(backend);
        await backend.dispose();
      },
    };
  } catch (error) {
    await trainer.disposeWebGPUState(backend).catch(() => undefined);
    await backend.dispose();
    throw error;
  }
}
