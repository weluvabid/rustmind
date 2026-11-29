export interface ModelConfig {
  readonly vocabSize: number;
  readonly dModel: number;
  readonly numLayers: number;
  readonly numHeads: number;
  readonly contextLength: number;
  readonly ffnDim: number;
  readonly layerNormEpsilon: number;
}

export const MIN_BYTE_VOCAB_SIZE = 260;

export const DEFAULT_MODEL_CONFIG: ModelConfig = Object.freeze({
  vocabSize: 260,
  dModel: 128,
  numLayers: 4,
  numHeads: 4,
  contextLength: 256,
  ffnDim: 512,
  layerNormEpsilon: 1e-5,
});

export function validateModelConfig(config: ModelConfig): void {
  const positiveIntegers: (keyof ModelConfig)[] = [
    'vocabSize',
    'dModel',
    'numLayers',
    'numHeads',
    'contextLength',
    'ffnDim',
  ];

  for (const key of positiveIntegers) {
    const value = config[key];

    if (!Number.isSafeInteger(value) || value <= 0) {
      throw new RangeError(`${key} must be a positive safe integer`);
    }
  }

  if (config.vocabSize < MIN_BYTE_VOCAB_SIZE) {
    throw new RangeError(`vocabSize must be at least ${MIN_BYTE_VOCAB_SIZE} for the byte tokenizer`);
  }

  if (config.dModel % config.numHeads !== 0) {
    throw new RangeError('dModel must be divisible by numHeads');
  }

  if (!Number.isFinite(config.layerNormEpsilon) || config.layerNormEpsilon <= 0) {
    throw new RangeError('layerNormEpsilon must be a positive finite number');
  }
}
