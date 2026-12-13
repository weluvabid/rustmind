import { readFile, writeFile } from 'node:fs/promises';
import { basename, resolve } from 'node:path';
import { performance } from 'node:perf_hooks';
import { parseCorpusJsonl } from '../src/dataset/corpus.js';
import { TokenDataset } from '../src/dataset/token-dataset.js';
import { Transformer } from '../src/nn/transformer.js';
import { Trainer } from '../src/training/trainer.js';
import { Generator } from '../src/inference/generator.js';
import { decodeCheckpoint, restoreCheckpoint } from '../src/persistence/checkpoint.js';

const inputPath = process.argv[2];
if (inputPath === undefined)
  throw new Error('Usage: pnpm diagnose:checkpoint -- <checkpoint.rmckpt> [report.json]');
const started = performance.now();
const bytes = new Uint8Array(await readFile(resolve(inputPath)));
const checkpoint = decodeCheckpoint(bytes);
const model = new Transformer(checkpoint.config, checkpoint.trainer.randomState);
// Checkpoints serialize an unset gradient-clipping limit as `null`, while the
// runtime optimizer config represents that state by omitting the optional field.
const { maxGradientNorm, ...optimizerConfig } = checkpoint.optimizer.config;
const trainer = new Trainer(model, {
  batchSize: checkpoint.trainer.batchSize,
  sequenceLength: checkpoint.trainer.sequenceLength,
  optimizer: {
    ...optimizerConfig,
    ...(maxGradientNorm === null ? {} : { maxGradientNorm }),
  },
  seed: checkpoint.trainer.randomState,
});
restoreCheckpoint(checkpoint, model, trainer);
const generator = new Generator(model);
const prompts = ['Rust is', 'A Future in Rust represents', 'Ownership in Rust'];
const generation = prompts.map((prompt) => {
  const result = generator.generate(prompt, { maxNewTokens: 96, temperature: 0, topK: 1 });
  return {
    prompt,
    text: result.text,
    tokenIds: Array.from(result.tokenIds),
    generatedTokens: result.generatedTokens,
    replacementCharacters: (result.text.match(/\uFFFD/gu) ?? []).length,
    controlCharacters: (result.text.match(/[\u0000-\u0008\u000B\u000C\u000E-\u001F\u007F]/gu) ?? []).length,
  };
});
const trainingDocuments = parseCorpusJsonl(await readFile(resolve('corpus/train/foundations.jsonl'), 'utf8'));
const validationDocuments = parseCorpusJsonl(
  await readFile(resolve('corpus/validation/core-concepts.jsonl'), 'utf8'),
);
const training = new TokenDataset(
  trainingDocuments.map((document) => `${document.title}\n\n${document.content}`),
);
const validation = new TokenDataset(
  validationDocuments.map((document) => `${document.title}\n\n${document.content}`),
);
const trainingMetrics = trainer.evaluate(training, 16);
const validationMetrics = trainer.evaluate(validation, 16);
const parameters = model.getParameterState().map((parameter) => {
  let min = Infinity;
  let max = -Infinity;
  let sum = 0;
  let squared = 0;
  let nonFinite = 0;
  for (const value of parameter.values) {
    if (!Number.isFinite(value)) {
      nonFinite += 1;
      continue;
    }
    min = Math.min(min, value);
    max = Math.max(max, value);
    sum += value;
    squared += value * value;
  }
  const count = parameter.values.length - nonFinite;
  return {
    name: parameter.name,
    shape: parameter.shape,
    count: parameter.values.length,
    nonFinite,
    min,
    max,
    mean: count ? sum / count : null,
    rms: count ? Math.sqrt(squared / count) : null,
  };
});
const report = {
  schemaVersion: 1,
  generatedAt: new Date().toISOString(),
  source: basename(inputPath),
  checkpoint: {
    byteLength: bytes.byteLength,
    createdAt: checkpoint.createdAt,
    format: 1,
    step: checkpoint.trainer.step,
    optimizerStep: checkpoint.optimizer.step,
    config: checkpoint.config,
    batchSize: checkpoint.trainer.batchSize,
    sequenceLength: checkpoint.trainer.sequenceLength,
    optimizer: checkpoint.optimizer.config,
    parameterTensors: checkpoint.parameters.length,
    parameterCount: checkpoint.parameters.reduce((sum, parameter) => sum + parameter.values.length, 0),
    optimizerParameterTensors: checkpoint.optimizer.parameters.length,
    tokenizer: { kind: 'byte-level UTF-8', vocabSize: checkpoint.config.vocabSize },
  },
  corpus: {
    trainingDocuments: trainingDocuments.length,
    validationDocuments: validationDocuments.length,
    trainingTokens: training.textTokenCount,
    validationTokens: validation.textTokenCount,
  },
  metrics: { training: trainingMetrics, validation: validationMetrics },
  generation,
  parameters,
  durationMilliseconds: performance.now() - started,
};
const outputPath = resolve(process.argv[3] ?? 'experiments/results/checkpoint-diagnostics.json');
await writeFile(outputPath, `${JSON.stringify(report, null, 2)}\n`);
process.stdout.write(
  `${JSON.stringify({ status: 'passed', step: report.checkpoint.step, parameterCount: report.checkpoint.parameterCount, trainingLoss: trainingMetrics.loss, validationLoss: validationMetrics.loss, generation: generation.map(({ prompt, text, replacementCharacters, controlCharacters }) => ({ prompt, text, replacementCharacters, controlCharacters })), outputPath, durationMilliseconds: report.durationMilliseconds }, null, 2)}\n`,
);
