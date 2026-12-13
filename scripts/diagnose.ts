import { readFile, writeFile } from 'node:fs/promises';
import { mkdir } from 'node:fs/promises';
import { resolve } from 'node:path';
import { performance } from 'node:perf_hooks';
import { Random } from '../src/core/random.js';
import { parseCorpusJsonl } from '../src/dataset/corpus.js';
import { TokenDataset } from '../src/dataset/token-dataset.js';
import { Transformer } from '../src/nn/transformer.js';
import { Trainer } from '../src/training/trainer.js';
import { ByteTokenizer, SPECIAL_TOKENS, VOCAB_SIZE } from '../src/tokenizer/byte-tokenizer.js';
import { Generator } from '../src/inference/generator.js';
import { crossEntropy } from '../src/tensor/tensor.js';
import { encodeCheckpoint, decodeCheckpoint, restoreCheckpoint } from '../src/persistence/checkpoint.js';

const SEED = 20261129;
const outputPath = resolve(process.argv[2] ?? 'experiments/results/diagnostics.json');
const started = performance.now();
const checks: { name: string; passed: boolean; detail: string }[] = [];
const check = (name: string, passed: boolean, detail: string): void => {
  checks.push({ name, passed, detail });
};
const finite = (values: ArrayLike<number>): boolean => {
  for (let index = 0; index < values.length; index += 1) if (!Number.isFinite(values[index])) return false;
  return true;
};

const tokenizer = new ByteTokenizer();
const tokenizerCases = [
  'Rust is a systems programming language.',
  'async fn main() { println!("héllo 🦀"); }',
  'tabs\tnewlines\ntrailing spaces  ',
  'NUL:\u0000 and replacement: �',
];
const tokenizerResults = tokenizerCases.map((input) => {
  const encoded = tokenizer.encode(input);
  const decoded = tokenizer.decode(encoded);
  return {
    inputBytes: new TextEncoder().encode(input).length,
    tokenCount: encoded.length,
    roundTrip: decoded === input,
  };
});
check(
  'tokenizer-round-trip',
  tokenizerResults.every((result) => result.roundTrip),
  `${tokenizerResults.filter((result) => result.roundTrip).length}/${tokenizerResults.length} cases; vocab=${VOCAB_SIZE}; special=${JSON.stringify(SPECIAL_TOKENS)}`,
);

const trainingDocuments = parseCorpusJsonl(await readFile(resolve('corpus/train/foundations.jsonl'), 'utf8'));
const validationDocuments = parseCorpusJsonl(
  await readFile(resolve('corpus/validation/core-concepts.jsonl'), 'utf8'),
);
const testQuestions = (await readFile(resolve('corpus/test/questions.jsonl'), 'utf8'))
  .split(/\r?\n/u)
  .filter((line) => line.trim().length > 0).length;
const toText = (document: (typeof trainingDocuments)[number]): string =>
  `${document.title}\n\n${document.content}`;
const training = new TokenDataset(trainingDocuments.map(toText));
const validation = new TokenDataset(validationDocuments.map(toText));
const documentLengths = trainingDocuments.map((document) => tokenizer.encode(toText(document)).length - 2);
const corpus = {
  trainingDocuments: trainingDocuments.length,
  validationDocuments: validationDocuments.length,
  heldOutQuestions: testQuestions,
  trainingTokensIncludingSpecial: training.length,
  validationTokensIncludingSpecial: validation.length,
  trainingTextBytes: training.metadata.bytes,
  documentTokenLength: {
    min: Math.min(...documentLengths),
    median: [...documentLengths].sort((a, b) => a - b)[Math.floor(documentLengths.length / 2)]!,
    max: Math.max(...documentLengths),
  },
  documentsExceedingContext64: documentLengths.filter((length) => length > 64).length,
};
check(
  'corpus-loaded',
  trainingDocuments.length > 0 && validationDocuments.length > 0,
  `${corpus.trainingDocuments} train docs, ${corpus.validationDocuments} validation docs, ${testQuestions} held-out questions`,
);

const sampled = training.sampleBatch(2, 48, new Random(SEED));
const sampleAlignment = Array.from({ length: sampled.batchSize }, (_, batch) => {
  const offset = batch * sampled.sequenceLength;
  for (let time = 0; time + 1 < sampled.sequenceLength; time += 1) {
    if (sampled.targets[offset + time] !== sampled.inputs[offset + time + 1]) return false;
  }
  return true;
}).every(Boolean);
const targetRange = sampled.targets.every((token) => token >= 0 && token < VOCAB_SIZE);
check(
  'dataset-target-range',
  targetRange,
  `sampled ${sampled.targets.length} next-token targets; all within [0, ${VOCAB_SIZE})`,
);
check(
  'dataset-sample-shape',
  sampled.inputs.length === 96 && sampled.targets.length === 96 && sampleAlignment,
  `inputs=${sampled.inputs.length}, targets=${sampled.targets.length}, batch=2, sequence=48`,
);
const decodedSamples = Array.from({ length: sampled.batchSize }, (_, batch) => {
  const offset = batch * sampled.sequenceLength;
  return {
    input: tokenizer.decode(sampled.inputs.subarray(offset, offset + sampled.sequenceLength), false),
    target: tokenizer.decode(sampled.targets.subarray(offset, offset + sampled.sequenceLength), false),
  };
});

const modelConfig = {
  vocabSize: VOCAB_SIZE,
  dModel: 32,
  numLayers: 2,
  numHeads: 4,
  contextLength: 64,
  ffnDim: 128,
  layerNormEpsilon: 1e-5,
} as const;
const trainerConfig = {
  batchSize: 2,
  sequenceLength: 48,
  optimizer: { learningRate: 1e-3, weightDecay: 0.01, maxGradientNorm: 1 },
  seed: SEED,
} as const;
const model = new Transformer(modelConfig, SEED);
const trainer = new Trainer(model, trainerConfig);
const logits = model.forward(sampled.inputs, { batchSize: 2, sequenceLength: 48, trackGradients: false });
const logitsFinite = finite(logits.data);
const initialSampleLoss = crossEntropy(logits, sampled.targets).data[0]!;
check(
  'forward-logits-finite',
  logitsFinite && logits.data.length === 2 * 48 * VOCAB_SIZE,
  `shape=[2,48,${VOCAB_SIZE}], finite=${logitsFinite}, loss=${initialSampleLoss.toFixed(6)}`,
);

model.zeroGrad();
const gradientLogits = model.forward(sampled.inputs, { batchSize: 2, sequenceLength: 48 });
const gradientLoss = crossEntropy(gradientLogits, sampled.targets);
gradientLoss.backward();
const gradientAudit = model.parameters.map(({ name, tensor }) => {
  const gradient = tensor.grad;
  let squaredNorm = 0;
  let nonZero = 0;
  let allFinite = gradient !== undefined;
  if (gradient !== undefined) {
    for (const value of gradient) {
      if (!Number.isFinite(value)) allFinite = false;
      squaredNorm += value * value;
      if (value !== 0) nonZero += 1;
    }
  }
  return {
    name,
    size: tensor.size,
    hasGradient: gradient !== undefined,
    finite: allFinite,
    nonZero,
    norm: Math.sqrt(squaredNorm),
  };
});
const gradientSummary = {
  parameterTensors: gradientAudit.length,
  tensorsWithGradients: gradientAudit.filter((item) => item.hasGradient).length,
  tensorsWithoutGradients: gradientAudit.filter((item) => !item.hasGradient).map((item) => item.name),
  nonFiniteGradientTensors: gradientAudit.filter((item) => !item.finite).map((item) => item.name),
  zeroGradientTensors: gradientAudit
    .filter((item) => item.hasGradient && item.nonZero === 0)
    .map((item) => item.name),
  globalNorm: Math.sqrt(gradientAudit.reduce((sum, item) => sum + item.norm * item.norm, 0)),
};
check(
  'gradient-coverage',
  gradientSummary.tensorsWithoutGradients.length === 0 &&
    gradientSummary.nonFiniteGradientTensors.length === 0 &&
    gradientSummary.globalNorm > 0,
  `${gradientSummary.tensorsWithGradients}/${gradientSummary.parameterTensors} parameter tensors receive finite gradients; global norm=${gradientSummary.globalNorm.toFixed(6)}`,
);

const beforeParameters = model.parameters.map(({ tensor }) => tensor.data.slice());
const oneStep = trainer.trainBatch(sampled);
const changedParameters = model.parameters
  .filter(({ tensor }, index) => {
    const before = beforeParameters[index]!;
    return tensor.data.some((value, offset) => value !== before[offset]);
  })
  .map(({ name }) => name);
check(
  'optimizer-mutates-parameters',
  changedParameters.length > 0 && Number.isFinite(oneStep.gradientNorm),
  `${changedParameters.length}/${model.parameters.length} tensors changed; gradient norm=${oneStep.gradientNorm.toFixed(6)}`,
);

const tinyText = 'Rust is memory safe. Rust uses ownership.';
const tinyTokens = tokenizer.encode(tinyText);
const tinyInputs = tinyTokens.slice(0, -1);
const tinyTargets = tinyTokens.slice(1);
const tinyConfig = {
  vocabSize: VOCAB_SIZE,
  dModel: 16,
  numLayers: 1,
  numHeads: 2,
  contextLength: 64,
  ffnDim: 32,
  layerNormEpsilon: 1e-5,
} as const;
const overfitModel = new Transformer(tinyConfig, SEED ^ 0x0f17);
const overfitTrainer = new Trainer(overfitModel, {
  batchSize: 1,
  sequenceLength: tinyInputs.length,
  optimizer: { learningRate: 0.01, weightDecay: 0, maxGradientNorm: 1 },
  seed: SEED ^ 0x0f18,
});
const fixedBatch = {
  inputs: tinyInputs,
  targets: tinyTargets,
  batchSize: 1,
  sequenceLength: tinyInputs.length,
};
const measureFixedLoss = (): number =>
  crossEntropy(
    overfitModel.forward(tinyInputs, {
      batchSize: 1,
      sequenceLength: tinyInputs.length,
      trackGradients: false,
    }),
    tinyTargets,
  ).data[0]!;
const overfitBefore = measureFixedLoss();
const overfitSteps = Number(process.env['RUSTMIND_DIAGNOSTIC_STEPS'] ?? 300);
if (!Number.isSafeInteger(overfitSteps) || overfitSteps < 1 || overfitSteps > 5000)
  throw new RangeError('RUSTMIND_DIAGNOSTIC_STEPS must be an integer in [1, 5000]');
const overfitLosses: number[] = [];
for (let step = 0; step < overfitSteps; step += 1) {
  overfitTrainer.trainBatch(fixedBatch);
  if ((step + 1) % 10 === 0 || step + 1 === overfitSteps) overfitLosses.push(measureFixedLoss());
}
const overfitAfter = measureFixedLoss();
const overfit = {
  steps: overfitSteps,
  tokenCount: tinyInputs.length,
  initialLoss: overfitBefore,
  finalLoss: overfitAfter,
  lossReduction: overfitBefore - overfitAfter,
  reductionRatio: overfitBefore > 0 ? overfitAfter / overfitBefore : null,
  checkpoints: overfitLosses,
  generated: new Generator(overfitModel).generate('Rust is', { maxNewTokens: 32, temperature: 0, topK: 1 })
    .text,
};
check(
  'tiny-corpus-overfit',
  overfitAfter < overfitBefore * 0.5,
  `fixed-batch loss ${overfitBefore.toFixed(4)} -> ${overfitAfter.toFixed(4)} after ${overfitSteps} steps`,
);

const generator = new Generator(model);
const prompt = 'Rust is';
const greedy = generator.generate(prompt, { maxNewTokens: 48, temperature: 0, topK: 1 });
const cachedGreedy = generator.generateCached(prompt, { maxNewTokens: 48, temperature: 0, topK: 1 });
const cachedParity =
  greedy.tokenIds.length === cachedGreedy.tokenIds.length &&
  greedy.tokenIds.every((token, index) => token === cachedGreedy.tokenIds[index]);
const sampling = [0, 0.7, 1].map((temperature) => {
  const result = generator.generate(prompt, { maxNewTokens: 48, temperature, topK: 40, seed: SEED });
  return { temperature, generatedTokens: result.generatedTokens, text: result.text };
});
check(
  'cached-decoder-parity',
  cachedParity,
  `uncached and KV-cached greedy token IDs ${cachedParity ? 'match' : 'differ'}`,
);

const validationBefore = trainer.evaluate(validation, 4);
const checkpointBytes = encodeCheckpoint(model, trainer);
const decodedCheckpoint = decodeCheckpoint(checkpointBytes);
const restoredModel = new Transformer(modelConfig, SEED ^ 0x9999);
const restoredTrainer = new Trainer(restoredModel, trainerConfig);
restoreCheckpoint(decodedCheckpoint, restoredModel, restoredTrainer);
const checkpointParametersMatch = model.parameters.every(({ tensor }, index) =>
  tensor.data.every((value, offset) => value === restoredModel.parameters[index]!.tensor.data[offset]),
);
const checkpointStateMatch =
  JSON.stringify(trainer.getState()) === JSON.stringify(restoredTrainer.getState());
check(
  'checkpoint-round-trip',
  checkpointParametersMatch && checkpointStateMatch,
  `parameters=${checkpointParametersMatch}, trainer+optimizer state=${checkpointStateMatch}, bytes=${checkpointBytes.byteLength}`,
);
trainer.trainBatch(sampled);
restoredTrainer.trainBatch(sampled);
const resumedParametersMatch = model.parameters.every(({ tensor }, index) =>
  tensor.data.every((value, offset) => value === restoredModel.parameters[index]!.tensor.data[offset]),
);
const resumedStateMatch = JSON.stringify(trainer.getState()) === JSON.stringify(restoredTrainer.getState());
check(
  'checkpoint-resume-determinism',
  resumedParametersMatch && resumedStateMatch,
  `next update parameters=${resumedParametersMatch}, trainer+optimizer state=${resumedStateMatch}`,
);

const report = {
  schemaVersion: 1,
  generatedAt: new Date().toISOString(),
  environment: { node: process.version, platform: process.platform, architecture: process.arch },
  durationMilliseconds: performance.now() - started,
  status: checks.every((item) => item.passed) ? 'passed' : 'failed',
  checks,
  corpus,
  dataset: { sampleAlignment, decodedSamples },
  tokenizer: { cases: tokenizerResults },
  model: {
    config: modelConfig,
    parameterCount: model.parameterCount,
    forward: { logitsFinite, loss: initialSampleLoss, elements: logits.data.length },
  },
  gradients: { ...gradientSummary, parameters: gradientAudit },
  optimizer: { oneStep, changedParameterTensors: changedParameters },
  overfit,
  generation: { prompt, greedy: greedy.text, cachedGreedy: cachedGreedy.text, cachedParity, sampling },
  validationBefore: { loss: validationBefore.loss, perplexity: validationBefore.perplexity },
  checkpoint: {
    byteLength: checkpointBytes.byteLength,
    parametersMatch: checkpointParametersMatch,
    stateMatch: checkpointStateMatch,
    resumedParametersMatch,
    resumedStateMatch,
  },
};
await mkdir(resolve(outputPath, '..'), { recursive: true });
await writeFile(outputPath, `${JSON.stringify(report, null, 2)}\n`);
process.stdout.write(
  `${JSON.stringify({ status: report.status, outputPath, durationMilliseconds: report.durationMilliseconds, failedChecks: checks.filter((item) => !item.passed), overfit: { initialLoss: overfit.initialLoss, finalLoss: overfit.finalLoss, steps: overfit.steps }, generation: { greedy: greedy.text, cachedParity }, gradientSummary }, null, 2)}\n`,
);
if (report.status !== 'passed') process.exitCode = 1;
