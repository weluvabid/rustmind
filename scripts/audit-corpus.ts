import { readFile } from 'node:fs/promises';
import { resolve } from 'node:path';
import { auditCorpusSplits } from '../src/evaluation/corpus-audit.js';
import { parseCorpusJsonl, parseEvaluationJsonl } from '../src/dataset/corpus.js';

const root = process.cwd();
const [trainingSource, validationSource, testSource] = await Promise.all([
  readFile(resolve(root, 'corpus/train/foundations.jsonl'), 'utf8'),
  readFile(resolve(root, 'corpus/validation/core-concepts.jsonl'), 'utf8'),
  readFile(resolve(root, 'corpus/test/questions.jsonl'), 'utf8'),
]);

const report = auditCorpusSplits(
  parseCorpusJsonl(trainingSource),
  parseCorpusJsonl(validationSource),
  parseEvaluationJsonl(testSource),
);

process.stdout.write(`${JSON.stringify(report, null, 2)}\n`);

if (report.status !== 'passed') {
  process.exitCode = 1;
}
