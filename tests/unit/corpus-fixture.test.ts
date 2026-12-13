import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { resolve } from 'node:path';
import test from 'node:test';
import { parseCorpusJsonl, parseEvaluationJsonl } from '../../src/dataset/corpus.js';
import { auditCorpusSplits } from '../../src/evaluation/corpus-audit.js';
import { evaluateQuestionSet } from '../../src/evaluation/question-set.js';

test('checked-in corpus has complete, source-disjoint training, validation and test splits', async () => {
  const root = process.cwd();
  const [trainingText, validationText, testText] = await Promise.all([
    readFile(resolve(root, 'corpus/train/foundations.jsonl'), 'utf8'),
    readFile(resolve(root, 'corpus/validation/core-concepts.jsonl'), 'utf8'),
    readFile(resolve(root, 'corpus/test/questions.jsonl'), 'utf8'),
  ]);
  const training = parseCorpusJsonl(trainingText);
  const validation = parseCorpusJsonl(validationText);
  const questions = parseEvaluationJsonl(testText);
  const report = auditCorpusSplits(training, validation, questions);

  assert.equal(report.status, 'passed', report.issues.join('\n'));
  assert.equal(training.length, 61);
  assert.equal(validation.length, 20);
  assert.equal(questions.length, 34);
  assert.deepEqual(report.duplicateIds, []);
  assert.deepEqual(report.overlaps.trainingValidationSources, []);
  assert.deepEqual(report.overlaps.trainingTestSources, []);
  assert.deepEqual(report.overlaps.validationTestSources, []);
  assert.deepEqual(report.overlaps.duplicateTrainingValidationContent, []);

  const perfectRubricAnswers = questions.map((question) => ({
    questionId: question.id,
    text: question.expectedConcepts.join('. '),
  }));
  const evaluation = evaluateQuestionSet(questions, perfectRubricAnswers);
  assert.equal(evaluation.macroScore, 1);
  assert.equal(evaluation.microScore, 1);
});
