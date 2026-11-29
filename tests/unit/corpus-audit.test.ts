import assert from 'node:assert/strict';
import test from 'node:test';
import { auditCorpusSplits } from '../../src/evaluation/corpus-audit.js';
import type { CorpusDocument, EvaluationQuestion } from '../../src/dataset/corpus.js';

function document(id: string, source: string, content = `Content for ${id}`): CorpusDocument {
  return { id, topic: 'futures', title: `Title ${id}`, source, content };
}

function question(id: string, source: string): EvaluationQuestion {
  return {
    id,
    topic: 'futures',
    question: `Question ${id}`,
    expectedConcepts: ['future state'],
    source,
  };
}

test('corpus audit accepts source-disjoint splits and reports stable summaries', () => {
  const report = auditCorpusSplits(
    [document('train-1', 'https://example.com/train')],
    [document('validation-1', 'https://example.com/validation')],
    [question('test-1', 'https://example.com/test')],
  );

  assert.equal(report.status, 'passed');
  assert.deepEqual(report.issues, []);
  assert.equal(report.training.records, 1);
  assert.equal(report.training.uniqueSources, 1);
  assert.equal(report.validation.records, 1);
  assert.equal(report.test.records, 1);
});

test('corpus audit detects cross-split source reuse after URL normalization', () => {
  const report = auditCorpusSplits(
    [document('train-1', 'https://example.com/source/#training')],
    [document('validation-1', 'https://example.com/source')],
    [question('test-1', 'https://example.com/test')],
  );

  assert.equal(report.status, 'failed');
  assert.deepEqual(report.overlaps.trainingValidationSources, ['https://example.com/source']);
});

test('corpus audit detects duplicate IDs and normalized document content', () => {
  const report = auditCorpusSplits(
    [document('shared-id', 'https://example.com/train', 'Same   content.')],
    [document('shared-id', 'https://example.com/validation', 'same content')],
    [question('test-1', 'https://example.com/test')],
  );

  assert.equal(report.status, 'failed');
  assert.deepEqual(report.duplicateIds, ['shared-id']);
  assert.equal(report.overlaps.duplicateTrainingValidationContent.length, 1);
});
