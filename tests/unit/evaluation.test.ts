import assert from 'node:assert/strict';
import test from 'node:test';
import { evaluateConceptCoverage } from '../../src/evaluation/concept-coverage.js';

test('concept coverage performs normalized exact phrase matching', () => {
  const result = evaluateConceptCoverage(
    'A Future returns Poll::Pending when it cannot currently make progress.',
    ['poll pending', 'make progress', 'starts a new thread'],
  );

  assert.equal(result.score, 2 / 3);
  assert.deepEqual(result.matched, ['poll pending', 'make progress']);
  assert.deepEqual(result.missing, ['starts a new thread']);
});

test('concept coverage rejects empty prompts and expected concepts', () => {
  assert.throws(() => evaluateConceptCoverage('', ['future']), /must not be empty/);
  assert.throws(() => evaluateConceptCoverage('some output', []), /must not be empty/);
});


test('concept coverage respects phrase boundaries', () => {
  const result = evaluateConceptCoverage('The future is not ready.', ['no', 'not ready']);
  assert.equal(result.score, 1 / 2);
  assert.deepEqual(result.matched, ['not ready']);
  assert.deepEqual(result.missing, ['no']);
});

test('concept coverage rejects duplicate normalized concepts and punctuation-only output', () => {
  assert.throws(
    () => evaluateConceptCoverage('future state', ['future-state', 'FUTURE state']),
    /must be unique after normalization/,
  );
  assert.throws(
    () => evaluateConceptCoverage('...', ['future']),
    /must contain letters or numbers/,
  );
});


test('concept coverage respects phrase boundaries', () => {
  const result = evaluateConceptCoverage('The future is not ready.', ['no', 'not ready']);
  assert.equal(result.score, 1 / 2);
  assert.deepEqual(result.matched, ['not ready']);
  assert.deepEqual(result.missing, ['no']);
});

test('concept coverage rejects duplicate normalized concepts and punctuation-only output', () => {
  assert.throws(
    () => evaluateConceptCoverage('future state', ['future-state', 'FUTURE state']),
    /must be unique after normalization/,
  );
  assert.throws(
    () => evaluateConceptCoverage('...', ['future']),
    /must contain letters or numbers/,
  );
});
