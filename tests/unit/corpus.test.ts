import assert from 'node:assert/strict';
import test from 'node:test';
import { parseCorpusJsonl, parseEvaluationJsonl } from '../../src/dataset/corpus.js';

test('corpus parser validates records and rejects duplicate IDs', () => {
  const document = {
    id: 'future',
    topic: 'futures',
    title: 'The Future trait',
    source: 'https://doc.rust-lang.org/std/future/trait.Future.html',
    content: 'A Future represents an asynchronous computation.',
  };
  const parsed = parseCorpusJsonl(JSON.stringify(document));

  assert.equal(parsed.length, 1);
  assert.equal(parsed[0]!.id, 'future');
  assert.throws(
    () => parseCorpusJsonl(`${JSON.stringify(document)}\n${JSON.stringify(document)}`),
    /Duplicate corpus document ID/,
  );
});

test('corpus parser rejects non-HTTPS provenance', () => {
  const document = {
    id: 'future',
    topic: 'futures',
    title: 'The Future trait',
    source: 'http://example.com/future',
    content: 'A Future represents an asynchronous computation.',
  };

  assert.throws(() => parseCorpusJsonl(JSON.stringify(document)), /must use HTTPS/);
});

test('evaluation parser preserves expected concepts without treating questions as training documents', () => {
  const question = {
    id: 'test-await',
    topic: 'await',
    question: 'Does await create a thread?',
    expected_concepts: ['does not create a thread', 'suspends the state machine'],
    source: 'https://doc.rust-lang.org/reference/expressions/await-expr.html',
  };
  const parsed = parseEvaluationJsonl(JSON.stringify(question));

  assert.equal(parsed.length, 1);
  assert.equal(parsed[0]!.question, question.question);
  assert.deepEqual(parsed[0]!.expectedConcepts, question.expected_concepts);
  assert.throws(() => parseCorpusJsonl(JSON.stringify(question)), /title/);
});
