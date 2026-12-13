import assert from 'node:assert/strict';
import test from 'node:test';
import { evaluateQuestionSet } from '../../src/evaluation/question-set.js';
import type { EvaluationQuestion } from '../../src/dataset/corpus.js';

const questions: readonly EvaluationQuestion[] = [
  {
    id: 'await',
    topic: 'await',
    question: 'What does await do?',
    expectedConcepts: ['suspends the current task', 'does not spawn a thread'],
    source: 'https://example.com/await',
  },
  {
    id: 'pin',
    topic: 'pinning',
    question: 'What does Pin guarantee?',
    expectedConcepts: ['stable address'],
    source: 'https://example.com/pin',
  },
];

test('question-set evaluation reports macro and micro concept coverage', () => {
  const result = evaluateQuestionSet(questions, [
    { questionId: 'pin', text: 'Pin provides a stable address.' },
    { questionId: 'await', text: 'Await suspends the current task.' },
  ]);

  assert.equal(result.questionCount, 2);
  assert.equal(result.macroScore, 0.75);
  assert.equal(result.microScore, 2 / 3);
  assert.equal(result.matchedConcepts, 2);
  assert.equal(result.expectedConcepts, 3);
  assert.deepEqual(
    result.perQuestion.map((entry) => entry.id),
    ['await', 'pin'],
  );
});

test('question-set evaluation rejects incomplete, duplicate and unknown answers', () => {
  assert.throws(
    () => evaluateQuestionSet(questions, [{ questionId: 'await', text: 'Await suspends.' }]),
    /does not match question count/,
  );
  assert.throws(
    () =>
      evaluateQuestionSet(questions, [
        { questionId: 'await', text: 'Await suspends.' },
        { questionId: 'await', text: 'Another answer.' },
      ]),
    /Duplicate generated answer/,
  );
  assert.throws(
    () =>
      evaluateQuestionSet(questions, [
        { questionId: 'await', text: 'Await suspends.' },
        { questionId: 'other', text: 'Unknown question.' },
      ]),
    /unknown question/,
  );
});
