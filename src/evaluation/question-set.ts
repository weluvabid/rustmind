import type { EvaluationQuestion } from '../dataset/corpus.js';
import { evaluateConceptCoverage } from './concept-coverage.js';

export interface GeneratedAnswer {
  readonly questionId: string;
  readonly text: string;
}

export interface EvaluatedQuestion {
  readonly id: string;
  readonly topic: string;
  readonly score: number;
  readonly matched: readonly string[];
  readonly missing: readonly string[];
}

export interface QuestionSetEvaluation {
  readonly questionCount: number;
  readonly macroScore: number;
  readonly microScore: number;
  readonly matchedConcepts: number;
  readonly expectedConcepts: number;
  readonly perQuestion: readonly EvaluatedQuestion[];
}

/** Evaluate a complete answer set; missing, duplicate and unknown IDs are errors. */
export function evaluateQuestionSet(
  questions: readonly EvaluationQuestion[],
  answers: readonly GeneratedAnswer[],
): QuestionSetEvaluation {
  if (questions.length === 0) {
    throw new RangeError('questions must not be empty');
  }
  if (answers.length !== questions.length) {
    throw new RangeError(`answer count ${answers.length} does not match question count ${questions.length}`);
  }

  const questionIds = new Set<string>();
  for (const question of questions) {
    if (questionIds.has(question.id)) {
      throw new Error(`Duplicate evaluation question ID '${question.id}'`);
    }
    questionIds.add(question.id);
  }

  const answerById = new Map<string, string>();
  for (const answer of answers) {
    if (answer.questionId.trim().length === 0) {
      throw new TypeError('Generated answer requires a non-empty questionId');
    }
    if (answerById.has(answer.questionId)) {
      throw new Error(`Duplicate generated answer for question '${answer.questionId}'`);
    }
    if (!questionIds.has(answer.questionId)) {
      throw new Error(`Generated answer references unknown question '${answer.questionId}'`);
    }
    answerById.set(answer.questionId, answer.text);
  }

  const perQuestion: EvaluatedQuestion[] = [];
  let macroScore = 0;
  let matchedConcepts = 0;
  let expectedConcepts = 0;

  for (const question of questions) {
    const answer = answerById.get(question.id);
    if (answer === undefined) {
      throw new Error(`Missing generated answer for question '${question.id}'`);
    }

    const result = evaluateConceptCoverage(answer, question.expectedConcepts);
    perQuestion.push(
      Object.freeze({
        id: question.id,
        topic: question.topic,
        score: result.score,
        matched: result.matched,
        missing: result.missing,
      }),
    );
    macroScore += result.score;
    matchedConcepts += result.matched.length;
    expectedConcepts += question.expectedConcepts.length;
  }

  return Object.freeze({
    questionCount: questions.length,
    macroScore: macroScore / questions.length,
    microScore: matchedConcepts / expectedConcepts,
    matchedConcepts,
    expectedConcepts,
    perQuestion: Object.freeze(perQuestion),
  });
}
