import { TokenDataset } from './token-dataset.js';

export interface CorpusDocument {
  readonly id: string;
  readonly topic: string;
  readonly title: string;
  readonly source: string;
  readonly content: string;
}

export function parseCorpusJsonl(source: string): readonly CorpusDocument[] {
  const documents: CorpusDocument[] = [];
  const ids = new Set<string>();
  const lines = source.split(/\r?\n/u);

  for (let index = 0; index < lines.length; index += 1) {
    const line = lines[index]!.trim();

    if (line.length === 0) {
      continue;
    }

    let record: unknown;

    try {
      record = JSON.parse(line) as unknown;
    } catch (error) {
      throw new Error(`Invalid JSON in corpus line ${index + 1}`, { cause: error });
    }

    if (typeof record !== 'object' || record === null || Array.isArray(record)) {
      throw new TypeError(`Corpus line ${index + 1} must be a JSON object`);
    }

    const candidate = record as Record<string, unknown>;
    const fields = ['id', 'topic', 'title', 'source', 'content'] as const;

    for (const field of fields) {
      if (typeof candidate[field] !== 'string' || candidate[field].trim().length === 0) {
        throw new TypeError(`Corpus line ${index + 1} requires a non-empty string field '${field}'`);
      }
    }

    const document = candidate as unknown as CorpusDocument;

    if (ids.has(document.id)) {
      throw new Error(`Duplicate corpus document ID '${document.id}' at line ${index + 1}`);
    }

    let url: URL;

    try {
      url = new URL(document.source);
    } catch (error) {
      throw new TypeError(`Corpus source for '${document.id}' is not a valid URL`, { cause: error });
    }

    if (url.protocol !== 'https:') {
      throw new TypeError(`Corpus source for '${document.id}' must use HTTPS`);
    }

    ids.add(document.id);
    documents.push(Object.freeze({ ...document }));
  }

  if (documents.length === 0) {
    throw new RangeError('Corpus contains no documents');
  }

  return Object.freeze(documents);
}

export function createDatasetFromJsonl(source: string): TokenDataset {
  const documents = parseCorpusJsonl(source);
  return new TokenDataset(documents.map((document) => `${document.title}\n\n${document.content}`));
}

export interface EvaluationQuestion {
  readonly id: string;
  readonly topic: string;
  readonly question: string;
  readonly expectedConcepts: readonly string[];
  readonly source: string;
}

export function parseEvaluationJsonl(source: string): readonly EvaluationQuestion[] {
  const questions: EvaluationQuestion[] = [];
  const ids = new Set<string>();
  const lines = source.split(/\r?\n/u);

  for (let index = 0; index < lines.length; index += 1) {
    const line = lines[index]!.trim();

    if (line.length === 0) {
      continue;
    }

    let record: unknown;

    try {
      record = JSON.parse(line) as unknown;
    } catch (error) {
      throw new Error(`Invalid evaluation JSON in line ${index + 1}`, { cause: error });
    }

    if (typeof record !== 'object' || record === null || Array.isArray(record)) {
      throw new TypeError(`Evaluation line ${index + 1} must be a JSON object`);
    }

    const candidate = record as Record<string, unknown>;

    for (const field of ['id', 'topic', 'question', 'source'] as const) {
      if (typeof candidate[field] !== 'string' || candidate[field].trim().length === 0) {
        throw new TypeError(`Evaluation line ${index + 1} requires a non-empty string field '${field}'`);
      }
    }

    if (
      !Array.isArray(candidate['expected_concepts']) ||
      candidate['expected_concepts'].length === 0 ||
      !candidate['expected_concepts'].every(
        (concept) => typeof concept === 'string' && concept.trim().length > 0,
      )
    ) {
      throw new TypeError(`Evaluation line ${index + 1} requires a non-empty expected_concepts string array`);
    }

    const question = candidate as unknown as {
      id: string;
      topic: string;
      question: string;
      expected_concepts: string[];
      source: string;
    };

    if (ids.has(question.id)) {
      throw new Error(`Duplicate evaluation question ID '${question.id}' at line ${index + 1}`);
    }

    let url: URL;

    try {
      url = new URL(question.source);
    } catch (error) {
      throw new TypeError(`Evaluation source for '${question.id}' is not a valid URL`, { cause: error });
    }

    if (url.protocol !== 'https:') {
      throw new TypeError(`Evaluation source for '${question.id}' must use HTTPS`);
    }

    ids.add(question.id);
    questions.push(
      Object.freeze({
        id: question.id,
        topic: question.topic,
        question: question.question,
        expectedConcepts: Object.freeze([...question.expected_concepts]),
        source: question.source,
      }),
    );
  }

  if (questions.length === 0) {
    throw new RangeError('Evaluation set contains no questions');
  }

  return Object.freeze(questions);
}
