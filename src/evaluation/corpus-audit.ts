import type { CorpusDocument, EvaluationQuestion } from '../dataset/corpus.js';

export interface CorpusSplitSummary {
  readonly records: number;
  readonly uniqueSources: number;
  readonly utf8Bytes: number;
  readonly topics: Readonly<Record<string, number>>;
}

export interface CorpusSplitOverlap {
  readonly trainingValidationSources: readonly string[];
  readonly trainingTestSources: readonly string[];
  readonly validationTestSources: readonly string[];
  readonly duplicateTrainingValidationContent: readonly string[];
}

export interface CorpusAuditReport {
  readonly status: 'passed' | 'failed';
  readonly training: CorpusSplitSummary;
  readonly validation: CorpusSplitSummary;
  readonly test: CorpusSplitSummary;
  readonly duplicateIds: readonly string[];
  readonly overlaps: CorpusSplitOverlap;
  readonly issues: readonly string[];
}

function canonicalSource(source: string): string {
  const url = new URL(source);
  url.hash = '';
  url.pathname = url.pathname.replace(/\/+$/u, '') || '/';
  return url.href.replace(/\/$/u, '');
}

function normalizeContent(value: string): string {
  return value
    .normalize('NFKC')
    .toLocaleLowerCase('en-US')
    .replace(/[^\p{L}\p{N}]+/gu, ' ')
    .trim()
    .replace(/\s+/gu, ' ');
}

function summarize(
  records: readonly {
    readonly topic: string;
    readonly source: string;
    readonly title?: string;
    readonly content?: string;
    readonly question?: string;
  }[],
): CorpusSplitSummary {
  const topics: Record<string, number> = Object.create(null) as Record<string, number>;
  const sources = new Set<string>();
  let utf8Bytes = 0;
  const encoder = new TextEncoder();

  for (const record of records) {
    topics[record.topic] = (topics[record.topic] ?? 0) + 1;
    sources.add(canonicalSource(record.source));
    utf8Bytes += encoder.encode(record.title ?? record.question ?? '').byteLength;
    utf8Bytes += encoder.encode(record.content ?? '').byteLength;
  }

  return Object.freeze({
    records: records.length,
    uniqueSources: sources.size,
    utf8Bytes,
    topics: Object.freeze(
      Object.fromEntries(Object.entries(topics).sort(([left], [right]) => left.localeCompare(right))),
    ),
  });
}

function intersection(left: ReadonlySet<string>, right: ReadonlySet<string>): readonly string[] {
  return Object.freeze([...left].filter((value) => right.has(value)).sort());
}

function sourcesOf(records: readonly { readonly source: string }[]): Set<string> {
  return new Set(records.map((record) => canonicalSource(record.source)));
}

export function auditCorpusSplits(
  training: readonly CorpusDocument[],
  validation: readonly CorpusDocument[],
  test: readonly EvaluationQuestion[],
): CorpusAuditReport {
  const allIds = new Set<string>();
  const duplicateIds = new Set<string>();

  for (const record of [...training, ...validation, ...test]) {
    if (allIds.has(record.id)) {
      duplicateIds.add(record.id);
    }
    allIds.add(record.id);
  }

  const trainingSources = sourcesOf(training);
  const validationSources = sourcesOf(validation);
  const testSources = sourcesOf(test);
  const trainingContent = new Set(
    training.map((record) => normalizeContent(`${record.title}\n${record.content}`)),
  );
  const duplicateContent = new Set(
    validation
      .map((record) => normalizeContent(`${record.title}\n${record.content}`))
      .filter((content) => trainingContent.has(content)),
  );

  const overlaps: CorpusSplitOverlap = Object.freeze({
    trainingValidationSources: intersection(trainingSources, validationSources),
    trainingTestSources: intersection(trainingSources, testSources),
    validationTestSources: intersection(validationSources, testSources),
    duplicateTrainingValidationContent: Object.freeze([...duplicateContent].sort()),
  });

  const issues: string[] = [];

  if (duplicateIds.size > 0) {
    issues.push(`Duplicate IDs across splits: ${[...duplicateIds].sort().join(', ')}`);
  }
  if (overlaps.trainingValidationSources.length > 0) {
    issues.push(`Training/validation source overlap: ${overlaps.trainingValidationSources.join(', ')}`);
  }
  if (overlaps.trainingTestSources.length > 0) {
    issues.push(`Training/test source overlap: ${overlaps.trainingTestSources.join(', ')}`);
  }
  if (overlaps.validationTestSources.length > 0) {
    issues.push(`Validation/test source overlap: ${overlaps.validationTestSources.join(', ')}`);
  }
  if (overlaps.duplicateTrainingValidationContent.length > 0) {
    issues.push(
      `Duplicate normalized documents across training/validation: ${overlaps.duplicateTrainingValidationContent.length}`,
    );
  }
  if (training.length === 0 || validation.length === 0 || test.length === 0) {
    issues.push('Training, validation and test splits must all contain records');
  }

  return Object.freeze({
    status: issues.length === 0 ? 'passed' : 'failed',
    training: summarize(training),
    validation: summarize(validation),
    test: summarize(test),
    duplicateIds: Object.freeze([...duplicateIds].sort()),
    overlaps,
    issues: Object.freeze(issues),
  });
}
