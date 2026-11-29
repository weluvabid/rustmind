export interface ConceptCoverageResult {
  readonly score: number;
  readonly matched: readonly string[];
  readonly missing: readonly string[];
}

function normalizeConcept(value: string): string {
  return value.toLocaleLowerCase('en-US')
    .replace(/[^a-z0-9]+/gu, ' ')
    .trim()
    .replace(/\s+/gu, ' ');
}

/** Exact normalized phrase coverage; this is a lexical baseline, not a semantic evaluator. */
export function evaluateConceptCoverage(
  generatedText: string,
  expectedConcepts: readonly string[],
): ConceptCoverageResult {
  if (generatedText.trim().length === 0) {
    throw new RangeError('generatedText must not be empty');
  }

  if (expectedConcepts.length === 0) {
    throw new RangeError('expectedConcepts must not be empty');
  }

  const normalizedOutput = ` ${normalizeConcept(generatedText)} `;
  if (normalizedOutput.trim().length === 0) {
    throw new RangeError('generatedText must contain letters or numbers');
  }

  const matched: string[] = [];
  const missing: string[] = [];
  const seenConcepts = new Set<string>();

  for (const concept of expectedConcepts) {
    if (concept.trim().length === 0) {
      throw new RangeError('expected concepts must not contain empty strings');
    }

    const normalized = normalizeConcept(concept);

    if (normalized.length === 0) {
      throw new RangeError('expected concepts must contain letters or numbers');
    }
    if (seenConcepts.has(normalized)) {
      throw new RangeError(`expected concepts must be unique after normalization: '${concept}'`);
    }
    seenConcepts.add(normalized);

    if (normalizedOutput.includes(` ${normalized} `)) {
      matched.push(concept);
    } else {
      missing.push(concept);
    }
  }

  return Object.freeze({
    score: matched.length / expectedConcepts.length,
    matched: Object.freeze(matched),
    missing: Object.freeze(missing),
  });
}
