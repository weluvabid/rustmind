import { Random } from '../core/random.js';

export interface SamplingOptions {
  readonly temperature?: number;
  readonly topK?: number;
}

export function sampleNextToken(
  logits: Float32Array,
  random: Random,
  options: SamplingOptions = {},
): number {
  if (logits.length === 0) {
    throw new RangeError('Cannot sample from an empty logits vector');
  }

  const temperature = options.temperature ?? 1;
  const topK = options.topK ?? logits.length;

  if (!Number.isFinite(temperature) || temperature < 0) {
    throw new RangeError('temperature must be finite and non-negative');
  }

  if (!Number.isSafeInteger(topK) || topK <= 0) {
    throw new RangeError('topK must be a positive integer');
  }

  let bestIndex = 0;

  for (let index = 0; index < logits.length; index += 1) {
    if (!Number.isFinite(logits[index])) {
      throw new RangeError(`Non-finite logit at index ${index}`);
    }

    if (logits[index]! > logits[bestIndex]!) {
      bestIndex = index;
    }
  }

  if (temperature === 0 || topK === 1) {
    return bestIndex;
  }

  const candidates = Array.from({ length: logits.length }, (_, index) => index)
    .sort((left, right) => logits[right]! - logits[left]!)
    .slice(0, Math.min(topK, logits.length));
  const maximum = logits[candidates[0]!]! / temperature;
  const weights = candidates.map((index) => Math.exp(logits[index]! / temperature - maximum));
  const total = weights.reduce((sum, value) => sum + value, 0);

  if (!Number.isFinite(total) || total <= 0) {
    throw new RangeError('Sampling distribution has an invalid normalization constant');
  }

  let threshold = random.next() * total;

  for (let index = 0; index < candidates.length; index += 1) {
    threshold -= weights[index]!;

    if (threshold <= 0) {
      return candidates[index]!;
    }
  }

  return candidates[candidates.length - 1]!;
}
