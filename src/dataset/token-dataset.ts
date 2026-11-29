import { Random } from '../core/random.js';
import { ByteTokenizer, SPECIAL_TOKENS } from '../tokenizer/byte-tokenizer.js';

export interface TrainingBatch {
  readonly inputs: Int32Array;
  readonly targets: Int32Array;
  readonly batchSize: number;
  readonly sequenceLength: number;
}

export interface DatasetMetadata {
  readonly documents: number;
  readonly tokens: number;
  readonly bytes: number;
}

/** Packed corpus with explicit BOS/EOS boundaries and deterministic random windows. */
export class TokenDataset {
  readonly tokens: Int32Array;
  readonly metadata: DatasetMetadata;

  constructor(documents: readonly string[], tokenizer = new ByteTokenizer()) {
    if (documents.length === 0) {
      throw new RangeError('Dataset requires at least one document');
    }

    const encoded = documents.map((document, index) => {
      if (document.trim().length === 0) {
        throw new RangeError(`Document ${index} is empty`);
      }

      return tokenizer.encode(document);
    });
    const tokenCount = encoded.reduce((total, document) => total + document.length, 0);
    this.tokens = new Int32Array(tokenCount);

    let offset = 0;

    for (const document of encoded) {
      this.tokens.set(document, offset);
      offset += document.length;
    }

    this.metadata = Object.freeze({
      documents: documents.length,
      tokens: tokenCount,
      bytes: tokenCount - documents.length * 2,
    });
  }

  sampleBatch(batchSize: number, sequenceLength: number, random: Random): TrainingBatch {
    if (!Number.isSafeInteger(batchSize) || batchSize <= 0) {
      throw new RangeError('batchSize must be a positive integer');
    }

    if (!Number.isSafeInteger(sequenceLength) || sequenceLength <= 0) {
      throw new RangeError('sequenceLength must be a positive integer');
    }

    const maximumStart = this.tokens.length - sequenceLength - 1;

    if (maximumStart < 0) {
      throw new RangeError(
        `Dataset has ${this.tokens.length} tokens; at least ${sequenceLength + 1} are required`,
      );
    }

    const inputs = new Int32Array(batchSize * sequenceLength);
    const targets = new Int32Array(batchSize * sequenceLength);

    for (let batch = 0; batch < batchSize; batch += 1) {
      const start = Math.floor(random.next() * (maximumStart + 1));
      const outputOffset = batch * sequenceLength;

      for (let time = 0; time < sequenceLength; time += 1) {
        inputs[outputOffset + time] = this.tokens[start + time]!;
        targets[outputOffset + time] = this.tokens[start + time + 1]!;
      }
    }

    return { inputs, targets, batchSize, sequenceLength };
  }

  get length(): number {
    return this.tokens.length;
  }

  /** Count corpus tokens excluding structural BOS/EOS markers. */
  get textTokenCount(): number {
    let count = 0;

    for (const token of this.tokens) {
      if (token !== SPECIAL_TOKENS.bos && token !== SPECIAL_TOKENS.eos) {
        count += 1;
      }
    }

    return count;
  }
}
