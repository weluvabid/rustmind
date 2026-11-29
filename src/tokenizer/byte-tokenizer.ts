export const SPECIAL_TOKENS = Object.freeze({
  bos: 256,
  eos: 257,
  pad: 258,
  unk: 259,
});

export const VOCAB_SIZE = 260;

const encoder = new TextEncoder();
const decoder = new TextDecoder('utf-8', { fatal: false });

/** UTF-8 byte tokenizer with four reserved IDs. It requires no learned vocabulary. */
export class ByteTokenizer {
  encode(text: string, addSpecialTokens = true): Int32Array {
    const bytes = encoder.encode(text);
    const prefix = addSpecialTokens ? 1 : 0;
    const suffix = addSpecialTokens ? 1 : 0;
    const tokens = new Int32Array(prefix + bytes.length + suffix);

    let offset = 0;

    if (addSpecialTokens) {
      tokens[offset] = SPECIAL_TOKENS.bos;
      offset += 1;
    }

    tokens.set(bytes, offset);
    offset += bytes.length;

    if (addSpecialTokens) {
      tokens[offset] = SPECIAL_TOKENS.eos;
    }

    return tokens;
  }

  decode(tokens: ArrayLike<number>, skipSpecialTokens = true): string {
    const bytes = new Uint8Array(tokens.length);
    let length = 0;

    for (let index = 0; index < tokens.length; index += 1) {
      const token = tokens[index]!;

      if (token < 0 || token >= VOCAB_SIZE || !Number.isInteger(token)) {
        throw new RangeError(`Token ID ${token} is outside vocabulary range [0, ${VOCAB_SIZE})`);
      }

      if (token === SPECIAL_TOKENS.eos) {
        break;
      }

      if (token <= 255) {
        bytes[length] = token;
        length += 1;
      } else if (!skipSpecialTokens) {
        throw new Error(`Cannot decode special token ID ${token} as UTF-8 text`);
      }
    }

    return decoder.decode(bytes.subarray(0, length));
  }
}
