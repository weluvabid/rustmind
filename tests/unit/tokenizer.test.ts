import assert from 'node:assert/strict';
import test from 'node:test';
import { ByteTokenizer, SPECIAL_TOKENS, VOCAB_SIZE } from '../../src/tokenizer/byte-tokenizer.js';

test('byte tokenizer round-trips Rust source and Unicode', () => {
  const tokenizer = new ByteTokenizer();
  const source = 'async fn main() { println!("héllo 🦀"); }';
  const tokens = tokenizer.encode(source);

  assert.equal(tokens[0], SPECIAL_TOKENS.bos);
  assert.equal(tokens[tokens.length - 1], SPECIAL_TOKENS.eos);
  assert.equal(tokenizer.decode(tokens), source);
  assert.equal(VOCAB_SIZE, 260);
});

test('tokenizer rejects out-of-range IDs', () => {
  const tokenizer = new ByteTokenizer();
  assert.throws(() => tokenizer.decode(Int32Array.of(260)), /outside vocabulary/);
});
