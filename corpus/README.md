# Rust async corpus

The corpus is split by source:

- `train/` contains documents used for parameter updates.
- `validation/` contains held-out prose used to calculate validation loss.
- `test/` contains held-out questions and expected concepts for generation review.

The current snapshot contains 20 training documents, 3 validation documents and 6 test questions. All three splits use distinct canonical source URLs. Multiple questions may cite the same source within the test split.

A source URL must belong to one split only. The audit canonicalizes URLs by removing URL fragments and trailing slashes, then checks source separation, duplicate IDs and normalized training/validation content. Run the audit with `pnpm corpus:audit`; it is also part of `pnpm check`.

Training and validation records use the fields `id`, `topic`, `title`, `source` and `content`. Test records use `id`, `topic`, `question`, `expected_concepts` and `source`.

Each JSONL line is one UTF-8 JSON object. The `source` field records the primary documentation used to verify the material. Test questions are kept outside the training token stream.

The byte tokenizer encodes each document independently with BOS and EOS markers before dataset packing. Dataset windows are sampled deterministically from the packed token stream when supplied a seeded random generator.

Question-set evaluation reports both macro-average question coverage and micro-average concept coverage. Expected-concept coverage is a normalized phrase-matching baseline. It measures whether reference phrases appear in generated text; it does not determine whether an answer is factually correct or semantically equivalent.
