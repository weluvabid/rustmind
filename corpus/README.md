# Rust async corpus

The corpus is split by source:

- `train/` contains documents used for parameter updates.
- `validation/` contains held-out prose used to calculate validation loss and perplexity.
- `test/` contains held-out questions and expected concepts for generation review.

The current snapshot contains **28 training documents, 8 validation documents and 10 test questions**. Training, validation and test use distinct canonical source URLs. Multiple questions may cite the same source within the test split.

Training and validation records use the fields `id`, `topic`, `title`, `source` and `content`. Test records use `id`, `topic`, `question`, `expected_concepts` and `source`.

Each JSONL line is one UTF-8 JSON object. The `source` field records the primary documentation used to verify the material. Test questions are kept outside the training token stream.

The byte tokenizer encodes each document independently with BOS and EOS markers before dataset packing. Dataset windows are sampled deterministically from the packed token stream when supplied a seeded random generator.

The corpus audit checks globally unique record IDs, source separation across all three splits and duplicate normalized documents between training and validation. Run it with `pnpm corpus:audit`; it is also part of `pnpm check`.

Question-set evaluation reports macro-average question coverage and micro-average concept coverage. Expected-concept coverage uses normalized phrase matching.
