# Rust async corpus

The corpus is organized into three splits:

- `train/` contains documents used for parameter updates.
- `validation/` contains held-out prose used to calculate validation loss.
- `test/` contains held-out questions and expected concepts for generation review.

Training and validation records use the fields `id`, `topic`, `title`, `source` and `content`. Test records use `id`, `topic`, `question`, `expected_concepts` and `source`.

Each JSONL line is one UTF-8 JSON object. The `source` field records the primary documentation used to verify the material.

The byte tokenizer encodes each document independently with BOS and EOS markers before dataset packing. Test questions remain separate from the training token stream.
