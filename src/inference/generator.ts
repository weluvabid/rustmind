import { Random } from '../core/random.js';
import { Transformer } from '../nn/transformer.js';
import type { AsyncMathBackend } from '../tensor/tensor.js';
import { ByteTokenizer, SPECIAL_TOKENS } from '../tokenizer/byte-tokenizer.js';
import { sampleNextToken, SamplingOptions } from './sampler.js';

export interface GenerationOptions extends SamplingOptions {
  readonly maxNewTokens: number;
  readonly seed?: number;
  readonly stopAtEos?: boolean;
}

export interface GenerationResult {
  readonly tokenIds: Int32Array;
  readonly text: string;
  readonly generatedTokens: number;
}

/** Reference autoregressive decoder. It recomputes the full context on each step. */
export class Generator {
  constructor(
    private readonly model: Transformer,
    private readonly tokenizer = new ByteTokenizer(),
  ) {}

  generate(prompt: string, options: GenerationOptions): GenerationResult {
    if (!Number.isSafeInteger(options.maxNewTokens) || options.maxNewTokens < 0) {
      throw new RangeError('maxNewTokens must be a non-negative safe integer');
    }

    const random = new Random(options.seed ?? 0x47454e45);
    const promptBytes = this.tokenizer.encode(prompt, false);
    const promptTokens = Int32Array.from([SPECIAL_TOKENS.bos, ...promptBytes]);
    const generated: number[] = [];
    const contextLimit = this.model.config.contextLength;

    for (let step = 0; step < options.maxNewTokens; step += 1) {
      const context = [...promptTokens, ...generated].slice(-contextLimit);
      const input = Int32Array.from(context);
      const logits = this.model.forward(input, {
        batchSize: 1,
        sequenceLength: input.length,
        trackGradients: false,
      });
      const vocabularySize = this.model.config.vocabSize;
      const lastOffset = (input.length - 1) * vocabularySize;
      const next = sampleNextToken(
        logits.data.subarray(lastOffset, lastOffset + vocabularySize),
        random,
        options,
      );
      generated.push(next);

      if (options.stopAtEos !== false && next === SPECIAL_TOKENS.eos) {
        break;
      }
    }

    const tokenIds = Int32Array.from([...promptTokens, ...generated]);

    return {
      tokenIds,
      text: this.tokenizer.decode(tokenIds),
      generatedTokens: generated.length,
    };
  }

  generateCached(prompt: string, options: GenerationOptions): GenerationResult {
    this.validateOptions(options);
    const promptTokens = this.createPromptTokens(prompt);
    const generated: number[] = [];
    const context = Array.from(promptTokens).slice(-this.model.config.contextLength);
    const cache = this.model.createKVCache();

    if (options.maxNewTokens > 0) {
      let logits: Float32Array | undefined;
      for (const token of context) {
        logits = this.model.forwardTokenWithCache(token, cache).data;
      }

      const random = new Random(options.seed ?? 0x47454e45);
      for (let step = 0; step < options.maxNewTokens; step += 1) {
        const next = sampleNextToken(
          logits!.subarray(logits!.length - this.model.config.vocabSize),
          random,
          options,
        );
        generated.push(next);

        if (options.stopAtEos !== false && next === SPECIAL_TOKENS.eos) {
          break;
        }

        if (step + 1 < options.maxNewTokens) {
          context.push(next);
          if (context.length > this.model.config.contextLength) {
            context.shift();
            const rebuilt = this.model.createKVCache();
            for (const token of context) {
              logits = this.model.forwardTokenWithCache(token, rebuilt).data;
            }
            cache.length = rebuilt.length;
            for (let layer = 0; layer < cache.layers.length; layer += 1) {
              cache.layers[layer]!.key = rebuilt.layers[layer]!.key;
              cache.layers[layer]!.value = rebuilt.layers[layer]!.value;
            }
          } else {
            logits = this.model.forwardTokenWithCache(next, cache).data;
          }
        }
      }
    }

    const tokenIds = Int32Array.from([...promptTokens, ...generated]);
    return {
      tokenIds,
      text: this.tokenizer.decode(tokenIds),
      generatedTokens: generated.length,
    };
  }

  async generateWebGPUCached(
    prompt: string,
    options: GenerationOptions,
    backend: AsyncMathBackend,
  ): Promise<GenerationResult> {
    this.validateOptions(options);
    const promptTokens = this.createPromptTokens(prompt);
    const generated: number[] = [];
    const context = Array.from(promptTokens).slice(-this.model.config.contextLength);
    const cache = this.model.createKVCache();

    if (options.maxNewTokens > 0) {
      let logits: Float32Array | undefined;
      for (const token of context) {
        logits = (await this.model.forwardTokenWithCacheAsync(token, cache, backend)).data;
      }

      const random = new Random(options.seed ?? 0x47454e45);
      for (let step = 0; step < options.maxNewTokens; step += 1) {
        const next = sampleNextToken(
          logits!.subarray(logits!.length - this.model.config.vocabSize),
          random,
          options,
        );
        generated.push(next);

        if (options.stopAtEos !== false && next === SPECIAL_TOKENS.eos) {
          break;
        }

        if (step + 1 < options.maxNewTokens) {
          context.push(next);
          if (context.length > this.model.config.contextLength) {
            context.shift();
            const rebuilt = this.model.createKVCache();
            for (const token of context) {
              logits = (await this.model.forwardTokenWithCacheAsync(token, rebuilt, backend)).data;
            }
            cache.length = rebuilt.length;
            for (let layer = 0; layer < cache.layers.length; layer += 1) {
              cache.layers[layer]!.key = rebuilt.layers[layer]!.key;
              cache.layers[layer]!.value = rebuilt.layers[layer]!.value;
            }
          } else {
            logits = (await this.model.forwardTokenWithCacheAsync(next, cache, backend)).data;
          }
        }
      }
    }

    const tokenIds = Int32Array.from([...promptTokens, ...generated]);
    return {
      tokenIds,
      text: this.tokenizer.decode(tokenIds),
      generatedTokens: generated.length,
    };
  }

  private validateOptions(options: GenerationOptions): void {
    if (!Number.isSafeInteger(options.maxNewTokens) || options.maxNewTokens < 0) {
      throw new RangeError('maxNewTokens must be a non-negative safe integer');
    }
  }

  private createPromptTokens(prompt: string): Int32Array {
    const promptBytes = this.tokenizer.encode(prompt, false);
    return Int32Array.from([SPECIAL_TOKENS.bos, ...promptBytes]);
  }

  async generateWebGPU(
    prompt: string,
    options: GenerationOptions,
    backend: AsyncMathBackend,
  ): Promise<GenerationResult> {
    if (!Number.isSafeInteger(options.maxNewTokens) || options.maxNewTokens < 0) {
      throw new RangeError('maxNewTokens must be a non-negative safe integer');
    }

    const random = new Random(options.seed ?? 0x47454e45);
    const promptBytes = this.tokenizer.encode(prompt, false);
    const promptTokens = Int32Array.from([SPECIAL_TOKENS.bos, ...promptBytes]);
    const generated: number[] = [];
    const contextLimit = this.model.config.contextLength;

    for (let step = 0; step < options.maxNewTokens; step += 1) {
      const context = [...promptTokens, ...generated].slice(-contextLimit);
      const input = Int32Array.from(context);
      const logits = await this.model.forwardAsync(input, {
        batchSize: 1,
        sequenceLength: input.length,
        trackGradients: false,
      }, backend);
      const vocabularySize = this.model.config.vocabSize;
      const lastOffset = (input.length - 1) * vocabularySize;
      const next = sampleNextToken(
        logits.data.subarray(lastOffset, lastOffset + vocabularySize),
        random,
        options,
      );
      generated.push(next);

      if (options.stopAtEos !== false && next === SPECIAL_TOKENS.eos) {
        break;
      }
    }

    const tokenIds = Int32Array.from([...promptTokens, ...generated]);

    return {
      tokenIds,
      text: this.tokenizer.decode(tokenIds),
      generatedTokens: generated.length,
    };
  }

}
