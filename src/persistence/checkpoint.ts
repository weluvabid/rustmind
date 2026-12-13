import { ModelConfig } from '../core/config.js';
import { AdamWState } from '../optim/adamw.js';
import { Transformer } from '../nn/transformer.js';
import { Trainer } from '../training/trainer.js';

const MAGIC = new Uint8Array([0x52, 0x55, 0x53, 0x54, 0x4d, 0x49, 0x4e, 0x44]); // RUSTMIND
const FORMAT_VERSION = 1;
const PREFIX_BYTES = MAGIC.length + Uint32Array.BYTES_PER_ELEMENT;

interface ArrayDescriptor {
  readonly offset: number;
  readonly length: number;
}

interface CheckpointHeader {
  readonly formatVersion: number;
  readonly createdAt: string;
  readonly config: ModelConfig;
  readonly trainer: {
    readonly step: number;
    readonly randomState: number;
    readonly evaluationRandomState: number;
    readonly batchSize: number;
    readonly sequenceLength: number;
  };
  readonly optimizer: {
    readonly step: number;
    readonly config: AdamWState['config'];
    readonly parameters: readonly {
      readonly name: string;
      readonly firstMoment: ArrayDescriptor;
      readonly secondMoment: ArrayDescriptor;
    }[];
  };
  readonly parameters: readonly {
    readonly name: string;
    readonly shape: readonly number[];
    readonly values: ArrayDescriptor;
  }[];
  readonly payloadBytes: number;
}

export interface DecodedCheckpoint {
  readonly config: ModelConfig;
  readonly createdAt: string;
  readonly trainer: {
    readonly step: number;
    readonly randomState: number;
    readonly evaluationRandomState: number;
    readonly batchSize: number;
    readonly sequenceLength: number;
  };
  readonly optimizer: AdamWState;
  readonly parameters: readonly {
    readonly name: string;
    readonly shape: readonly number[];
    readonly values: Float32Array;
  }[];
}

export function encodeCheckpoint(model: Transformer, trainer: Trainer): Uint8Array {
  const trainerState = trainer.getState();
  const payloadArrays: Float32Array[] = [];
  let payloadBytes = 0;

  const append = (values: Float32Array): ArrayDescriptor => {
    const descriptor = { offset: payloadBytes, length: values.length };
    payloadArrays.push(values);
    payloadBytes += values.byteLength;
    return descriptor;
  };

  const parameters = model.getParameterState().map((parameter) => ({
    name: parameter.name,
    shape: parameter.shape,
    values: append(parameter.values),
  }));
  const optimizerParameters = trainerState.optimizer.parameters.map((parameter) => ({
    name: parameter.name,
    firstMoment: append(parameter.firstMoment),
    secondMoment: append(parameter.secondMoment),
  }));
  const header: CheckpointHeader = {
    formatVersion: FORMAT_VERSION,
    createdAt: new Date().toISOString(),
    config: model.config,
    trainer: {
      step: trainerState.step,
      randomState: trainerState.randomState,
      evaluationRandomState: trainerState.evaluationRandomState,
      batchSize: trainerState.batchSize,
      sequenceLength: trainerState.sequenceLength,
    },
    optimizer: {
      step: trainerState.optimizer.step,
      config: trainerState.optimizer.config,
      parameters: optimizerParameters,
    },
    parameters,
    payloadBytes,
  };
  const headerBytes = new TextEncoder().encode(JSON.stringify(header));
  const output = new Uint8Array(PREFIX_BYTES + headerBytes.length + payloadBytes);
  output.set(MAGIC, 0);
  new DataView(output.buffer).setUint32(MAGIC.length, headerBytes.length, true);
  output.set(headerBytes, PREFIX_BYTES);

  let offset = PREFIX_BYTES + headerBytes.length;

  for (const values of payloadArrays) {
    const view = new DataView(output.buffer, offset, values.byteLength);

    for (let index = 0; index < values.length; index += 1) {
      view.setFloat32(index * Float32Array.BYTES_PER_ELEMENT, values[index]!, true);
    }

    offset += values.byteLength;
  }

  return output;
}

export function decodeCheckpoint(bytes: Uint8Array): DecodedCheckpoint {
  if (bytes.byteLength < PREFIX_BYTES) {
    throw new RangeError('Checkpoint is truncated');
  }

  for (let index = 0; index < MAGIC.length; index += 1) {
    if (bytes[index] !== MAGIC[index]) {
      throw new Error('Invalid RustMind checkpoint magic');
    }
  }

  const headerLength = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength).getUint32(
    MAGIC.length,
    true,
  );
  const payloadStart = PREFIX_BYTES + headerLength;

  if (headerLength === 0 || payloadStart > bytes.byteLength) {
    throw new RangeError('Checkpoint header length is invalid');
  }

  let header: CheckpointHeader;

  try {
    header = JSON.parse(
      new TextDecoder().decode(bytes.subarray(PREFIX_BYTES, payloadStart)),
    ) as CheckpointHeader;
  } catch (error) {
    throw new Error('Checkpoint header is not valid JSON', { cause: error });
  }

  if (header.formatVersion !== FORMAT_VERSION) {
    throw new Error(`Unsupported checkpoint format version: ${header.formatVersion}`);
  }

  if (
    !Number.isSafeInteger(header.payloadBytes) ||
    header.payloadBytes < 0 ||
    payloadStart + header.payloadBytes !== bytes.byteLength
  ) {
    throw new RangeError('Checkpoint payload size does not match the file length');
  }

  const payload = bytes.subarray(payloadStart);
  const readArray = (descriptor: ArrayDescriptor): Float32Array => {
    if (
      !Number.isSafeInteger(descriptor.offset) ||
      descriptor.offset < 0 ||
      !Number.isSafeInteger(descriptor.length) ||
      descriptor.length < 0
    ) {
      throw new RangeError('Checkpoint contains an invalid array descriptor');
    }

    const byteOffset = descriptor.offset;
    const byteLength = descriptor.length * Float32Array.BYTES_PER_ELEMENT;

    if (byteOffset + byteLength > payload.byteLength) {
      throw new RangeError('Checkpoint array descriptor exceeds payload bounds');
    }

    const view = new DataView(payload.buffer, payload.byteOffset + byteOffset, byteLength);
    const values = new Float32Array(descriptor.length);

    for (let index = 0; index < values.length; index += 1) {
      values[index] = view.getFloat32(index * Float32Array.BYTES_PER_ELEMENT, true);

      if (!Number.isFinite(values[index])) {
        throw new RangeError(
          `Checkpoint contains a non-finite value at payload offset ${byteOffset + index * 4}`,
        );
      }
    }

    return values;
  };

  const parameters = header.parameters.map((parameter) => ({
    name: parameter.name,
    shape: parameter.shape,
    values: readArray(parameter.values),
  }));
  const optimizerParameters = header.optimizer.parameters.map((parameter) => ({
    name: parameter.name,
    firstMoment: readArray(parameter.firstMoment),
    secondMoment: readArray(parameter.secondMoment),
  }));

  if (
    !Number.isSafeInteger(header.trainer.step) ||
    header.trainer.step < 0 ||
    !Number.isInteger(header.trainer.evaluationRandomState) ||
    header.trainer.evaluationRandomState < 0 ||
    header.trainer.evaluationRandomState > 0xffff_ffff ||
    !Number.isSafeInteger(header.trainer.batchSize) ||
    header.trainer.batchSize <= 0 ||
    !Number.isSafeInteger(header.trainer.sequenceLength) ||
    header.trainer.sequenceLength <= 0 ||
    !Number.isInteger(header.trainer.randomState) ||
    header.trainer.randomState < 0 ||
    header.trainer.randomState > 0xffff_ffff ||
    !Number.isSafeInteger(header.optimizer.step) ||
    header.optimizer.step < 0
  ) {
    throw new RangeError('Checkpoint training metadata is invalid');
  }

  return {
    config: header.config,
    createdAt: header.createdAt,
    trainer: header.trainer,
    optimizer: {
      step: header.optimizer.step,
      config: header.optimizer.config,
      parameters: optimizerParameters,
    },
    parameters,
  };
}

export function restoreCheckpoint(checkpoint: DecodedCheckpoint, model: Transformer, trainer: Trainer): void {
  const expectedConfig = JSON.stringify(model.config);

  if (JSON.stringify(checkpoint.config) !== expectedConfig) {
    throw new Error('Checkpoint model configuration does not match the target model');
  }

  // Validate model and optimizer state before mutating either subsystem.
  const currentParameters = model.getParameterState();

  try {
    model.loadParameterState(checkpoint.parameters);
    trainer.loadState({
      step: checkpoint.trainer.step,
      randomState: checkpoint.trainer.randomState,
      evaluationRandomState: checkpoint.trainer.evaluationRandomState,
      batchSize: checkpoint.trainer.batchSize,
      sequenceLength: checkpoint.trainer.sequenceLength,
      optimizer: checkpoint.optimizer,
    });
  } catch (error) {
    model.loadParameterState(currentParameters);
    throw error;
  }
}
