import { NamedParameter } from '../nn/parameter.js';

export interface AdamWConfig {
  readonly learningRate: number;
  readonly beta1?: number;
  readonly beta2?: number;
  readonly epsilon?: number;
  readonly weightDecay?: number;
  readonly maxGradientNorm?: number;
}

export interface AdamWParameterState {
  readonly name: string;
  readonly firstMoment: Float32Array;
  readonly secondMoment: Float32Array;
}

export interface AdamWBackend {
  /** Location of the canonical parameter and optimizer state consumed by this backend. */
  readonly optimizerStateLocation?: 'host' | 'device';
  adamw(
    parameters: Float32Array,
    gradients: Float32Array,
    firstMoment: Float32Array,
    secondMoment: Float32Array,
    options: {
      step: number;
      learningRate: number;
      beta1?: number;
      beta2?: number;
      epsilon?: number;
      weightDecay?: number;
    },
  ): Promise<{ parameters: Float32Array; firstMoment: Float32Array; secondMoment: Float32Array }>;
  /** Optimized path: moments are prepared by the CPU reference and only parameters are read back. */
  adamwApply?(
    parameters: Float32Array,
    firstMoment: Float32Array,
    secondMoment: Float32Array,
    options: {
      step: number;
      learningRate: number;
      beta1?: number;
      beta2?: number;
      epsilon?: number;
      weightDecay?: number;
    },
  ): Promise<Float32Array>;
}

export interface AdamWState {
  readonly step: number;
  readonly config: {
    readonly learningRate: number;
    readonly beta1: number;
    readonly beta2: number;
    readonly epsilon: number;
    readonly weightDecay: number;
    readonly maxGradientNorm: number | null;
  };
  readonly parameters: readonly AdamWParameterState[];
}

interface MutableMoment {
  readonly first: Float32Array;
  readonly second: Float32Array;
}

function validateUnitInterval(name: string, value: number): void {
  if (!Number.isFinite(value) || value < 0 || value >= 1) {
    throw new RangeError(`${name} must be finite and in [0, 1)`);
  }
}

export class AdamW {
  private readonly beta1: number;
  private readonly beta2: number;
  private readonly epsilon: number;
  private readonly weightDecay: number;
  private readonly maxGradientNorm: number | undefined;
  private readonly moments = new Map<string, MutableMoment>();
  private stepCount = 0;
  readonly learningRate: number;

  constructor(config: AdamWConfig) {
    if (!Number.isFinite(config.learningRate) || config.learningRate <= 0) {
      throw new RangeError('learningRate must be positive and finite');
    }

    this.learningRate = config.learningRate;
    this.beta1 = config.beta1 ?? 0.9;
    this.beta2 = config.beta2 ?? 0.999;
    this.epsilon = config.epsilon ?? 1e-8;
    this.weightDecay = config.weightDecay ?? 0.01;
    this.maxGradientNorm = config.maxGradientNorm;

    validateUnitInterval('beta1', this.beta1);
    validateUnitInterval('beta2', this.beta2);

    if (!Number.isFinite(this.epsilon) || this.epsilon <= 0) {
      throw new RangeError('epsilon must be positive and finite');
    }

    if (!Number.isFinite(this.weightDecay) || this.weightDecay < 0) {
      throw new RangeError('weightDecay must be finite and non-negative');
    }

    if (
      this.maxGradientNorm !== undefined &&
      (!Number.isFinite(this.maxGradientNorm) || this.maxGradientNorm <= 0)
    ) {
      throw new RangeError('maxGradientNorm must be positive and finite');
    }
  }

  step(parameters: readonly NamedParameter[]): { gradientNorm: number; clipScale: number } {
    if (parameters.length === 0) {
      throw new RangeError('AdamW requires at least one parameter');
    }

    const names = new Set<string>();
    let squaredNorm = 0;
    let hasGradient = false;

    for (const parameter of parameters) {
      if (names.has(parameter.name)) {
        throw new Error(`Duplicate optimizer parameter name: ${parameter.name}`);
      }

      names.add(parameter.name);
      const gradient = parameter.tensor.grad;

      if (gradient === undefined) {
        continue;
      }

      hasGradient = true;

      if (gradient.length !== parameter.tensor.size) {
        throw new RangeError(`Gradient shape mismatch for ${parameter.name}`);
      }

      for (let index = 0; index < gradient.length; index += 1) {
        const value = gradient[index]!;

        if (!Number.isFinite(value)) {
          throw new RangeError(`Non-finite gradient in ${parameter.name} at ${index}`);
        }

        squaredNorm += value * value;
      }
    }

    if (!hasGradient) {
      throw new Error('AdamW received no parameter gradients');
    }

    const gradientNorm = Math.sqrt(squaredNorm);

    if (!Number.isFinite(gradientNorm)) {
      throw new RangeError('Global gradient norm is non-finite');
    }

    const clipScale =
      this.maxGradientNorm === undefined || gradientNorm <= this.maxGradientNorm
        ? 1
        : this.maxGradientNorm / (gradientNorm + Number.EPSILON);
    const nextStep = this.stepCount + 1;
    const firstCorrection = 1 - this.beta1 ** nextStep;
    const secondCorrection = 1 - this.beta2 ** nextStep;
    const decayScale = 1 - this.learningRate * this.weightDecay;

    if (decayScale < 0) {
      throw new RangeError('learningRate * weightDecay must not exceed 1');
    }

    // Stage every update before mutating any parameter or optimizer state.
    const staged: {
      name: string;
      parameter: Float32Array;
      values: Float32Array;
      first: Float32Array;
      second: Float32Array;
    }[] = [];

    for (const { name, tensor } of parameters) {
      const gradient = tensor.grad;

      if (gradient === undefined) {
        continue;
      }

      const previous = this.moments.get(name);
      const first = new Float32Array(tensor.size);
      const second = new Float32Array(tensor.size);
      const values = new Float32Array(tensor.size);
      const previousFirst = previous?.first;
      const previousSecond = previous?.second;

      if (
        previous !== undefined &&
        (previous.first.length !== tensor.size || previous.second.length !== tensor.size)
      ) {
        throw new RangeError(`Optimizer state shape mismatch for ${name}`);
      }

      for (let index = 0; index < tensor.size; index += 1) {
        const grad = gradient[index]! * clipScale;
        const firstValue = this.beta1 * (previousFirst?.[index] ?? 0) + (1 - this.beta1) * grad;
        const secondValue = this.beta2 * (previousSecond?.[index] ?? 0) + (1 - this.beta2) * grad * grad;
        const firstHat = firstValue / firstCorrection;
        const secondHat = secondValue / secondCorrection;
        const update = firstHat / (Math.sqrt(secondHat) + this.epsilon);
        const nextValue = tensor.data[index]! * decayScale - this.learningRate * update;

        if (!Number.isFinite(nextValue) || !Number.isFinite(firstValue) || !Number.isFinite(secondValue)) {
          throw new RangeError(`AdamW produced a non-finite update for ${name} at ${index}`);
        }

        first[index] = firstValue;
        second[index] = secondValue;
        values[index] = nextValue;
      }

      staged.push({ name, parameter: tensor.data, values, first, second });
    }

    for (const update of staged) {
      update.parameter.set(update.values);
      this.moments.set(update.name, { first: update.first, second: update.second });
    }

    this.stepCount = nextStep;
    return { gradientNorm, clipScale };
  }

  prepareDeviceStep(gradientNorm: number): { step: number; gradientNorm: number; clipScale: number } {
    if (!Number.isFinite(gradientNorm) || gradientNorm < 0) {
      throw new RangeError('Global gradient norm must be finite and non-negative');
    }
    if (this.learningRate * this.weightDecay > 1) {
      throw new RangeError('learningRate * weightDecay must not exceed 1');
    }
    const clipScale =
      this.maxGradientNorm === undefined || gradientNorm <= this.maxGradientNorm
        ? 1
        : this.maxGradientNorm / (gradientNorm + Number.EPSILON);
    return { step: this.stepCount + 1, gradientNorm, clipScale };
  }

  commitDeviceStep(step: number): void {
    if (!Number.isSafeInteger(step) || step !== this.stepCount + 1) {
      throw new RangeError('Device optimizer step is not the next sequential step');
    }
    this.stepCount = step;
  }

  async stepWebGPU(
    parameters: readonly NamedParameter[],
    backend: AdamWBackend,
  ): Promise<{ gradientNorm: number; clipScale: number }> {
    // Array-backed callers keep canonical parameters and optimizer moments on
    // the host. The persistent WebGPU training path uses GpuTrainingBackend's
    // device-tensor update operation instead of this compatibility method.
    if (backend.optimizerStateLocation === 'host') {
      return this.step(parameters);
    }

    if (parameters.length === 0) {
      throw new RangeError('AdamW requires at least one parameter');
    }

    if (this.learningRate * this.weightDecay > 1) {
      throw new RangeError('learningRate * weightDecay must not exceed 1');
    }

    const names = new Set<string>();
    const active: { name: string; tensor: NamedParameter['tensor']; gradient: Float32Array }[] = [];
    let squaredNorm = 0;
    let totalSize = 0;

    for (const parameter of parameters) {
      if (names.has(parameter.name)) {
        throw new Error(`Duplicate optimizer parameter name: ${parameter.name}`);
      }

      names.add(parameter.name);
      const gradient = parameter.tensor.grad;

      if (gradient === undefined) {
        continue;
      }

      if (gradient.length !== parameter.tensor.size) {
        throw new RangeError(`Gradient shape mismatch for ${parameter.name}`);
      }

      for (let index = 0; index < gradient.length; index += 1) {
        const value = gradient[index]!;

        if (!Number.isFinite(value)) {
          throw new RangeError(`Non-finite gradient in ${parameter.name} at ${index}`);
        }

        squaredNorm += value * value;
      }

      active.push({ name: parameter.name, tensor: parameter.tensor, gradient });
      totalSize += parameter.tensor.size;
    }

    if (active.length === 0) {
      throw new Error('AdamW received no parameter gradients');
    }

    const gradientNorm = Math.sqrt(squaredNorm);

    if (!Number.isFinite(gradientNorm)) {
      throw new RangeError('Global gradient norm is non-finite');
    }

    const clipScale =
      this.maxGradientNorm === undefined || gradientNorm <= this.maxGradientNorm
        ? 1
        : this.maxGradientNorm / (gradientNorm + Number.EPSILON);
    const nextStep = this.stepCount + 1;
    const flatParameters = new Float32Array(totalSize);
    const optimizedApply = backend.adamwApply !== undefined;
    const flatGradients = optimizedApply ? undefined : new Float32Array(totalSize);
    const flatFirstMoment = optimizedApply ? undefined : new Float32Array(totalSize);
    const flatSecondMoment = optimizedApply ? undefined : new Float32Array(totalSize);
    const nextFirstMoment = new Float32Array(totalSize);
    const nextSecondMoment = new Float32Array(totalSize);
    const offsets: { name: string; tensor: NamedParameter['tensor']; start: number; end: number }[] = [];
    let offset = 0;

    for (const entry of active) {
      const previous = this.moments.get(entry.name);

      if (
        previous !== undefined &&
        (previous.first.length !== entry.tensor.size || previous.second.length !== entry.tensor.size)
      ) {
        throw new RangeError(`Optimizer state shape mismatch for ${entry.name}`);
      }

      const end = offset + entry.tensor.size;
      flatParameters.set(entry.tensor.data, offset);

      for (let index = 0; index < entry.tensor.size; index += 1) {
        const gradient = entry.gradient[index]! * clipScale;
        const previousFirst = previous?.first[index] ?? 0;
        const previousSecond = previous?.second[index] ?? 0;
        const first = this.beta1 * previousFirst + (1 - this.beta1) * gradient;
        const second = this.beta2 * previousSecond + (1 - this.beta2) * gradient * gradient;

        if (!Number.isFinite(first) || !Number.isFinite(second)) {
          throw new RangeError(`AdamW produced non-finite moments for ${entry.name} at ${index}`);
        }

        nextFirstMoment[offset + index] = first;
        nextSecondMoment[offset + index] = second;
        if (!optimizedApply) {
          flatGradients![offset + index] = gradient;
          flatFirstMoment![offset + index] = previousFirst;
          flatSecondMoment![offset + index] = previousSecond;
        }
      }

      offsets.push({ name: entry.name, tensor: entry.tensor, start: offset, end });
      offset = end;
    }

    const options = {
      step: nextStep,
      learningRate: this.learningRate,
      beta1: this.beta1,
      beta2: this.beta2,
      epsilon: this.epsilon,
      weightDecay: this.weightDecay,
    };
    let updatedParameters: Float32Array;
    let committedFirstMoment = nextFirstMoment;
    let committedSecondMoment = nextSecondMoment;

    if (optimizedApply) {
      updatedParameters = await backend.adamwApply!(
        flatParameters,
        nextFirstMoment,
        nextSecondMoment,
        options,
      );
    } else {
      const updated = await backend.adamw(
        flatParameters,
        flatGradients!,
        flatFirstMoment!,
        flatSecondMoment!,
        options,
      );
      if (
        updated.parameters.length !== totalSize ||
        updated.firstMoment.length !== totalSize ||
        updated.secondMoment.length !== totalSize
      ) {
        throw new RangeError('GPU AdamW returned arrays with invalid lengths');
      }
      committedFirstMoment = updated.firstMoment;
      committedSecondMoment = updated.secondMoment;
      updatedParameters = updated.parameters;
    }

    if (updatedParameters.length !== totalSize) {
      throw new RangeError('GPU AdamW returned parameters with an invalid length');
    }
    for (let index = 0; index < updatedParameters.length; index += 1) {
      if (!Number.isFinite(updatedParameters[index])) {
        throw new RangeError(`GPU AdamW returned a non-finite parameter value at ${index}`);
      }
    }
    if (!optimizedApply) {
      for (const [label, values] of [
        ['first moments', committedFirstMoment],
        ['second moments', committedSecondMoment],
      ] as const) {
        for (let index = 0; index < values.length; index += 1) {
          if (!Number.isFinite(values[index])) {
            throw new RangeError(`GPU AdamW returned a non-finite ${label} value at ${index}`);
          }
        }
      }
    }

    // Commit only after the complete packed update has passed validation.
    for (const entry of offsets) {
      entry.tensor.data.set(updatedParameters.subarray(entry.start, entry.end));
      this.moments.set(entry.name, {
        first: committedFirstMoment.slice(entry.start, entry.end),
        second: committedSecondMoment.slice(entry.start, entry.end),
      });
    }

    this.stepCount = nextStep;
    return { gradientNorm, clipScale };
  }

  getState(): AdamWState {
    return {
      step: this.stepCount,
      config: {
        learningRate: this.learningRate,
        beta1: this.beta1,
        beta2: this.beta2,
        epsilon: this.epsilon,
        weightDecay: this.weightDecay,
        maxGradientNorm: this.maxGradientNorm ?? null,
      },
      parameters: [...this.moments.entries()].map(([name, moment]) => ({
        name,
        firstMoment: moment.first.slice(),
        secondMoment: moment.second.slice(),
      })),
    };
  }

  loadState(state: AdamWState, parameters: readonly NamedParameter[]): void {
    if (!Number.isSafeInteger(state.step) || state.step < 0) {
      throw new RangeError('Optimizer step must be a non-negative safe integer');
    }

    const expectedConfig = {
      learningRate: this.learningRate,
      beta1: this.beta1,
      beta2: this.beta2,
      epsilon: this.epsilon,
      weightDecay: this.weightDecay,
      maxGradientNorm: this.maxGradientNorm ?? null,
    };

    if (JSON.stringify(state.config) !== JSON.stringify(expectedConfig)) {
      throw new Error('Optimizer checkpoint configuration does not match the active optimizer');
    }

    const parameterMap = new Map(parameters.map((parameter) => [parameter.name, parameter.tensor]));
    const staged = new Map<string, MutableMoment>();

    for (const entry of state.parameters) {
      const parameter = parameterMap.get(entry.name);

      if (parameter === undefined) {
        throw new Error(`Optimizer state references unknown parameter ${entry.name}`);
      }

      if (entry.firstMoment.length !== parameter.size || entry.secondMoment.length !== parameter.size) {
        throw new RangeError(`Optimizer moment shape mismatch for ${entry.name}`);
      }

      if (staged.has(entry.name)) {
        throw new Error(`Duplicate optimizer state for ${entry.name}`);
      }

      for (let index = 0; index < parameter.size; index += 1) {
        if (!Number.isFinite(entry.firstMoment[index]) || !Number.isFinite(entry.secondMoment[index])) {
          throw new RangeError(`Non-finite optimizer state for ${entry.name}`);
        }
      }

      staged.set(entry.name, {
        first: entry.firstMoment.slice(),
        second: entry.secondMoment.slice(),
      });
    }

    this.moments.clear();

    for (const [name, moment] of staged) {
      this.moments.set(name, moment);
    }

    this.stepCount = state.step;
  }

  get stepNumber(): number {
    return this.stepCount;
  }
}
