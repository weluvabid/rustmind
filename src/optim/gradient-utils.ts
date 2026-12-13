import type { NamedParameter } from '../nn/parameter.js';

export interface ActiveGradient {
  readonly name: string;
  readonly tensor: NamedParameter['tensor'];
  readonly gradient: Float32Array;
}

export interface GradientSummary {
  readonly active: ActiveGradient[];
  readonly gradientNorm: number;
  readonly totalSize: number;
}

/** Reject ambiguous parameter identities before optimizer state is read or changed. */
export function validateUniqueNames(parameters: readonly NamedParameter[]): void {
  const names = new Set<string>();
  for (const { name } of parameters) {
    if (names.has(name)) {
      throw new Error(`Duplicate optimizer parameter name: ${name}`);
    }
    names.add(name);
  }
}

/** Collect active gradients and calculate their global L2 norm in one pass. */
export function summarizeGradients(parameters: readonly NamedParameter[]): GradientSummary {
  validateUniqueNames(parameters);
  const active: ActiveGradient[] = [];
  let squaredNorm = 0;
  let totalSize = 0;

  for (const { name, tensor } of parameters) {
    const gradient = tensor.grad;
    if (gradient === undefined) continue;
    if (gradient.length !== tensor.size) {
      throw new RangeError(`Gradient shape mismatch for ${name}`);
    }

    for (let index = 0; index < gradient.length; index += 1) {
      const value = gradient[index]!;
      if (!Number.isFinite(value)) {
        throw new RangeError(`Non-finite gradient in ${name} at ${index}`);
      }
      squaredNorm += value * value;
    }

    active.push({ name, tensor, gradient });
    totalSize += tensor.size;
  }

  if (active.length === 0) {
    throw new Error('AdamW received no parameter gradients');
  }

  const gradientNorm = Math.sqrt(squaredNorm);
  if (!Number.isFinite(gradientNorm)) {
    throw new RangeError('Global gradient norm is non-finite');
  }

  return { active, gradientNorm, totalSize };
}

export function calculateGradientClipScale(
  gradientNorm: number,
  maxGradientNorm: number | undefined,
): number {
  if (!Number.isFinite(gradientNorm) || gradientNorm < 0) {
    throw new RangeError('Global gradient norm must be finite and non-negative');
  }
  return maxGradientNorm === undefined || gradientNorm <= maxGradientNorm
    ? 1
    : maxGradientNorm / (gradientNorm + Number.EPSILON);
}

export function validateMomentShape(
  name: string,
  size: number,
  first: Float32Array,
  second: Float32Array,
): void {
  if (first.length !== size || second.length !== size) {
    throw new RangeError(`Optimizer state shape mismatch for ${name}`);
  }
}
