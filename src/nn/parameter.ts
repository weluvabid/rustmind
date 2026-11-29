import { Tensor } from '../tensor/tensor.js';

export interface NamedParameter {
  readonly name: string;
  readonly tensor: Tensor;
}

export function zeroGrad(parameters: readonly NamedParameter[]): void {
  for (const parameter of parameters) {
    parameter.tensor.zeroGrad();
  }
}

export function countParameters(parameters: readonly NamedParameter[]): number {
  return parameters.reduce((total, parameter) => total + parameter.tensor.size, 0);
}
