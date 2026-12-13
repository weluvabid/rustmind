import {
  assertSameShape,
  broadcastOffset,
  broadcastShape,
  ravelIndex,
  sizeOf,
  stridesOf,
  unravelIndex,
} from '../core/shapes.js';
import { Random } from '../core/random.js';

export type BackwardFunction = (gradient: Float32Array) => void;
export type AsyncBackwardFunction = (gradient: Float32Array) => Promise<void>;

export interface AsyncMathBackend {
  matmul(
    left: Float32Array,
    right: Float32Array,
    rows: number,
    inner: number,
    columns: number,
  ): Promise<Float32Array>;
  batchedMatmul(
    left: Float32Array,
    right: Float32Array,
    batchCount: number,
    rows: number,
    inner: number,
    columns: number,
  ): Promise<Float32Array>;
  /** Optional batched matmul where the right operand has a fixed row/batch stride. */
  batchedMatmulRightStrided?(
    left: Float32Array,
    right: Float32Array,
    batchCount: number,
    rows: number,
    inner: number,
    columns: number,
    rightRowStride: number,
    rightBatchStride: number,
  ): Promise<Float32Array>;
  softmax(input: Float32Array, rows: number, width: number): Promise<Float32Array>;
  gelu(input: Float32Array): Promise<Float32Array>;
  layerNorm(
    input: Float32Array,
    gamma: Float32Array,
    beta: Float32Array,
    rows: number,
    width: number,
    epsilon?: number,
  ): Promise<Float32Array>;
}

interface Operation {
  readonly parents: readonly Tensor[];
  readonly backward?: BackwardFunction;
  readonly backwardAsync?: AsyncBackwardFunction;
}

function accumulate(target: Tensor, gradient: Float32Array): void {
  if (target.grad === undefined) {
    target.grad = new Float32Array(target.size);
  }

  for (let index = 0; index < target.size; index += 1) {
    target.grad[index] = target.grad[index]! + gradient[index]!;
  }
}

function assertFinite(data: Float32Array, label: string): void {
  for (let index = 0; index < data.length; index += 1) {
    if (!Number.isFinite(data[index])) {
      throw new RangeError(`${label} contains a non-finite value at index ${index}`);
    }
  }
}

export class Tensor {
  private static gradientTrackingEnabled = true;

  static noGrad<T>(operation: () => T): T {
    const previous = Tensor.gradientTrackingEnabled;
    Tensor.gradientTrackingEnabled = false;

    try {
      return operation();
    } finally {
      Tensor.gradientTrackingEnabled = previous;
    }
  }

  static shouldTrack(...tensors: readonly Tensor[]): boolean {
    return Tensor.gradientTrackingEnabled && tensors.some((tensor) => tensor.requiresGrad);
  }

  readonly data: Float32Array;
  readonly shape: readonly number[];
  readonly size: number;
  readonly requiresGrad: boolean;
  grad: Float32Array | undefined;
  private operation: Operation | undefined;

  constructor(
    data: Float32Array | readonly number[],
    shape: readonly number[],
    options: { requiresGrad?: boolean; copy?: boolean } = {},
  ) {
    this.size = sizeOf(shape);

    if (data.length !== this.size) {
      throw new RangeError(`Data length ${data.length} does not match shape [${shape}]`);
    }

    this.data =
      data instanceof Float32Array ? (options.copy === true ? data.slice() : data) : Float32Array.from(data);
    this.shape = Object.freeze([...shape]);
    this.requiresGrad = options.requiresGrad ?? false;
  }

  static zeros(shape: readonly number[], requiresGrad = false): Tensor {
    return new Tensor(new Float32Array(sizeOf(shape)), shape, { requiresGrad });
  }

  static ones(shape: readonly number[], requiresGrad = false): Tensor {
    const data = new Float32Array(sizeOf(shape));
    data.fill(1);
    return new Tensor(data, shape, { requiresGrad });
  }

  static full(shape: readonly number[], value: number, requiresGrad = false): Tensor {
    if (!Number.isFinite(value)) {
      throw new RangeError('Fill value must be finite');
    }

    const data = new Float32Array(sizeOf(shape));
    data.fill(value);
    return new Tensor(data, shape, { requiresGrad });
  }

  static from(
    data: Float32Array | readonly number[],
    shape: readonly number[],
    requiresGrad = false,
  ): Tensor {
    return new Tensor(data, shape, { requiresGrad, copy: true });
  }

  static randn(
    shape: readonly number[],
    random: Random,
    standardDeviation = 1,
    requiresGrad = false,
  ): Tensor {
    if (!Number.isFinite(standardDeviation) || standardDeviation < 0) {
      throw new RangeError('Standard deviation must be finite and non-negative');
    }

    const data = new Float32Array(sizeOf(shape));

    for (let index = 0; index < data.length; index += 1) {
      data[index] = random.normal() * standardDeviation;
    }

    return new Tensor(data, shape, { requiresGrad });
  }

  static scalar(value: number, requiresGrad = false): Tensor {
    return new Tensor([value], [], { requiresGrad });
  }

  setOperation(parents: readonly Tensor[], backward: BackwardFunction): this {
    if (this.requiresGrad) {
      this.operation = { parents, backward };
    }

    return this;
  }

  setAsyncOperation(parents: readonly Tensor[], backward: AsyncBackwardFunction): this {
    if (this.requiresGrad) {
      this.operation = { parents, backwardAsync: backward };
    }

    return this;
  }

  detach(): Tensor {
    return new Tensor(this.data, this.shape);
  }

  zeroGrad(): void {
    this.grad = undefined;
  }

  backward(seed?: Float32Array): void {
    const ordered = this.buildBackwardOrder(seed);

    if (ordered.some((tensor) => tensor.operation?.backwardAsync !== undefined)) {
      throw new Error('This graph contains asynchronous operations; use backwardAsync()');
    }

    this.seedBackward(ordered, seed);

    for (let index = ordered.length - 1; index >= 0; index -= 1) {
      const tensor = ordered[index]!;

      if (tensor.grad !== undefined) {
        tensor.operation?.backward?.(tensor.grad);
      }
    }
  }

  async backwardAsync(seed?: Float32Array): Promise<void> {
    const ordered = this.buildBackwardOrder(seed);
    this.seedBackward(ordered, seed);

    for (let index = ordered.length - 1; index >= 0; index -= 1) {
      const tensor = ordered[index]!;

      if (tensor.grad !== undefined) {
        if (tensor.operation?.backwardAsync !== undefined) {
          await tensor.operation.backwardAsync(tensor.grad);
        } else {
          tensor.operation?.backward?.(tensor.grad);
        }
      }
    }
  }

  private buildBackwardOrder(seed?: Float32Array): Tensor[] {
    if (!this.requiresGrad) {
      throw new Error('Cannot backpropagate from a tensor that does not require gradients');
    }

    if (seed !== undefined && seed.length !== this.size) {
      throw new RangeError('Backward seed has an incompatible size');
    }

    if (seed === undefined && this.size !== 1) {
      throw new Error('Implicit backward requires a scalar tensor');
    }

    const ordered: Tensor[] = [];
    const visited = new Set<Tensor>();

    const visit = (tensor: Tensor): void => {
      if (visited.has(tensor)) {
        return;
      }

      visited.add(tensor);

      for (const parent of tensor.operation?.parents ?? []) {
        visit(parent);
      }

      ordered.push(tensor);
    };

    visit(this);
    return ordered;
  }

  private seedBackward(ordered: readonly Tensor[], seed?: Float32Array): void {
    const initial = seed ?? Float32Array.of(1);
    assertFinite(initial, 'backward seed');

    // Validate the seed before clearing existing gradients so an invalid
    // backward request leaves the graph's observable state unchanged.
    for (const tensor of ordered) {
      tensor.grad = undefined;
    }

    this.grad = initial.slice();
  }

  add(other: Tensor | number): Tensor {
    return binaryOperation(this, other, 'add');
  }

  sub(other: Tensor | number): Tensor {
    return binaryOperation(this, other, 'sub');
  }

  mul(other: Tensor | number): Tensor {
    return binaryOperation(this, other, 'mul');
  }

  div(other: Tensor | number): Tensor {
    return binaryOperation(this, other, 'div');
  }

  neg(): Tensor {
    const output = new Float32Array(this.size);

    for (let index = 0; index < this.size; index += 1) {
      output[index] = -this.data[index]!;
    }

    assertFinite(output, 'neg output');

    return new Tensor(output, this.shape, { requiresGrad: Tensor.shouldTrack(this) }).setOperation(
      [this],
      (gradient) => {
        const result = new Float32Array(this.size);

        for (let index = 0; index < this.size; index += 1) {
          result[index] = -gradient[index]!;
        }

        accumulate(this, result);
      },
    );
  }

  exp(): Tensor {
    const output = new Float32Array(this.size);

    for (let index = 0; index < this.size; index += 1) {
      output[index] = Math.exp(this.data[index]!);
    }

    assertFinite(output, 'exp output');

    return new Tensor(output, this.shape, { requiresGrad: Tensor.shouldTrack(this) }).setOperation(
      [this],
      (gradient) => {
        const result = new Float32Array(this.size);

        for (let index = 0; index < this.size; index += 1) {
          result[index] = gradient[index]! * output[index]!;
        }

        accumulate(this, result);
      },
    );
  }

  log(): Tensor {
    const output = new Float32Array(this.size);

    for (let index = 0; index < this.size; index += 1) {
      const value = this.data[index]!;

      if (value <= 0) {
        throw new RangeError(`log requires positive inputs; received ${value} at ${index}`);
      }

      output[index] = Math.log(value);
    }

    assertFinite(output, 'log output');

    return new Tensor(output, this.shape, { requiresGrad: Tensor.shouldTrack(this) }).setOperation(
      [this],
      (gradient) => {
        const result = new Float32Array(this.size);

        for (let index = 0; index < this.size; index += 1) {
          result[index] = gradient[index]! / this.data[index]!;
        }

        accumulate(this, result);
      },
    );
  }

  sum(): Tensor {
    let total = 0;

    for (let index = 0; index < this.size; index += 1) {
      total += this.data[index]!;
    }

    if (!Number.isFinite(total)) {
      throw new RangeError('sum produced a non-finite result');
    }

    return new Tensor([total], [], { requiresGrad: Tensor.shouldTrack(this) }).setOperation(
      [this],
      (gradient) => {
        const result = new Float32Array(this.size);
        result.fill(gradient[0]!);
        accumulate(this, result);
      },
    );
  }

  mean(): Tensor {
    return this.sum().div(this.size);
  }

  reshape(shape: readonly number[]): Tensor {
    if (sizeOf(shape) !== this.size) {
      throw new RangeError(`Cannot reshape [${this.shape}] to [${shape}]`);
    }

    return new Tensor(this.data, shape, { requiresGrad: Tensor.shouldTrack(this) }).setOperation(
      [this],
      (gradient) => accumulate(this, gradient),
    );
  }

  permute(axes: readonly number[]): Tensor {
    if (axes.length !== this.shape.length || new Set(axes).size !== axes.length) {
      throw new RangeError('Permutation must contain every axis exactly once');
    }

    for (const axis of axes) {
      if (!Number.isInteger(axis) || axis < 0 || axis >= this.shape.length) {
        throw new RangeError(`Invalid permutation axis: ${axis}`);
      }
    }

    const outputShape = axes.map((axis) => this.shape[axis]!);
    const output = new Float32Array(this.size);
    const inverse = new Array<number>(axes.length);

    axes.forEach((axis, index) => {
      inverse[axis] = index;
    });

    for (let index = 0; index < output.length; index += 1) {
      const outputCoordinates = unravelIndex(index, outputShape);
      const inputCoordinates = new Array<number>(axes.length);

      for (let axis = 0; axis < axes.length; axis += 1) {
        inputCoordinates[axis] = outputCoordinates[inverse[axis]!]!;
      }

      output[index] = this.data[ravelIndex(inputCoordinates, this.shape)]!;
    }

    return new Tensor(output, outputShape, { requiresGrad: Tensor.shouldTrack(this) }).setOperation(
      [this],
      (gradient) => {
        const result = new Float32Array(this.size);

        for (let index = 0; index < gradient.length; index += 1) {
          const outputCoordinates = unravelIndex(index, outputShape);
          const inputCoordinates = new Array<number>(axes.length);

          for (let axis = 0; axis < axes.length; axis += 1) {
            inputCoordinates[axis] = outputCoordinates[inverse[axis]!]!;
          }

          result[ravelIndex(inputCoordinates, this.shape)] = gradient[index]!;
        }

        accumulate(this, result);
      },
    );
  }

  transpose(): Tensor {
    if (this.shape.length !== 2) {
      throw new RangeError('transpose() requires a rank-2 tensor; use permute() for other ranks');
    }

    return this.permute([1, 0]);
  }

  sliceLastDim(start: number, end: number): Tensor {
    if (this.shape.length === 0) {
      throw new RangeError('Cannot slice a scalar tensor');
    }

    const lastDimension = this.shape[this.shape.length - 1]!;

    if (
      !Number.isInteger(start) ||
      !Number.isInteger(end) ||
      start < 0 ||
      end <= start ||
      end > lastDimension
    ) {
      throw new RangeError(`Invalid last-dimension slice [${start}, ${end}) for size ${lastDimension}`);
    }

    const outerSize = this.size / lastDimension;
    const width = end - start;
    const output = new Float32Array(outerSize * width);

    for (let outer = 0; outer < outerSize; outer += 1) {
      const sourceOffset = outer * lastDimension + start;
      output.set(this.data.subarray(sourceOffset, sourceOffset + width), outer * width);
    }

    const outputShape = [...this.shape.slice(0, -1), width];

    return new Tensor(output, outputShape, { requiresGrad: Tensor.shouldTrack(this) }).setOperation(
      [this],
      (gradient) => {
        const result = new Float32Array(this.size);

        for (let outer = 0; outer < outerSize; outer += 1) {
          result.set(gradient.subarray(outer * width, (outer + 1) * width), outer * lastDimension + start);
        }

        accumulate(this, result);
      },
    );
  }

  matmul(other: Tensor): Tensor {
    return matmul(this, other);
  }

  matmulAsync(other: Tensor, backend: AsyncMathBackend, trackGradients = true): Promise<Tensor> {
    return matmulAsync(this, other, backend, trackGradients);
  }

  softmax(): Tensor {
    return softmax(this);
  }

  softmaxAsync(backend: AsyncMathBackend, trackGradients = true): Promise<Tensor> {
    return softmaxAsync(this, backend, trackGradients);
  }

  gelu(): Tensor {
    return gelu(this);
  }

  geluAsync(backend: AsyncMathBackend, trackGradients = true): Promise<Tensor> {
    return geluAsync(this, backend, trackGradients);
  }

  layerNorm(gamma: Tensor, beta: Tensor, epsilon = 1e-5): Tensor {
    return layerNorm(this, gamma, beta, epsilon);
  }

  layerNormAsync(
    gamma: Tensor,
    beta: Tensor,
    backend: AsyncMathBackend,
    epsilon = 1e-5,
    trackGradients = true,
  ): Promise<Tensor> {
    return layerNormAsync(this, gamma, beta, backend, epsilon, trackGradients);
  }

  static embedding(weight: Tensor, indices: Int32Array, indexShape: readonly number[]): Tensor {
    if (weight.shape.length !== 2) {
      throw new RangeError('Embedding weight must have shape [vocabSize, embeddingDim]');
    }

    if (sizeOf(indexShape) !== indices.length) {
      throw new RangeError('Index data length does not match index shape');
    }

    const vocabularySize = weight.shape[0]!;
    const dimension = weight.shape[1]!;
    const output = new Float32Array(indices.length * dimension);

    for (let token = 0; token < indices.length; token += 1) {
      const index = indices[token]!;

      if (!Number.isInteger(index) || index < 0 || index >= vocabularySize) {
        throw new RangeError(`Embedding index ${index} is outside [0, ${vocabularySize})`);
      }

      output.set(weight.data.subarray(index * dimension, (index + 1) * dimension), token * dimension);
    }

    return new Tensor(output, [...indexShape, dimension], {
      requiresGrad: Tensor.shouldTrack(weight),
    }).setOperation([weight], (gradient) => {
      const result = new Float32Array(weight.size);

      for (let token = 0; token < indices.length; token += 1) {
        const targetOffset = indices[token]! * dimension;
        const sourceOffset = token * dimension;

        for (let channel = 0; channel < dimension; channel += 1) {
          result[targetOffset + channel] =
            result[targetOffset + channel]! + gradient[sourceOffset + channel]!;
        }
      }

      accumulate(weight, result);
    });
  }
}

function binaryOperation(
  left: Tensor,
  rightInput: Tensor | number,
  kind: 'add' | 'sub' | 'mul' | 'div',
): Tensor {
  const right = typeof rightInput === 'number' ? Tensor.scalar(rightInput) : rightInput;
  const outputShape = broadcastShape(left.shape, right.shape);
  const outputSize = sizeOf(outputShape);
  const output = new Float32Array(outputSize);
  const leftOffsets = new Uint32Array(outputSize);
  const rightOffsets = new Uint32Array(outputSize);

  for (let index = 0; index < outputSize; index += 1) {
    const coordinates = unravelIndex(index, outputShape);
    const leftOffset = broadcastOffset(coordinates, left.shape);
    const rightOffset = broadcastOffset(coordinates, right.shape);
    const a = left.data[leftOffset]!;
    const b = right.data[rightOffset]!;

    if (kind === 'div' && b === 0) {
      throw new RangeError('Division by zero in tensor operation');
    }

    leftOffsets[index] = leftOffset;
    rightOffsets[index] = rightOffset;
    output[index] = kind === 'add' ? a + b : kind === 'sub' ? a - b : kind === 'mul' ? a * b : a / b;
  }

  assertFinite(output, `${kind} output`);

  return new Tensor(output, outputShape, {
    requiresGrad: Tensor.shouldTrack(left, right),
  }).setOperation([left, right], (gradient) => {
    if (left.requiresGrad) {
      const result = new Float32Array(left.size);

      for (let index = 0; index < outputSize; index += 1) {
        const b = right.data[rightOffsets[index]!]!;
        const contribution =
          kind === 'add'
            ? gradient[index]!
            : kind === 'sub'
              ? gradient[index]!
              : kind === 'mul'
                ? gradient[index]! * b
                : gradient[index]! / b;
        result[leftOffsets[index]!] = result[leftOffsets[index]!]! + contribution;
      }

      accumulate(left, result);
    }

    if (right.requiresGrad) {
      const result = new Float32Array(right.size);

      for (let index = 0; index < outputSize; index += 1) {
        const a = left.data[leftOffsets[index]!]!;
        const b = right.data[rightOffsets[index]!]!;
        const contribution =
          kind === 'add'
            ? gradient[index]!
            : kind === 'sub'
              ? -gradient[index]!
              : kind === 'mul'
                ? gradient[index]! * a
                : (-gradient[index]! * a) / (b * b);
        result[rightOffsets[index]!] = result[rightOffsets[index]!]! + contribution;
      }

      accumulate(right, result);
    }
  });
}

function transposeMatrix(values: Float32Array, rows: number, columns: number): Float32Array {
  const output = new Float32Array(values.length);

  for (let row = 0; row < rows; row += 1) {
    for (let column = 0; column < columns; column += 1) {
      output[column * rows + row] = values[row * columns + column]!;
    }
  }

  return output;
}

function transposeBatchedMatrices(
  values: Float32Array,
  batchCount: number,
  rows: number,
  columns: number,
): Float32Array {
  const matrixSize = rows * columns;
  const output = new Float32Array(values.length);

  for (let batch = 0; batch < batchCount; batch += 1) {
    const offset = batch * matrixSize;
    output.set(transposeMatrix(values.subarray(offset, offset + matrixSize), rows, columns), offset);
  }

  return output;
}

export async function matmulAsync(
  left: Tensor,
  right: Tensor,
  backend: AsyncMathBackend,
  trackGradients = true,
): Promise<Tensor> {
  const leftRank = left.shape.length;
  const rightRank = right.shape.length;
  let outputShape: number[];
  let output: Float32Array;
  let backward: AsyncBackwardFunction;

  if (leftRank === 2 && rightRank === 2) {
    const rows = left.shape[0]!;
    const inner = left.shape[1]!;
    const rightInner = right.shape[0]!;
    const columns = right.shape[1]!;

    if (inner !== rightInner) {
      throw new RangeError(`Matmul inner dimensions differ: ${inner} !== ${rightInner}`);
    }

    outputShape = [rows, columns];
    output = await backend.matmul(left.data, right.data, rows, inner, columns);
    backward = async (gradient) => {
      if (left.requiresGrad) {
        const gradientLeft = await backend.matmul(
          gradient,
          transposeMatrix(right.data, inner, columns),
          rows,
          columns,
          inner,
        );
        accumulate(left, gradientLeft);
      }

      if (right.requiresGrad) {
        const gradientRight = await backend.matmul(
          transposeMatrix(left.data, rows, inner),
          gradient,
          inner,
          rows,
          columns,
        );
        accumulate(right, gradientRight);
      }
    };
  } else if (leftRank === 3 && rightRank === 2) {
    const batch = left.shape[0]!;
    const rowsPerBatch = left.shape[1]!;
    const inner = left.shape[2]!;
    const rightInner = right.shape[0]!;
    const columns = right.shape[1]!;
    const rows = batch * rowsPerBatch;

    if (inner !== rightInner) {
      throw new RangeError(`Matmul inner dimensions differ: ${inner} !== ${rightInner}`);
    }

    outputShape = [batch, rowsPerBatch, columns];
    output = await backend.matmul(left.data, right.data, rows, inner, columns);
    backward = async (gradient) => {
      if (left.requiresGrad) {
        const gradientLeft = await backend.matmul(
          gradient,
          transposeMatrix(right.data, inner, columns),
          rows,
          columns,
          inner,
        );
        accumulate(left, gradientLeft);
      }

      if (right.requiresGrad) {
        const gradientRight = await backend.matmul(
          transposeMatrix(left.data, rows, inner),
          gradient,
          inner,
          rows,
          columns,
        );
        accumulate(right, gradientRight);
      }
    };
  } else if (leftRank === 4 && rightRank === 4) {
    const batch = left.shape[0]! * left.shape[1]!;
    const rows = left.shape[2]!;
    const inner = left.shape[3]!;
    const rightInner = right.shape[2]!;
    const columns = right.shape[3]!;

    if (left.shape[0] !== right.shape[0] || left.shape[1] !== right.shape[1] || inner !== rightInner) {
      throw new RangeError('Batched matmul requires matching batch dimensions and inner dimensions');
    }

    outputShape = [left.shape[0]!, left.shape[1]!, rows, columns];
    output = await backend.batchedMatmul(left.data, right.data, batch, rows, inner, columns);
    backward = async (gradient) => {
      if (left.requiresGrad) {
        const gradientLeft = await backend.batchedMatmul(
          gradient,
          transposeBatchedMatrices(right.data, batch, inner, columns),
          batch,
          rows,
          columns,
          inner,
        );
        accumulate(left, gradientLeft);
      }

      if (right.requiresGrad) {
        const gradientRight = await backend.batchedMatmul(
          transposeBatchedMatrices(left.data, batch, rows, inner),
          gradient,
          batch,
          inner,
          rows,
          columns,
        );
        accumulate(right, gradientRight);
      }
    };
  } else {
    throw new RangeError(
      'Async matmul supports rank-2, rank-3 x rank-2, and matching rank-4 batched operands',
    );
  }

  if (output.length !== sizeOf(outputShape)) {
    throw new RangeError('Async matmul backend returned an output with an invalid length');
  }

  assertFinite(output, 'async matmul output');
  return new Tensor(output, outputShape, {
    requiresGrad: trackGradients && Tensor.shouldTrack(left, right),
  }).setAsyncOperation([left, right], backward);
}

export async function softmaxAsync(
  input: Tensor,
  backend: AsyncMathBackend,
  trackGradients = true,
): Promise<Tensor> {
  if (input.shape.length === 0) {
    throw new RangeError('Softmax requires at least one dimension');
  }

  const width = input.shape[input.shape.length - 1]!;
  const rows = input.size / width;
  const output = await backend.softmax(input.data, rows, width);

  if (output.length !== input.size) {
    throw new RangeError('Async softmax backend returned an output with an invalid length');
  }

  assertFinite(output, 'async softmax output');
  return new Tensor(output, input.shape, {
    requiresGrad: trackGradients && Tensor.shouldTrack(input),
  }).setAsyncOperation([input], async (gradient) => {
    const result = new Float32Array(input.size);

    for (let row = 0; row < rows; row += 1) {
      const offset = row * width;
      let dot = 0;

      for (let column = 0; column < width; column += 1) {
        dot += gradient[offset + column]! * output[offset + column]!;
      }

      for (let column = 0; column < width; column += 1) {
        result[offset + column] = output[offset + column]! * (gradient[offset + column]! - dot);
      }
    }

    accumulate(input, result);
  });
}

export async function geluAsync(
  input: Tensor,
  backend: AsyncMathBackend,
  trackGradients = true,
): Promise<Tensor> {
  const output = await backend.gelu(input.data);

  if (output.length !== input.size) {
    throw new RangeError('Async GELU backend returned an output with an invalid length');
  }

  assertFinite(output, 'async GELU output');
  return new Tensor(output, input.shape, {
    requiresGrad: trackGradients && Tensor.shouldTrack(input),
  }).setAsyncOperation([input], async (gradient) => {
    const result = new Float32Array(input.size);
    const sqrtTwoOverPi = Math.sqrt(2 / Math.PI);

    for (let index = 0; index < input.size; index += 1) {
      const value = input.data[index]!;
      const cubic = value + 0.044715 * value * value * value;
      const inner = sqrtTwoOverPi * cubic;
      const tanh = Math.tanh(inner);
      const derivative =
        0.5 * (1 + tanh) +
        0.5 * value * (1 - tanh * tanh) * sqrtTwoOverPi * (1 + 3 * 0.044715 * value * value);
      result[index] = gradient[index]! * derivative;
    }

    accumulate(input, result);
  });
}

export async function layerNormAsync(
  input: Tensor,
  gamma: Tensor,
  beta: Tensor,
  backend: AsyncMathBackend,
  epsilon = 1e-5,
  trackGradients = true,
): Promise<Tensor> {
  if (input.shape.length === 0) {
    throw new RangeError('LayerNorm requires at least one dimension');
  }

  const width = input.shape[input.shape.length - 1]!;
  const rows = input.size / width;

  if (
    gamma.shape.length !== 1 ||
    beta.shape.length !== 1 ||
    gamma.shape[0] !== width ||
    beta.shape[0] !== width
  ) {
    throw new RangeError(`LayerNorm parameters must both have shape [${width}]`);
  }

  if (!Number.isFinite(epsilon) || epsilon <= 0) {
    throw new RangeError('LayerNorm epsilon must be positive and finite');
  }

  const output = await backend.layerNorm(input.data, gamma.data, beta.data, rows, width, epsilon);

  if (output.length !== input.size) {
    throw new RangeError('Async LayerNorm backend returned an output with an invalid length');
  }

  assertFinite(output, 'async LayerNorm output');
  return new Tensor(output, input.shape, {
    requiresGrad: trackGradients && Tensor.shouldTrack(input, gamma, beta),
  }).setAsyncOperation([input, gamma, beta], async (gradient) => {
    const gradientInput = new Float32Array(input.size);
    const gradientGamma = new Float32Array(width);
    const gradientBeta = new Float32Array(width);

    for (let row = 0; row < rows; row += 1) {
      const offset = row * width;
      let mean = 0;

      for (let column = 0; column < width; column += 1) {
        mean += input.data[offset + column]!;
      }

      mean /= width;
      let variance = 0;

      for (let column = 0; column < width; column += 1) {
        const centered = input.data[offset + column]! - mean;
        variance += centered * centered;
      }

      variance /= width;
      const inverseStandardDeviation = 1 / Math.sqrt(variance + epsilon);
      let sumGradient = 0;
      let sumGradientNormalized = 0;

      for (let column = 0; column < width; column += 1) {
        const normalized = (input.data[offset + column]! - mean) * inverseStandardDeviation;
        const value = gradient[offset + column]!;
        const scaled = value * gamma.data[column]!;
        sumGradient += scaled;
        sumGradientNormalized += scaled * normalized;
        gradientGamma[column] = gradientGamma[column]! + value * normalized;
        gradientBeta[column] = gradientBeta[column]! + value;
      }

      for (let column = 0; column < width; column += 1) {
        const normalized = (input.data[offset + column]! - mean) * inverseStandardDeviation;
        const scaled = gradient[offset + column]! * gamma.data[column]!;
        gradientInput[offset + column] =
          (inverseStandardDeviation / width) *
          (width * scaled - sumGradient - normalized * sumGradientNormalized);
      }
    }

    if (input.requiresGrad) {
      accumulate(input, gradientInput);
    }

    if (gamma.requiresGrad) {
      accumulate(gamma, gradientGamma);
    }

    if (beta.requiresGrad) {
      accumulate(beta, gradientBeta);
    }
  });
}

export function matmul(left: Tensor, right: Tensor): Tensor {
  if (left.shape.length < 2 || right.shape.length < 2) {
    throw new RangeError('matmul requires tensors with rank >= 2');
  }

  const leftRank = left.shape.length;
  const rightRank = right.shape.length;
  const m = left.shape[leftRank - 2]!;
  const k = left.shape[leftRank - 1]!;
  const rightK = right.shape[rightRank - 2]!;
  const n = right.shape[rightRank - 1]!;

  if (k !== rightK) {
    throw new RangeError(`matmul inner dimensions do not match: ${k} and ${rightK}`);
  }

  const leftBatchShape = left.shape.slice(0, -2);
  const rightBatchShape = right.shape.slice(0, -2);
  const batchShape = broadcastShape(leftBatchShape, rightBatchShape);
  const batchCount = sizeOf(batchShape);
  const outputShape = [...batchShape, m, n];
  const output = new Float32Array(batchCount * m * n);
  const leftBatchStrides = stridesOf(left.shape).slice(0, -2);
  const rightBatchStrides = stridesOf(right.shape).slice(0, -2);
  const batchCoordinates = new Array<number>(batchShape.length);

  const getBatchOffset = (
    coordinates: readonly number[],
    shape: readonly number[],
    strides: readonly number[],
  ): number => {
    const rankOffset = coordinates.length - shape.length;
    let offset = 0;

    for (let axis = 0; axis < shape.length; axis += 1) {
      const dimension = shape[axis]!;
      const coordinate = dimension === 1 ? 0 : coordinates[axis + rankOffset]!;
      offset += coordinate * strides[axis]!;
    }

    return offset;
  };

  for (let batch = 0; batch < batchCount; batch += 1) {
    const coordinates = unravelIndex(batch, batchShape);
    batchCoordinates.splice(0, batchCoordinates.length, ...coordinates);
    const leftOffset = getBatchOffset(batchCoordinates, leftBatchShape, leftBatchStrides);
    const rightOffset = getBatchOffset(batchCoordinates, rightBatchShape, rightBatchStrides);
    const outputOffset = batch * m * n;

    for (let row = 0; row < m; row += 1) {
      for (let column = 0; column < n; column += 1) {
        let sum = 0;

        for (let inner = 0; inner < k; inner += 1) {
          sum += left.data[leftOffset + row * k + inner]! * right.data[rightOffset + inner * n + column]!;
        }

        output[outputOffset + row * n + column] = sum;
      }
    }
  }

  assertFinite(output, 'matmul output');

  return new Tensor(output, outputShape, {
    requiresGrad: Tensor.shouldTrack(left, right),
  }).setOperation([left, right], (gradient) => {
    const leftGradient = left.requiresGrad ? new Float32Array(left.size) : undefined;
    const rightGradient = right.requiresGrad ? new Float32Array(right.size) : undefined;

    for (let batch = 0; batch < batchCount; batch += 1) {
      const coordinates = unravelIndex(batch, batchShape);
      const leftOffset = getBatchOffset(coordinates, leftBatchShape, leftBatchStrides);
      const rightOffset = getBatchOffset(coordinates, rightBatchShape, rightBatchStrides);
      const outputOffset = batch * m * n;

      for (let row = 0; row < m; row += 1) {
        for (let column = 0; column < n; column += 1) {
          const upstream = gradient[outputOffset + row * n + column]!;

          for (let inner = 0; inner < k; inner += 1) {
            if (leftGradient !== undefined) {
              const index = leftOffset + row * k + inner;
              leftGradient[index] =
                leftGradient[index]! + upstream * right.data[rightOffset + inner * n + column]!;
            }

            if (rightGradient !== undefined) {
              const index = rightOffset + inner * n + column;
              rightGradient[index] =
                rightGradient[index]! + left.data[leftOffset + row * k + inner]! * upstream;
            }
          }
        }
      }
    }

    if (leftGradient !== undefined) {
      accumulate(left, leftGradient);
    }

    if (rightGradient !== undefined) {
      accumulate(right, rightGradient);
    }
  });
}

export function softmax(input: Tensor): Tensor {
  assertFinite(input.data, 'softmax input');

  if (input.shape.length === 0) {
    throw new RangeError('softmax requires a tensor with rank >= 1');
  }

  const width = input.shape[input.shape.length - 1]!;
  const rows = input.size / width;
  const output = new Float32Array(input.size);

  for (let row = 0; row < rows; row += 1) {
    const offset = row * width;
    let maximum = Number.NEGATIVE_INFINITY;

    for (let column = 0; column < width; column += 1) {
      maximum = Math.max(maximum, input.data[offset + column]!);
    }

    let denominator = 0;

    for (let column = 0; column < width; column += 1) {
      const value = Math.exp(input.data[offset + column]! - maximum);
      output[offset + column] = value;
      denominator += value;
    }

    if (!Number.isFinite(denominator) || denominator === 0) {
      throw new RangeError(`softmax encountered an invalid normalization denominator in row ${row}`);
    }

    for (let column = 0; column < width; column += 1) {
      output[offset + column] = output[offset + column]! / denominator;
    }
  }

  return new Tensor(output, input.shape, { requiresGrad: Tensor.shouldTrack(input) }).setOperation(
    [input],
    (gradient) => {
      const result = new Float32Array(input.size);

      for (let row = 0; row < rows; row += 1) {
        const offset = row * width;
        let dot = 0;

        for (let column = 0; column < width; column += 1) {
          dot += gradient[offset + column]! * output[offset + column]!;
        }

        for (let column = 0; column < width; column += 1) {
          result[offset + column] = output[offset + column]! * (gradient[offset + column]! - dot);
        }
      }

      accumulate(input, result);
    },
  );
}

export function gelu(input: Tensor): Tensor {
  const output = new Float32Array(input.size);
  const coefficient = Math.sqrt(2 / Math.PI);

  for (let index = 0; index < input.size; index += 1) {
    const value = input.data[index]!;
    const inner = coefficient * (value + 0.044715 * value ** 3);
    output[index] = 0.5 * value * (1 + Math.tanh(inner));
  }

  assertFinite(output, 'GELU output');

  return new Tensor(output, input.shape, { requiresGrad: Tensor.shouldTrack(input) }).setOperation(
    [input],
    (gradient) => {
      const result = new Float32Array(input.size);

      for (let index = 0; index < input.size; index += 1) {
        const value = input.data[index]!;
        const cubic = value + 0.044715 * value ** 3;
        const inner = coefficient * cubic;
        const tanh = Math.tanh(inner);
        const derivative =
          0.5 * (1 + tanh) + 0.5 * value * (1 - tanh * tanh) * coefficient * (1 + 3 * 0.044715 * value ** 2);
        result[index] = gradient[index]! * derivative;
      }

      accumulate(input, result);
    },
  );
}

export function layerNorm(input: Tensor, gamma: Tensor, beta: Tensor, epsilon = 1e-5): Tensor {
  assertFinite(input.data, 'LayerNorm input');
  assertFinite(gamma.data, 'LayerNorm gamma');
  assertFinite(beta.data, 'LayerNorm beta');

  if (input.shape.length === 0) {
    throw new RangeError('LayerNorm requires a tensor with rank >= 1');
  }

  const width = input.shape[input.shape.length - 1]!;
  assertSameShape(gamma.shape, [width]);
  assertSameShape(beta.shape, [width]);

  if (!Number.isFinite(epsilon) || epsilon <= 0) {
    throw new RangeError('LayerNorm epsilon must be positive and finite');
  }

  const rows = input.size / width;
  const normalized = new Float32Array(input.size);
  const inverseStd = new Float32Array(rows);
  const output = new Float32Array(input.size);

  for (let row = 0; row < rows; row += 1) {
    const offset = row * width;
    let mean = 0;

    for (let column = 0; column < width; column += 1) {
      mean += input.data[offset + column]!;
    }

    mean /= width;
    let variance = 0;

    for (let column = 0; column < width; column += 1) {
      const centered = input.data[offset + column]! - mean;
      variance += centered * centered;
    }

    variance /= width;
    const inv = 1 / Math.sqrt(variance + epsilon);
    inverseStd[row] = inv;

    for (let column = 0; column < width; column += 1) {
      const value = (input.data[offset + column]! - mean) * inv;
      normalized[offset + column] = value;
      output[offset + column] = value * gamma.data[column]! + beta.data[column]!;
    }
  }

  assertFinite(output, 'LayerNorm output');

  return new Tensor(output, input.shape, {
    requiresGrad: Tensor.shouldTrack(input, gamma, beta),
  }).setOperation([input, gamma, beta], (gradient) => {
    const inputGradient = input.requiresGrad ? new Float32Array(input.size) : undefined;
    const gammaGradient = gamma.requiresGrad ? new Float32Array(width) : undefined;
    const betaGradient = beta.requiresGrad ? new Float32Array(width) : undefined;

    for (let row = 0; row < rows; row += 1) {
      const offset = row * width;
      let sumDy = 0;
      let sumDyXhat = 0;

      for (let column = 0; column < width; column += 1) {
        const dy = gradient[offset + column]! * gamma.data[column]!;
        sumDy += dy;
        sumDyXhat += dy * normalized[offset + column]!;

        if (gammaGradient !== undefined) {
          gammaGradient[column] =
            gammaGradient[column]! + gradient[offset + column]! * normalized[offset + column]!;
        }

        if (betaGradient !== undefined) {
          betaGradient[column] = betaGradient[column]! + gradient[offset + column]!;
        }
      }

      if (inputGradient !== undefined) {
        const inv = inverseStd[row]!;

        for (let column = 0; column < width; column += 1) {
          const dy = gradient[offset + column]! * gamma.data[column]!;
          const xhat = normalized[offset + column]!;
          inputGradient[offset + column] = (inv / width) * (width * dy - sumDy - xhat * sumDyXhat);
        }
      }
    }

    if (inputGradient !== undefined) {
      accumulate(input, inputGradient);
    }

    if (gammaGradient !== undefined) {
      accumulate(gamma, gammaGradient);
    }

    if (betaGradient !== undefined) {
      accumulate(beta, betaGradient);
    }
  });
}

export function crossEntropy(logits: Tensor, targets: Int32Array): Tensor {
  assertFinite(logits.data, 'cross entropy logits');

  if (logits.shape.length < 2) {
    throw new RangeError('Cross entropy logits must have rank >= 2');
  }

  const vocabularySize = logits.shape[logits.shape.length - 1]!;
  const rows = logits.size / vocabularySize;

  if (targets.length !== rows) {
    throw new RangeError(`Expected ${rows} targets, received ${targets.length}`);
  }

  const probabilities = new Float32Array(logits.size);
  let loss = 0;

  for (let row = 0; row < rows; row += 1) {
    const target = targets[row]!;

    if (!Number.isInteger(target) || target < 0 || target >= vocabularySize) {
      throw new RangeError(`Target ${target} is outside vocabulary range [0, ${vocabularySize})`);
    }

    const offset = row * vocabularySize;
    let maximum = Number.NEGATIVE_INFINITY;

    for (let column = 0; column < vocabularySize; column += 1) {
      maximum = Math.max(maximum, logits.data[offset + column]!);
    }

    let denominator = 0;

    for (let column = 0; column < vocabularySize; column += 1) {
      const value = Math.exp(logits.data[offset + column]! - maximum);
      probabilities[offset + column] = value;
      denominator += value;
    }

    const logNormalizer = maximum + Math.log(denominator);
    loss += logNormalizer - logits.data[offset + target]!;

    for (let column = 0; column < vocabularySize; column += 1) {
      probabilities[offset + column] = probabilities[offset + column]! / denominator;
    }
  }

  loss /= rows;

  return new Tensor([loss], [], { requiresGrad: Tensor.shouldTrack(logits) }).setOperation(
    [logits],
    (gradient) => {
      const result = probabilities.slice();

      for (let row = 0; row < rows; row += 1) {
        const offset = row * vocabularySize;
        result[offset + targets[row]!] = result[offset + targets[row]!]! - 1;

        for (let column = 0; column < vocabularySize; column += 1) {
          result[offset + column] = (result[offset + column]! * gradient[0]!) / rows;
        }
      }

      accumulate(logits, result);
    },
  );
}
