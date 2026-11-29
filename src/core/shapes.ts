export function sizeOf(shape: readonly number[]): number {
  if (shape.length === 0) {
    return 1;
  }

  let size = 1;

  for (const dimension of shape) {
    if (!Number.isSafeInteger(dimension) || dimension <= 0) {
      throw new RangeError(`Invalid tensor dimension: ${dimension}`);
    }

    size *= dimension;

    if (!Number.isSafeInteger(size)) {
      throw new RangeError('Tensor contains too many elements');
    }
  }

  return size;
}

export function stridesOf(shape: readonly number[]): number[] {
  const strides = new Array<number>(shape.length);
  let stride = 1;

  for (let index = shape.length - 1; index >= 0; index -= 1) {
    strides[index] = stride;
    stride *= shape[index]!;
  }

  return strides;
}

export function unravelIndex(index: number, shape: readonly number[]): number[] {
  const strides = stridesOf(shape);
  const coordinates = new Array<number>(shape.length);
  let remainder = index;

  for (let axis = 0; axis < shape.length; axis += 1) {
    const stride = strides[axis]!;
    coordinates[axis] = stride === 0 ? 0 : Math.floor(remainder / stride);
    remainder = stride === 0 ? 0 : remainder % stride;
  }

  return coordinates;
}

export function ravelIndex(coordinates: readonly number[], shape: readonly number[]): number {
  const strides = stridesOf(shape);
  let index = 0;

  for (let axis = 0; axis < shape.length; axis += 1) {
    index += coordinates[axis]! * strides[axis]!;
  }

  return index;
}

export function broadcastShape(a: readonly number[], b: readonly number[]): number[] {
  const rank = Math.max(a.length, b.length);
  const result = new Array<number>(rank);

  for (let offset = 1; offset <= rank; offset += 1) {
    const aDimension = a[a.length - offset] ?? 1;
    const bDimension = b[b.length - offset] ?? 1;

    if (aDimension !== bDimension && aDimension !== 1 && bDimension !== 1) {
      throw new RangeError(`Shapes [${a}] and [${b}] are not broadcast-compatible`);
    }

    result[rank - offset] = Math.max(aDimension, bDimension);
  }

  return result;
}

export function broadcastOffset(
  coordinates: readonly number[],
  targetShape: readonly number[],
): number {
  const rankOffset = coordinates.length - targetShape.length;
  let offset = 0;
  let stride = 1;

  for (let axis = targetShape.length - 1; axis >= 0; axis -= 1) {
    const dimension = targetShape[axis]!;
    const coordinate = dimension === 1 ? 0 : coordinates[axis + rankOffset]!;
    offset += coordinate * stride;
    stride *= dimension;
  }

  return offset;
}

export function assertSameShape(a: readonly number[], b: readonly number[]): void {
  if (a.length !== b.length || a.some((dimension, index) => dimension !== b[index])) {
    throw new RangeError(`Expected matching shapes, received [${a}] and [${b}]`);
  }
}
