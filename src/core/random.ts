/** Small deterministic PRNG. Suitable for reproducible experiments, not cryptography. */
export class Random {
  private state: number;
  private spareNormal: number | undefined;

  constructor(seed = 0x6d2b79f5) {
    if (!Number.isInteger(seed)) {
      throw new TypeError('Seed must be an integer');
    }

    this.state = seed >>> 0;
  }

  nextUint32(): number {
    let value = (this.state += 0x6d2b79f5);
    value = Math.imul(value ^ (value >>> 15), value | 1);
    value ^= value + Math.imul(value ^ (value >>> 7), value | 61);
    return (value ^ (value >>> 14)) >>> 0;
  }

  next(): number {
    return this.nextUint32() / 0x1_0000_0000;
  }

  normal(): number {
    if (this.spareNormal !== undefined) {
      const value = this.spareNormal;
      this.spareNormal = undefined;
      return value;
    }

    let u = 0;
    let v = 0;

    while (u === 0) {
      u = this.next();
    }

    while (v === 0) {
      v = this.next();
    }

    const magnitude = Math.sqrt(-2 * Math.log(u));
    const angle = 2 * Math.PI * v;
    this.spareNormal = magnitude * Math.sin(angle);
    return magnitude * Math.cos(angle);
  }

  getState(): number {
    return this.state >>> 0;
  }

  setState(state: number): void {
    if (!Number.isInteger(state) || state < 0 || state > 0xffff_ffff) {
      throw new RangeError('PRNG state must be an unsigned 32-bit integer');
    }

    this.state = state >>> 0;
    this.spareNormal = undefined;
  }
}
