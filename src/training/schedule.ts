export interface CosineScheduleConfig {
  readonly peakLearningRate: number;
  readonly minimumLearningRate: number;
  readonly warmupSteps: number;
  readonly totalSteps: number;
}

export class CosineLearningRateSchedule {
  constructor(private readonly config: CosineScheduleConfig) {
    const { peakLearningRate, minimumLearningRate, warmupSteps, totalSteps } = config;

    if (
      !Number.isFinite(peakLearningRate) ||
      peakLearningRate <= 0 ||
      !Number.isFinite(minimumLearningRate) ||
      minimumLearningRate < 0 ||
      minimumLearningRate > peakLearningRate
    ) {
      throw new RangeError('Learning-rate bounds are invalid');
    }

    if (
      !Number.isSafeInteger(warmupSteps) ||
      warmupSteps < 0 ||
      !Number.isSafeInteger(totalSteps) ||
      totalSteps <= 0 ||
      warmupSteps >= totalSteps
    ) {
      throw new RangeError('Schedule requires 0 <= warmupSteps < totalSteps');
    }
  }

  at(step: number): number {
    if (!Number.isSafeInteger(step) || step < 0) {
      throw new RangeError('Schedule step must be a non-negative safe integer');
    }

    const { peakLearningRate, minimumLearningRate, warmupSteps, totalSteps } = this.config;

    if (step >= totalSteps) {
      return minimumLearningRate;
    }

    if (warmupSteps > 0 && step < warmupSteps) {
      return (peakLearningRate * (step + 1)) / warmupSteps;
    }

    const decaySteps = totalSteps - warmupSteps;
    const progress = (step - warmupSteps) / decaySteps;
    const cosine = 0.5 * (1 + Math.cos(Math.PI * progress));

    return minimumLearningRate + (peakLearningRate - minimumLearningRate) * cosine;
  }
}
