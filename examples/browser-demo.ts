import type { TrainingWorkerRequest, TrainingWorkerResponse } from './train-worker-protocol.js';

const worker = new Worker(new URL('./train-worker.js', import.meta.url), {
  type: 'module',
  name: 'rustmind-training',
});
const $ = <T extends HTMLElement>(id: string): T => {
  const element = document.getElementById(id);
  if (element === null) throw new Error(`Missing demo element #${id}`);
  return element as T;
};

const status = $('status');
const progress = $('progress') as HTMLProgressElement;
const progressLabel = $('progress-label');
const stepLabel = $('step');
const lossLabel = $('loss');
const gradientLabel = $('gradient');
const validationLabel = $('validation');
const trainButton = $('train') as HTMLButtonElement;
const cancelButton = $('cancel') as HTMLButtonElement;
const generateButton = $('generate') as HTMLButtonElement;
const saveButton = $('save-checkpoint') as HTMLButtonElement;
const loadButton = $('load-checkpoint') as HTMLButtonElement;
const exportButton = $('export-checkpoint') as HTMLButtonElement;
const listButton = $('refresh-checkpoints') as HTMLButtonElement;
const stepsInput = $('steps') as HTMLInputElement;
const checkpointIdInput = $('checkpoint-id') as HTMLInputElement;
const checkpointSelect = $('checkpoints') as HTMLSelectElement;
const promptInput = $('prompt') as HTMLTextAreaElement;
const output = $('output') as HTMLTextAreaElement;
const trainingMeta = $('training-meta');
const evaluateButton = $('evaluate') as HTMLButtonElement;
const evaluationProgress = $('evaluation-progress') as HTMLProgressElement;
const evaluationProgressLabel = $('evaluation-progress-label');
const evaluationMacro = $('evaluation-macro');
const evaluationMicro = $('evaluation-micro');
const evaluationMatched = $('evaluation-matched');
const evaluationResults = $('evaluation-results');

const pending = new Map<
  string,
  { resolve: (value: TrainingWorkerResponse) => void; reject: (error: Error) => void }
>();
let activeRunId: string | undefined;
let initialized = false;
let currentStep = 0;
let exclusiveAction = false;

function setExclusiveAction(active: boolean): void {
  exclusiveAction = active;
  const disabled = active || activeRunId !== undefined || !initialized;
  trainButton.disabled = disabled;
  generateButton.disabled = disabled;
  saveButton.disabled = disabled;
  listButton.disabled = disabled;
  evaluateButton.disabled = disabled;
  loadButton.disabled = disabled || checkpointSelect.options.length === 0;
  exportButton.disabled = disabled || checkpointSelect.options.length === 0;
}

function requestId(): string {
  return crypto.randomUUID();
}
function setStatus(message: string, kind: 'normal' | 'error' = 'normal'): void {
  status.textContent = message;
  status.dataset['state'] = kind;
}
function send(message: TrainingWorkerRequest): void {
  worker.postMessage(message);
}
function request(message: TrainingWorkerRequest, id: string): Promise<TrainingWorkerResponse> {
  return new Promise((resolve, reject) => {
    if (pending.has(id)) {
      reject(new Error(`Duplicate request ID '${id}'`));
      return;
    }
    pending.set(id, { resolve, reject });
    try {
      send(message);
    } catch (error) {
      pending.delete(id);
      reject(error instanceof Error ? error : new Error(String(error)));
    }
  });
}
function errorFrom(value: {
  readonly name: string;
  readonly message: string;
  readonly stack?: string;
  readonly cause?: string;
}): Error {
  const error = new Error(value.message);
  error.name = value.name;
  if (value.stack !== undefined) error.stack = value.stack;
  return error;
}

worker.addEventListener('message', (event: MessageEvent<TrainingWorkerResponse>) => {
  const message = event.data;
  if (message.type === 'evaluation-progress') {
    evaluationProgress.max = message.totalQuestions;
    evaluationProgress.value = message.completedQuestions;
    evaluationProgressLabel.textContent = `${message.completedQuestions} / ${message.totalQuestions} · ${message.questionId}`;
    return;
  }
  if (message.type === 'progress') {
    if (message.runId !== activeRunId) return;
    progress.max = message.totalSteps;
    progress.value = message.completedSteps;
    progressLabel.textContent = `${message.completedSteps.toLocaleString()} / ${message.totalSteps.toLocaleString()} steps`;
    stepLabel.textContent = message.step.step.toLocaleString();
    lossLabel.textContent = message.step.loss.toFixed(4);
    gradientLabel.textContent = message.step.gradientNorm.toFixed(4);
    return;
  }
  if (message.type === 'error') {
    const error = errorFrom(message.error);
    if (message.requestId !== undefined) {
      const operation = pending.get(message.requestId);
      if (operation !== undefined) {
        pending.delete(message.requestId);
        operation.reject(error);
      }
    }
    if (message.runId !== undefined && message.runId === activeRunId) {
      activeRunId = undefined;
      setExclusiveAction(false);
      cancelButton.disabled = true;
      setStatus(`${error.name}: ${error.message}`, 'error');
    }
    return;
  }
  if ('requestId' in message) {
    const operation = pending.get(message.requestId);
    if (operation !== undefined) {
      pending.delete(message.requestId);
      operation.resolve(message);
    }
  }
  if (message.type === 'training-complete') {
    if (message.runId !== activeRunId) return;
    activeRunId = undefined;
    setExclusiveAction(false);
    cancelButton.disabled = true;
    validationLabel.textContent = `${message.validation.loss.toFixed(4)} loss · ${message.validation.perplexity.toFixed(2)} perplexity`;
    setStatus(`Training finished · ${message.result.completedSteps} steps completed`);
  } else if (message.type === 'cancelled') {
    if (message.runId !== activeRunId) return;
    activeRunId = undefined;
    setExclusiveAction(false);
    cancelButton.disabled = true;
    setStatus(`Training cancelled after ${message.completedSteps} completed steps`);
  } else if (message.type === 'generated') {
    output.value = message.result.text;
    setStatus(`Generated ${message.result.generatedTokens} tokens`);
  } else if (message.type === 'checkpoint-saved') {
    setStatus(`Saved checkpoint “${message.id}” · ${(message.byteLength / 1024 / 1024).toFixed(2)} MiB`);
  } else if (message.type === 'checkpoint-exported') {
    const blob = new Blob([message.bytes.slice().buffer as ArrayBuffer], {
      type: 'application/vnd.rustmind.checkpoint',
    });
    const url = URL.createObjectURL(blob);
    const anchor = document.createElement('a');
    anchor.href = url;
    anchor.download = `rustmind-${message.id.replace(/[^a-z0-9._-]+/giu, '_')}.rmckpt`;
    anchor.click();
    setTimeout(() => URL.revokeObjectURL(url), 30_000);
    setStatus(
      `Exported checkpoint “${message.id}” · ${(message.bytes.byteLength / 1024 / 1024).toFixed(2)} MiB`,
    );
  } else if (message.type === 'checkpoint-loaded') {
    currentStep = message.step;
    stepLabel.textContent = currentStep.toLocaleString();
    setStatus(`Restored checkpoint “${message.id}” at step ${message.step}`);
  } else if (message.type === 'checkpoint-list') {
    checkpointSelect.replaceChildren();
    for (const checkpoint of message.checkpoints) {
      const option = document.createElement('option');
      option.value = checkpoint.id;
      option.textContent = `${checkpoint.id} · ${new Date(checkpoint.createdAt).toLocaleString()} · ${(checkpoint.byteLength / 1024 / 1024).toFixed(2)} MiB`;
      checkpointSelect.append(option);
    }
    loadButton.disabled = message.checkpoints.length === 0;
    exportButton.disabled = message.checkpoints.length === 0 || exclusiveAction;
  } else if (message.type === 'checkpoint-deleted') {
    setStatus(`Deleted checkpoint “${message.id}”`);
    void refreshCheckpoints();
  }
});

worker.addEventListener('error', (event) => {
  const error = new Error(event.message || 'Training worker crashed');
  for (const operation of pending.values()) operation.reject(error);
  pending.clear();
  activeRunId = undefined;
  setExclusiveAction(true);
  cancelButton.disabled = true;
  setStatus(error.message, 'error');
});
worker.addEventListener('messageerror', () => {
  const error = new Error('Worker sent a message that could not be deserialized');
  for (const operation of pending.values()) operation.reject(error);
  pending.clear();
  activeRunId = undefined;
  setExclusiveAction(true);
  cancelButton.disabled = true;
  setStatus(error.message, 'error');
});

async function initialize(): Promise<void> {
  setStatus('Initializing WebGPU and loading corpus…');
  const id = requestId();
  const response = await request({ type: 'initialize', requestId: id }, id);
  if (response.type !== 'initialized') throw new Error('Unexpected worker initialization response');
  initialized = true;
  currentStep = response.step;
  stepLabel.textContent = currentStep.toLocaleString();
  trainingMeta.textContent = `${response.trainingTokens.toLocaleString()} training tokens · ${response.validationTokens.toLocaleString()} validation tokens`;
  validationLabel.textContent = `${response.validation.loss.toFixed(4)} baseline loss · ${response.validation.perplexity.toFixed(2)} perplexity`;
  setExclusiveAction(false);
  setStatus('Ready · model initialized from random weights');
  await refreshCheckpoints();
}

async function refreshCheckpoints(): Promise<void> {
  if (!initialized) return;
  const wasBusy = exclusiveAction;
  if (!wasBusy) setExclusiveAction(true);
  try {
    const id = requestId();
    await request({ type: 'checkpoint-list', requestId: id }, id);
  } finally {
    if (!wasBusy) setExclusiveAction(false);
  }
}

trainButton.addEventListener('click', async () => {
  const steps = Number(stepsInput.value);
  if (!Number.isSafeInteger(steps) || steps <= 0) {
    setStatus('Enter a positive integer number of steps', 'error');
    return;
  }
  const runId = requestId();
  activeRunId = runId;
  progress.max = steps;
  progress.value = 0;
  progressLabel.textContent = `0 / ${steps.toLocaleString()} steps`;
  setExclusiveAction(true);
  cancelButton.disabled = false;
  validationLabel.textContent = 'Training…';
  setStatus('Training on WebGPU in a dedicated worker…');
  send({ type: 'train', runId, steps });
});

cancelButton.addEventListener('click', () => {
  if (activeRunId === undefined) return;
  cancelButton.disabled = true;
  setStatus('Cancellation requested · finishing the current GPU step…');
  send({ type: 'cancel', runId: activeRunId });
});

generateButton.addEventListener('click', async () => {
  if (activeRunId !== undefined) return;
  setExclusiveAction(true);
  try {
    const id = requestId();
    const response = await request(
      {
        type: 'generate',
        requestId: id,
        prompt: promptInput.value,
        maxNewTokens: 96,
        temperature: 0.8,
        topK: 40,
      },
      id,
    );
    if (response.type !== 'generated') throw new Error('Unexpected generation response');
  } catch (error) {
    setStatus(error instanceof Error ? error.message : String(error), 'error');
  } finally {
    setExclusiveAction(false);
  }
});

evaluateButton.addEventListener('click', async () => {
  if (activeRunId !== undefined) return;
  setExclusiveAction(true);
  evaluationProgress.value = 0;
  evaluationProgressLabel.textContent = 'Generating held-out answers…';
  evaluationResults.replaceChildren();
  setStatus('Evaluating the held-out question set on WebGPU…');
  try {
    const id = requestId();
    const response = await request({ type: 'evaluate', requestId: id, maxNewTokens: 64 }, id);
    if (response.type !== 'evaluated') throw new Error('Unexpected evaluation response');
    const { result } = response;
    evaluationMacro.textContent = `${(result.macroScore * 100).toFixed(1)}%`;
    evaluationMicro.textContent = `${(result.microScore * 100).toFixed(1)}%`;
    evaluationMatched.textContent = `${result.matchedConcepts} / ${result.expectedConcepts}`;
    evaluationProgress.value = result.questionCount;
    evaluationProgress.max = result.questionCount;
    evaluationProgressLabel.textContent = `${result.questionCount} questions · ${(response.elapsedMilliseconds / 1000).toFixed(1)} s`;
    for (const question of [...result.perQuestion]
      .sort((left, right) => left.score - right.score)
      .slice(0, 8)) {
      const item = document.createElement('li');
      item.textContent = `${question.topic} · ${(question.score * 100).toFixed(0)}% · missing: ${question.missing.join(', ') || 'none'}`;
      evaluationResults.append(item);
    }
    setStatus('Held-out evaluation complete');
  } catch (error) {
    setStatus(error instanceof Error ? error.message : String(error), 'error');
  } finally {
    setExclusiveAction(false);
  }
});

saveButton.addEventListener('click', async () => {
  if (activeRunId !== undefined) return;
  const id = checkpointIdInput.value.trim();
  if (id.length === 0) {
    setStatus('Checkpoint name cannot be empty', 'error');
    return;
  }
  setExclusiveAction(true);
  try {
    const requestKey = requestId();
    await request({ type: 'checkpoint-save', requestId: requestKey, id }, requestKey);
    await refreshCheckpoints();
  } catch (error) {
    setStatus(error instanceof Error ? error.message : String(error), 'error');
  } finally {
    setExclusiveAction(false);
  }
});

exportButton.addEventListener('click', async () => {
  if (activeRunId !== undefined || checkpointSelect.value.length === 0) return;
  setExclusiveAction(true);
  try {
    const requestKey = requestId();
    const response = await request(
      { type: 'checkpoint-export', requestId: requestKey, id: checkpointSelect.value },
      requestKey,
    );
    if (response.type !== 'checkpoint-exported') throw new Error('Unexpected checkpoint export response');
  } catch (error) {
    setStatus(error instanceof Error ? error.message : String(error), 'error');
  } finally {
    setExclusiveAction(false);
  }
});

loadButton.addEventListener('click', async () => {
  if (activeRunId !== undefined || checkpointSelect.value.length === 0) return;
  setExclusiveAction(true);
  try {
    const requestKey = requestId();
    await request({ type: 'checkpoint-load', requestId: requestKey, id: checkpointSelect.value }, requestKey);
  } catch (error) {
    setStatus(error instanceof Error ? error.message : String(error), 'error');
  } finally {
    setExclusiveAction(false);
  }
});

listButton.addEventListener(
  'click',
  () =>
    void refreshCheckpoints().catch((error: unknown) =>
      setStatus(error instanceof Error ? error.message : String(error), 'error'),
    ),
);

void initialize().catch((error: unknown) => {
  setExclusiveAction(true);
  setStatus(error instanceof Error ? error.message : String(error), 'error');
});

window.addEventListener('pagehide', () => worker.terminate(), { once: true });
