type WorkerRequest = { readonly type: 'run'; readonly profile?: string };
type WebGPUProfileProgress = {
  readonly profile: string;
  readonly completedProfiles: number;
  readonly totalProfiles: number;
  readonly status: 'running' | 'complete' | 'failed';
  readonly error?: string;
};
type WorkerResponse =
  | { readonly type: 'progress'; readonly progress: WebGPUProfileProgress }
  | { readonly type: 'result'; readonly report: Record<string, unknown> }
  | { readonly type: 'error'; readonly message: string; readonly stack?: string };

interface ProfileWorkerScope {
  onmessage: ((event: MessageEvent<WorkerRequest>) => void) | null;
  postMessage(message: WorkerResponse): void;
}

const scope = globalThis as unknown as ProfileWorkerScope;
let running = false;

scope.onmessage = async (event): Promise<void> => {
  if (event.data.type !== 'run' || running) return;
  running = true;
  try {
    if (typeof navigator === 'undefined' || navigator.gpu === undefined) {
      throw new Error('WebGPU is unavailable in this worker. Use a supported browser and secure context.');
    }
    // Load the profiling graph only after the worker is running. A static import
    // failure otherwise fires a generic ErrorEvent before this handler can report it.
    const { runWebGPUProfileSuite } = await import('./webgpu-profile-suite.js');
    const report = await runWebGPUProfileSuite((progress) => {
      scope.postMessage({ type: 'progress', progress });
    }, event.data.profile);
    scope.postMessage({ type: 'result', report });
  } catch (error) {
    scope.postMessage({
      type: 'error',
      message: error instanceof Error ? error.message : String(error),
      ...(error instanceof Error && error.stack !== undefined ? { stack: error.stack } : {}),
    });
  } finally {
    running = false;
  }
};
