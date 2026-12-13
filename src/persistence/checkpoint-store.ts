const DATABASE_NAME = 'rustmind';
const DATABASE_VERSION = 1;
const STORE_NAME = 'checkpoints';

export interface StoredCheckpoint {
  readonly id: string;
  readonly createdAt: string;
  readonly byteLength: number;
}

function requestResult<T>(request: IDBRequest<T>): Promise<T> {
  return new Promise((resolve, reject) => {
    request.addEventListener('success', () => resolve(request.result), { once: true });
    request.addEventListener('error', () => reject(request.error ?? new Error('IndexedDB request failed')), {
      once: true,
    });
  });
}

function transactionDone(transaction: IDBTransaction): Promise<void> {
  return new Promise((resolve, reject) => {
    transaction.addEventListener('complete', () => resolve(), { once: true });
    transaction.addEventListener(
      'abort',
      () => reject(transaction.error ?? new Error('IndexedDB transaction aborted')),
      { once: true },
    );
    transaction.addEventListener(
      'error',
      () => reject(transaction.error ?? new Error('IndexedDB transaction failed')),
      { once: true },
    );
  });
}

export class CheckpointStore {
  private databasePromise: Promise<IDBDatabase> | undefined;

  async save(id: string, bytes: Uint8Array, createdAt = new Date().toISOString()): Promise<void> {
    this.assertId(id);
    const database = await this.database();
    const transaction = database.transaction(STORE_NAME, 'readwrite');
    const done = transactionDone(transaction);
    void done.catch(() => undefined);
    transaction.objectStore(STORE_NAME).put({
      id,
      bytes: bytes.slice().buffer,
      createdAt,
      byteLength: bytes.byteLength,
    });
    await done;
  }

  async load(id: string): Promise<Uint8Array | undefined> {
    this.assertId(id);
    const database = await this.database();
    const transaction = database.transaction(STORE_NAME, 'readonly');
    const done = transactionDone(transaction);
    void done.catch(() => undefined);
    const record = await requestResult<{ bytes: ArrayBuffer } | undefined>(
      transaction.objectStore(STORE_NAME).get(id),
    );
    await done;
    return record === undefined ? undefined : new Uint8Array(record.bytes);
  }

  async list(): Promise<readonly StoredCheckpoint[]> {
    const database = await this.database();
    const transaction = database.transaction(STORE_NAME, 'readonly');
    const done = transactionDone(transaction);
    void done.catch(() => undefined);
    const records = await requestResult<StoredCheckpoint[]>(transaction.objectStore(STORE_NAME).getAll());
    await done;
    return records.sort((left, right) => right.createdAt.localeCompare(left.createdAt));
  }

  async delete(id: string): Promise<void> {
    this.assertId(id);
    const database = await this.database();
    const transaction = database.transaction(STORE_NAME, 'readwrite');
    const done = transactionDone(transaction);
    void done.catch(() => undefined);
    transaction.objectStore(STORE_NAME).delete(id);
    await done;
  }

  async close(): Promise<void> {
    const database = await this.databasePromise;

    if (database !== undefined) {
      database.close();
      this.databasePromise = undefined;
    }
  }

  private database(): Promise<IDBDatabase> {
    if (typeof indexedDB === 'undefined') {
      return Promise.reject(new Error('IndexedDB is unavailable in this environment'));
    }

    if (this.databasePromise !== undefined) {
      return this.databasePromise;
    }

    const opening = new Promise<IDBDatabase>((resolve, reject) => {
      const request = indexedDB.open(DATABASE_NAME, DATABASE_VERSION);
      let settled = false;

      request.addEventListener('upgradeneeded', () => {
        const database = request.result;

        if (!database.objectStoreNames.contains(STORE_NAME)) {
          database.createObjectStore(STORE_NAME, { keyPath: 'id' });
        }
      });
      request.addEventListener(
        'success',
        () => {
          if (settled) {
            request.result.close();
            return;
          }

          settled = true;
          request.result.addEventListener('versionchange', () => {
            request.result.close();

            if (this.databasePromise === opening) {
              this.databasePromise = undefined;
            }
          });
          resolve(request.result);
        },
        { once: true },
      );
      request.addEventListener(
        'error',
        () => {
          if (!settled) {
            settled = true;
            reject(request.error ?? new Error('Unable to open IndexedDB'));
          }
        },
        { once: true },
      );
      request.addEventListener(
        'blocked',
        () => {
          if (!settled) {
            settled = true;
            reject(new Error('IndexedDB upgrade is blocked by another tab'));
          }
        },
        { once: true },
      );
    });

    this.databasePromise = opening;
    void opening.catch(() => {
      if (this.databasePromise === opening) {
        this.databasePromise = undefined;
      }
    });
    return opening;
  }

  private assertId(id: string): void {
    if (id.trim().length === 0) {
      throw new RangeError('Checkpoint ID must not be empty');
    }
  }
}
