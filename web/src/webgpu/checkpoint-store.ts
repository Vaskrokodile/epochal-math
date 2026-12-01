// Persistent IndexedDB checkpoint store for WebGPU-trained mathematical models

import type { TransformerConfig } from './transformer';

export interface SavedModelCheckpoint {
  id: string;
  name: string;
  createdAt: string;
  trainedEpochs: string[];
  finalLoss: number;
  finalPerplexity: number;
  vocab: string[];
  config: TransformerConfig;
  tensors: Array<{ name: string; values: number[] }>;
}

const DB_NAME = 'epochal-math-webgpu-db';
const STORE_NAME = 'checkpoints';
const DB_VERSION = 1;

function openDb(): Promise<IDBDatabase> {
  return new Promise((resolve, reject) => {
    if (typeof indexedDB === 'undefined') {
      reject(new Error('IndexedDB unavailable'));
      return;
    }
    const req = indexedDB.open(DB_NAME, DB_VERSION);
    req.onupgradeneeded = () => {
      const db = req.result;
      if (!db.objectStoreNames.contains(STORE_NAME)) {
        db.createObjectStore(STORE_NAME, { keyPath: 'id' });
      }
    };
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error ?? new Error('IndexedDB open failed'));
  });
}

export async function saveCheckpointToIdb(ckpt: SavedModelCheckpoint): Promise<void> {
  if (typeof indexedDB === 'undefined') return;
  const db = await openDb();
  return new Promise((resolve, reject) => {
    const tx = db.transaction(STORE_NAME, 'readwrite');
    tx.objectStore(STORE_NAME).put(ckpt);
    tx.oncomplete = () => resolve();
    tx.onerror = () => reject(tx.error ?? new Error('Failed to save checkpoint'));
  });
}

export async function listCheckpointsFromIdb(): Promise<SavedModelCheckpoint[]> {
  if (typeof indexedDB === 'undefined') return [];
  try {
    const db = await openDb();
    return await new Promise((resolve, reject) => {
      const tx = db.transaction(STORE_NAME, 'readonly');
      const req = tx.objectStore(STORE_NAME).getAll();
      req.onsuccess = () => {
        const rows = (req.result as SavedModelCheckpoint[]) ?? [];
        rows.sort((a, b) => b.createdAt.localeCompare(a.createdAt));
        resolve(rows);
      };
      req.onerror = () => reject(req.error ?? new Error('Failed to list checkpoints'));
    });
  } catch {
    return [];
  }
}

export async function deleteCheckpointFromIdb(id: string): Promise<void> {
  if (typeof indexedDB === 'undefined') return;
  const db = await openDb();
  return new Promise((resolve, reject) => {
    const tx = db.transaction(STORE_NAME, 'readwrite');
    tx.objectStore(STORE_NAME).delete(id);
    tx.oncomplete = () => resolve();
    tx.onerror = () => reject(tx.error ?? new Error('Failed to delete checkpoint'));
  });
}
