import type { Message } from './strings';
export type Prediction = {
  top_k: { label: string; confidence: number }[];
  is_confident: boolean;
  threshold: number;
};
export class Failure extends Error {
  constructor(public key: Message) {
    super(key);
  }
}
export async function api<T = void>(
  path: string,
  method = 'GET',
  input?: unknown,
  signal?: AbortSignal,
): Promise<T> {
  const r = await fetch('/api/' + path, {
    method,
    headers: { 'X-SignBridge': '1', 'Content-Type': 'application/json' },
    body: JSON.stringify(input),
    keepalive: path === 'consent',
    signal: signal ?? AbortSignal.timeout(15000),
  });
  if (!r.ok) {
    const messages: Record<number, Message> = {
      401: path === 'auth/login' ? 'loginError' : 'expired',
      403: 'permission',
      409: 'exists',
      422: 'invalid',
      429: 'limited',
      502: 'unavailable',
      503: 'unavailable',
      504: 'unavailable',
    };
    throw new Failure(messages[r.status] ?? 'generic');
  }
  return (r.status === 204 ? undefined : await r.json()) as T;
}
export function errorKey(e: unknown): Message {
  return e instanceof Failure ? e.key : 'generic';
}
