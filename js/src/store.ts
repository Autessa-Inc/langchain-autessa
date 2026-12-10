/**
 * Where the middleware keeps what it remembers about a session between calls. Values are JSON strings, one key per
 * session and purpose, and each value is capped in size by the middleware.
 *
 * The default ({@link MemorySessionStore}) lives in one middleware instance: it is lost on restart, isn't shared
 * between server instances, and starts empty when you build a new middleware per request. Pass a store backed by
 * something shared (Redis, your database) to keep it across all of those. Both methods may be sync or async.
 */
export interface SessionStore {
  get(key: string): string | null | undefined | Promise<string | null | undefined>;
  set(key: string, value: string): void | Promise<void>;
}

/**
 * The default {@link SessionStore}: in memory, in this process. Holds at most `maxKeys` keys (sessions); the least
 * recently used is forgotten first, so an active session is kept while traffic from others comes and goes.
 */
export class MemorySessionStore implements SessionStore {
  private readonly entries = new Map<string, string>();

  constructor(readonly maxKeys = 1000) {}

  get(key: string): string | undefined {
    const value = this.entries.get(key);
    if (value !== undefined) {
      this.entries.delete(key);
      this.entries.set(key, value);
    }
    return value;
  }

  set(key: string, value: string): void {
    this.entries.delete(key);
    this.entries.set(key, value);
    while (this.entries.size > this.maxKeys) this.entries.delete(this.entries.keys().next().value as string);
  }

  clear(): void {
    this.entries.clear();
  }
}
