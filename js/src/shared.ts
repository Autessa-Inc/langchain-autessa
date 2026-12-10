import type { BaseMessage } from '@langchain/core/messages';
import { AutessaError, ConnectionError, RateLimitError, ServerError, TimeoutError } from '@autessa/core';
import { toJsonSchema } from '@langchain/core/utils/json_schema';

/**
 * Whether a failed check may follow `failOpen`: Autessa couldn't be reached, ran out of time (a 408, or `timedOut`:
 * the caller's own time limit ran out), failed on its side (5xx), was still too busy to answer after the client's
 * retries (429), or sent an answer that couldn't be read. Any other
 * error (a missing, wrong or revoked key, a key without permission, an account out of credit, a request Autessa
 * rejected, a bad setting) is a setup problem that `failOpen` would hide, so it is always thrown.
 */
export function canFailOpen(err: unknown, timedOut = false): boolean {
  if (timedOut) return true;
  if (err instanceof ConnectionError || err instanceof TimeoutError || err instanceof ServerError || err instanceof RateLimitError) return true;
  return err instanceof AutessaError && (err.status === 408 || err.code === 'invalid_response');
}

/** Plain text of a message, whatever its content shape. */
export function messageText(msg: BaseMessage | undefined): string {
  if (!msg) return '';
  const c = msg.content as unknown;
  if (typeof c === 'string') return c;
  if (Array.isArray(c)) {
    return c
      .map((b) => (typeof b === 'string' ? b : b && typeof b === 'object' && (b as { type?: string }).type === 'text' ? String((b as { text?: unknown }).text ?? '') : ''))
      .join('');
  }
  return '';
}

/** The message type ("human", "ai", "tool", ...), across message classes and plain objects. */
export function messageType(msg: BaseMessage | undefined): string | undefined {
  if (!msg) return undefined;
  const m = msg as unknown as { getType?: () => string; _getType?: () => string; type?: string };
  return m.getType?.() ?? m._getType?.() ?? m.type;
}

/** A LangChain tool's input schema as JSON Schema (Zod or JSON Schema in, JSON Schema out). */
export function toolInputSchema(tool: unknown): Record<string, unknown> | undefined {
  const schema = (tool as { schema?: unknown })?.schema;
  if (!schema) return undefined;
  try {
    return toJsonSchema(schema as Parameters<typeof toJsonSchema>[0]) as Record<string, unknown>;
  } catch {
    return typeof schema === 'object' ? (schema as Record<string, unknown>) : undefined;
  }
}

/** Reads `configurable.thread_id` from a runtime-like object, if present. */
export function threadIdOf(runtime: unknown): string | undefined {
  const id = (runtime as { configurable?: { thread_id?: unknown } } | undefined)?.configurable?.thread_id;
  return typeof id === 'string' && id ? id : undefined;
}

