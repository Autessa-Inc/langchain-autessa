import type { BaseMessage } from '@langchain/core/messages';
import { toJsonSchema } from '@langchain/core/utils/json_schema';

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


export const isMap = (v: unknown): v is Record<string, unknown> => typeof v === 'object' && v !== null && !Array.isArray(v);

let toldNoId = false;

/** Says once, at start-up, that no check can be made. */
export function tellIfNoFirewallId(firewallId: string | undefined): void {
  if (firewallId?.trim() || toldNoId) return;
  toldNoId = true;
  console.warn(
    "Autessa firewall: no firewallId, so every check will fail. Pass { firewallId }, or set AUTESSA_FIREWALL_ID. It is on the external agent's page in Autessa.",
  );
}

/** Lets a test see the warning again. */
export function resetNoFirewallIdWarning(): void {
  toldNoId = false;
}
