import { AIMessage } from '@langchain/core/messages';
import { isMap } from './shared';

export const REASONING_BLOCKS: ReadonlySet<string> = new Set(['reasoning', 'thinking', 'redacted_thinking']);

type Args = Record<string, unknown>;

/** The words in a JSON value: its keys and everything in it, cut at spaces and punctuation. */
function words(v: unknown): string[] {
  if (Array.isArray(v)) return v.flatMap(words);
  if (isMap(v)) return Object.entries(v).flatMap(([k, x]) => [k, ...words(x)]);
  return v === null || v === undefined ? [] : String(v).split(/[\s"'`,;:()<>[\]{}\\]+/);
}

/** The words of the original arguments that aren't in the changed ones. */
function takenOut(original: unknown, changed: unknown): string[] {
  const left = new Set(words(changed));
  return words(original).filter((w) => w.length >= 3 && !left.has(w));
}

/** Where providers put a call's arguments, as an object or as JSON text. */
const ARGUMENT_FIELDS = ['args', 'input', 'arguments'] as const;

/** A provider's own copy of a message, with the arguments of the changed calls replaced wherever a call's id is found. */
function replaced(v: unknown, changed: ReadonlyMap<string, Args>): unknown {
  if (Array.isArray(v)) return v.map((x) => replaced(x, changed));
  if (!isMap(v)) return v;
  const args = [v['id'], v['call_id'], v['tool_call_id']].map((id) => (typeof id === 'string' ? changed.get(id) : undefined)).find(Boolean);
  const swap = (o: Args): Args =>
    Object.fromEntries(
      Object.entries(o).map(([k, x]) => [k, (ARGUMENT_FIELDS as readonly string[]).includes(k) ? (typeof x === 'string' ? JSON.stringify(args) : args) : x]),
    );
  const out = args ? swap(v) : v;
  // OpenAI keeps the arguments one level deeper: { id, function: { arguments } }.
  if (args && isMap(out['function'])) return { ...out, function: swap(out['function']) };
  return Object.fromEntries(Object.entries(out).map(([k, x]) => [k, args && (ARGUMENT_FIELDS as readonly string[]).includes(k) ? x : replaced(x, changed)]));
}

/**
 * The model's message with the arguments of some calls changed, under the same id. Every copy a provider keeps in the
 * message is changed too. Whatever still quotes what was taken out goes: reasoning, other blocks and metadata. The text
 * stays, because it is checked as the reply.
 */
export function withChangedCalls(ai: AIMessage, changed: ReadonlyMap<string, Args>): AIMessage {
  const taken = (ai.tool_calls ?? []).flatMap((c) => (c.id && changed.has(c.id) ? takenOut(c.args, changed.get(c.id)) : []));
  const quotes = (v: unknown): boolean => {
    const json = JSON.stringify(v) ?? '';
    return taken.some((w) => json.includes(w));
  };
  const clean = (fields: Record<string, unknown> | undefined): Record<string, unknown> =>
    Object.fromEntries(Object.entries(replaced(fields ?? {}, changed) as Args).filter(([, v]) => !quotes(v)));
  const content = Array.isArray(ai.content)
    ? (replaced(ai.content, changed) as Args[]).filter((b) => typeof b === 'string' || b['type'] === 'text' || !quotes(b))
    : ai.content;
  return new AIMessage({
    content: content as AIMessage['content'],
    tool_calls: (ai.tool_calls ?? []).map((c) => (c.id && changed.has(c.id) ? { ...c, args: changed.get(c.id)! } : c)),
    ...(ai.invalid_tool_calls?.length ? { invalid_tool_calls: ai.invalid_tool_calls.filter((c) => !quotes(c)) } : {}),
    additional_kwargs: clean(ai.additional_kwargs),
    response_metadata: clean(ai.response_metadata),
    ...(ai.usage_metadata ? { usage_metadata: ai.usage_metadata } : {}),
    ...(ai.name ? { name: ai.name } : {}),
    ...(ai.id ? { id: ai.id } : {}),
  });
}
