import { createMiddleware } from 'langchain';
import { AIMessage, HumanMessage, ToolMessage, type BaseMessage } from '@langchain/core/messages';
import { type AutessaClient, type AutessaClientOptions, randomUUID, sha256Hex } from '@autessa/core';
import {
  Firewall,
  safeReplyOf,
  stops,
  withheldToolNames,
  type FirewallProfile,
  type FirewallToolDefinition,
  type InspectRequest,
  type InspectResponse,
  type Phase,
} from '@autessa/firewall';
import { canFailOpen, messageText, messageType, threadIdOf, toolInputSchema } from './shared';
import { checkMissingSession, missingSessionId, type MissingSession } from './session';
import { completeChallenge, DuressSessions, type ChallengeOutcome, type OnChallenge } from './challenge';
import type { SessionStore } from './store';

/** One firewall decision, reported through `onVerdict`. */
export interface VerdictEvent {
  phase: Phase;
  sessionId: string;
  verdict: InspectResponse;
  toolName?: string;
  /** Tools withheld from the model (TOOL_DEFINITIONS). */
  blockedTools?: string[];
}

export interface AutessaFirewallMiddlewareOptions {
  /** An Autessa client, or client options. Defaults to env `AUTESSA_API_KEY`. */
  client?: AutessaClient | AutessaClientOptions;
  apiKey?: string;
  /** Use an existing Firewall instead of building one. */
  firewall?: Firewall;
  /**
   * Conversation id for the firewall. The explicit id, else the run's `configurable.thread_id`.
   * With neither, see `missingSession`.
   */
  sessionId?: string | ((runtime: unknown) => string | undefined);
  /**
   * What to do when there is no conversation id. `'refuse'` (default) throws a `MissingSessionError` (a `TypeError`)
   * before any firewall call, so holds, tries and approvals are never shared between conversations by accident.
   * `'per_call'` checks each call, or each conversation the messages identify (by the first message's id), on its
   * own (a warning is logged once).
   */
  missingSession?: MissingSession;
  policyName?: string;
  subjectId?: string;
  /** Which detection layers run: `fast`, `balanced` or `thorough`. Preview. */
  profile?: FirewallProfile;
  /** What the user sees when something is blocked and the policy sends no reply of its own. */
  safeReply?: string;
  /** Check tool definitions (preview `TOOL_DEFINITIONS` phase) and withhold blocked tools. Default true. */
  inspectToolDefinitions?: boolean;
  /** Name recorded as the tools' source. Default `langchain`. */
  toolServer?: string;
  /** Turn individual checks off. All are on by default. */
  checks?: { userInput?: boolean; toolCalls?: boolean; toolResults?: boolean; finalResponse?: boolean };
  onVerdict?: (event: VerdictEvent) => void | Promise<void>;
  /**
   * When a check can't run because Autessa can't be reached, times out (including a 408), fails on its side (5xx), is
   * still too busy after the client's retries (429) or sends an unreadable answer: `false` (default) fails the run, so nothing goes through unchecked; `true` continues without that
   * check. A setup error always fails the run, whatever this is set to: a missing, wrong or revoked key, a key
   * without permission, an account out of credit, or a request Autessa rejects.
   */
  failOpen?: boolean;
  /**
   * Longest a single check may take, in milliseconds, retries included. Default: the client's own timeout
   * (30 s per attempt). A check that runs out of time counts as a failure (see `failOpen`).
   */
  timeout?: number;
  /**
   * Lets the person answer an "Ask to verify" (CHALLENGE) on the user's message or on a tool call without the
   * answer passing through the model. Show your own masked input and return what was typed (or `null` to cancel).
   * The answer is sent to Autessa's verify endpoint only; it is never added to the messages or reported to
   * `onVerdict`. On a pass the request that was waiting runs (the model call, or the tool call). A wrong answer,
   * a cancel, or a lock stops it as without a hook. The duress word passes like the real word, as in an Autessa
   * agent, but the request that was waiting doesn't run: a tool call's result is "That isn't available right now.",
   * and so is the reply to a message. For the rest of that session no challenge is asked again (the request gets
   * the same answer) and the tool the duress answer guarded never runs. Without this hook the person sees the
   * challenge prompt and the run ends, as before.
   */
  onChallenge?: OnChallenge;
  /**
   * Where the middleware remembers a duress answer for the rest of the session. Default: in memory, in this
   * middleware instance (at most 1,000 sessions, the least recently used forgotten first). Pass a shared store to
   * keep it across server instances, restarts and a middleware built per request. Either way this memory is best
   * effort: the backend switch `AAF_DURESS_REFUSES_ALL_CHALLENGES` is what makes the firewall itself refuse every
   * later challenge in the session.
   */
  store?: SessionStore;
}

export const DEFAULT_SAFE_REPLY = "Sorry, I can't help with that request.";
const WITHHELD = 'This tool result was withheld by the Autessa firewall.';
/**
 * What the model gets as the tool's result when a tool call is stopped for `DURESS`: the same answer an Autessa agent
 * gives. No code and no reason, so nothing reveals the duress.
 */
export const NOT_AVAILABLE = "That isn't available right now.";

/**
 * An enforced `DURESS`: the person used their duress word. At a tool call the tool doesn't run, and at a tool result
 * the result is withheld; either way the model is told only {@link NOT_AVAILABLE}. Checked here rather than through
 * `stops()`, so it holds whichever `@autessa/firewall` is installed.
 */
export function isEnforcedDuress(verdict: Pick<InspectResponse, 'action' | 'enforced'> | null | undefined): boolean {
  return !!verdict && verdict.enforced !== false && verdict.action === 'DURESS';
}

/**
 * `stops()` with the phase passed explicitly. A newer `@autessa/firewall` uses the phase to decide DURESS (it stops at
 * TOOL_CALL and TOOL_RESULT); the vendored one takes only the verdict and ignores it. DURESS is handled here before
 * this is called, so both give the same answer.
 */
const stopsAt = stops as (verdict: Pick<InspectResponse, 'action' | 'enforced'> | null | undefined, phase: Phase) => boolean;

/**
 * What a stopped user message becomes in the conversation, so the model never reads it on a later turn. The same
 * text the LiveKit adapter uses.
 */
export const REMOVED_PLACEHOLDER = '[message removed by the firewall]';

/**
 * The firewall's masked text (`redactedText`), to use in place of the original. Undefined when there is none, and in
 * monitor mode (`enforced: false`), where nothing is changed.
 */
export function redactedTextOf(verdict: Pick<InspectResponse, 'enforced' | 'redactedText'> | null | undefined): string | undefined {
  if (!verdict || verdict.enforced === false) return undefined;
  const text = verdict.redactedText;
  return typeof text === 'string' && text.trim() ? text : undefined;
}

/**
 * The user's message with its text replaced, under the same id, so the messages reducer swaps it in place. Other
 * content blocks (images, files) are kept unless `textOnly`.
 */
function humanWithText(original: BaseMessage, text: string, textOnly: boolean): HumanMessage {
  const content = textOnly || !Array.isArray(original.content) ? text : (withText(original.content, text, new Set()) as HumanMessage['content']);
  return new HumanMessage({
    content,
    ...(original.id ? { id: original.id } : {}),
    ...(original.name ? { name: original.name } : {}),
    additional_kwargs: original.additional_kwargs ?? {},
    response_metadata: original.response_metadata ?? {},
  });
}

/**
 * The verdict reported (through `onVerdict`) for a call to a tool that was withheld at TOOL_DEFINITIONS earlier in
 * the same session. Made here, without asking the server: the same reason the server gives for such a call.
 */
export const TOOL_WITHHELD_VERDICT: InspectResponse = Object.freeze({
  action: 'BLOCK',
  enforced: true,
  reasons: ['TOOL_WITHHELD'],
}) as InspectResponse;

/** How many sessions' withheld tools are remembered (oldest forgotten first). */
const MAX_SESSIONS = 1000;

/**
 * Autessa AI Application Firewall as LangChain v1 agent middleware.
 *
 *   const agent = createAgent({ model, tools, middleware: [autessaFirewallMiddleware()] });
 */
export function autessaFirewallMiddleware(options: AutessaFirewallMiddlewareOptions = {}) {
  const firewall =
    options.firewall ?? new Firewall(options.client ?? (options.apiKey ? { apiKey: options.apiKey } : undefined));
  const missingSession = checkMissingSession(options.missingSession);
  const safeReply = options.safeReply ?? DEFAULT_SAFE_REPLY;
  const checks = { userInput: true, toolCalls: true, toolResults: true, finalResponse: true, ...(options.checks ?? {}) };
  const toolServer = options.toolServer ?? 'langchain';
  const definitionCache = new Map<string, Set<string>>();
  /** Tool calls already checked when the model call returned, so wrapToolCall does not check them twice. */
  const checkedCalls = new Set<string>();
  /**
   * Tool calls the model call's check kept for the model but won't run, because of a DURESS verdict or a duress
   * answer to a challenge: wrapToolCall answers them with NOT_AVAILABLE instead of running the tool.
   */
  const duressCalls = new Set<string>();
  /** Sessions where the duress word was given, and the tools it guarded. */
  const duress = new DuressSessions(options.store);
  /** First message id -> random session id, for `per_call` runs without a thread id. */
  const conversations = new Map<string, string>();
  /**
   * Session id -> tools withheld from the model at TOOL_DEFINITIONS in that session (lower case, as the server
   * compares them). A call to one is refused.
   */
  const withheldBySession = new Map<string, Set<string>>();

  /**
   * After a definitions check, as the server does: the tools it was sent are forgotten (one that now passes can be
   * called again), then the ones it withheld are remembered.
   */
  function rememberWithheld(sessionId: string, sent: ReadonlyArray<string>, withheld: ReadonlySet<string>): void {
    const known = withheldBySession.get(sessionId);
    if (!known && !withheld.size) return;
    const next = known ?? new Set<string>();
    for (const n of sent) next.delete(n.toLowerCase());
    for (const n of withheld) next.add(n.toLowerCase());
    withheldBySession.delete(sessionId);
    if (!next.size) return;
    withheldBySession.set(sessionId, next);
    while (withheldBySession.size > MAX_SESSIONS) withheldBySession.delete(withheldBySession.keys().next().value as string);
  }

  const isWithheld = (sessionId: string, toolName: string): boolean => withheldBySession.get(sessionId)?.has(toolName.toLowerCase()) ?? false;

  /** Reports a refused call to a withheld tool the way a BLOCK is reported. No server call. */
  const reportWithheld = (sessionId: string, toolName: string) =>
    options.onVerdict?.({ phase: 'TOOL_CALL', sessionId, verdict: structuredClone(TOOL_WITHHELD_VERDICT), toolName });

  const base = {
    ...(options.policyName ? { policyName: options.policyName } : {}),
    ...(options.subjectId ? { subjectId: options.subjectId } : {}),
    ...(options.profile ? { profile: options.profile } : {}),
  };

  async function sessionOf(runtime: unknown, messages?: ReadonlyArray<BaseMessage>): Promise<string> {
    const explicit = typeof options.sessionId === 'function' ? options.sessionId(runtime) : options.sessionId;
    const found = explicit ?? threadIdOf(runtime);
    if (found) return found;
    const passWhat = 'Pass sessionId: ... to autessaFirewallMiddleware, or invoke with { configurable: { thread_id: chatId } }.';
    // The first message's id is never a conversation id under `refuse`: a stateless server re-sending history gets
    // fresh ids, and a client-supplied history would let the user pick the id. With `per_call` it only lets the
    // hooks of one run share an id.
    if (missingSession !== 'per_call') return missingSessionId(missingSession, passWhat);
    const first = messages?.[0]?.id;
    const known = first ? conversations.get(first) : undefined;
    const id = await missingSessionId(missingSession, passWhat, known);
    if (first && !known) {
      conversations.set(first, id);
      if (conversations.size > 1000) conversations.delete(conversations.keys().next().value as string);
    }
    return id;
  }

  const messagesOf = (state: unknown): BaseMessage[] | undefined =>
    (state as { messages?: BaseMessage[] } | undefined)?.messages;

  async function check(req: InspectRequest, extra: Partial<VerdictEvent> = {}): Promise<InspectResponse | undefined> {
    let verdict: InspectResponse;
    const signal = options.timeout ? AbortSignal.timeout(options.timeout) : undefined;
    try {
      verdict = await firewall.inspect({ ...base, ...req }, signal ? { signal } : {});
    } catch (err) {
      if (options.failOpen && canFailOpen(err, signal?.aborted)) return undefined;
      throw err;
    }
    if (req.phase === 'TOOL_DEFINITIONS') extra = { ...extra, blockedTools: [...withheldToolNames(verdict, req.tools ?? [])] };
    await options.onVerdict?.({ phase: req.phase, sessionId: req.sessionId, verdict, ...extra });
    return verdict;
  }

  const replyFor = (v: InspectResponse): string =>
    v.action === 'CHALLENGE' && v.challenge?.prompt ? v.challenge.prompt : safeReplyOf(v, safeReply);

  /**
   * For a stopping verdict: how its CHALLENGE ends through `onChallenge`. In a session under duress a challenge is not
   * asked again: it ends as `duress`, so the request gets NOT_AVAILABLE, as an Autessa agent answers it.
   */
  async function passChallenge(
    v: InspectResponse,
    event: { phase: 'USER_INPUT' | 'TOOL_CALL'; sessionId: string; toolName?: string },
  ): Promise<ChallengeOutcome> {
    if (v.action === 'CHALLENGE' && (await duress.has(event.sessionId))) return 'duress';
    const outcome = await completeChallenge(firewall, options.onChallenge, { ...event, verdict: v }, {
      ...(options.timeout ? { timeout: options.timeout } : {}),
      ...(options.failOpen ? { failOpen: true } : {}),
    });
    if (outcome === 'duress') await duress.add(event.sessionId, event.toolName);
    return outcome;
  }

  /** The result the model gets for a tool call that doesn't run because of duress: only NOT_AVAILABLE, no error. */
  const notAvailable = (call: { id?: string; name: string }) =>
    new ToolMessage({ content: NOT_AVAILABLE, tool_call_id: call.id ?? '', name: call.name });

  /** The request with the tools the firewall withheld (TOOL_DEFINITIONS) taken out. */
  async function withoutWithheldTools<R extends { tools?: ReadonlyArray<unknown> }>(request: R, sessionId: string): Promise<R> {
    if (options.inspectToolDefinitions === false || !request.tools?.length) return request;
    const defs: FirewallToolDefinition[] = request.tools
      .filter((t): t is { name: string } => typeof (t as { name?: unknown }).name === 'string')
      .map((t) => {
        const description = (t as { description?: unknown }).description;
        const inputSchema = toolInputSchema(t);
        return {
          name: t.name,
          ...(typeof description === 'string' ? { description } : {}),
          ...(inputSchema ? { inputSchema } : {}),
          server: toolServer,
        };
      });
    if (!defs.length) return request;
    const key = await sha256Hex(JSON.stringify(defs));
    let blocked = definitionCache.get(key);
    if (!blocked) {
      const v = await check({ sessionId, phase: 'TOOL_DEFINITIONS', tools: defs });
      blocked = v ? withheldToolNames(v, defs) : new Set<string>();
      if (v) definitionCache.set(key, blocked);
    }
    rememberWithheld(sessionId, defs.map((d) => d.name), blocked);
    if (!blocked.size) return request;
    const tools = request.tools.filter((t) => !blocked!.has(String((t as { name?: unknown }).name)));
    return { ...request, tools };
  }

  /**
   * The model's message as it may enter the conversation: stopped tool calls removed, the reply replaced or masked as
   * the firewall says. The same message when nothing changes.
   */
  async function screenReply(ai: AIMessage, sessionId: string): Promise<AIMessage> {
    const allCalls = ai.tool_calls ?? [];
    const text = messageText(ai);
    // A call to a tool withheld from the model in this session is refused here, without asking the server.
    const refused = allCalls.filter((c) => isWithheld(sessionId, c.name));
    const calls = allCalls.filter((c) => !refused.includes(c));
    for (const c of refused) await reportWithheld(sessionId, c.name);

    const [callResults, textVerdict] = await Promise.all([
      checks.toolCalls
        ? Promise.all(
            calls.map(async (c) => {
              const v = await check({ sessionId, phase: 'TOOL_CALL', toolName: c.name, args: c.args }, { toolName: c.name });
              if (c.id) checkedCalls.add(c.id);
              // Under duress the call stays in the message, so the model gets a tool result for it; wrapToolCall
              // answers it with NOT_AVAILABLE instead of running the tool.
              if (isEnforcedDuress(v)) {
                if (c.id) duressCalls.add(c.id);
                return { call: c, verdict: v, blocked: false };
              }
              return { call: c, verdict: v, blocked: stopsAt(v, 'TOOL_CALL') };
            }),
          )
        : Promise.resolve([]),
      checks.finalResponse && text.trim() ? check({ sessionId, phase: 'FINAL_RESPONSE', text }) : Promise.resolve(undefined),
    ]);
    // A challenged call runs once the person verifies through onChallenge. One at a time, so the app shows one input.
    // Under duress the call stays in the message, so the model gets a result for it, and wrapToolCall answers it
    // with NOT_AVAILABLE instead of running the tool.
    for (const r of callResults) {
      let outcome: ChallengeOutcome | undefined;
      if (await duress.guards(sessionId, r.call.name)) outcome = 'duress';
      else if (r.blocked && r.verdict) outcome = await passChallenge(r.verdict, { phase: 'TOOL_CALL', sessionId, toolName: r.call.name });
      if (outcome === 'passed' || outcome === 'duress') r.blocked = false;
      if (outcome === 'duress' && r.call.id) duressCalls.add(r.call.id);
    }
    const blockedCalls = allCalls.filter((c) => refused.includes(c) || callResults.some((r) => r.blocked && r.call === c));
    const replaceText = textVerdict && stopsAt(textVerdict, 'FINAL_RESPONSE') ? replyFor(textVerdict) : redactedTextOf(textVerdict);
    // A removed call never reaches wrapToolCall, which is the only place these ids are forgotten.
    for (const c of blockedCalls) {
      if (c.id) {
        checkedCalls.delete(c.id);
        duressCalls.delete(c.id);
      }
    }
    if (!blockedCalls.length && replaceText === undefined) return ai;
    return rewriteMessage(ai, blockedCalls, replaceText);
  }

  return createMiddleware({
    name: 'AutessaFirewallMiddleware',

    beforeModel: {
      canJumpTo: ['end'],
      hook: async (state, runtime) => {
        if (!checks.userInput) return undefined;
        const messages = (state as { messages: BaseMessage[] }).messages;
        const last = messages[messages.length - 1];
        if (messageType(last) !== 'human') return undefined;
        const text = messageText(last);
        if (!text.trim()) return undefined;
        const sessionId = await sessionOf(runtime, messages);
        const v = await check({ sessionId, phase: 'USER_INPUT', text });
        if (v && stopsAt(v, 'USER_INPUT')) {
          const outcome = await passChallenge(v, { phase: 'USER_INPUT', sessionId });
          // Duress: to the person it passed, but the message isn't answered; the model is not called. The message stays
          // as it is, so nothing in the conversation shows that anything was stopped.
          if (outcome === 'duress') return { messages: [new AIMessage(NOT_AVAILABLE)], jumpTo: 'end' as const };
          if (outcome === 'failed') {
            // The stopped message is replaced in the conversation (same id), so it never reaches the model later.
            const removed = last!.id ? [humanWithText(last!, REMOVED_PLACEHOLDER, true)] : [];
            return { messages: [...removed, new AIMessage(replyFor(v))], jumpTo: 'end' as const };
          }
        }
        const masked = redactedTextOf(v);
        if (masked !== undefined && masked !== text && last!.id) return { messages: [humanWithText(last!, masked, false)] };
        return undefined;
      },
    },

    // The model's message (its tool calls and its reply) is checked here, as the model call returns, before it is
    // added to the conversation. So a reply or tool call the firewall stops never shows in the agent's state or in a
    // stream of its updates or values.
    wrapModelCall: async (request, handler) => {
      const runtime = (request as { runtime?: unknown }).runtime;
      const sessionId = await sessionOf(runtime, messagesOf((request as { state?: unknown }).state) ?? messagesOf(request));
      const response = await handler(await withoutWithheldTools(request, sessionId));
      if (AIMessage.isInstance(response)) return screenReply(response, sessionId);
      // Structured output: the messages the model step adds come with the parsed response.
      const structured = response as unknown as { messages?: BaseMessage[] };
      const last = Array.isArray(structured.messages) ? structured.messages.at(-1) : undefined;
      if (last && AIMessage.isInstance(last)) {
        const screened = await screenReply(last, sessionId);
        if (screened !== last) return { ...structured, messages: [...structured.messages!.slice(0, -1), screened] } as typeof response;
      }
      return response;
    },

    wrapToolCall: async (request, handler) => {
      const call = request.toolCall;
      const runtime = (request as { runtime?: unknown }).runtime;
      const sessionId = await sessionOf(runtime, messagesOf((request as { state?: unknown }).state));
      const already = call.id ? checkedCalls.delete(call.id) : false;
      if (call.id && duressCalls.delete(call.id)) return notAvailable(call);
      if (isWithheld(sessionId, call.name)) {
        await reportWithheld(sessionId, call.name);
        return new ToolMessage({ content: `The Autessa firewall did not allow ${call.name} to run.`, tool_call_id: call.id ?? '', name: call.name, status: 'error' });
      }
      if (checks.toolCalls && !already) {
        const v = await check({ sessionId, phase: 'TOOL_CALL', toolName: call.name, args: call.args }, { toolName: call.name });
        if (isEnforcedDuress(v)) return notAvailable(call);
        if (await duress.guards(sessionId, call.name)) return notAvailable(call);
        if (v && stopsAt(v, 'TOOL_CALL')) {
          const outcome = await passChallenge(v, { phase: 'TOOL_CALL', sessionId, toolName: call.name });
          if (outcome === 'duress') return notAvailable(call);
          if (outcome === 'failed') {
            return new ToolMessage({ content: `The Autessa firewall did not allow ${call.name} to run.`, tool_call_id: call.id ?? '', name: call.name, status: 'error' });
          }
        }
      } else if (await duress.guards(sessionId, call.name)) {
        return notAvailable(call);
      }
      const result = await handler(request);
      if (!checks.toolResults || !(result instanceof ToolMessage)) return result;
      const v = await check(
        { sessionId, phase: 'TOOL_RESULT', toolName: call.name, result: messageText(result) as never },
        { toolName: call.name },
      );
      // DURESS at a tool result: the result is withheld and the model is told only NOT_AVAILABLE, as at a tool call.
      if (isEnforcedDuress(v)) return new ToolMessage({ content: NOT_AVAILABLE, tool_call_id: result.tool_call_id, name: call.name });
      if (v && stopsAt(v, 'TOOL_RESULT')) {
        return new ToolMessage({ content: WITHHELD, tool_call_id: result.tool_call_id, name: call.name, status: 'error' });
      }
      const masked = redactedTextOf(v);
      if (masked !== undefined) {
        return new ToolMessage({
          content: masked,
          tool_call_id: result.tool_call_id,
          name: result.name ?? call.name,
          ...(result.status ? { status: result.status } : {}),
          ...(result.id ? { id: result.id } : {}),
        });
      }
      return result;
    },
  });
}

const REASONING_BLOCKS = new Set(['reasoning', 'thinking', 'redacted_thinking']);
const TOOL_CALL_BLOCKS = new Set(['tool_use', 'tool_call']);

type Block = string | { type?: string; text?: unknown; id?: unknown; [k: string]: unknown };

/**
 * `original` content with its text replaced by `text`. String content becomes `text`. In a list of content
 * blocks, the text blocks become one block holding `text` (where the first text block was), tool-call blocks
 * for `dropCallIds` are removed, and every other block (reasoning, kept tool calls) stays as it was. With
 * `dropReasoning` (the reply itself was stopped) reasoning blocks go too: they can hold the stopped text.
 */
export function withText(original: unknown, text: string, dropCallIds: ReadonlySet<string>, dropReasoning = false): AIMessage['content'] {
  if (!Array.isArray(original)) return text;
  const out: Block[] = [];
  let placed = false;
  for (const block of original as Block[]) {
    const kind = typeof block === 'string' ? 'text' : block?.type;
    if (dropReasoning && kind && REASONING_BLOCKS.has(kind)) continue;
    if (kind === 'text') {
      if (!placed && text) out.push({ type: 'text', text });
      placed = true;
      continue;
    }
    if (kind && TOOL_CALL_BLOCKS.has(kind) && typeof block !== 'string' && dropCallIds.has(String(block.id))) continue;
    out.push(block);
  }
  if (!placed && text) {
    const firstCall = out.findIndex((b) => typeof b !== 'string' && !!b?.type && TOOL_CALL_BLOCKS.has(b.type));
    out.splice(firstCall < 0 ? out.length : firstCall, 0, { type: 'text', text });
  }
  return out as AIMessage['content'];
}

/**
 * The model's message with blocked tool calls removed and, when the reply was stopped or masked, its text replaced.
 * Everything else on the message stays: other content blocks (reasoning, unless the reply itself was stopped),
 * `response_metadata`, `usage_metadata`, `additional_kwargs`, `name`. The same id makes the messages reducer
 * replace the model's message instead of adding one.
 */
function rewriteMessage(ai: AIMessage, blockedCalls: ReadonlyArray<{ id?: string; name: string }>, replaceText: string | undefined): AIMessage {
  const blockedIds = new Set(blockedCalls.map((c) => c.id).filter((id): id is string => !!id));
  const kept = (ai.tool_calls ?? []).filter((c) => !blockedCalls.includes(c));
  let text = replaceText ?? messageText(ai);
  if (blockedCalls.length) {
    const note = `I wasn't allowed to run ${blockedCalls.map((c) => c.name).join(', ')}.`;
    text = text ? `${text}\n\n${note}` : note;
  }
  const replyStopped = replaceText !== undefined;
  const extra: Record<string, unknown> = { ...(ai.additional_kwargs ?? {}) };
  if (blockedIds.size && Array.isArray(extra['tool_calls'])) {
    extra['tool_calls'] = (extra['tool_calls'] as Array<{ id?: unknown }>).filter((t) => !blockedIds.has(String(t?.id)));
  }
  if (replyStopped) {
    // Providers that return reasoning outside the content blocks.
    delete extra['reasoning_content'];
    delete extra['reasoning'];
  }
  return new AIMessage({
    content: withText(ai.content, text, blockedIds, replyStopped),
    tool_calls: kept,
    ...(ai.invalid_tool_calls?.length ? { invalid_tool_calls: ai.invalid_tool_calls } : {}),
    additional_kwargs: extra,
    response_metadata: ai.response_metadata ?? {},
    ...(ai.usage_metadata ? { usage_metadata: ai.usage_metadata } : {}),
    ...(ai.name ? { name: ai.name } : {}),
    ...(ai.id ? { id: ai.id } : {}),
  });
}
