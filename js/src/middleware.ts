import { createMiddleware } from 'langchain';
import { AIMessage, HumanMessage, ToolMessage, type BaseMessage } from '@langchain/core/messages';
import { type AutessaClient, type AutessaClientOptions, AutessaError, sha256Hex } from '@autessa/core';
import {
  DEFAULT_SAFE_REPLY,
  decide,
  failModeApplies,
  Firewall,
  withheldToolNames,
  type DecideOptions,
  type FirewallDecision,
  type FirewallProfile,
  type FirewallSessionOptions,
  type FirewallToolDefinition,
  type InspectRequest,
  type InspectResponse,
  type Phase,
} from '@autessa/firewall';
import { messageText, messageType, threadIdOf, toolInputSchema } from './shared';
import { checkMissingSession, missingSessionId, type MissingSession } from './session';

/** One firewall verdict, reported through `onVerdict`. */
export interface VerdictEvent {
  phase: Phase;
  sessionId: string;
  verdict: InspectResponse;
  toolName?: string;
  /** Tools withheld from the model (TOOL_DEFINITIONS). */
  blockedTools?: string[];
}

/** What `onChallenge` is given when the firewall asks the person to verify. It never holds an answer. */
export interface ChallengeEvent {
  /** What is waiting: the user's message, or a tool call the model asked for. */
  phase: 'USER_INPUT' | 'TOOL_CALL';
  sessionId: string;
  /** The challenge to answer. */
  challengeId: string;
  /** What to show the person, e.g. "Please enter the word of the day." */
  prompt?: string;
  /** The ways the person can answer (`WORD_OF_DAY`, `PASSPHRASE`, `TOTP`). */
  methods?: string[];
  /** The tool that is waiting (TOOL_CALL). */
  toolName?: string;
  /** The verdict that asked for the challenge. */
  verdict: InspectResponse;
}

/**
 * Shows your own (masked) input and returns what the person typed. Return `null`, `undefined` or `''` when the
 * person cancels. The answer goes straight to Autessa's verify endpoint and never to the model.
 */
export type OnChallenge = (event: ChallengeEvent) => Promise<string | null | undefined> | string | null | undefined;

export interface AutessaFirewallMiddlewareOptions {
  /** An Autessa client, or client options. Defaults to env `AUTESSA_API_KEY`. */
  client?: AutessaClient | AutessaClientOptions;
  apiKey?: string;
  /** Use an existing Firewall instead of building one. `sessions` is then ignored. */
  firewall?: Firewall;
  /**
   * How conversation ids become signed session ids: your signing `secret` (default: env `AUTESSA_SESSION_SECRET`,
   * else Autessa signs them) and the `environment`.
   */
  sessions?: FirewallSessionOptions;
  /**
   * Your own conversation id. The explicit id, else the run's `configurable.thread_id`. With neither, see
   * `missingSession`. An id that can't stand for one conversation (a placeholder such as `demo`, or under 8 bytes)
   * throws.
   */
  sessionId?: string | ((runtime: unknown) => string | undefined);
  /**
   * What to do when there is no conversation id. `'refuse'` (default) throws a `MissingSessionError` (a `TypeError`)
   * before any firewall call, so holds, tries and approvals are never shared between conversations by accident.
   * `'per_call'` checks each call, or each conversation the messages identify (by the first message's id), on its
   * own (a warning is logged once). A tool call then can't wait for an approval.
   */
  missingSession?: MissingSession;
  policyName?: string;
  /** Your own id for the signed-in person, sent with every check. Verification and approvals need it. */
  subjectId?: string;
  /** Which detection layers run: `fast`, `balanced` or `thorough`. */
  profile?: FirewallProfile;
  /** What the user sees when something is stopped and the firewall sends no reply of its own. */
  safeReply?: string;
  /** Check tool definitions (the `TOOL_DEFINITIONS` phase) and withhold blocked tools. Default true. */
  inspectToolDefinitions?: boolean;
  /** Name sent as the tools' source, with their definitions, calls and results. Default `langchain`; `''` sends none. */
  toolServer?: string;
  /**
   * Names of tools that need a verified person. This and the next two can only add protection: when your policy has a
   * setting for the tool, the policy's is used.
   */
  gatedTools?: readonly string[];
  /** Names of tools that return sensitive records. */
  sensitiveTools?: readonly string[];
  /** What kind of tool each one is, by name, for example `{ send_invoice: 'SEND_EMAIL' }`. */
  toolTypes?: Readonly<Record<string, string>>;
  /** Turn individual checks off. All are on by default. */
  checks?: { userInput?: boolean; toolCalls?: boolean; toolResults?: boolean; finalResponse?: boolean };
  onVerdict?: (event: VerdictEvent) => void | Promise<void>;
  /**
   * When a check can't be made because Autessa can't be reached, times out, is overloaded or fails: `false` (default)
   * fails the run, so nothing goes through unchecked; `true` continues without that check. Any other error always
   * fails the run: a problem with the key or the request, an account out of credit, a refused session id, or an answer
   * that can't be read as a verdict.
   */
  failOpen?: boolean;
  /**
   * Longest a single check may take, in milliseconds, retries included. Default: the client's own timeout
   * (30 s per attempt). A check that runs out of time counts as a failure (see `failOpen`).
   */
  timeout?: number;
  /**
   * Lets the person verify when the firewall asks for it on their message or on a tool call. Show your own masked
   * input and return what was typed (or `null` to cancel). The answer goes to Autessa's verify endpoint only: never
   * to the messages, the model, `onVerdict` or a log. When it passes, the same step is checked again and the new
   * answer decides. Without this hook, when the person doesn't pass, or when the second check can't be made (even with
   * `failOpen`), the step is stopped. Called for one step of a conversation at a time.
   */
  onChallenge?: OnChallenge;
}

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
  const content = textOnly || !Array.isArray(original.content) ? text : (withText(original.content, text, false) as HumanMessage['content']);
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

/** One conversation. `own` is false when each call is its own conversation, so nothing can be picked up again later. */
interface Session {
  id: string;
  own: boolean;
}

/**
 * Autessa AI Application Firewall as LangChain v1 agent middleware. It does what the firewall's answer says
 * (`decide()` in `@autessa/firewall`) at every step.
 *
 *   const agent = createAgent({ model, tools, middleware: [autessaFirewallMiddleware()] });
 */
export function autessaFirewallMiddleware(options: AutessaFirewallMiddlewareOptions = {}) {
  const firewall =
    options.firewall ??
    new Firewall(options.client ?? (options.apiKey ? { apiKey: options.apiKey } : undefined), options.sessions ? { sessions: options.sessions } : {});
  const missingSession = checkMissingSession(options.missingSession);
  const safeReply = options.safeReply || DEFAULT_SAFE_REPLY;
  const checks = { userInput: true, toolCalls: true, toolResults: true, finalResponse: true, ...(options.checks ?? {}) };
  const toolServer = options.toolServer ?? 'langchain';
  const definitionCache = new Map<string, Set<string>>();
  /** First message id -> random session id, for `per_call` runs without a thread id. */
  const conversations = new Map<string, string>();
  /** Session id -> the last `onChallenge` call in it, so the app shows one input at a time. */
  const asking = new Map<string, Promise<boolean>>();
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

  const base = {
    ...(options.policyName ? { policyName: options.policyName } : {}),
    ...(options.subjectId ? { subjectId: options.subjectId } : {}),
    ...(options.profile ? { profile: options.profile } : {}),
  };

  /** What a TOOL_CALL or TOOL_RESULT check says about the tool. */
  const aboutTool = (toolName: string) => ({
    toolName,
    ...(toolServer ? { toolServer } : {}),
    ...(options.gatedTools?.includes(toolName) ? { toolGated: true } : {}),
    ...(options.sensitiveTools?.includes(toolName) ? { toolDisclosure: { sensitive: true } } : {}),
    ...(options.toolTypes && Object.hasOwn(options.toolTypes, toolName) ? { toolType: options.toolTypes[toolName]! } : {}),
  });

  async function sessionOf(runtime: unknown, messages?: ReadonlyArray<BaseMessage>): Promise<Session> {
    const explicit = typeof options.sessionId === 'function' ? options.sessionId(runtime) : options.sessionId;
    const found = explicit || threadIdOf(runtime);
    if (found) return { id: found, own: true };
    const passWhat = 'Pass sessionId: ... to autessaFirewallMiddleware, or invoke with { configurable: { thread_id: chatId } }.';
    // The first message's id is never a conversation id under `refuse`: a stateless server re-sending history gets
    // fresh ids, and a client-supplied history would let the user pick the id. With `per_call` it only lets the
    // hooks of one run share an id.
    const first = messages?.[0]?.id;
    const known = first ? conversations.get(first) : undefined;
    const id = await missingSessionId(missingSession, passWhat, known);
    if (first && !known) {
      conversations.set(first, id);
      if (conversations.size > MAX_SESSIONS) conversations.delete(conversations.keys().next().value as string);
    }
    return { id, own: false };
  }

  const messagesOf = (state: unknown): BaseMessage[] | undefined =>
    (state as { messages?: BaseMessage[] } | undefined)?.messages;

  const timed = () => (options.timeout ? { signal: AbortSignal.timeout(options.timeout) } : {});

  /** One check. Undefined when it couldn't be made and `failOpen` lets the step go on without it. */
  async function inspect(req: InspectRequest): Promise<InspectResponse | undefined> {
    let verdict: InspectResponse;
    try {
      verdict = await firewall.inspect({ ...base, ...req }, timed());
    } catch (err) {
      if (options.failOpen && failModeApplies(err)) return undefined;
      throw err;
    }
    await options.onVerdict?.({
      phase: req.phase,
      sessionId: req.sessionId,
      verdict,
      ...(req.toolName ? { toolName: req.toolName } : {}),
      ...(req.phase === 'TOOL_DEFINITIONS' ? { blockedTools: [...withheldToolNames(verdict, req.tools ?? [])] } : {}),
    });
    return verdict;
  }

  /** `decide()`, with this middleware's `safeReply` when the server sends none. */
  const decideOn = (verdict: InspectResponse, phase: Phase, waits: DecideOptions = {}): FirewallDecision =>
    decide({ ...verdict, safeReply: verdict.safeReply?.trim() ? verdict.safeReply : safeReply }, { ...waits, phase });

  /**
   * Checks one step and says what to do with it. When the firewall asks the person to verify and `onChallenge` gets an
   * answer that passes, the same step is checked again, once, and only the new answer counts. When that check can't be
   * made, the step is stopped, even with `failOpen`: a pass alone never lets it run.
   */
  async function check(session: Session, req: Omit<InspectRequest, 'sessionId'>): Promise<{ stopped?: FirewallDecision; masked?: string }> {
    const { phase } = req;
    const request = { ...req, sessionId: session.id };
    // An approved call is found again only in the same conversation.
    const canApprove = phase === 'TOOL_CALL' && session.own;
    let verdict = await inspect(request);
    if (!verdict) return {};
    let decision = decideOn(verdict, phase, { canApprove, canVerify: !!options.onChallenge });
    if (decision.hold?.kind === 'VERIFY') {
      if (await verifies(decision.hold.id, request, verdict)) verdict = (await inspect(request)) ?? verdict;
      decision = decideOn(verdict, phase, { canApprove });
    }
    if (!decision.proceed) return { stopped: decision };
    const masked = redactedTextOf(verdict);
    return masked === undefined ? {} : { masked };
  }

  /** Asks the person through `onChallenge` and sends their answer to Autessa. True only when it passed. */
  function verifies(challengeId: string | undefined, req: InspectRequest, verdict: InspectResponse): Promise<boolean> {
    const ask = async (): Promise<boolean> => {
      if (!challengeId) return false;
      const { prompt, methods } = verdict.challenge ?? {};
      const answer = await options.onChallenge!({
        phase: req.phase as ChallengeEvent['phase'],
        sessionId: req.sessionId,
        challengeId,
        verdict,
        ...(prompt ? { prompt } : {}),
        ...(methods ? { methods: [...methods] } : {}),
        ...(req.toolName ? { toolName: req.toolName } : {}),
      });
      if (typeof answer !== 'string' || !answer.trim()) return false;
      try {
        return (await firewall.handleChallenge(challengeId, answer, timed())).passed;
      } catch (err) {
        console.warn(`Autessa firewall: the answer couldn't be verified, so the step is stopped (${err instanceof AutessaError ? err.code : 'error'}).`);
        return false;
      }
    };
    const turn = (asking.get(req.sessionId) ?? Promise.resolve(false)).then(ask, ask);
    asking.set(req.sessionId, turn);
    const done = () => {
      if (asking.get(req.sessionId) === turn) asking.delete(req.sessionId);
    };
    turn.then(done, done);
    return turn;
  }

  /** The tool's result for the model when the firewall stopped the call or what it returned. */
  const stoppedTool = (call: { id?: string; name: string }, decision: FirewallDecision, phase: Phase) =>
    new ToolMessage({
      content: decision.toolResult ?? decideOn({ action: 'BLOCK' }, phase).toolResult!,
      tool_call_id: call.id ?? '',
      name: call.name,
      status: 'error',
    });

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
          ...(toolServer ? { server: toolServer } : {}),
        };
      });
    if (!defs.length) return request;
    const key = await sha256Hex(JSON.stringify(defs));
    let blocked = definitionCache.get(key);
    if (!blocked) {
      const v = await inspect({ sessionId, phase: 'TOOL_DEFINITIONS', tools: defs });
      blocked = v ? withheldToolNames(v, defs) : new Set<string>();
      if (v) definitionCache.set(key, blocked);
    }
    rememberWithheld(sessionId, defs.map((d) => d.name), blocked);
    if (!blocked.size) return request;
    const tools = request.tools.filter((t) => !blocked!.has(String((t as { name?: unknown }).name)));
    return { ...request, tools };
  }

  /** The model's message as it may enter the conversation: its text replaced or masked as the firewall says. */
  async function screenReply(ai: AIMessage, session: Session): Promise<AIMessage> {
    const text = messageText(ai);
    if (!checks.finalResponse || !text.trim()) return ai;
    const { stopped, masked } = await check(session, { phase: 'FINAL_RESPONSE', text });
    const instead = stopped ? (stopped.reply ?? safeReply) : masked;
    return instead === undefined ? ai : withReply(ai, instead);
  }

  return createMiddleware({
    name: 'AutessaFirewallMiddleware',

    beforeModel: {
      canJumpTo: ['end'],
      hook: async (state, runtime) => {
        if (!checks.userInput) return undefined;
        const messages = (state as { messages: BaseMessage[] }).messages;
        // Every user message the model hasn't answered yet: several sent at once, or one left by a run that failed.
        let from = messages.length;
        while (from > 0 && messageType(messages[from - 1]) === 'human') from--;
        const waiting = messages.slice(from).filter((m) => messageText(m).trim());
        if (!waiting.length) return undefined;
        const session = await sessionOf(runtime, messages);
        const changed: BaseMessage[] = [];
        let reply: string | undefined;
        for (const message of waiting) {
          const text = messageText(message);
          const { stopped, masked } = await check(session, { phase: 'USER_INPUT', text });
          if (stopped) {
            reply ??= stopped.reply ?? safeReply;
            // Replaced in the conversation (same id), so the model never reads it later.
            if (message.id) changed.push(humanWithText(message, stopped.tombstone ?? decideOn({ action: 'BLOCK' }, 'USER_INPUT').tombstone!, true));
          } else if (masked !== undefined && masked !== text && message.id) {
            changed.push(humanWithText(message, masked, false));
          }
        }
        if (reply !== undefined) return { messages: [...changed, new AIMessage(reply)], jumpTo: 'end' as const };
        return changed.length ? { messages: changed } : undefined;
      },
    },

    // The model's reply is checked here, as the model call returns, before it is added to the conversation. So a reply
    // the firewall stops never shows in the agent's state or in a stream of its updates or values.
    wrapModelCall: async (request, handler) => {
      const runtime = (request as { runtime?: unknown }).runtime;
      const session = await sessionOf(runtime, messagesOf((request as { state?: unknown }).state) ?? messagesOf(request));
      const response = await handler(await withoutWithheldTools(request, session.id));
      if (AIMessage.isInstance(response)) return screenReply(response, session);
      // Structured output: the messages the model step adds come with the parsed response.
      const structured = response as unknown as { messages?: BaseMessage[] };
      const last = Array.isArray(structured.messages) ? structured.messages.at(-1) : undefined;
      if (last && AIMessage.isInstance(last)) {
        const screened = await screenReply(last, session);
        if (screened !== last) return { ...structured, messages: [...structured.messages!.slice(0, -1), screened] } as typeof response;
      }
      return response;
    },

    // A stopped call stays in the model's message and gets the firewall's text as its result, so the two stay paired.
    wrapToolCall: async (request, handler) => {
      const call = request.toolCall;
      const runtime = (request as { runtime?: unknown }).runtime;
      const session = await sessionOf(runtime, messagesOf((request as { state?: unknown }).state));
      if (withheldBySession.get(session.id)?.has(call.name.toLowerCase())) {
        const verdict = structuredClone(TOOL_WITHHELD_VERDICT);
        await options.onVerdict?.({ phase: 'TOOL_CALL', sessionId: session.id, verdict, toolName: call.name });
        return stoppedTool(call, decideOn(TOOL_WITHHELD_VERDICT, 'TOOL_CALL'), 'TOOL_CALL');
      }
      if (checks.toolCalls) {
        const { stopped } = await check(session, { phase: 'TOOL_CALL', ...aboutTool(call.name), args: call.args });
        if (stopped) return stoppedTool(call, stopped, 'TOOL_CALL');
      }
      const result = await handler(request);
      if (!checks.toolResults || !(result instanceof ToolMessage)) return result;
      const { stopped, masked } = await check(session, { phase: 'TOOL_RESULT', ...aboutTool(call.name), result: messageText(result) as never });
      if (stopped) return stoppedTool({ id: result.tool_call_id, name: call.name }, stopped, 'TOOL_RESULT');
      if (masked === undefined) return result;
      return new ToolMessage({
        content: masked,
        tool_call_id: result.tool_call_id,
        name: result.name ?? call.name,
        ...(result.status ? { status: result.status } : {}),
        ...(result.id ? { id: result.id } : {}),
      });
    },
  });
}

const REASONING_BLOCKS = new Set(['reasoning', 'thinking', 'redacted_thinking']);
const TOOL_CALL_BLOCKS = new Set(['tool_use', 'tool_call']);

type Block = string | { type?: string; [k: string]: unknown };

/**
 * `original` content with its text replaced by `text`. String content becomes `text`. In a list of content blocks, the
 * text blocks become one block holding `text` (where the first text block was), and every other block stays as it was.
 * With `dropReasoning` reasoning blocks go too: they can hold the text that was replaced.
 */
function withText(original: unknown, text: string, dropReasoning: boolean): AIMessage['content'] {
  if (!Array.isArray(original)) return text;
  const out: Block[] = [];
  let placed = false;
  for (const block of original as Block[]) {
    const kind = typeof block === 'string' ? 'text' : block?.type;
    if (dropReasoning && kind && REASONING_BLOCKS.has(kind)) continue;
    if (kind === 'text') {
      if (!placed) out.push({ type: 'text', text });
      placed = true;
      continue;
    }
    out.push(block);
  }
  if (!placed) {
    const firstCall = out.findIndex((b) => typeof b !== 'string' && !!b?.type && TOOL_CALL_BLOCKS.has(b.type));
    out.splice(firstCall < 0 ? out.length : firstCall, 0, { type: 'text', text });
  }
  return out as AIMessage['content'];
}

/**
 * The model's message with its text replaced. Its reasoning goes too. Everything else stays: tool calls, other content
 * blocks, `response_metadata`, `usage_metadata`, `name`, and the id.
 */
function withReply(ai: AIMessage, text: string): AIMessage {
  const extra: Record<string, unknown> = { ...(ai.additional_kwargs ?? {}) };
  // Providers that return reasoning outside the content blocks.
  delete extra['reasoning_content'];
  delete extra['reasoning'];
  return new AIMessage({
    content: withText(ai.content, text, true),
    tool_calls: ai.tool_calls ?? [],
    ...(ai.invalid_tool_calls?.length ? { invalid_tool_calls: ai.invalid_tool_calls } : {}),
    additional_kwargs: extra,
    response_metadata: ai.response_metadata ?? {},
    ...(ai.usage_metadata ? { usage_metadata: ai.usage_metadata } : {}),
    ...(ai.name ? { name: ai.name } : {}),
    ...(ai.id ? { id: ai.id } : {}),
  });
}
