import { createMiddleware } from 'langchain';
import { AIMessage, HumanMessage, ToolMessage, type BaseMessage } from '@langchain/core/messages';
import { Command, isCommand } from '@langchain/langgraph';
import type { AutessaClient, AutessaClientOptions } from '@autessa/core';
import {
  DEFAULT_SAFE_REPLY,
  decide,
  failModeApplies,
  Firewall,
  safeReplyOf,
  UNCHECKED_CALL,
  withheldToolNames,
  type CheckOptions,
  type FirewallDecision,
  type FirewallSessionOptions,
  type InspectRequest,
  type InspectResponse,
  type Phase,
  type RunToolOptions,
  type ToolRun,
  type VerifiedCheck,
} from '@autessa/firewall';
import { REASONING_BLOCKS, withChangedCalls } from './changed';
import { isMap, messageText, messageType, tellIfNoFirewallId, threadIdOf, toolInputSchema } from './shared';
import { checkMissingSession, missingSessionId, type MissingSession } from './session';
import { autessaRunOf, STARTED, type StartedRun } from './toolkit';
import { interruptIn, type Ask, type VerificationEvent } from './verification';

/** One firewall verdict, reported through `onVerdict`. */
export interface VerdictEvent {
  phase: Phase;
  sessionId: string;
  verdict: InspectResponse;
  toolName?: string;
  toolCallId?: string;
  /** Tools withheld from the model (TOOL_DEFINITIONS). */
  blockedTools?: string[];
}

export interface AutessaFirewallMiddlewareOptions {
  /** An Autessa client, or client options. Defaults to env `AUTESSA_API_KEY`. */
  client?: AutessaClient | AutessaClientOptions;
  apiKey?: string;
  /**
   * Which external agent this is: its firewall config in Autessa decides. Default: the `firewall`'s own, else env
   * `AUTESSA_FIREWALL_ID`. Without one every check fails, so nothing goes ahead.
   */
  firewallId?: string;
  /**
   * Use an existing Firewall instead of building one. Build one for the whole server and pass it to every middleware: it
   * keeps the signed session ids and the results that wait for the person. `sessions` is then ignored.
   */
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
   * before any firewall call, so what is held for one person never counts for another by accident. `'per_call'` checks
   * each call, or each conversation the messages identify (by the first message's id), on its own (a warning is logged
   * once).
   */
  missingSession?: MissingSession;
  /**
   * Your own id for the signed-in person, the same one for the whole conversation. It comes from your server, never from
   * the browser or the model, because Autessa can't check that it is the right person. Without it nobody can verify, and
   * limits for each person can't count. A function gets the run's runtime, for an agent that serves everybody.
   */
  subjectId?: string | ((runtime: unknown) => string | undefined);
  /** On a phone call to an Autessa number: the `callId` your agent got when the call started. */
  callId?: string | ((runtime: unknown) => string | undefined);
  /** True when the person speaks their answers. A verification is then worded for it. */
  voice?: boolean;
  /** Where the person is (`ip`, `country`, `userAgent`), to spot unusual behavior. */
  origin?: CheckOptions['origin'] | ((runtime: unknown) => CheckOptions['origin']);
  /** What the user sees when something is stopped and the firewall sends no reply of its own. */
  safeReply?: string;
  /** Check the tool list and leave out the tools the firewall withholds. Default true. */
  inspectToolDefinitions?: boolean;
  /**
   * The MCP server (or other named server) a tool is on: a name for all the tools, or a function that gives it by tool
   * name. Leave it out for your app's own tools. Two servers can have a tool of the same name, and this tells them apart.
   */
  toolServer?: string | ((toolName: string) => string | undefined);
  /**
   * Names of tools that need a verified person. This and the next two can only add protection: what the agent's config
   * says about the tool comes first.
   */
  gatedTools?: readonly string[];
  /** Names of tools that return sensitive records. */
  sensitiveTools?: readonly string[];
  /** What kind of tool each one is, by name, for example `{ send_invoice: 'SEND_EMAIL' }`. */
  toolTypes?: Readonly<Record<string, string>>;
  /** Turn individual checks off. All are on by default. A setting that needs a step you don't send can't work. */
  checks?: { userInput?: boolean; toolCalls?: boolean; toolResults?: boolean; finalResponse?: boolean };
  onVerdict?: (event: VerdictEvent) => void | Promise<void>;
  /**
   * Asks the person to verify, while the run waits. Show your own masked input and return what they typed, or `null` for
   * never mind. After a wrong answer it is called again, with one try less, until the server locks them out. Their answer
   * goes to Autessa's verify endpoint only.
   *
   * Without it the model is told that the person has to verify first, and `onVerification` gives you the open question.
   */
  ask?: Ask;
  /** Called when a step needed the person to verify: how it went, why they can't, and the question that is still open. */
  onVerification?: (event: VerificationEvent) => void | Promise<void>;
  /**
   * When Autessa can't be reached, doesn't answer in time or fails (a 5xx): `false` (default) stops the step, so
   * nothing goes through unchecked. `true` goes on without the check. It never counts for a refusal (any 4xx: a
   * problem with the key, the account, the session id or the request, or too many of them), an answer that isn't a
   * verdict, a step that was already held, or a result that waits.
   */
  failOpen?: boolean;
  /**
   * Longest a single check may take, in milliseconds, retries included. Default: the client's own timeout (30 s). A
   * check with an AI review can take about 20 seconds, so with less than 25 you can miss an answer. Running out of
   * time counts as Autessa not answering (see `failOpen`).
   */
  timeout?: number;
  /**
   * `streamMode: 'messages'` gives each reply whole, once it is checked. `true` lets it stream the model's raw tokens
   * instead, **before any check**: replies that are then stopped, and tool arguments that are then changed. Never show
   * those to the person. Default false.
   */
  streamTokens?: boolean;
}

/** The user's message with only `text` left, under the same id, so the messages reducer swaps it in place. */
function humanWithText(original: BaseMessage, text: string): HumanMessage {
  return new HumanMessage({
    content: text,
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

/** How many sessions, or tool calls, are remembered (oldest forgotten first). */
const MAX_REMEMBERED = 1000;
/** How long the check of a call the model just made counts for running it. After that the call is checked again. */
const EARLY_MS = 60_000;

/** One conversation, and what is sent with each of its checks. */
interface Session {
  id: string;
  about: Partial<Omit<InspectRequest, 'sessionId' | 'phase'>>;
  signal?: AbortSignal | undefined;
}

/** The answer to the check of a call, made when the model asked for it. */
interface EarlyCheck {
  /** The arguments the call has now, as JSON. */
  args: string;
  until: number;
  verdict?: InspectResponse;
  error?: unknown;
}

type Call = { id?: string; name: string; args: Record<string, unknown> };

/** Leaves `runTool` without checking the result, for a tool that returned nothing the model reads. */
class NothingToRead extends Error {
  constructor(
    readonly output: unknown,
    readonly args: Record<string, unknown>,
  ) {
    super('nothing to read');
  }
}

/**
 * Autessa AI Application Firewall as LangChain v1 agent middleware. It does what the firewall's answer says
 * (`decide()` in `@autessa/firewall`) at every step. Put it first in the list, so it sees what the others do.
 *
 *   const agent = createAgent({ model, tools, middleware: [autessaFirewallMiddleware({ firewallId, subjectId })] });
 */
export function autessaFirewallMiddleware(options: AutessaFirewallMiddlewareOptions = {}) {
  const firewall =
    options.firewall ??
    new Firewall(options.client ?? (options.apiKey ? { apiKey: options.apiKey } : undefined), {
      ...(options.firewallId ? { firewallId: options.firewallId } : {}),
      ...(options.sessions ? { sessions: options.sessions } : {}),
    });
  tellIfNoFirewallId(options.firewallId ?? firewall.firewallId);
  const missingSession = checkMissingSession(options.missingSession);
  const safeReply = options.safeReply || DEFAULT_SAFE_REPLY;
  const checks = { userInput: true, toolCalls: true, toolResults: true, finalResponse: true, ...(options.checks ?? {}) };
  const { ask } = options;
  /** First message id -> random session id, for `per_call` runs without a thread id. */
  const conversations = new Map<string, string>();
  /** Session id -> the tools the model wasn't given the last time it got its tools. A call to one never runs. */
  const withheldBySession = new Map<string, Set<string>>();
  /** Call -> the check made when the model asked for it, so running it doesn't check it again. */
  const early = new Map<string, EarlyCheck>();
  /** Call -> the arguments it ran with, when they were changed after the call was already in the conversation. */
  const changedLate = new Map<string, Record<string, unknown>>();

  const callKey = (session: Session, id: string | undefined): string => JSON.stringify([session.id, id ?? '']);

  const serverOf = (toolName: string): string | undefined =>
    (typeof options.toolServer === 'function' ? options.toolServer(toolName) : options.toolServer) || undefined;

  /** What a TOOL_CALL or TOOL_RESULT check says about the tool. */
  function aboutTool(toolName: string) {
    const toolServer = serverOf(toolName);
    return {
      ...(toolServer ? { toolServer } : {}),
      ...(options.gatedTools?.includes(toolName) ? { toolGated: true } : {}),
      ...(options.sensitiveTools?.includes(toolName) ? { toolDisclosure: { sensitive: true } } : {}),
      ...(options.toolTypes && Object.hasOwn(options.toolTypes, toolName) ? { toolType: options.toolTypes[toolName]! } : {}),
    };
  }

  async function sessionOf(runtime: unknown, messages?: ReadonlyArray<BaseMessage>): Promise<Session> {
    const from = <T,>(v: T | ((runtime: unknown) => T | undefined) | undefined): T | undefined =>
      typeof v === 'function' ? (v as (runtime: unknown) => T | undefined)(runtime) : v;
    const subjectId = from(options.subjectId);
    const callId = from(options.callId);
    const origin = from(options.origin);
    const session = {
      about: {
        ...(options.firewallId ? { firewallId: options.firewallId } : {}),
        ...(subjectId ? { subjectId } : {}),
        ...(callId ? { callId } : {}),
        ...(options.voice ? { voice: true } : {}),
        ...(origin ? { origin } : {}),
      },
      signal: (runtime as { signal?: AbortSignal } | undefined)?.signal,
    };
    const found = from(options.sessionId) || threadIdOf(runtime);
    if (found) return { ...session, id: found };
    const passWhat = 'Pass sessionId: ... to autessaFirewallMiddleware, or invoke with { configurable: { thread_id: chatId } }.';
    // The first message's id is never a conversation id under `refuse`: a stateless server re-sending history gets
    // fresh ids, and a client-supplied history would let the user pick the id. With `per_call` it only lets the
    // hooks of one run share an id.
    const first = messages?.[0]?.id;
    const known = first ? conversations.get(first) : undefined;
    const id = await missingSessionId(missingSession, passWhat, known);
    if (first && !known) remember(conversations, first, id);
    return { ...session, id };
  }

  const messagesOf = (state: unknown): BaseMessage[] | undefined =>
    (state as { messages?: BaseMessage[] } | undefined)?.messages;

  /** The signal for one check: the run's own, and the time a check may take. */
  function limits(session: Session): { signal?: AbortSignal } {
    const signals = [...(session.signal ? [session.signal] : []), ...(options.timeout ? [AbortSignal.timeout(options.timeout)] : [])];
    return signals.length ? { signal: signals.length === 1 ? signals[0]! : AbortSignal.any(signals) } : {};
  }

  const aboutCall = (call: Call | undefined) => (call ? { toolName: call.name, ...(call.id ? { toolCallId: call.id } : {}) } : {});

  const report = async (session: Session, phase: Phase, verdict: InspectResponse, more: Partial<VerdictEvent> = {}): Promise<void> => {
    await options.onVerdict?.({ phase, sessionId: session.id, verdict, ...more });
  };

  /** For verdicts the SDK tells about while it works: `told` waits for your handler, and passes on what it throws. */
  function telling(session: Session) {
    const events: Promise<void>[] = [];
    const tell = (phase: Phase, verdict: InspectResponse, more: Partial<VerdictEvent>): void => {
      const event = report(session, phase, verdict, more);
      event.catch(() => undefined); // thrown by `told`
      events.push(event);
    };
    return { tell, told: () => Promise.all(events) };
  }

  function reportVerification(session: Session, phase: Phase, verdict: InspectResponse | undefined, run: Pick<ToolRun, 'verification' | 'cantVerify'> & { until?: string }, call?: Call) {
    const hold = verdict && !run.verification ? decide(verdict, { phase, canVerify: true, canChangeArgs: true }).hold : undefined;
    const challenge = hold?.kind === 'VERIFY' ? { ...verdict!.challenge, challengeId: hold.id } : undefined;
    const { verification, cantVerify } = run;
    const until = run.until ?? cantVerify?.until;
    if (!verification && !cantVerify && !challenge) return undefined;
    return options.onVerification?.({
      phase,
      sessionId: session.id,
      ...aboutCall(call),
      ...(verification ? { verification } : {}),
      ...(cantVerify ? { cantVerify } : {}),
      ...(until ? { until } : {}),
      ...(challenge ? { challenge } : {}),
    });
  }

  const asking = (session: Session, phase: Phase, call?: Call, asked?: () => void) => {
    const { subjectId } = session.about;
    return ask
      ? { ask: (q: Parameters<Ask>[0]) => (asked?.(), ask(q, { sessionId: session.id, phase, ...(subjectId ? { subjectId } : {}), ...(call?.id ? { toolCallId: call.id } : {}) })) }
      : {};
  };

  /** Makes one check, and reports its verdict. */
  async function inspect(session: Session, step: Omit<InspectRequest, 'sessionId'>, call?: Call): Promise<InspectResponse> {
    const verdict = await firewall.inspect({ ...session.about, ...step, sessionId: session.id }, limits(session));
    await report(session, step.phase, verdict, aboutCall(call));
    return verdict;
  }

  /**
   * Checks a step. When it waits for the person and `ask` is set, they are asked, and only the server's last answer counts.
   * `made`: the first check was made already. Undefined: Autessa couldn't answer, and `failOpen` covers that.
   */
  async function check(session: Session, step: Omit<InspectRequest, 'sessionId'>, call?: Call, made?: EarlyCheck): Promise<VerifiedCheck | undefined> {
    const { phase, toolName } = step;
    let first = made;
    try {
      return await firewall.checkWithVerification(
        async () => {
          const known = first;
          first = undefined;
          if (known?.verdict) return known.verdict;
          if (known) throw known.error;
          return inspect(session, step, call);
        },
        {
          ...asking(session, phase, call),
          canChangeArgs: phase === 'TOOL_CALL',
          conversationId: session.id,
          ...(session.about.subjectId ? { subjectId: session.about.subjectId } : {}),
          ...(toolName ? { toolName } : {}),
          voice: options.voice === true,
          ...(session.signal ? { signal: session.signal } : {}),
        },
      );
    } catch (err) {
      const interrupt = interruptIn(err);
      if (interrupt) throw interrupt;
      session.signal?.throwIfAborted();
      if (options.failOpen && failModeApplies(err)) return undefined;
      throw err;
    }
  }

  /** Checks the user's message or the reply. Undefined: it goes on as it is. */
  async function stoppedText(session: Session, phase: 'USER_INPUT' | 'FINAL_RESPONSE', text: string): Promise<FirewallDecision | undefined> {
    const checked = await check(session, { phase, text });
    if (!checked) return undefined;
    const { verdict } = checked;
    await reportVerification(session, phase, verdict, { ...checked, ...(verdict.cantVerify ? { cantVerify: verdict.cantVerify } : {}) });
    const decision = decide({ ...verdict, safeReply: safeReplyOf(verdict, safeReply) }, { phase });
    return decision.proceed ? undefined : decision;
  }

  /** The request without the tools the firewall withholds. Throws when the list can't be checked, so the model isn't called. */
  async function withoutWithheldTools<R extends { tools?: ReadonlyArray<unknown> }>(request: R, session: Session): Promise<R> {
    if (options.inspectToolDefinitions === false || !request.tools?.length) return request;
    const listed = request.tools
      .filter((t): t is { name: string } => typeof (t as { name?: unknown }).name === 'string')
      .map((t) => {
        const description = (t as { description?: unknown }).description;
        const inputSchema = toolInputSchema(t);
        const server = serverOf(t.name);
        return {
          name: t.name,
          ...(typeof description === 'string' ? { description } : {}),
          ...(inputSchema ? { inputSchema } : {}),
          ...(server ? { server } : {}),
        };
      });
    if (!listed.length) return request;
    let offered: typeof listed;
    const { tell, told } = telling(session);
    try {
      offered = await firewall.toolsToOffer(session.id, listed, {
        ...session.about,
        ...limits(session),
        onVerdict: (verdict, phase) => tell(phase, verdict, { blockedTools: [...withheldToolNames(verdict, listed)] }),
      });
    } catch (err) {
      session.signal?.throwIfAborted();
      if (options.failOpen && failModeApplies(err)) return request;
      throw err;
    }
    await told();
    const names = new Set(offered.map((t) => t.name));
    const withheld = new Set(listed.map((t) => t.name).filter((n) => !names.has(n)));
    if (withheld.size) remember(withheldBySession, session.id, withheld);
    else withheldBySession.delete(session.id);
    return withheld.size ? { ...request, tools: request.tools.filter((t) => !withheld.has(String((t as { name?: unknown }).name))) } : request;
  }

  /**
   * Checks the calls the model just made, before its message is part of the conversation, a checkpoint or a stream. So the
   * original of a changed call is never in them. Running a call uses this answer.
   */
  async function checkCallsEarly(ai: AIMessage, session: Session, tools: ReadonlyArray<unknown>): Promise<AIMessage> {
    if (!checks.toolCalls || !ai.tool_calls?.length) return ai;
    const known = new Map(tools.map((t) => [(t as { name?: unknown }).name, t]));
    const changed = new Map<string, Record<string, unknown>>();
    await Promise.all(
      (ai.tool_calls as Call[]).map(async (call) => {
        if (!call.id || withheldBySession.get(session.id)?.has(call.name) || autessaRunOf(known.get(call.name))?.firewall === firewall) return;
        const made: EarlyCheck = { args: JSON.stringify(call.args ?? {}), until: Date.now() + EARLY_MS };
        try {
          made.verdict = await inspect(session, callStep(call), call);
          const { args } = decide(made.verdict, { phase: 'TOOL_CALL', canChangeArgs: true, canVerify: true });
          if (args) {
            changed.set(call.id, args);
            made.args = JSON.stringify(args);
          }
        } catch (err) {
          session.signal?.throwIfAborted();
          delete made.verdict;
          made.error = err;
        }
        remember(early, callKey(session, call.id), made);
      }),
    );
    return changed.size ? withChangedCalls(ai, changed) : ai;
  }

  /** Checks a whole answer of the model: its calls, and its text. */
  async function screen(ai: AIMessage, session: Session, tools: ReadonlyArray<unknown>): Promise<AIMessage> {
    const text = messageText(ai);
    const [checked, stopped] = await Promise.all([
      checkCallsEarly(ai, session, tools),
      checks.finalResponse && text.trim() ? stoppedText(session, 'FINAL_RESPONSE', text) : undefined,
    ]);
    return stopped ? withReply(checked, stopped.reply ?? safeReply) : checked;
  }

  const callStep = (call: Call) => ({ phase: 'TOOL_CALL' as const, toolName: call.name, args: call.args ?? {}, ...aboutTool(call.name) });

  /** The check made when the model asked for this call, if it is still recent and about the same arguments. Used once. */
  function madeEarly(session: Session, call: Call): EarlyCheck | undefined {
    const key = callKey(session, call.id);
    const made = early.get(key);
    early.delete(key);
    return made && made.until >= Date.now() && made.args === JSON.stringify(call.args ?? {}) ? made : undefined;
  }

  /** The firewall for checking results: each check has the time one may take, or passes when they are turned off. */
  function forResults(session: Session): Firewall {
    const checkToolResult: Firewall['checkToolResult'] = async (id, name, result, opts) =>
      checks.toolResults ? firewall.checkToolResult(id, name, result, { ...opts, ...limits(session) }) : PASSED.verdict;
    return Object.create(firewall, { checkToolResult: { value: checkToolResult } }) as Firewall;
  }

  /** `result` as the node's output, with the call in the conversation changed to what it ran with. */
  function withCleanHistory(result: unknown, session: Session, call: Call, args: Record<string, unknown>, state: unknown): unknown {
    if (!call.id || JSON.stringify(args) === JSON.stringify(call.args ?? {})) return result;
    remember(changedLate, callKey(session, call.id), args);
    const cleaned = cleanCalls(messagesOf(state) ?? [], session);
    if (!cleaned.length) return result;
    if (!isCommand(result)) return new Command({ update: { messages: [...cleaned, result] } });
    const { update } = result as Command;
    if (!isMap(update)) return result; // cleaned before the next model call
    const messages = update['messages'];
    return new Command({ ...(result as Command), update: { ...update, messages: [...cleaned, ...(Array.isArray(messages) ? messages : messages ? [messages] : [])] } });
  }

  /** The model's messages that still have the original of a call that was changed later, with it replaced, under their ids. */
  function cleanCalls(messages: ReadonlyArray<BaseMessage>, session: Session): AIMessage[] {
    if (!changedLate.size) return [];
    return messages.flatMap((m) => {
      if (!AIMessage.isInstance(m) || !m.id) return [];
      const changed = new Map<string, Record<string, unknown>>();
      for (const c of m.tool_calls ?? []) {
        const args = changedLate.get(callKey(session, c.id));
        if (args && c.id && JSON.stringify(args) !== JSON.stringify(c.args)) changed.set(c.id, args);
      }
      return changed.size ? [withChangedCalls(m, changed)] : [];
    });
  }

  return createMiddleware({
    name: 'AutessaFirewallMiddleware',

    beforeModel: {
      canJumpTo: ['end'],
      hook: async (state, runtime) => {
        const messages = (state as { messages: BaseMessage[] }).messages;
        // Every user message the model hasn't answered yet: several sent at once, or one left by a run that failed.
        let from = messages.length;
        while (from > 0 && messageType(messages[from - 1]) === 'human') from--;
        const waiting = checks.userInput ? messages.slice(from).filter((m) => messageText(m).trim()) : [];
        if (!waiting.length && !changedLate.size) return undefined;
        const session = await sessionOf(runtime, messages);
        const changed: BaseMessage[] = cleanCalls(messages, session);
        let reply: string | undefined;
        for (const message of waiting) {
          const stopped = await stoppedText(session, 'USER_INPUT', messageText(message));
          if (!stopped) continue;
          reply ??= stopped.reply ?? safeReply;
          // Replaced in the conversation (same id), so the model never reads it later.
          if (message.id) changed.push(humanWithText(message, stopped.tombstone ?? decide({ action: 'BLOCK' }, { phase: 'USER_INPUT' }).tombstone!));
        }
        if (reply !== undefined) return { messages: [...changed, new AIMessage(reply)], jumpTo: 'end' as const };
        return changed.length ? { messages: changed } : undefined;
      },
    },

    // For a run that ends with its tools, without another model call.
    afterAgent: async (state, runtime) => {
      if (!changedLate.size) return undefined;
      const { messages } = state as { messages: BaseMessage[] };
      const cleaned = cleanCalls(messages, await sessionOf(runtime, messages));
      return cleaned.length ? { messages: cleaned } : undefined;
    },

    // The model's answer is checked here, as the model call returns, before it is added to the conversation. So a reply
    // the firewall stops, and arguments it takes something out of, never show in the agent's state or in a stream of it.
    wrapModelCall: async (request, handler) => {
      const runtime = (request as { runtime?: unknown }).runtime;
      const session = await sessionOf(runtime, messagesOf((request as { state?: unknown }).state) ?? messagesOf(request));
      const offered = await withoutWithheldTools(request, session);
      const settings = (offered as { modelSettings?: Record<string, unknown> }).modelSettings ?? {};
      const tags = Array.isArray(settings['tags']) ? (settings['tags'] as string[]) : [];
      const response = await handler(options.streamTokens ? offered : { ...offered, modelSettings: { ...settings, tags: [...tags, 'nostream'] } });
      const tools = request.tools ?? [];
      if (AIMessage.isInstance(response)) return screen(response, session, tools);
      // Structured output: the messages the model step adds come with the parsed response. Its call is no tool's.
      const structured = response as unknown as { messages?: BaseMessage[] };
      const last = Array.isArray(structured.messages) ? structured.messages.at(-1) : undefined;
      if (last && AIMessage.isInstance(last)) {
        const text = messageText(last);
        const stopped = checks.finalResponse && text.trim() ? await stoppedText(session, 'FINAL_RESPONSE', text) : undefined;
        // The parsed answer says the same as the text, and so do the messages before it (its call, and that call's result).
        if (stopped) return { ...structured, structuredResponse: undefined, messages: [withReply(last, stopped.reply ?? safeReply)] } as typeof response;
      }
      return response;
    },

    // A stopped call stays in the model's message and gets the firewall's text as its result, so the two stay paired.
    wrapToolCall: async (request, handler) => {
      const call = request.toolCall as Call;
      const { state } = request as { state?: unknown };
      const session = await sessionOf((request as { runtime?: unknown }).runtime, messagesOf(state));
      const say = (content: string) => new ToolMessage({ content, tool_call_id: call.id ?? '', name: call.name, status: 'error' });
      if (withheldBySession.get(session.id)?.has(call.name)) {
        await report(session, 'TOOL_CALL', structuredClone(TOOL_WITHHELD_VERDICT), { toolName: call.name, ...(call.id ? { toolCallId: call.id } : {}) });
        return say(decide(TOOL_WITHHELD_VERDICT, { phase: 'TOOL_CALL' }).toolResult!);
      }

      // One of Autessa's own tools: Autessa checks the call and its result where the tool runs.
      const own = autessaRunOf((request as { tool?: unknown }).tool);
      if (own?.firewall === firewall && call.id) {
        const { firewallId, subjectId, voice } = session.about;
        const started: StartedRun = {
          about: { sessionId: session.id, ...(firewallId ? { firewallId } : {}), ...(subjectId ? { subjectId } : {}), ...(voice ? { voice } : {}), ...(ask ? { ask } : {}) },
        };
        const result = await handler({ ...request, toolCall: { ...request.toolCall, [STARTED]: started } as typeof request.toolCall });
        const { run } = started;
        if (!run) return result;
        await reportRun(options.onVerification, session.id, call, run);
        if (!run.ok && ToolMessage.isInstance(result)) result.status = 'error';
        return withCleanHistory(result, session, call, run.args, state) as typeof result;
      }

      let checked = PASSED;
      if (checks.toolCalls) {
        try {
          checked = (await check(session, callStep(call), call, madeEarly(session, call))) ?? PASSED;
        } catch (err) {
          if (interruptIn(err) || session.signal?.aborted) throw err;
          const { name, code } = err as { name?: string; code?: string };
          console.warn(`Autessa firewall: the call of ${call.name} couldn't be checked, so it didn't run (${code ?? name ?? 'error'}).`);
          return say(UNCHECKED_CALL);
        }
      }

      let output: ToolMessage | Command | undefined;
      let last: { verdict: InspectResponse; phase: Phase } = { verdict: checked.verdict, phase: 'TOOL_CALL' };
      /** The step the person was asked about last. */
      let askedAt: Phase = 'TOOL_CALL';
      let failed = false;
      const { tell, told } = telling(session);
      let run: ToolRun;
      try {
        run = await forResults(session).runTool(
          session.id,
          {
            name: call.name,
            args: call.args ?? {},
            run: async (args) => {
              session.signal?.throwIfAborted(); // given up since the call was checked
              try {
                output = (await handler({ ...request, toolCall: { ...request.toolCall, args: structuredClone(args) } })) as ToolMessage | Command;
              } catch (err) {
                // Arguments that don't fit the tool: the model reads why, and that text is checked like any result.
                const invalid = invalidArguments(err);
                if (invalid === undefined) throw err;
                failed = true;
                return invalid;
              }
              const message = readBy(output, call.id);
              if (!message) throw new NothingToRead(output, args);
              return valueOf(message);
            },
          },
          {
            ...(session.about as RunToolOptions),
            ...aboutTool(call.name),
            checked,
            ...asking(session, 'TOOL_RESULT', call, () => (askedAt = 'TOOL_RESULT')),
            ...(session.signal ? { signal: session.signal } : {}),
            ...(options.failOpen ? { failOpen: true } : {}),
            onVerdict: (verdict, phase) => {
              last = { verdict, phase };
              if (verdict !== PASSED.verdict) tell(phase, verdict, aboutCall(call));
            },
          },
        );
      } catch (err) {
        if (err instanceof NothingToRead) return withCleanHistory(err.output, session, call, err.args, state) as Command;
        throw err;
      }
      await told();
      const interrupt = interruptIn(run.error);
      if (interrupt) throw interrupt;
      session.signal?.throwIfAborted();
      await reportVerification(session, run.verification ? askedAt : last.phase, run.ok || run.error ? undefined : last.verdict, { ...(checked.until ? { until: checked.until } : {}), ...run }, call);

      let result: ToolMessage | Command;
      if (!run.ok) result = replaceRead(output, call.id, say(run.text!));
      else if (run.ran && output && !failed) result = output;
      else {
        const content = typeof run.result === 'string' ? run.result : JSON.stringify(run.result ?? null);
        result = failed ? say(content) : new ToolMessage({ content, tool_call_id: call.id ?? '', name: call.name });
      }
      return withCleanHistory(result, session, call, run.args, state) as typeof result;
    },
  });
}

/** What a check comes to when it is turned off, or when `failOpen` goes on without it. */
const PASSED: VerifiedCheck = Object.freeze({ verdict: Object.freeze({ action: 'ALLOW' }), decision: { proceed: true, stopTurn: false, withheldTools: [] } });

function remember<V>(map: Map<string, V>, key: string, value: V): void {
  map.delete(key);
  map.set(key, value);
  while (map.size > MAX_REMEMBERED) map.delete(map.keys().next().value as string);
}

function reportRun(onVerification: AutessaFirewallMiddlewareOptions['onVerification'], sessionId: string, call: Call, run: ToolRun & { question?: VerificationEvent['challenge'] }) {
  if (!run.verification && !run.cantVerify && !run.question) return undefined;
  return onVerification?.({
    phase: run.ran && !run.ok ? 'TOOL_RESULT' : 'TOOL_CALL',
    sessionId,
    toolName: call.name,
    ...(call.id ? { toolCallId: call.id } : {}),
    ...(run.verification ? { verification: run.verification } : {}),
    ...(run.cantVerify ? { cantVerify: run.cantVerify } : {}),
    ...(run.cantVerify?.until ? { until: run.cantVerify.until } : {}),
    ...(run.question ? { challenge: run.question } : {}),
  });
}

/** The error LangChain throws for arguments that don't fit a tool, as the text it would give the model. */
function invalidArguments(err: unknown): string | undefined {
  for (let e = err as { '~brand'?: unknown; message?: string; cause?: unknown } | undefined, n = 0; e && n < 10; e = e.cause as typeof e, n++) {
    if (e['~brand'] === 'ToolInvocationError') return e.message ?? 'Invalid arguments.';
  }
  return undefined;
}

/** The message with a tool's result, in what the tool step returned. A tool can return a Command that has it. */
function readBy(output: ToolMessage | Command, callId: string | undefined): ToolMessage | undefined {
  if (ToolMessage.isInstance(output)) return output;
  const { update } = output;
  const messages = isMap(update) ? update['messages'] : undefined;
  return (Array.isArray(messages) ? messages : [messages]).find((m): m is ToolMessage => ToolMessage.isInstance(m) && m.tool_call_id === callId);
}

/** What the tool step returned, with `instead` in place of the tool's result. */
function replaceRead(output: ToolMessage | Command | undefined, callId: string | undefined, instead: ToolMessage): ToolMessage | Command {
  if (!output || ToolMessage.isInstance(output)) return instead;
  const old = readBy(output, callId);
  const update = output.update as Record<string, unknown>;
  const messages = Array.isArray(update['messages']) ? update['messages'] : [update['messages']];
  return new Command({ ...output, update: { ...update, messages: messages.map((m) => (m === old ? instead : m)) } });
}

/**
 * What a tool's message says, to be checked. LangChain gives the model an object as JSON text. It is checked as the object,
 * so that limits can count its records, but only when the text says exactly that.
 */
function valueOf(message: ToolMessage): unknown {
  const text = messageText(message);
  if (!/^[[{]/.test(text)) return text;
  try {
    const value: unknown = JSON.parse(text);
    return JSON.stringify(value) === text ? value : text;
  } catch {
    return text;
  }
}

const TOOL_CALL_BLOCKS = new Set(['tool_use', 'tool_call']);

type Block = string | { type?: string; [k: string]: unknown };

/**
 * `original` content with its text replaced by `text`. String content becomes `text`. In a list of content blocks, the
 * text blocks become one block holding `text` (where the first text block was), and every other block stays as it was,
 * except reasoning: it can hold the text that was replaced.
 */
function withText(original: unknown, text: string): AIMessage['content'] {
  if (!Array.isArray(original)) return text;
  const out: Block[] = [];
  let placed = false;
  for (const block of original as Block[]) {
    const kind = typeof block === 'string' ? 'text' : block?.type;
    if (kind && REASONING_BLOCKS.has(kind)) continue;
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
 * The model's message with its text replaced. Its reasoning goes too, and what was parsed from the text. Everything else
 * stays: tool calls, other content blocks, `response_metadata`, `usage_metadata`, `name`, and the id.
 */
function withReply(ai: AIMessage, text: string): AIMessage {
  const extra: Record<string, unknown> = { ...(ai.additional_kwargs ?? {}) };
  // Providers that return reasoning, or the parsed answer, outside the content blocks.
  delete extra['reasoning_content'];
  delete extra['reasoning'];
  delete extra['parsed'];
  return new AIMessage({
    content: withText(ai.content, text),
    tool_calls: ai.tool_calls ?? [],
    ...(ai.invalid_tool_calls?.length ? { invalid_tool_calls: ai.invalid_tool_calls } : {}),
    additional_kwargs: extra,
    response_metadata: ai.response_metadata ?? {},
    ...(ai.usage_metadata ? { usage_metadata: ai.usage_metadata } : {}),
    ...(ai.name ? { name: ai.name } : {}),
    ...(ai.id ? { id: ai.id } : {}),
  });
}
