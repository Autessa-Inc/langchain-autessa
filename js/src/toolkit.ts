import { BaseToolkit, tool, type StructuredToolInterface } from '@langchain/core/tools';
import {
  AutessaError,
  type AgentTool,
  type AutessaClient,
  type AutessaClientOptions,
  env,
  invokeAgentToolRaw,
  listAgentTools,
  randomUUID,
  resolveClient,
} from '@autessa/core';
import { Firewall, type ToolRun } from '@autessa/firewall';
import { MissingSessionError } from './session';
import { threadIdOf } from './shared';
import { interruptIn, type Ask, type VerificationEvent } from './verification';

export interface AutessaToolkitOptions {
  client?: AutessaClient | AutessaClientOptions;
  /**
   * Which external agent runs the tools: its firewall config decides, on Autessa's side. Default: the `firewall`'s own,
   * else env `AUTESSA_FIREWALL_ID`. Without one there is no firewall for these tools, unless the middleware checks their
   * calls as it does for any other tool.
   */
  firewallId?: string;
  /**
   * The Firewall to use. Pass the one the middleware uses: the tools then run for the conversation and the person of each
   * run, and their calls aren't checked twice.
   */
  firewall?: Firewall;
  /** Built-in feature tools, your company's tools, or both (default). */
  include?: ReadonlyArray<'builtin' | 'tenant'>;
  only?: readonly string[];
  exclude?: readonly string[];
  /** Your conversation id. Default: the run's `configurable.thread_id`. */
  sessionId?: string;
  /** Your own id for the signed-in person, from your server, never from the browser or the model. */
  subjectId?: string;
  /** With a `firewallId`: check the tools' descriptions when loading, and leave out the ones the firewall withholds. Default true. */
  inspectDefinitions?: boolean;
}

/**
 * HTTP statuses Autessa uses when it rejects a tool call's input (a bad argument, an unknown id, a conflict):
 * the model can fix those, so it reads them. Key, permission, budget, rate-limit and server errors still throw.
 */
const INPUT_ERROR_STATUSES = new Set([400, 404, 409, 422]);
const isInputError = (err: unknown): err is AutessaError =>
  err instanceof AutessaError && INPUT_ERROR_STATUSES.has(err.status) && !/^(SESSION|STEP|FIREWALL)_/.test(err.code);

/** For whom one of the tools runs. */
export interface RunFor {
  sessionId: string;
  firewallId?: string;
  subjectId?: string;
  voice?: boolean;
  ask?: Ask;
}

/** What came of it. `question`: what is still open to ask, when nobody was asked. */
type AutessaRun = ToolRun & { isError?: boolean; question?: NonNullable<VerificationEvent['challenge']> };

/** One call the middleware started: for whom it runs, and what came of it. */
export interface StartedRun {
  about: RunFor;
  run?: AutessaRun;
}

/** Where the middleware puts a {@link StartedRun} on the tool call. A model's or a user's JSON can't have it. */
export const STARTED = Symbol('autessa.startedRun');

/** The tools that Autessa runs under the agent's settings. The middleware doesn't check their calls a second time. */
export class AutessaRuns {
  constructor(readonly firewall: Firewall) {}

  async invoke(name: string, input: Record<string, unknown>, about: RunFor, callId: string | undefined, signal: AbortSignal | undefined): Promise<AutessaRun> {
    const { sessionId, ask, ...ids } = about;
    let question: AutessaRun['question'];
    const run = await this.firewall.runAutessaTool(sessionId, name, input, {
      ...ids,
      ...(signal ? { signal } : {}),
      // Without `ask`, only the question is kept. Never mind sends nothing.
      ask: (q) => {
        if (ask) return ask(q, { sessionId, phase: 'TOOL_CALL', ...(about.subjectId ? { subjectId: about.subjectId } : {}), ...(callId ? { toolCallId: callId } : {}) });
        const { challengeId, prompt, methods, attemptsLeft, expiresAt } = q;
        question = {
          challengeId,
          ...(prompt ? { prompt } : {}),
          methods: methods as NonNullable<NonNullable<AutessaRun['question']>['methods']>,
          ...(attemptsLeft === undefined ? {} : { attemptsLeft }),
          ...(expiresAt ? { expiresAt } : {}),
        };
        return null;
      },
    });
    const interrupt = interruptIn(run.error);
    if (interrupt) throw interrupt;
    if (!question) return run;
    const { verification: _never, ...rest } = run;
    return { ...rest, question };
  }
}

const autessaRuns = new WeakMap<object, AutessaRuns>();

export function autessaRunOf(t: unknown): AutessaRuns | undefined {
  return typeof t === 'object' && t !== null ? autessaRuns.get(t) : undefined;
}

const asText = (out: unknown): string => (typeof out === 'string' ? out : JSON.stringify(out ?? null));

/**
 * Wraps one Autessa agent tool as a LangChain tool, without a firewall of its own. Tool errors, and Autessa rejecting the
 * call's input, come back as `{"error": ...}` text the model can read.
 */
export function agentToolToLangChain(client: AutessaClient, t: AgentTool, sessionId?: string): StructuredToolInterface {
  return asTool(t, async (input) => {
    try {
      const res = await invokeAgentToolRaw(client, t.name!, input, sessionId ? { sessionId } : {});
      return res.isError || res.stopped ? { error: res.output ?? 'The tool reported an error.' } : res.output;
    } catch (err) {
      if (!isInputError(err)) throw err;
      return { error: err.message };
    }
  });
}

interface RunConfig {
  configurable?: { thread_id?: unknown };
  toolCall?: { id?: string; [STARTED]?: StartedRun };
  signal?: AbortSignal;
}

function asTool(t: AgentTool, run: (input: Record<string, unknown>, config: RunConfig) => Promise<unknown>): StructuredToolInterface {
  return tool(async (input: Record<string, unknown>, config: unknown) => asText(await run(input ?? {}, (config ?? {}) as RunConfig)), {
    name: t.name!,
    description: t.description ?? '',
    schema: (t.inputSchema ?? { type: 'object', properties: {} }) as Record<string, unknown>,
  }) as unknown as StructuredToolInterface;
}

/** The same, under the agent's settings on Autessa's side. */
function checkedTool(runs: AutessaRuns, t: AgentTool, options: AutessaToolkitOptions): StructuredToolInterface {
  const made = asTool(t, async (input, config) => {
    const callId = config.toolCall?.id;
    const started = config.toolCall?.[STARTED];
    const sessionId = started?.about.sessionId ?? options.sessionId ?? threadIdOf(config);
    if (!sessionId) throw new MissingSessionError('Pass sessionId: ... to AutessaToolkit.fromApi, or invoke with { configurable: { thread_id: chatId } }.');
    const about: RunFor = started?.about ?? { sessionId, ...(options.subjectId ? { subjectId: options.subjectId } : {}) };
    const run = await runs.invoke(t.name!, input, { ...(options.firewallId ? { firewallId: options.firewallId } : {}), ...about }, callId, config.signal);
    if (started) started.run = run;
    // Errors go back to the model as data, so it can explain or try something else.
    if (run.ok) return run.isError ? { error: run.result ?? 'The tool reported an error.' } : run.result;
    return { error: isInputError(run.error) ? run.error.message : run.text };
  });
  autessaRuns.set(made, runs);
  return made;
}

/**
 * Autessa agent tools (table and Drive search, Drive read, SMS, email, approvals, and your
 * company's own tools) for LangChain agents.
 *
 *   const toolkit = await AutessaToolkit.fromApi({ firewall, only: ['drive_search', 'send_sms'] });
 *   const agent = createAgent({ model, tools: toolkit.getTools(), middleware: [autessaFirewallMiddleware({ firewall })] });
 *
 * With a `firewallId` the agent's settings apply on Autessa's side: what they stop doesn't run, whatever your app does.
 */
export class AutessaToolkit extends BaseToolkit {
  tools: StructuredToolInterface[];

  constructor(tools: StructuredToolInterface[]) {
    super();
    this.tools = tools;
  }

  /** Loads the tools this key may run. */
  static async fromApi(options: AutessaToolkitOptions = {}): Promise<AutessaToolkit> {
    const client = resolveClient(options.client ?? options.firewall?.client, 'langchain');
    const firewallId = (options.firewallId ?? options.firewall?.firewallId ?? env('AUTESSA_FIREWALL_ID'))?.trim();
    if (options.firewall && !firewallId) throw new TypeError('AutessaToolkit needs a firewallId: pass it to the Firewall, or set AUTESSA_FIREWALL_ID.');
    const firewall = firewallId ? (options.firewall ?? new Firewall(client, { firewallId })) : undefined;
    let list = (await listAgentTools(client, options.include ? { include: options.include } : {})).filter((t): t is AgentTool & { name: string } => !!t.name);
    if (options.only) list = list.filter((t) => options.only!.includes(t.name));
    if (options.exclude) list = list.filter((t) => !options.exclude!.includes(t.name));
    if (firewall && options.inspectDefinitions !== false) {
      list = await firewall.toolsToOffer(options.sessionId ?? (await randomUUID()), list, {
        firewallId: firewallId!,
        ...(options.sessionId && options.subjectId ? { subjectId: options.subjectId } : {}),
      });
    }
    const runs = firewall ? new AutessaRuns(firewall) : undefined;
    return new AutessaToolkit(list.map((t) => (runs ? checkedTool(runs, t, options) : agentToolToLangChain(client, t, options.sessionId))));
  }
}
