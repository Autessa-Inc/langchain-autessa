import { Runnable, type RunnableConfig, type RunnableToolLike } from '@langchain/core/runnables';
import { isBaseMessage, type BaseMessage } from '@langchain/core/messages';
import type { InteropZodType } from '@langchain/core/utils/types';
import { z } from 'zod';
import type { AutessaClient, AutessaClientOptions } from '@autessa/core';
import { Agents } from '@autessa/agents';
import { messageText, messageType, threadIdOf } from './shared';
import { checkMissingSession, missingSessionId, type MissingSession } from './session';

type MessageLike = BaseMessage | { role?: string; type?: string; content?: unknown } | [string, string];

/**
 * What an AutessaAgent takes: the message as text, a LangChain message, `{ message }` / `{ input }`,
 * or an agent state `{ messages }` (its last user message is sent).
 */
export type AutessaAgentInput = string | BaseMessage | { message: string } | { input: string } | { messages: MessageLike[] };

export interface AutessaAgentFields {
  /** The deployed agent's id. Your key must be allowed to use it. */
  agentId: string;
  /** The tool name in `asTool()`. Default `autessa_agent`. */
  name?: string;
  /** What the agent does: the tool description in `asTool()`. */
  description?: string;
  /** The conversation to use when the run has no `configurable.thread_id`. */
  sessionId?: string;
  /**
   * With no `configurable.thread_id` and no `sessionId`: `'refuse'` (default) throws a `MissingSessionError`
   * (a `TypeError`) before anything is sent, so two people never share a conversation by accident; `'per_call'`
   * starts a new conversation for each call (a warning is logged once).
   */
  missingSession?: MissingSession;
  /** Values the agent's tools see, sent when a conversation starts. */
  metadata?: Record<string, string | number | boolean>;
  client?: AutessaClient | AutessaClientOptions;
  /** Use an existing Agents instance. */
  agents?: Agents;
}

const DEFAULT_DESCRIPTION = 'Ask an Autessa agent. Send one message; it answers in plain words.';

function contentText(content: unknown): string {
  return messageText({ content } as unknown as BaseMessage);
}

function textOf(m: MessageLike): string {
  if (Array.isArray(m)) return String(m[1] ?? '');
  if (isBaseMessage(m)) return messageText(m);
  return contentText((m as { content?: unknown }).content);
}

function kindOf(m: MessageLike): string | undefined {
  if (Array.isArray(m)) return m[0];
  if (isBaseMessage(m)) return messageType(m);
  return (m as { role?: string; type?: string }).role ?? (m as { type?: string }).type;
}

/** The message to send, from any accepted input. */
export function agentMessageFrom(input: AutessaAgentInput): string {
  if (typeof input === 'string') return input;
  if (isBaseMessage(input)) return messageText(input);
  const o = input as Record<string, unknown>;
  for (const key of ['message', 'input', 'query', 'question']) if (typeof o[key] === 'string') return o[key] as string;
  const messages = o['messages'];
  if (Array.isArray(messages) && messages.length) {
    for (let i = messages.length - 1; i >= 0; i--) {
      const m = messages[i] as MessageLike;
      const kind = kindOf(m);
      if (kind === 'human' || kind === 'user') return textOf(m);
    }
    return textOf(messages[messages.length - 1] as MessageLike);
  }
  throw new Error('Give a message: a string, a message, { message } or { messages }.');
}

/**
 * Calls one of your deployed Autessa agents, as a LangChain Runnable.
 *
 *   const support = new AutessaAgent({ agentId: 'agt_123' });
 *   const reply = await support.invoke('Where is order 1042?', { configurable: { thread_id: 't-1' } });
 *
 * Each thread keeps its own conversation with the agent: the thread is the run's
 * `configurable.thread_id`, else `sessionId`. With neither, a run is refused (see `missingSession`). `asTool()` lets
 * another agent delegate to it. The agent's firewall policy runs on the server, on every turn.
 */
export class AutessaAgent extends Runnable<AutessaAgentInput, string> {
  static override lc_name(): string {
    return 'AutessaAgent';
  }

  lc_namespace = ['autessa', 'agents'];

  readonly agentId: string;
  readonly description: string;
  readonly sessionId: string | undefined;
  readonly metadata: Record<string, string | number | boolean> | undefined;
  readonly agents: Agents;
  /** Session -> conversation id (a promise while the conversation is starting). */
  private readonly conversations = new Map<string, Promise<string>>();
  readonly missingSession: MissingSession;

  constructor(fields: AutessaAgentFields) {
    super(fields);
    if (!fields?.agentId) throw new Error('AutessaAgent needs an agentId.');
    this.agentId = fields.agentId;
    this.name = fields.name ?? 'autessa_agent';
    this.description = fields.description ?? DEFAULT_DESCRIPTION;
    this.sessionId = fields.sessionId;
    this.missingSession = checkMissingSession(fields.missingSession);
    this.metadata = fields.metadata;
    this.agents = fields.agents ?? new Agents(fields.client);
  }

  /** The session a run belongs to: its thread id, else `sessionId`, else per `missingSession`. */
  async sessionFor(config?: RunnableConfig): Promise<string> {
    const thread = threadIdOf(config);
    if (thread) return thread;
    if (this.sessionId) return this.sessionId;
    return missingSessionId(this.missingSession, 'Pass sessionId: ... to AutessaAgent, or invoke with { configurable: { thread_id: chatId } }.');
  }

  /** The Autessa conversation id for a session, once it has started. */
  async conversationId(session?: string): Promise<string | undefined> {
    const key = session ?? this.sessionId;
    return key ? this.conversations.get(key) : undefined;
  }

  private async send(input: AutessaAgentInput, config?: RunnableConfig): Promise<string> {
    const message = agentMessageFrom(input);
    const session = await this.sessionFor(config);
    const existing = this.conversations.get(session);
    if (existing) {
      const conversationId = await existing;
      return (await this.agents.send(conversationId, message, {}, this.agentId)).reply;
    }
    const started = this.agents.start({
      agentId: this.agentId,
      message,
      externalId: session,
      ...(this.metadata ? { metadata: this.metadata } : {}),
    });
    const id = started.then((r) => r.conversationId);
    this.conversations.set(session, id);
    id.catch(() => this.conversations.delete(session));
    return (await started).reply;
  }

  override async invoke(input: AutessaAgentInput, options?: Partial<RunnableConfig>): Promise<string> {
    return this._callWithConfig((i: AutessaAgentInput, config?: Partial<RunnableConfig>) => this.send(i, config), input, options);
  }

  /** Ends a session's conversation on the server, so the next message starts a new one. */
  async close(session?: string): Promise<void> {
    const key = session ?? this.sessionId;
    const id = key ? this.conversations.get(key) : undefined;
    if (!key || !id) return;
    this.conversations.delete(key);
    await this.agents.close(await id, this.agentId);
  }

  /**
   * This agent as a tool with one `message` argument, so another agent can delegate to it. The tool keeps
   * one conversation per thread of the calling agent.
   */
  override asTool<T extends AutessaAgentInput = AutessaAgentInput>(
    fields: { name?: string; description?: string; schema?: InteropZodType<T> } = {},
  ): RunnableToolLike<InteropZodType<T | import('@langchain/core/messages').ToolCall>, string> {
    const schema = (fields.schema ?? z.object({ message: z.string().describe('What to ask or tell the agent, in plain words.') })) as InteropZodType<T>;
    return super.asTool<T>({ name: fields.name ?? this.name ?? 'autessa_agent', description: fields.description ?? this.description, schema });
  }
}
