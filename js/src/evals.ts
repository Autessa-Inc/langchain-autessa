import { BaseCallbackHandler } from '@langchain/core/callbacks/base';
import type { Serialized } from '@langchain/core/load/serializable';
import { isBaseMessage, type BaseMessage } from '@langchain/core/messages';
import type { ChainValues } from '@langchain/core/utils/types';
import type { AutessaClient, AutessaClientOptions } from '@autessa/core';
import { Evals, type EvalGradeResponse, type TranscriptTurn } from '@autessa/evals';
import { messageText, messageType } from './shared';

/** One grading case, the shape `evals.grade` takes (roles `USER`, `ASSISTANT`, `TOOL_CALL`, `TOOL_RESULT`). */
export interface GradeCase {
  agentInstructions: string;
  turns: TranscriptTurn[];
  expectedOutcome?: string;
  externalId?: string;
}

/** A conversation to grade: an agent result `{ messages }`, LangChain messages, `{ role, content }` objects or turns. */
export type Conversation = { messages: unknown[] } | unknown[];

const ROLES: Record<string, string> = { human: 'USER', user: 'USER', ai: 'ASSISTANT', assistant: 'ASSISTANT' };

const str = (v: unknown): string => (typeof v === 'string' ? v : JSON.stringify(v ?? null));

function contentText(content: unknown): string {
  return messageText({ content } as unknown as BaseMessage);
}

function normalize(m: unknown): unknown {
  if (Array.isArray(m) && m.length === 2 && typeof m[0] === 'string') return { role: m[0], content: m[1] };
  return m;
}

/**
 * LangChain messages (or `{ role, content }` objects, or turns) as Autessa transcript turns. Human messages
 * become `USER`, AI text `ASSISTANT`, each tool call `TOOL_CALL` (with `toolName` and `arguments`) and each
 * tool message `TOOL_RESULT`. System messages are left out: they are the agent's instructions.
 */
export function toTurns(messages: readonly unknown[]): TranscriptTurn[] {
  const turns: TranscriptTurn[] = [];
  const toolNames = new Map<string, string>();
  for (const raw of messages) {
    const m = normalize(raw);
    if (typeof m === 'string') {
      turns.push({ role: 'USER', content: m });
      continue;
    }
    if (isBaseMessage(m)) {
      const kind = messageType(m);
      if (kind === 'system') continue;
      if (kind === 'tool') {
        const t = m as BaseMessage & { tool_call_id?: string };
        turns.push({ role: 'TOOL_RESULT', toolName: m.name ?? toolNames.get(t.tool_call_id ?? '') ?? '', result: messageText(m) });
        continue;
      }
      if (kind === 'ai') {
        const text = messageText(m);
        if (text) turns.push({ role: 'ASSISTANT', content: text });
        for (const call of (m as BaseMessage & { tool_calls?: Array<{ id?: string; name: string; args?: Record<string, unknown> }> }).tool_calls ?? []) {
          if (call.id) toolNames.set(call.id, call.name);
          const args: Record<string, string> = {};
          for (const [k, v] of Object.entries(call.args ?? {})) args[k] = str(v);
          turns.push({ role: 'TOOL_CALL', toolName: call.name, arguments: args });
        }
        continue;
      }
      const role = ROLES[kind ?? ''];
      if (role) turns.push({ role, content: messageText(m) });
      continue;
    }
    if (m && typeof m === 'object') {
      const o = m as Record<string, unknown>;
      const role = String(o['role'] ?? '').toLowerCase();
      if (role === 'system') continue;
      const turn: TranscriptTurn = { ...(o as TranscriptTurn), role: ROLES[role] ?? role.toUpperCase() };
      if ('content' in o) turn.content = contentText(o['content']);
      turns.push(turn);
    }
  }
  return turns;
}

function systemText(messages: readonly unknown[]): string | undefined {
  for (const raw of messages) {
    const m = normalize(raw);
    if (isBaseMessage(m) && messageType(m) === 'system') return messageText(m);
    if (m && typeof m === 'object' && !isBaseMessage(m) && String((m as { role?: unknown }).role ?? '').toLowerCase() === 'system') {
      return contentText((m as { content?: unknown }).content);
    }
  }
  return undefined;
}

function messagesOf(conversation: Conversation): unknown[] {
  return Array.isArray(conversation) ? conversation : conversation.messages;
}

export interface GradeOptions {
  expectedOutcome?: string;
  externalId?: string;
  /** Overrides the grader's instructions for this conversation. */
  agentInstructions?: string;
  evaluationNotes?: string;
}

export interface AutessaGraderOptions {
  /** What the agent was told to do. Default: the conversation's system message. */
  agentInstructions?: string;
  client?: AutessaClient | AutessaClientOptions;
  /** Use an existing Evals instance. */
  evals?: Evals;
}

/**
 * Grades conversations with Autessa evaluations.
 *
 *   const grader = new AutessaGrader({ agentInstructions: 'You help customers track orders.' });
 *   const result = await agent.invoke({ messages: [{ role: 'user', content: 'Where is order 1042?' }] });
 *   const { passed } = await grader.grade(result, { expectedOutcome: 'The agent gives the order status.' });
 */
export class AutessaGrader {
  readonly evals: Evals;
  agentInstructions: string | undefined;

  constructor(options: AutessaGraderOptions = {}) {
    this.evals = options.evals ?? new Evals(options.client);
    this.agentInstructions = options.agentInstructions;
  }

  /** Grades one conversation and waits for the result (`passed`, `evaluation`, `expectedOutcomeVerdict`). */
  async grade(conversation: Conversation, options: GradeOptions = {}): Promise<EvalGradeResponse> {
    const messages = messagesOf(conversation);
    const agentInstructions = options.agentInstructions ?? this.agentInstructions ?? systemText(messages);
    if (!agentInstructions) throw new Error('Give agentInstructions (what the agent was told to do), or include a system message.');
    const turns = toTurns(messages);
    if (!turns.length) throw new Error('There is nothing to grade: the conversation has no turns.');
    return this.evals.grade({
      agentInstructions,
      turns,
      ...(options.expectedOutcome !== undefined ? { expectedOutcome: options.expectedOutcome } : {}),
      ...(options.externalId !== undefined ? { externalId: options.externalId } : {}),
      ...(options.evaluationNotes !== undefined ? { evaluationNotes: options.evaluationNotes } : {}),
    });
  }

  /** Grades one case from `AutessaSynthLoader.loadEvalCases` (or `toEvalCases`); lower-case roles are fine. */
  gradeCase(c: { agentInstructions: string; turns: unknown[]; expectedOutcome?: string; externalId?: string }): Promise<EvalGradeResponse> {
    return this.grade(c.turns, {
      agentInstructions: c.agentInstructions,
      ...(c.expectedOutcome !== undefined ? { expectedOutcome: c.expectedOutcome } : {}),
      ...(c.externalId !== undefined ? { externalId: c.externalId } : {}),
    });
  }
}

export interface AutessaGradingCallbackOptions extends AutessaGraderOptions {
  /** Used when the run's metadata has no `expectedOutcome` / `expected_outcome`. */
  expectedOutcome?: string;
  grader?: AutessaGrader;
  /** Called with each result and the graded turns. */
  onResult?: (result: EvalGradeResponse, turns: TranscriptTurn[]) => unknown;
  /** Fail the run when grading fails. Default false: the error goes to `errors`. */
  raiseError?: boolean;
}

interface RunState {
  inputs: ChainValues;
  metadata: Record<string, unknown>;
  tools: unknown[];
}

function inputMessages(inputs: ChainValues): unknown[] {
  if (Array.isArray(inputs['messages'])) return inputs['messages'] as unknown[];
  for (const key of ['input', 'question', 'query', 'message']) {
    if (key in inputs) {
      const v = inputs[key];
      if (isBaseMessage(v)) return [v];
      if (Array.isArray(v)) return v as unknown[];
      return [{ role: 'user', content: typeof v === 'string' ? v : str(v) }];
    }
  }
  return [{ role: 'user', content: str(inputs) }];
}

function outputMessages(outputs: ChainValues): { messages: unknown[]; whole: boolean } {
  if (Array.isArray(outputs['messages'])) return { messages: outputs['messages'] as unknown[], whole: true };
  for (const key of ['output', 'answer', 'result', 'text']) {
    if (key in outputs) {
      const v = outputs[key];
      return { messages: [isBaseMessage(v) ? v : { role: 'assistant', content: typeof v === 'string' ? v : str(v) }], whole: false };
    }
  }
  return { messages: [{ role: 'assistant', content: str(outputs) }], whole: false };
}

/**
 * Grades each top-level run of a chain or agent when it ends.
 *
 *   const grading = new AutessaGradingCallback({ agentInstructions: 'You help customers track orders.' });
 *   await agent.invoke(input, { callbacks: [grading], metadata: { expectedOutcome: 'The agent gives the order status.' } });
 *   grading.results.at(-1)?.passed;
 *
 * The conversation is the run's messages (an agent's `{ messages }` result), or its input and output plus
 * the tool calls made inside it. `expectedOutcome` and `externalId` come from the run's metadata, else the
 * handler's own.
 */
export class AutessaGradingCallback extends BaseCallbackHandler {
  name = 'AutessaGradingCallback';
  readonly grader: AutessaGrader;
  readonly results: EvalGradeResponse[] = [];
  readonly errors: unknown[] = [];
  private readonly expectedOutcome: string | undefined;
  private readonly onResult: AutessaGradingCallbackOptions['onResult'];
  private readonly runs = new Map<string, RunState>();
  private readonly parents = new Map<string, string>();

  constructor(options: AutessaGradingCallbackOptions = {}) {
    super();
    this.awaitHandlers = true;
    this.raiseError = options.raiseError ?? false;
    this.grader = options.grader ?? new AutessaGrader(options);
    if (options.grader && options.agentInstructions && !options.grader.agentInstructions) options.grader.agentInstructions = options.agentInstructions;
    this.expectedOutcome = options.expectedOutcome;
    this.onResult = options.onResult;
  }

  private root(runId: string | undefined): string | undefined {
    let id = runId;
    while (id !== undefined && !this.runs.has(id)) id = this.parents.get(id);
    return id;
  }

  // The callback manager passes (chain, inputs, runId, parentRunId, tags, metadata, runType, runName).
  override handleChainStart(_chain: Serialized, inputs: ChainValues, runId: string, parentRunId?: string, _tags?: string[], metadata?: Record<string, unknown>): void {
    if (parentRunId === undefined) this.runs.set(runId, { inputs, metadata: { ...(metadata ?? {}) }, tools: [] });
    else this.parents.set(runId, parentRunId);
  }

  override handleToolStart(tool: Serialized, input: string, runId: string, parentRunId?: string, _tags?: string[], _metadata?: Record<string, unknown>, runName?: string): void {
    if (parentRunId !== undefined) this.parents.set(runId, parentRunId);
    const root = this.root(parentRunId);
    if (!root) return;
    let args: Record<string, unknown> = { input };
    try {
      const parsed = JSON.parse(input) as unknown;
      if (parsed && typeof parsed === 'object' && !Array.isArray(parsed)) args = parsed as Record<string, unknown>;
    } catch {
      // a plain string input
    }
    const name = runName ?? (tool as { name?: string }).name ?? '';
    const a: Record<string, string> = {};
    for (const [k, v] of Object.entries(args)) a[k] = str(v);
    this.runs.get(root)!.tools.push({ role: 'TOOL_CALL', toolName: name, arguments: a }, { role: 'TOOL_RESULT', toolName: name, pending: runId });
  }

  override handleToolEnd(output: unknown, runId: string, parentRunId?: string): void {
    const root = this.root(parentRunId);
    if (!root) return;
    const result = isBaseMessage(output) ? messageText(output) : str(output);
    for (const t of this.runs.get(root)!.tools as Array<Record<string, unknown>>) {
      if (t['pending'] === runId) {
        delete t['pending'];
        t['result'] = result;
      }
    }
  }

  override handleChainError(_err: Error, runId: string, parentRunId?: string): void {
    if (parentRunId === undefined) this.forget(runId);
  }

  private forget(runId: string): void {
    this.runs.delete(runId);
    for (const [k, v] of [...this.parents]) if (this.root(v) === undefined) this.parents.delete(k);
  }

  override async handleChainEnd(outputs: ChainValues, runId: string, parentRunId?: string): Promise<void> {
    if (parentRunId !== undefined) return;
    const run = this.runs.get(runId);
    if (!run) return;
    this.forget(runId);
    const { messages: replies, whole } = outputMessages(outputs);
    const tools = (run.tools as Array<Record<string, unknown>>).map(({ pending: _p, ...t }) => t);
    const messages = whole ? replies : [...inputMessages(run.inputs), ...tools, ...replies];
    const meta = run.metadata;
    const expectedOutcome = (meta['expectedOutcome'] ?? meta['expected_outcome'] ?? this.expectedOutcome) as string | undefined;
    const externalId = (meta['externalId'] ?? meta['external_id']) as string | undefined;
    try {
      const result = await this.grader.grade(messages, {
        ...(expectedOutcome !== undefined ? { expectedOutcome } : {}),
        ...(externalId !== undefined ? { externalId } : {}),
      });
      this.results.push(result);
      await this.onResult?.(result, toTurns(messages));
    } catch (err) {
      this.errors.push(err);
      if (this.raiseError) throw err;
    }
  }
}
