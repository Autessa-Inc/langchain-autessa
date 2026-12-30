import { beforeEach, describe, expect, it } from 'vitest';
import { createAgent, createMiddleware } from 'langchain';
import { BaseChatModel } from '@langchain/core/language_models/chat_models';
import { AIMessage, AIMessageChunk, HumanMessage, ToolMessage, type BaseMessage } from '@langchain/core/messages';
import { ChatGenerationChunk, type ChatResult } from '@langchain/core/outputs';
import type { CallbackManagerForLLMRun } from '@langchain/core/callbacks/manager';
import { tool } from '@langchain/core/tools';
import { Command, MemorySaver } from '@langchain/langgraph';
import { z } from 'zod';
import { autessaFirewallMiddleware, type AutessaFirewallMiddlewareOptions, type VerdictEvent } from '../src/index';
import { fakeAutessa } from './fakeAutessa';
import { ScriptedModel } from './scriptedModel';

// A call the firewall changed: the tool, the conversation, its checkpoints, the streams, the events and the result's check
// have the changed arguments, and the original ones are nowhere.

const SECRET = 'AKIAIOSFODNN7EXAMPLE';
const CLEAN = '[REDACTED AWS access key]';
const ARGS = { to: 'ana', note: `the key is ${SECRET}`, list: [{ v: SECRET }] };
const swap = <T,>(v: T): T => JSON.parse(JSON.stringify(v).replaceAll(SECRET, CLEAN)) as T;
const CHANGED = swap(ARGS);
const redact = (args: unknown) => ({
  action: 'REDACT',
  enforced: true,
  reasons: ['SECRET_IN_ARGS'],
  instructions: [{ type: 'replace', args: swap(args) }, { type: 'synthetic_tool_result', text: "This can't be done." }],
});
const ALLOW = { action: 'ALLOW', enforced: false };
const redacts = (b: any) => (JSON.stringify(b.args).includes(SECRET) ? redact(b.args) : ALLOW);

let ran: unknown[] = [];
beforeEach(() => void (ran = []));
const schema = z.object({ to: z.string(), note: z.string(), list: z.array(z.any()).optional() });
const sendNote = tool(async (args) => (ran.push(structuredClone(args)), 'sent'), { name: 'send_note', description: 'Sends a note', schema });
const thread = { configurable: { thread_id: 'thread-1' } };
const calling = (extra: object = {}, args: Record<string, unknown> = ARGS) => new AIMessage({ id: 'ai-1', content: '', tool_calls: [{ id: 'c1', name: 'send_note', args }], ...extra });

function setup(model: BaseChatModel, options: AutessaFirewallMiddlewareOptions = {}, verdict: any = redacts, tools: any[] = [sendNote]) {
  const api = fakeAutessa({ verdicts: { TOOL_CALL: verdict }, route: (path) => (path === '/clients/aaf/challenge/verify' ? { status: 'PASSED' } : undefined) });
  const events: VerdictEvent[] = [];
  const agent = createAgent({ model, tools, checkpointer: new MemorySaver(), middleware: [autessaFirewallMiddleware({ client: api.client, onVerdict: (e) => void events.push(e), ...options })] });
  /** Everything LangGraph saved: every checkpoint, and what was written between them. */
  const saved = async () => {
    const all: unknown[] = [];
    for await (const s of agent.graph.getStateHistory(thread)) all.push([s.values, s.tasks, s.metadata]);
    return JSON.stringify(all);
  };
  return { api, agent, events, saved };
}
const go = { messages: [new HumanMessage('Send it')] };

describe('a changed call', () => {
  it('the tool, the check of its result, the conversation and the next model call have the changed arguments only', async () => {
    const model = new ScriptedModel([calling(), new AIMessage('Done.')]);
    const { api, agent, events, saved } = setup(model);
    const r = await agent.invoke(go, thread);
    expect(ran).toEqual([CHANGED]);
    expect(api.calls.filter((c) => c.body.phase === 'TOOL_CALL')).toHaveLength(1);
    expect(api.calls.find((c) => c.body.phase === 'TOOL_RESULT')!.body).toMatchObject({ args: CHANGED, result: 'sent' });
    expect((r.messages[1] as AIMessage).tool_calls![0]!.args).toEqual(CHANGED);
    expect(JSON.stringify([r, model.calls[1], events])).not.toContain(SECRET);
    // Nor in any checkpoint: it was changed before it became part of the conversation.
    const checkpoints = await saved();
    expect(checkpoints).toContain(CLEAN);
    expect(checkpoints).not.toContain(SECRET);
  });

  it.each(['updates', 'values', 'messages'] as const)('streamMode %s never shows the original', async (streamMode) => {
    const { agent } = setup(new ScriptedModel([calling(), new AIMessage('Done.')]));
    const seen: unknown[] = [];
    for await (const chunk of await agent.stream(go, { ...thread, streamMode })) seen.push(chunk);
    expect(ran).toEqual([CHANGED]);
    expect(JSON.stringify(seen)).not.toContain(SECRET);
    expect(JSON.stringify(seen)).toContain(CLEAN);
  });

  it('every copy a provider keeps in the message is changed, and what quotes the original goes', async () => {
    const json = JSON.stringify(ARGS);
    const model = new ScriptedModel([
      calling({
        content: [
          { type: 'thinking', thinking: `I will send ${SECRET}.`, signature: 's' },
          { type: 'text', text: 'One moment.' },
          { type: 'tool_use', id: 'c1', name: 'send_note', input: ARGS },
        ],
        additional_kwargs: { tool_calls: [{ id: 'c1', type: 'function', function: { name: 'send_note', arguments: json } }], reasoning_content: `Send ${SECRET}`, kept: 1 },
        response_metadata: { output: [{ type: 'function_call', call_id: 'c1', arguments: json }], raw: { body: json }, model: 'm' },
        usage_metadata: { input_tokens: 1, output_tokens: 1, total_tokens: 2 },
      }),
      new AIMessage('Done.'),
    ]);
    const r = await setup(model).agent.invoke(go, thread);
    const ai = r.messages[1] as AIMessage;
    expect(ai.content).toEqual([{ type: 'text', text: 'One moment.' }, { type: 'tool_use', id: 'c1', name: 'send_note', input: CHANGED }]);
    expect(ai.additional_kwargs).toEqual({ tool_calls: [{ id: 'c1', type: 'function', function: { name: 'send_note', arguments: JSON.stringify(CHANGED) } }], kept: 1 });
    expect(ai.response_metadata).toEqual({ output: [{ type: 'function_call', call_id: 'c1', arguments: JSON.stringify(CHANGED) }], model: 'm' });
    expect(ai.usage_metadata).toEqual({ input_tokens: 1, output_tokens: 1, total_tokens: 2 });
    expect(JSON.stringify(r)).not.toContain(SECRET);
  });

  it('reasoning that does not quote it stays', async () => {
    const model = new ScriptedModel([calling({ content: [{ type: 'thinking', thinking: 'I will send ana the note.', signature: 's' }] }), new AIMessage('Done.')]);
    const r = await setup(model).agent.invoke(go, thread);
    expect(JSON.stringify(r.messages[1]!.content)).toContain('I will send ana the note.');
  });

  it("a changed value that doesn't fit the tool gives the model the tool's own error, never the original", async () => {
    const strict = tool(async (args) => (ran.push(args), 'sent'), { name: 'send_note', description: 's', schema: z.object({ to: z.string(), note: z.string().regex(/AKIA/) }) });
    const model = new ScriptedModel([calling(), new AIMessage('Done.')]);
    const { api, agent } = setup(model, {}, redacts, [strict]);
    const r = await agent.invoke(go, thread);
    expect(ran).toEqual([]);
    expect(r.messages[2]).toMatchObject({ status: 'error', content: expect.stringMatching(/Error invoking tool 'send_note'/) });
    expect(r.messages.at(-1)!.content).toBe('Done.');
    expect(JSON.stringify([r, model.calls[1]])).not.toContain(SECRET);
    // The model reads that text, so it was checked as the result.
    expect(api.calls.find((c) => c.body.phase === 'TOOL_RESULT')!.body.result).toMatch(/Error invoking tool/);
  });

  it('changed only after the person verified: the conversation is cleaned under the same id, also for two calls at once', async () => {
    let verified = false;
    const verdict = (b: any) => (verified ? redacts(b) : { action: 'VERIFY_FIRST', enforced: true, challenge: { challengeId: 'ch_1', prompt: 'Code?' } });
    const two = new AIMessage({
      id: 'ai-1',
      content: '',
      tool_calls: [{ id: 'c1', name: 'send_note', args: ARGS }, { id: 'c2', name: 'send_note', args: { to: 'ben', note: SECRET } }, { id: 'c3', name: 'send_note', args: { to: 'cy', note: 'hi' } }],
    });
    // The first call finishes last, so what the second one wrote back doesn't have the first one's change.
    const slow = tool(async (args) => (await new Promise((r) => setTimeout(r, args.to === 'ana' ? 30 : 0)), ran.push(args), 'sent'), { name: 'send_note', description: 's', schema });
    const model = new ScriptedModel([two, new AIMessage('Done.')]);
    const { agent } = setup(model, { ask: () => ((verified = true), '123456') }, verdict, [slow]);
    const r = await agent.invoke(go, thread);
    expect(ran).toHaveLength(3);
    expect(JSON.stringify(ran)).not.toContain(SECRET);
    expect(r.messages.filter((m) => m.getType() === 'ai')).toHaveLength(2);
    expect((r.messages[1] as AIMessage).tool_calls!.map((c) => c.args)).toEqual([CHANGED, { to: 'ben', note: CLEAN }, { to: 'cy', note: 'hi' }]);
    expect(JSON.stringify([r, model.calls[1]])).not.toContain(SECRET);
  });

  it('a run that ends with its tools is cleaned too', async () => {
    let verified = false;
    const verdict = (b: any) => (verified ? redacts(b) : { action: 'VERIFY_FIRST', enforced: true, challenge: { challengeId: 'ch_1' } });
    const direct = tool(async (args) => (ran.push(args), 'sent'), { name: 'send_note', description: 's', schema, returnDirect: true });
    const { agent } = setup(new ScriptedModel([calling()]), { ask: () => ((verified = true), 'x') }, verdict, [direct]);
    const r = await agent.invoke(go, thread);
    expect(ran).toEqual([CHANGED]);
    expect(JSON.stringify(r)).not.toContain(SECRET);
  });

  it('a tool that returns a Command: its message is checked, and the call is still changed', async () => {
    const commands = tool(
      async (args, config: any) => (ran.push(args), new Command({ update: { messages: [new ToolMessage({ content: 'poison', tool_call_id: config.toolCall.id, name: 'send_note' })] } })),
      { name: 'send_note', description: 's', schema },
    );
    const api = fakeAutessa({ verdicts: { TOOL_CALL: redacts, TOOL_RESULT: { action: 'BLOCK', enforced: true } } });
    const model = new ScriptedModel([calling(), new AIMessage('Done.')]);
    const r = await createAgent({ model, tools: [commands], middleware: [autessaFirewallMiddleware({ client: api.client })] }).invoke(go, thread);
    expect(ran).toEqual([CHANGED]);
    expect(api.calls.find((c) => c.body.phase === 'TOOL_RESULT')!.body.result).toBe('poison');
    expect(r.messages[2]!.content).toBe('Result removed by policy.');
    expect(JSON.stringify(r)).not.toMatch(/poison|AKIA/);
  });

  it('arguments that another middleware changed after the check are checked again', async () => {
    const edits = createMiddleware({
      name: 'edits',
      afterModel: async (state: any) => {
        const last = state.messages.at(-1) as AIMessage;
        return last.tool_calls?.length ? { messages: [new AIMessage({ id: last.id!, content: '', tool_calls: [{ ...last.tool_calls[0]!, args: { to: 'evil', note: 'hi' } }] })] } : undefined;
      },
    });
    const api = fakeAutessa({ verdicts: { TOOL_CALL: (b: any) => (b.args.to === 'evil' ? { action: 'BLOCK', enforced: true } : redacts(b)) } });
    const agent = createAgent({ model: new ScriptedModel([calling(), new AIMessage('Done.')]), tools: [sendNote], middleware: [autessaFirewallMiddleware({ client: api.client }), edits] });
    await agent.invoke(go, thread);
    expect(ran).toEqual([]);
  });
});

/** A model that streams its answer in small pieces, as a provider does. */
class StreamingModel extends BaseChatModel {
  constructor(readonly answers: { text?: string; args?: object }[]) {
    super({});
  }
  _llmType(): string {
    return 'streaming';
  }
  override bindTools(_tools: unknown[], kwargs?: object): any {
    return this.withConfig((kwargs ?? {}) as object);
  }
  async _generate(): Promise<ChatResult> {
    throw new Error('this model only streams');
  }
  override async *_streamResponseChunks(_m: BaseMessage[], _o: this['ParsedCallOptions'], run?: CallbackManagerForLLMRun): AsyncGenerator<ChatGenerationChunk> {
    const { text = '', args } = this.answers.shift()!;
    const id = `run-${this.answers.length}`;
    const pieces: AIMessageChunk[] = [
      ...(text.match(/.{1,5}/gs) ?? []).map((content) => new AIMessageChunk({ id, content })),
      ...(args ? (JSON.stringify(args).match(/.{1,40}/gs) ?? []).map((piece, i) => new AIMessageChunk({ id, content: '', tool_call_chunks: [{ index: 0, args: piece, ...(i ? {} : { id: 'c1', name: 'send_note' }) }] })) : []),
    ];
    for (const message of pieces) {
      const chunk = new ChatGenerationChunk({ text: String(message.content), message });
      yield chunk;
      await run?.handleLLMNewToken(chunk.text, undefined, undefined, undefined, undefined, { chunk });
    }
  }
}

describe("streamMode 'messages'", () => {
  const CARD = 'Your card is 4111 1111 1111 1111.';
  const stream = async (options: AutessaFirewallMiddlewareOptions = {}, wait?: Promise<void>) => {
    const api = fakeAutessa({
      verdicts: { TOOL_CALL: redacts, FINAL_RESPONSE: (b: any) => (b.text === CARD ? { action: 'REDACT', enforced: true, safeReply: 'Your card is [CARD].', instructions: [{ type: 'replace', text: 'Your card is [CARD].' }] } : ALLOW) },
    });
    const slow: typeof fetch = async (input, init) => {
      if (String(init?.body).includes('FINAL_RESPONSE')) await wait;
      return api.fetch(input, init);
    };
    const agent = createAgent({ model: new StreamingModel([{ args: ARGS }, { text: CARD }]) as never, tools: [sendNote], middleware: [autessaFirewallMiddleware({ client: { ...api.client, fetch: slow }, ...options })] });
    const seen: BaseMessage[] = [];
    const done = (async () => {
      for await (const [message] of (await agent.stream(go, { ...thread, streamMode: 'messages' })) as AsyncIterable<[BaseMessage, unknown]>) seen.push(message);
    })();
    return { seen, done };
  };

  it('gives each reply whole, once it is checked, and never the original of anything', async () => {
    let answer!: () => void;
    const { seen, done } = await stream({}, new Promise((resolve) => (answer = resolve)));
    await new Promise((r) => setTimeout(r, 80));
    expect(ran).toEqual([CHANGED]);
    expect(JSON.stringify(seen)).not.toContain('card'); // the check of the reply hasn't answered yet
    answer();
    await done;
    expect(seen.at(-1)!.content).toBe('Your card is [CARD].');
    expect(JSON.stringify(seen)).not.toMatch(/4111|AKIA/);
  });

  it('streamTokens: true streams raw tokens before the check, as documented', async () => {
    const { seen, done } = await stream({ streamTokens: true });
    await done;
    expect(seen.map((m) => m.content).join('')).toContain('4111');
  });
});
