import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { createAgent } from 'langchain';
import { AIMessage, HumanMessage } from '@langchain/core/messages';
import { AutessaAgent, AutessaToolkit, MissingSessionError, autessaFirewallMiddleware } from '../src/index';
import { resetMissingSessionWarning } from '../src/session';
import { fakeAutessa } from './fakeAutessa';
import { ScriptedModel } from './scriptedModel';

const inspects = (api: ReturnType<typeof fakeAutessa>) => api.calls.filter((c) => c.path === '/clients/aaf/inspect');
const state = (text = 'hi', id?: string) => ({ messages: [new HumanMessage({ content: text, ...(id ? { id } : {}) })] });

let warn: ReturnType<typeof vi.spyOn>;
beforeEach(() => {
  resetMissingSessionWarning();
  warn = vi.spyOn(console, 'warn').mockImplementation(() => {});
});
afterEach(() => warn.mockRestore());

describe('middleware without a conversation id', () => {
  it('refuses before any request', async () => {
    const api = fakeAutessa();
    const mw = autessaFirewallMiddleware({ client: api.client, inspectToolDefinitions: false });
    await expect((mw as any).beforeModel.hook(state(), {})).rejects.toThrow(MissingSessionError);
    await expect((mw as any).beforeModel.hook(state(), {})).rejects.toThrow(/sessionId: .*thread_id.*missingSession: 'per_call'/);
    expect(api.calls).toEqual([]);
  });

  it('is not turned into an allow by failOpen', async () => {
    const api = fakeAutessa();
    const mw = autessaFirewallMiddleware({ client: api.client, failOpen: true });
    const err = await (mw as any).beforeModel.hook(state(), {}).catch((e: unknown) => e);
    expect(err).toBeInstanceOf(TypeError);
    expect(api.calls).toEqual([]);
  });

  it('per_call gives each call its own id and warns once', async () => {
    const api = fakeAutessa();
    const mw = autessaFirewallMiddleware({ client: api.client, missingSession: 'per_call', inspectToolDefinitions: false });
    await (mw as any).beforeModel.hook(state(), {});
    await (mw as any).beforeModel.hook(state(), {});
    const ids = inspects(api).map((c) => c.body.sessionId);
    expect(ids).toHaveLength(2);
    expect(ids[0]).not.toBe(ids[1]);
    expect(warn).toHaveBeenCalledTimes(1);
  });

  it('uses an explicit id, a callable and the thread id as before', async () => {
    const api = fakeAutessa();
    await (autessaFirewallMiddleware({ client: api.client, sessionId: 'mine' }) as any).beforeModel.hook(state(), {});
    await (autessaFirewallMiddleware({ client: api.client, sessionId: () => 'from-callable' }) as any).beforeModel.hook(state(), {});
    await (autessaFirewallMiddleware({ client: api.client }) as any).beforeModel.hook(state(), { configurable: { thread_id: 'thread-1' } });
    expect(inspects(api).map((c) => c.body.sessionId)).toEqual(['mine', 'from-callable', 'thread-1']);
  });

  it('a real agent run without a thread id is refused by default, even though its messages have ids', async () => {
    const api = fakeAutessa();
    const mw = autessaFirewallMiddleware({ client: api.client });
    const agent = createAgent({ model: new ScriptedModel([new AIMessage('a')]), tools: [], middleware: [mw] });
    await expect(agent.invoke(state('hi', 'm-1'))).rejects.toThrow(MissingSessionError);
    expect(api.calls).toEqual([]);
  });

  it('per_call lets a real agent run proceed, and the hooks of one run share an id', async () => {
    const api = fakeAutessa();
    const mw = autessaFirewallMiddleware({ client: api.client, missingSession: 'per_call' });
    const agent = createAgent({ model: new ScriptedModel([new AIMessage('a'), new AIMessage('b')]), tools: [], middleware: [mw] });
    await agent.invoke(state('hi'));
    const first = new Set(inspects(api).map((c) => c.body.sessionId));
    expect(inspects(api).length).toBeGreaterThan(1);
    expect(first.size).toBe(1);
    await agent.invoke(state('hi again'));
    expect(new Set(inspects(api).map((c) => c.body.sessionId)).size).toBe(2);
  });

  it('two concurrent conversations through one instance never share an id', async () => {
    const api = fakeAutessa();
    const mw = autessaFirewallMiddleware({ client: api.client, missingSession: 'per_call', inspectToolDefinitions: false });
    const agent = createAgent({ model: new ScriptedModel(Array.from({ length: 8 }, (_, i) => new AIMessage(String(i)))), tools: [], middleware: [mw] });
    await Promise.all(Array.from({ length: 8 }, (_, i) => agent.invoke(state(`chat ${i}`, `first-${i}`))));
    const ids = inspects(api).filter((c) => c.body.phase === 'USER_INPUT').map((c) => c.body.sessionId);
    expect(ids).toHaveLength(8);
    expect(new Set(ids).size).toBe(8);
  });

  it('rejects another value at construction', () => {
    expect(() => autessaFirewallMiddleware({ missingSession: 'share' as never })).toThrow(/missingSession/);
  });
});

describe('AutessaAgent without a conversation id', () => {
  const routes = () => {
    let n = 0;
    return fakeAutessa({
      route: (path) => {
        if (path === '/clients/agents/execute-create') return { conversationId: `conv-${++n}` };
        if (path === '/clients/agents/execute') return { output: [{ outputType: 'TEXT', content: 'ok' }] };
        return undefined;
      },
    });
  };

  it('refuses and sends nothing', async () => {
    const api = routes();
    await expect(new AutessaAgent({ agentId: 'agt_1', client: api.client }).invoke('hello')).rejects.toThrow(MissingSessionError);
    expect(api.calls).toEqual([]);
  });

  it('per_call starts a new conversation each time and warns once', async () => {
    const api = routes();
    const agent = new AutessaAgent({ agentId: 'agt_1', client: api.client, missingSession: 'per_call' });
    await agent.invoke('one');
    await agent.invoke('two');
    const creates = api.calls.filter((c) => c.path === '/clients/agents/execute-create');
    expect(creates).toHaveLength(2);
    expect(warn).toHaveBeenCalledTimes(1);
  });

  it('rejects another value at construction', () => {
    expect(() => new AutessaAgent({ agentId: 'agt_1', missingSession: 'share' as never })).toThrow(/missingSession/);
  });
});

describe('AutessaToolkit without a conversation id', () => {
  const tools = [{ name: 'drive_search', description: 'Search Drive', inputSchema: { type: 'object', properties: {} }, source: 'BUILTIN' }];

  it('checks the definitions under a fresh id when none is given', async () => {
    const api = fakeAutessa({ tools });
    await AutessaToolkit.fromApi({ client: api.client });
    await AutessaToolkit.fromApi({ client: api.client });
    const ids = inspects(api).map((c) => c.body.sessionId);
    expect(ids).toHaveLength(2);
    expect(ids[0]).toBeTruthy();
    expect(ids[0]).not.toBe(ids[1]);
  });

  it('uses the given sessionId', async () => {
    const api = fakeAutessa({ tools });
    await AutessaToolkit.fromApi({ client: api.client, sessionId: 'conv-9' });
    expect(inspects(api).map((c) => c.body.sessionId)).toEqual(['conv-9']);
  });
});
