import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { createAgent } from 'langchain';
import { AIMessage, HumanMessage, type ToolMessage } from '@langchain/core/messages';
import { tool } from '@langchain/core/tools';
import { Command, interrupt, MemorySaver } from '@langchain/langgraph';
import { z } from 'zod';
import { autessaFirewallMiddleware, type ChallengeEvent, type OnChallenge, type VerdictEvent } from '../src/index';
import { fakeAutessa } from './fakeAutessa';
import { ScriptedModel } from './scriptedModel';

// Waiting for a person: onChallenge (the person verifies, then the same step is checked again) and approvals (the
// same call runs once it is approved). decision-table.test.ts has what each answer does.

const ANSWER = 'lantern-7731';
const PROMPT = 'Please enter the word of the day.';
const PENDING = "This is waiting for approval. Try the same call again once it's approved.";
const VERIFY = '/clients/aaf/challenge/verify';
const allow = { action: 'ALLOW', enforced: true };
const challenge = (id: string) => ({ action: 'CHALLENGE', enforced: true, challenge: { challengeId: id, methods: ['WORD_OF_DAY'], prompt: PROMPT } });

/** A fake API that challenges `phase` until ANSWER is verified. `verify` replaces the verify answer. */
function api(phase: string, verify?: () => unknown) {
  let verified = false;
  let n = 0;
  return fakeAutessa({
    verdicts: { [phase]: () => (verified ? allow : challenge(`ch-${++n}`)) },
    route: (path, body) => {
      if (path !== VERIFY) return undefined;
      if (verify) return verify();
      verified ||= body.answer === ANSWER;
      return { status: verified ? 'PASSED' : 'FAILED' };
    },
  });
}

let ran: string[] = [];
const toolNamed = (name: string) => tool(async () => (ran.push(name), 'done'), { name, description: name, schema: z.object({}) });
const refund = toolNamed('issue_refund');
const calls = (...names: string[]) => new AIMessage({ content: '', tool_calls: names.map((name, i) => ({ id: `c${i}`, name, args: {} })) });
const contents = (messages: { content: unknown }[]) => JSON.stringify(messages.map((m) => m.content));
const toolResults = (r: { messages: any[] }) => r.messages.filter((m) => m.getType() === 'tool').map((m: ToolMessage) => m.content);
const agentWith = (a: ReturnType<typeof fakeAutessa>, model: ScriptedModel, onChallenge?: OnChallenge, options: object = {}) =>
  createAgent({
    model,
    tools: [refund, toolNamed('close_account')],
    checkpointer: new MemorySaver(),
    middleware: [autessaFirewallMiddleware({ client: a.client, subjectId: 'ana', inspectToolDefinitions: false, ...(onChallenge ? { onChallenge } : {}), ...options })],
  });
const thread = { configurable: { thread_id: 'thread-1' } };

let warn: ReturnType<typeof vi.spyOn>;
beforeEach(() => {
  ran = [];
  warn = vi.spyOn(console, 'warn').mockImplementation(() => {});
});
afterEach(() => warn.mockRestore());

describe('onChallenge', () => {
  it.each(['USER_INPUT', 'TOOL_CALL'] as const)('%s: the answer goes to verify only, and the same step is checked again', async (phase) => {
    const a = api(phase);
    const asked: ChallengeEvent[] = [];
    const events: VerdictEvent[] = [];
    const model = new ScriptedModel([calls('issue_refund'), new AIMessage('Refunded.')]);
    const r = await agentWith(a, model, async (e) => (asked.push(e), ANSWER), { onVerdict: (e: VerdictEvent) => void events.push(e) }).invoke({ messages: [new HumanMessage('Refund order 1042')] }, thread);

    expect(r.messages.at(-1)!.content).toBe('Refunded.');
    expect(ran).toEqual(['issue_refund']);
    expect(asked).toHaveLength(1);
    expect(asked[0]).toMatchObject({ phase, sessionId: 'thread-1', challengeId: 'ch-1', prompt: PROMPT, methods: ['WORD_OF_DAY'], ...(phase === 'TOOL_CALL' ? { toolName: 'issue_refund' } : {}) });
    expect(a.calls.filter((c) => c.path === VERIFY).map((c) => c.body)).toEqual([{ challengeId: 'ch-1', answer: ANSWER }]);
    const [first, second] = a.calls.filter((c) => c.body.phase === phase);
    expect(second!.body).toEqual(first!.body);
    expect(contents(model.calls.flatMap((c) => c.messages)) + contents(r.messages)).not.toContain(ANSWER);
    expect(JSON.stringify(a.calls.filter((c) => c.path !== VERIFY)) + JSON.stringify(events)).not.toContain(ANSWER);
  });

  it.each([
    ['a lock', () => ({ status: 'LOCKED' })],
    ['a phone approval not given yet', () => ({ status: 'PENDING' })],
    ['an outage', () => new Response('{"errors":["unavailable"]}', { status: 503 })],
    ['a challenge that ended', () => new Response('{"errors":["gone"]}', { status: 404 })],
  ])('%s is no pass: the step is stopped, even with failOpen, and the answer is not logged', async (_what, verify) => {
    const a = api('TOOL_CALL', verify);
    const r = await agentWith(a, new ScriptedModel([calls('issue_refund'), new AIMessage('Sorry.')]), () => ANSWER, { failOpen: true }).invoke({ messages: [new HumanMessage('Refund')] }, thread);
    expect(ran).toEqual([]);
    expect(toolResults(r)).toEqual(["This can't be done."]);
    expect(a.phases().filter((p) => p === 'TOOL_CALL')).toHaveLength(1);
    expect(JSON.stringify(warn.mock.calls)).not.toContain(ANSWER);
  });

  it.each(['USER_INPUT', 'TOOL_CALL'])('%s: a pass is not enough when the second check can not be made, even with failOpen', async (phase) => {
    let checks = 0;
    const a = fakeAutessa({
      route: (path, body) => {
        if (path === VERIFY) return { status: 'PASSED' };
        if (body.phase !== phase) return undefined;
        return ++checks === 1 ? challenge('ch-1') : new Response('{"errors":["unavailable"]}', { status: 503 });
      },
    });
    const model = new ScriptedModel([calls('issue_refund'), new AIMessage('Sorry.')]);
    const r = await agentWith(a, model, () => ANSWER, { failOpen: true }).invoke({ messages: [new HumanMessage('Refund')] }, thread);
    expect(a.calls.filter((c) => c.path === VERIFY)).toHaveLength(1);
    expect(checks).toBeGreaterThan(1);
    expect(ran).toEqual([]);
    if (phase === 'USER_INPUT') {
      expect(model.calls).toHaveLength(0);
      expect(r.messages.map((m) => m.content)).toEqual(['[message removed by policy]', "Sorry, I can't help with that."]);
    } else expect(toolResults(r)).toEqual(["This can't be done."]);
  });

  it("the hook's own error fails the run", async () => {
    const agent = agentWith(api('USER_INPUT'), new ScriptedModel([]), () => Promise.reject(new Error('no input')), { failOpen: true });
    await expect(agent.invoke({ messages: [new HumanMessage('Refund')] }, thread)).rejects.toThrow('no input');
  });

  it('asks for one tool call at a time', async () => {
    let open = 0;
    let most = 0;
    let n = 0;
    const a = fakeAutessa({
      verdicts: { TOOL_CALL: () => (n++ < 2 ? challenge(`ch-${n}`) : allow) },
      route: (path) => (path === VERIFY ? { status: 'PASSED' } : undefined),
    });
    const ask = async () => {
      most = Math.max(most, ++open);
      await new Promise((done) => setTimeout(done, 20));
      open--;
      return ANSWER;
    };
    await agentWith(a, new ScriptedModel([calls('issue_refund', 'close_account'), new AIMessage('Done.')]), ask).invoke({ messages: [new HumanMessage('Do both')] }, thread);
    expect(ran.sort()).toEqual(['close_account', 'issue_refund']);
    expect(most).toBe(1);
  });

  it('can ask with a LangGraph interrupt: the run waits, and goes on with the answer', async () => {
    const a = api('TOOL_CALL');
    const model = new ScriptedModel([calls('issue_refund'), new AIMessage('Refunded.')]);
    const agent = agentWith(a, model, (e) => interrupt({ prompt: e.prompt }) as string);
    const paused: any = await agent.invoke({ messages: [new HumanMessage('Refund order 1042')] }, thread);
    expect(paused.__interrupt__[0].value).toEqual({ prompt: PROMPT });
    expect(ran).toEqual([]);
    const r: any = await agent.invoke(new Command({ resume: ANSWER }), thread);
    expect(ran).toEqual(['issue_refund']);
    expect(r.messages.at(-1).content).toBe('Refunded.');
    expect(contents(r.messages)).not.toContain(ANSWER);
  });
});

describe('approval', () => {
  it('the model is told the call is waiting, and the same call runs once it is approved', async () => {
    let approved = false;
    const a = fakeAutessa({ verdicts: { TOOL_CALL: () => (approved ? allow : { action: 'REQUIRE_APPROVAL', enforced: true, eventId: 'evt_1' }) } });
    const model = new ScriptedModel([calls('issue_refund'), new AIMessage('It is waiting for approval.'), calls('issue_refund'), new AIMessage('Refunded.')]);
    const agent = agentWith(a, model);
    const first = await agent.invoke({ messages: [new HumanMessage('Refund order 1042')] }, thread);
    expect(toolResults(first)).toEqual([PENDING]);
    expect(ran).toEqual([]);
    approved = true;
    const second = await agent.invoke({ messages: [new HumanMessage('Try again')] }, thread);
    expect(ran).toEqual(['issue_refund']);
    expect(toolResults(second)).toEqual([PENDING, 'done']);
    const sent = a.calls.filter((c) => c.body.phase === 'TOOL_CALL').map((c) => c.body);
    expect(sent[1]).toEqual(sent[0]);
  });
});
