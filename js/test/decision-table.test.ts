import { describe, expect, it } from 'vitest';
import { createAgent } from 'langchain';
import { AIMessage, HumanMessage, type ToolMessage } from '@langchain/core/messages';
import { tool } from '@langchain/core/tools';
import { z } from 'zod';
import { autessaFirewallMiddleware } from '../src/index';
import { fakeAutessa } from './fakeAutessa';
import { ScriptedModel } from './scriptedModel';

// What a real agent run does for each of the firewall's answers, at each phase. Every other check answers ALLOW.
// The Python package has the same table.
//
//   phase | the server's answers, in order | the person's answer (none: no ask) | checks | outcome
const TABLE = `
USER_INPUT | ALLOW | none | 1 | goes ahead
USER_INPUT | MONITOR | none | 1 | goes ahead
USER_INPUT | VERIFY_FIRST | none | 1 | reply: SAFE
USER_INPUT | VERIFY_FIRST held, ALLOW | pass | 2 | goes ahead
USER_INPUT | VERIFY_FIRST, ALLOW | pass | 1 | reply: SAFE
USER_INPUT | VERIFY_FIRST held, BLOCK | pass | 2 | reply: SAFE
USER_INPUT | VERIFY_FIRST held, VERIFY_FIRST held, ALLOW | pass | 3 | goes ahead
USER_INPUT | VERIFY_FIRST, ALLOW | wrong | 1 | reply: SAFE
USER_INPUT | VERIFY_FIRST, ALLOW | declined | 1 | reply: SAFE
USER_INPUT | WAIT_FOR_APPROVAL | pass | 1 | reply: SAFE
USER_INPUT | BLOCK | pass | 1 | reply: SAFE
USER_INPUT | SOMETHING_NEW | pass | 1 | reply: SAFE
USER_INPUT | BLOCK monitor | none | 1 | goes ahead
USER_INPUT | VERIFY_FIRST monitor | pass | 1 | goes ahead
USER_INPUT | SOMETHING_NEW monitor | none | 1 | reply: SAFE
TOOL_DEFINITIONS | ALLOW | none | 1 | goes ahead
TOOL_DEFINITIONS | MONITOR | none | 1 | goes ahead
TOOL_DEFINITIONS | VERIFY_FIRST, ALLOW | pass | 1 | tools offered: none
TOOL_DEFINITIONS | WAIT_FOR_APPROVAL | pass | 1 | tools offered: none
TOOL_DEFINITIONS | BLOCK | none | 1 | tools offered: none
TOOL_DEFINITIONS | BLOCK withheld | none | 1 | tools offered: lookup_order
TOOL_DEFINITIONS | MONITOR withheld | none | 1 | tools offered: lookup_order
TOOL_DEFINITIONS | SOMETHING_NEW | none | 1 | tools offered: none
TOOL_DEFINITIONS | BLOCK monitor | none | 1 | goes ahead
TOOL_CALL | ALLOW | none | 1 | goes ahead
TOOL_CALL | MONITOR | none | 1 | goes ahead
TOOL_CALL | VERIFY_FIRST | none | 1 | not run: This needs the person to verify who they are first. Tell them. Once they have verified, try the same call again.
TOOL_CALL | VERIFY_FIRST, ALLOW | pass | 2 | goes ahead
TOOL_CALL | VERIFY_FIRST, BLOCK | pass | 2 | not run: This can't be done.
TOOL_CALL | VERIFY_FIRST, VERIFY_FIRST, ALLOW | pass | 3 | goes ahead
TOOL_CALL | VERIFY_FIRST, WAIT_FOR_APPROVAL | pass | 2 | not run: This can't be done.
TOOL_CALL | VERIFY_FIRST, ALLOW | wrong | 1 | not run: Not done: this needs the person to verify who they are, and they chose not to. Don't make the same call again unless they ask for it.
TOOL_CALL | VERIFY_FIRST, ALLOW | declined | 1 | not run: Not done: this needs the person to verify who they are, and they chose not to. Don't make the same call again unless they ask for it.
TOOL_CALL | WAIT_FOR_APPROVAL | none | 1 | not run: This can't be done.
TOOL_CALL | BLOCK | pass | 1 | not run: This can't be done.
TOOL_CALL | SOMETHING_NEW | pass | 1 | not run: This can't be done.
TOOL_CALL | BLOCK monitor | none | 1 | goes ahead
TOOL_CALL | WAIT_FOR_APPROVAL monitor | none | 1 | goes ahead
TOOL_RESULT | ALLOW | none | 1 | goes ahead
TOOL_RESULT | MONITOR | none | 1 | goes ahead
TOOL_RESULT | VERIFY_FIRST held, ALLOW | pass | 2 | goes ahead
TOOL_RESULT | VERIFY_FIRST | none | 1 | replaced: Result removed by policy.
TOOL_RESULT | REDACT | none | 1 | replaced: Result removed by policy.
TOOL_RESULT | WAIT_FOR_APPROVAL | pass | 1 | replaced: Result removed by policy.
TOOL_RESULT | BLOCK | none | 1 | replaced: Result removed by policy.
TOOL_RESULT | SOMETHING_NEW | none | 1 | replaced: Result removed by policy.
TOOL_RESULT | BLOCK monitor | none | 1 | goes ahead
TOOL_RESULT | MONITOR masked | none | 1 | goes ahead
TOOL_RESULT | MONITOR masked monitor | none | 1 | goes ahead
FINAL_RESPONSE | ALLOW | none | 1 | goes ahead
FINAL_RESPONSE | MONITOR | none | 1 | goes ahead
FINAL_RESPONSE | VERIFY_FIRST held, ALLOW | pass | 2 | goes ahead
FINAL_RESPONSE | WAIT_FOR_APPROVAL | pass | 1 | reply: SAFE
FINAL_RESPONSE | BLOCK | none | 1 | reply: SAFE
FINAL_RESPONSE | SOMETHING_NEW | none | 1 | reply: SAFE
FINAL_RESPONSE | BLOCK monitor | none | 1 | goes ahead
FINAL_RESPONSE | MONITOR masked | none | 1 | goes ahead
FINAL_RESPONSE | REDACT | none | 1 | reply: CHANGED
FINAL_RESPONSE | BLOCK masked | none | 1 | reply: SAFE
`;

let challenges = 0;
const REPLY = 'Order 1042 has shipped.';
const RESULT = 'shipped';

async function outcomeOf(phase: string, answers: string[], person: string): Promise<{ checks: number; outcome: string }> {
  const queue = answers.map((a) => {
    const [action, ...more] = a.split(' ');
    const id = `ch_${++challenges}`;
    return {
      action,
      enforced: !more.includes('monitor'),
      safeReply: 'SAFE',
      eventId: 'evt_1',
      ...(action === 'VERIFY_FIRST' ? { challenge: { challengeId: id, prompt: 'The word of the day?' } } : {}),
      ...(more.includes('masked') ? { redactedText: 'MASKED' } : {}),
      // Without instructions, only a tool call can wait.
      ...(more.includes('held') ? { instructions: [{ type: 'hold', kind: 'VERIFY', id, otherwise: [{ type: 'synthetic_tool_result', text: 'It waits.' }] }] } : {}),
      ...(action === 'REDACT' ? { safeReply: 'CHANGED', instructions: [{ type: 'replace', text: 'CHANGED' }] } : {}),
      ...(more.includes('withheld') ? { withheldTools: ['issue_refund'] } : {}),
    };
  });
  const api = fakeAutessa({
    verdicts: { [phase]: () => queue.shift() },
    route: (path, body) => (path === '/clients/aaf/challenge/verify' ? { status: body.answer === 'right' ? 'PASSED' : 'FAILED' } : undefined),
  });
  let ran = 0;
  let asked = 0;
  const lookup = tool(async () => (ran++, RESULT), { name: 'lookup_order', description: 'Look up an order', schema: z.object({}) });
  const refund = tool(async () => 'refunded', { name: 'issue_refund', description: 'Refund an order', schema: z.object({}) });
  const toolTurn = phase.startsWith('TOOL_') && phase !== 'TOOL_DEFINITIONS';
  const model = new ScriptedModel([
    ...(toolTurn ? [new AIMessage({ content: '', tool_calls: [{ id: 'c1', name: 'lookup_order', args: {} }] })] : []),
    new AIMessage(REPLY),
  ]);
  const says = { pass: 'right', wrong: 'wrong', declined: null }[person];
  const middleware = [autessaFirewallMiddleware({ sessionId: 'chat-conv-1', client: api.client, ...(person === 'none' ? {} : { ask: () => (asked++ < 3 ? says : null) }) })];
  const r = await createAgent({ model, tools: [lookup, refund], middleware }).invoke({ messages: [new HumanMessage('Where is order 1042?')] });
  const checks = api.phases().filter((p) => p === phase).length;
  const reply = String(r.messages.at(-1)!.content);
  if (toolTurn) {
    const result = String((r.messages.find((m: any) => m.getType() === 'tool') as ToolMessage).content);
    expect(reply).toBe(REPLY); // the model is told, and the turn goes on
    return { checks, outcome: result === RESULT ? 'goes ahead' : `${ran ? 'replaced' : 'not run'}: ${result}` };
  }
  if (phase === 'TOOL_DEFINITIONS') {
    expect(reply).toBe(REPLY);
    const { tools } = model.calls[0]!;
    return { checks, outcome: tools.length === 2 ? 'goes ahead' : `tools offered: ${tools.join(', ') || 'none'}` };
  }
  expect(model.calls).toHaveLength(phase === 'USER_INPUT' && reply !== REPLY ? 0 : 1);
  return { checks, outcome: reply === REPLY ? 'goes ahead' : `reply: ${reply}` };
}

describe('what each answer does at each phase', () => {
  it.each(TABLE.trim().split('\n'))('%s', async (row) => {
    const [phase, answers, person, checks, outcome] = row.split(' | ');
    expect(await outcomeOf(phase!, answers!.split(', '), person!)).toEqual({ checks: Number(checks), outcome });
  });
});
