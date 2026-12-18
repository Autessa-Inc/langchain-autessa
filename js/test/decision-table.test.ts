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
//   phase | the server's answers, in order | the person's answer to a challenge (none: no onChallenge) | checks | outcome
const TABLE = `
USER_INPUT | ALLOW | none | 1 | goes ahead
USER_INPUT | FLAG | none | 1 | goes ahead
USER_INPUT | CHALLENGE | none | 1 | reply: SAFE
USER_INPUT | CHALLENGE, ALLOW | pass | 2 | goes ahead
USER_INPUT | CHALLENGE, BLOCK | pass | 2 | reply: SAFE
USER_INPUT | CHALLENGE, CHALLENGE, ALLOW | pass | 2 | reply: SAFE
USER_INPUT | CHALLENGE, ALLOW | wrong | 1 | reply: SAFE
USER_INPUT | CHALLENGE, ALLOW | declined | 1 | reply: SAFE
USER_INPUT | REQUIRE_APPROVAL | pass | 1 | reply: SAFE
USER_INPUT | BLOCK | pass | 1 | reply: SAFE
USER_INPUT | SOMETHING_NEW | pass | 1 | reply: SAFE
USER_INPUT | BLOCK monitor | none | 1 | goes ahead
USER_INPUT | CHALLENGE monitor | pass | 1 | goes ahead
USER_INPUT | SOMETHING_NEW monitor | none | 1 | goes ahead
TOOL_DEFINITIONS | ALLOW | none | 1 | goes ahead
TOOL_DEFINITIONS | FLAG | none | 1 | goes ahead
TOOL_DEFINITIONS | CHALLENGE, ALLOW | pass | 1 | tools offered: none
TOOL_DEFINITIONS | REQUIRE_APPROVAL | pass | 1 | tools offered: none
TOOL_DEFINITIONS | BLOCK | none | 1 | tools offered: none
TOOL_DEFINITIONS | BLOCK withheld | none | 1 | tools offered: lookup_order
TOOL_DEFINITIONS | FLAG withheld | none | 1 | tools offered: lookup_order
TOOL_DEFINITIONS | SOMETHING_NEW | none | 1 | tools offered: none
TOOL_DEFINITIONS | BLOCK monitor | none | 1 | goes ahead
TOOL_CALL | ALLOW | none | 1 | goes ahead
TOOL_CALL | FLAG | none | 1 | goes ahead
TOOL_CALL | CHALLENGE | none | 1 | not run: This can't be done.
TOOL_CALL | CHALLENGE, ALLOW | pass | 2 | goes ahead
TOOL_CALL | CHALLENGE, BLOCK | pass | 2 | not run: This can't be done.
TOOL_CALL | CHALLENGE, CHALLENGE, ALLOW | pass | 2 | not run: This can't be done.
TOOL_CALL | CHALLENGE, REQUIRE_APPROVAL | pass | 2 | not run: This is waiting for approval. Try the same call again once it's approved.
TOOL_CALL | CHALLENGE, ALLOW | wrong | 1 | not run: This can't be done.
TOOL_CALL | CHALLENGE, ALLOW | declined | 1 | not run: This can't be done.
TOOL_CALL | REQUIRE_APPROVAL | none | 1 | not run: This is waiting for approval. Try the same call again once it's approved.
TOOL_CALL | BLOCK | pass | 1 | not run: This can't be done.
TOOL_CALL | SOMETHING_NEW | pass | 1 | not run: This can't be done.
TOOL_CALL | BLOCK monitor | none | 1 | goes ahead
TOOL_CALL | REQUIRE_APPROVAL monitor | none | 1 | goes ahead
TOOL_RESULT | ALLOW | none | 1 | goes ahead
TOOL_RESULT | FLAG | none | 1 | goes ahead
TOOL_RESULT | CHALLENGE, ALLOW | pass | 1 | replaced: Result removed by policy.
TOOL_RESULT | REQUIRE_APPROVAL | pass | 1 | replaced: Result removed by policy.
TOOL_RESULT | BLOCK | none | 1 | replaced: Result removed by policy.
TOOL_RESULT | SOMETHING_NEW | none | 1 | replaced: Result removed by policy.
TOOL_RESULT | BLOCK monitor | none | 1 | goes ahead
TOOL_RESULT | FLAG masked | none | 1 | replaced: MASKED
TOOL_RESULT | FLAG masked monitor | none | 1 | goes ahead
FINAL_RESPONSE | ALLOW | none | 1 | goes ahead
FINAL_RESPONSE | FLAG | none | 1 | goes ahead
FINAL_RESPONSE | CHALLENGE, ALLOW | pass | 1 | reply: SAFE
FINAL_RESPONSE | REQUIRE_APPROVAL | pass | 1 | reply: SAFE
FINAL_RESPONSE | BLOCK | none | 1 | reply: SAFE
FINAL_RESPONSE | SOMETHING_NEW | none | 1 | reply: SAFE
FINAL_RESPONSE | BLOCK monitor | none | 1 | goes ahead
FINAL_RESPONSE | FLAG masked | none | 1 | reply: MASKED
FINAL_RESPONSE | BLOCK masked | none | 1 | reply: SAFE
`;

const REPLY = 'Order 1042 has shipped.';
const RESULT = 'shipped';

async function outcomeOf(phase: string, answers: string[], person: string): Promise<{ checks: number; outcome: string }> {
  const queue = answers.map((a) => {
    const [action, ...more] = a.split(' ');
    return {
      action,
      enforced: !more.includes('monitor'),
      safeReply: 'SAFE',
      eventId: 'evt_1',
      ...(action === 'CHALLENGE' ? { challenge: { challengeId: 'ch_1', prompt: 'The word of the day?' } } : {}),
      ...(more.includes('masked') ? { redactedText: 'MASKED' } : {}),
      ...(more.includes('withheld') ? { withheldTools: ['langchain/issue_refund'] } : {}),
    };
  });
  const api = fakeAutessa({
    verdicts: { [phase]: () => queue.shift() },
    route: (path, body) => (path === '/clients/aaf/challenge/verify' ? { status: body.answer === 'right' ? 'PASSED' : 'FAILED' } : undefined),
  });
  let ran = 0;
  const lookup = tool(async () => (ran++, RESULT), { name: 'lookup_order', description: 'Look up an order', schema: z.object({}) });
  const refund = tool(async () => 'refunded', { name: 'issue_refund', description: 'Refund an order', schema: z.object({}) });
  const toolTurn = phase.startsWith('TOOL_') && phase !== 'TOOL_DEFINITIONS';
  const model = new ScriptedModel([
    ...(toolTurn ? [new AIMessage({ content: '', tool_calls: [{ id: 'c1', name: 'lookup_order', args: {} }] })] : []),
    new AIMessage(REPLY),
  ]);
  const says = { pass: 'right', wrong: 'wrong', declined: null }[person];
  const middleware = [autessaFirewallMiddleware({ sessionId: 'chat-conv-1', client: api.client, ...(person === 'none' ? {} : { onChallenge: () => says }) })];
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
