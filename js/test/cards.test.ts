import { describe, expect, it } from 'vitest';
import { createAgent } from 'langchain';
import { AIMessage } from '@langchain/core/messages';
import { AutessaCardTools, CARD_TOOL_NAMES } from '../src/index';
import { fakeAutessa } from './fakeAutessa';
import { ScriptedModel } from './scriptedModel';

const CARD = '1b9d6bcd-bbfd-4b2d-9b5d-ab8dfbbd4bed';
const REQ = '6ec0bd7f-11c0-43da-975e-2a8ad9ebae0b';
const PAN = '4242424242424242';
const approved = {
  id: REQ,
  cardId: CARD,
  type: 'PURCHASE',
  status: 'APPROVED',
  merchantName: 'Staples',
  amountCents: 19_500,
  currency: 'usd',
  cardSummary: 'card ready ••••4242, $195 limit, Staples',
};
const json = (status: number, b: unknown) => new Response(JSON.stringify(b), { status, headers: { 'content-type': 'application/json' } });

describe('AutessaCardTools', () => {
  it('makes the nine Agent Cards tools without calling Autessa', () => {
    const api = fakeAutessa();
    const kit = AutessaCardTools.fromApi({ client: api.client });
    expect(kit.getTools().map((t) => t.name)).toEqual([...CARD_TOOL_NAMES]);
    expect(api.calls).toEqual([]);
    expect(AutessaCardTools.fromApi({ client: api.client, only: ['card_balance', 'list_vendors'], exclude: ['list_vendors'] }).getTools().map((t) => t.name)).toEqual(['card_balance']);
  });

  it('request_purchase answers with a masked summary and never fetches card details', async () => {
    const api = fakeAutessa({
      route: (path) => (path === '/clients/cards/intents' ? { request: approved } : path === '/clients/cards/intents/card' ? { number: PAN, cvc: '987' } : undefined),
    });
    const [purchase] = AutessaCardTools.fromApi({ client: api.client, cardId: CARD, only: ['request_purchase'] }).getTools();
    const out = await purchase!.invoke({ merchant: 'Staples', amountCents: 19_500, reason: 'Paper' });
    expect(String(out)).toMatch(/^Approved: purchase of \$195\.00 at Staples\. card ready ••••4242/);
    expect(String(out)).not.toContain(PAN);
    expect(api.calls.map((c) => c.path)).toEqual(['/clients/cards/intents']);
    expect(api.calls[0]!.body).toEqual({ cardId: CARD, type: 'PURCHASE', merchantName: 'Staples', amountCents: 19_500, reason: 'Paper' });
  });

  it('check_payment_request says to call again while pending; refused input comes back as text', async () => {
    const api = fakeAutessa({
      route: (path) =>
        path === '/clients/cards/intents/get'
          ? { request: { ...approved, status: 'PENDING_APPROVAL', cardSummary: null } }
          : path === '/clients/cards/intents/cancel'
            ? json(409, { errors: ['This request has already been used.'] })
            : undefined,
    });
    const tools = Object.fromEntries(AutessaCardTools.fromApi({ client: api.client, checkWaitSeconds: 0 }).getTools().map((t) => [t.name, t]));
    expect(String(await tools['check_payment_request']!.invoke({ requestId: REQ }))).toMatch(/It is still waiting: call check_payment_request again with the same request id\./);
    expect(String(await tools['cancel_payment_request']!.invoke({ requestId: REQ }))).toBe("Couldn't cancel a payment request: This request has already been used.");
  });

  it('works in a LangChain agent', async () => {
    const api = fakeAutessa({
      route: (path) => (path === '/clients/cards/balance' ? { cardId: CARD, spendableCents: 50_000, balanceCents: 120_000 } : undefined),
    });
    const model = new ScriptedModel([
      new AIMessage({ content: '', tool_calls: [{ id: 't1', name: 'card_balance', args: { cardId: CARD } }] }),
      new AIMessage('You can spend $500.'),
    ]);
    const agent = createAgent({ model, tools: AutessaCardTools.fromApi({ client: api.client }).getTools() });
    const result = await agent.invoke({ messages: [{ role: 'user', content: 'How much can you spend?' }] });
    const toolMessage = result.messages.find((m: any) => m.getType?.() === 'tool' || m._getType?.() === 'tool')!;
    expect(String(toolMessage.content)).toBe('Can pay up to $500.00 in one payment right now. Company balance: $1,200.00.');
    expect(result.messages.at(-1)!.content).toBe('You can spend $500.');
    expect(model.calls[0]!.tools).toContain('request_purchase');
  });
});
