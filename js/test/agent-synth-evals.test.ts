import { describe, expect, it } from 'vitest';
import { createAgent } from 'langchain';
import { AIMessage, HumanMessage, SystemMessage, ToolMessage } from '@langchain/core/messages';
import { ChatPromptTemplate } from '@langchain/core/prompts';
import { RunnableLambda } from '@langchain/core/runnables';
import { tool } from '@langchain/core/tools';
import { z } from 'zod';
import { AutessaAgent, AutessaGrader, AutessaGradingCallback, AutessaSynthLoader, rowsFromFile, toTurns } from '../src/index';
import { fakeAutessa } from './fakeAutessa';
import { ScriptedModel } from './scriptedModel';

/** A fake agents API: each execute-create opens conv-N; execute echoes "[conv] text". */
function agentsApi() {
  let n = 0;
  return fakeAutessa({
    route: (path, body) => {
      if (path === '/clients/agents/execute-create') return { conversationId: `conv-${++n}` };
      if (path === '/clients/agents/execute') return { output: [{ outputType: 'TEXT', content: `[${body.conversationId}] ${body.input[0].content}` }] };
      if (path === '/clients/agents/execute-close') return {};
      return undefined;
    },
  });
}

describe('AutessaAgent', () => {
  it('keeps one conversation per thread', async () => {
    const api = agentsApi();
    const agent = new AutessaAgent({ agentId: 'agt_1', client: api.client });
    const t1 = { configurable: { thread_id: 'thread-a' } };
    expect(await agent.invoke('Where is order 1042?', t1)).toBe('[conv-1] Where is order 1042?');
    expect(await agent.invoke(new HumanMessage('And when will it arrive?'), t1)).toBe('[conv-1] And when will it arrive?');
    expect(await agent.invoke({ message: 'Hi' }, { configurable: { thread_id: 'thread-b' } })).toBe('[conv-2] Hi');
    const creates = api.calls.filter((c) => c.path.endsWith('/execute-create'));
    expect(creates).toHaveLength(2);
    const firstTurn = api.calls.find((c) => c.path === '/clients/agents/execute')!;
    expect(firstTurn.body.agentId).toBe('agt_1');
    expect(firstTurn.body.environmentVariables).toEqual({ externalId: 'thread-a' });
    expect(await agent.conversationId('thread-a')).toBe('conv-1');
  });

  it('uses sessionId without a thread id, and closes it', async () => {
    const api = agentsApi();
    const agent = new AutessaAgent({ agentId: 'agt_1', client: api.client, sessionId: 's-1' });
    await agent.invoke('one');
    await agent.invoke({ messages: [new SystemMessage('x'), new HumanMessage('two'), new AIMessage('ok')] });
    expect(api.calls.filter((c) => c.path.endsWith('/execute-create'))).toHaveLength(1);
    const session = api.calls.find((c) => c.path === '/clients/agents/execute')!.body.environmentVariables.externalId;
    expect(session).toBe('s-1');
    expect(api.calls.filter((c) => c.path === '/clients/agents/execute').at(-1)!.body.input[0].content).toBe('two');
    await agent.close();
    expect(api.calls.at(-1)!.body).toEqual({ agentId: 'agt_1', conversationId: 'conv-1' });
    expect(await agent.conversationId()).toBeUndefined();
  });

  it('rejects input with no message', async () => {
    const agent = new AutessaAgent({ agentId: 'agt_1', client: agentsApi().client });
    await expect(agent.invoke({ nothing: 1 } as never)).rejects.toThrow(/Give a message/);
  });

  it('works as a tool inside another agent, following its thread', async () => {
    const api = agentsApi();
    const support = new AutessaAgent({ agentId: 'agt_1', name: 'support_agent', description: 'Answers order questions.', client: api.client });
    const asTool = support.asTool();
    expect(asTool.name).toBe('support_agent');
    expect(asTool.description).toBe('Answers order questions.');
    const model = new ScriptedModel([
      new AIMessage({ content: '', tool_calls: [{ id: 'c1', name: 'support_agent', args: { message: 'Status of order 1042?' } }] }),
      new AIMessage('Order 1042 has shipped.'),
    ]);
    const outer = createAgent({ model, tools: [asTool] });
    const r = await outer.invoke({ messages: [new HumanMessage('Ask support about order 1042.')] }, { configurable: { thread_id: 'outer-7' } });
    const toolMsg = r.messages.find((m: any) => ToolMessage.isInstance(m))!;
    expect(toolMsg.content).toBe('[conv-1] Status of order 1042?');
    expect(api.calls.find((c) => c.path === '/clients/agents/execute')!.body.environmentVariables).toEqual({ externalId: 'outer-7' });
  });
});

const cell = (v: string) => ({ columnType: 'SHORT_TEXT', textValue: v });

describe('AutessaSynthLoader', () => {
  it('reads every preview batch, and gives eval cases with upper-case roles', async () => {
    const pages: Record<string, unknown> = {
      first: { batchIndex: 0, nextBatchIndex: 1, rows: [{ question: cell('Reset my PIN'), expected: cell('Explains PIN reset') }] },
      '1': { batchIndex: 1, rows: [{ question: cell('My card 4111111111111111 was charged twice'), expected: cell('Opens a dispute') }] },
    };
    const api = fakeAutessa({
      route: (path, _b, url) => (path === '/clients/synthetic-data/jobs/job_1/preview' ? pages[url.searchParams.get('batchIndex') ?? 'first'] : undefined),
    });
    const loader = new AutessaSynthLoader({ jobId: 'job_1', contentColumns: ['question'], client: api.client });
    const docs = await loader.load();
    expect(docs.map((d) => d.pageContent)).toEqual(['Reset my PIN', 'My card 4111111111111111 was charged twice']);
    expect(docs[0]!.metadata).toEqual({ question: 'Reset my PIN', expected: 'Explains PIN reset' });
    const cases = await loader.loadEvalCases({ user: 'question', expectedOutcome: 'expected', agentInstructions: 'You help bank customers.' });
    expect(cases[1]).toEqual({
      agentInstructions: 'You help bank customers.',
      turns: [{ role: 'USER', content: 'My card 4111111111111111 was charged twice' }],
      expectedOutcome: 'Opens a dispute',
    });
  });

  it('generates rows from a description, proposing the columns first', async () => {
    const columns = [{ columnName: 'name', columnType: 'SHORT_TEXT' }, { columnName: 'ssn', columnType: 'SHORT_TEXT' }];
    const api = fakeAutessa({
      route: (path) =>
        path === '/clients/synthetic-data/schema/propose'
          ? { schema: { tableName: 'Customers', columnDefinitions: columns } }
          : path === '/clients/synthetic-data/generate'
            ? { rows: [{ name: 'Ana', ssn: '900-12-3456' }], rowCount: 1 }
            : undefined,
    });
    const docs = await new AutessaSynthLoader({ description: 'Customers', rowCount: 1, client: api.client }).load();
    expect(docs[0]!.pageContent).toBe('name: Ana\nssn: 900-12-3456');
    // Autessa refuses a generate without columns, so a description alone gets them from schema/propose.
    expect(api.calls.map((c) => c.path)).toEqual(['/clients/synthetic-data/schema/propose', '/clients/synthetic-data/generate']);
    expect(api.calls[1]!.body).toMatchObject({ description: 'Customers', rowCount: 1, columnDefinitions: columns });
  });

  it('generates from the columns given, without proposing', async () => {
    const columns = [{ columnName: 'q', columnType: 'SHORT_TEXT' }];
    const api = fakeAutessa({ route: (path) => (path === '/clients/synthetic-data/generate' ? { rows: [{ q: 'Hi' }], rowCount: 1 } : undefined) });
    await new AutessaSynthLoader({ description: 'Questions', columns: columns as never, rowCount: 1, client: api.client }).load();
    expect(api.calls.map((c) => c.path)).toEqual(['/clients/synthetic-data/generate']);
  });

  it('reads an export after waiting for the job', async () => {
    const api = fakeAutessa({
      route: (path) => {
        if (path === '/clients/synthetic-data/jobs/job_2') return { job: { jobId: 'job_2', status: 'COMPLETED' } };
        if (path === '/clients/synthetic-data/jobs/job_2/export') return { downloadUrl: 'https://files.test/job_2.csv' };
        return undefined;
      },
    });
    const download = (async () => new Response('question,answer\n"Hi, there",Hello\n')) as unknown as typeof fetch;
    const docs = await new AutessaSynthLoader({ jobId: 'job_2', export: true, wait: true, exportFormat: 'csv', client: api.client, fetch: download }).load();
    expect(docs.map((d) => d.metadata)).toEqual([{ question: 'Hi, there', answer: 'Hello' }]);
  });

  it('parses JSON, JSON Lines and CSV exports; validates options', () => {
    expect(rowsFromFile('[{"a":1}]')).toEqual([{ a: 1 }]);
    expect(rowsFromFile('{"rows":[{"a":1}]}')).toEqual([{ a: 1 }]);
    expect(rowsFromFile('{"a":1}\n{"a":2}\n')).toEqual([{ a: 1 }, { a: 2 }]);
    expect(rowsFromFile('a,b\r\n1,"x ""y"""\r\n')).toEqual([{ a: '1', b: 'x "y"' }]);
    expect(() => new AutessaSynthLoader({})).toThrow(/jobId/);
    expect(() => new AutessaSynthLoader({ jobId: 'j', description: 'x' })).toThrow(/not both/);
  });
});

const GRADED = { passed: true, expectedOutcomeVerdict: { rating: 'MET', justification: 'Gave the status.' } };
const gradeApi = (reply: unknown = GRADED) => fakeAutessa({ route: (path) => (path === '/clients/evaluations/grade' ? reply : undefined) });

const lookupOrder = tool(async () => 'shipped', { name: 'lookup_order', description: 'Find an order by its id.', schema: z.object({ orderId: z.string() }) });

describe('grading', () => {
  it('maps messages to turns', () => {
    expect(
      toTurns([
        new SystemMessage('You track orders.'),
        new HumanMessage('Where is order 1042?'),
        new AIMessage({ content: '', tool_calls: [{ id: 't1', name: 'lookup_order', args: { orderId: '1042', verbose: true } }] }),
        new ToolMessage({ content: 'shipped', tool_call_id: 't1' }),
        new AIMessage('It shipped.'),
        ['user', 'Thanks'],
        { role: 'assistant', content: 'Welcome' },
      ]),
    ).toEqual([
      { role: 'USER', content: 'Where is order 1042?' },
      { role: 'TOOL_CALL', toolName: 'lookup_order', arguments: { orderId: '1042', verbose: 'true' } },
      { role: 'TOOL_RESULT', toolName: 'lookup_order', result: 'shipped' },
      { role: 'ASSISTANT', content: 'It shipped.' },
      { role: 'USER', content: 'Thanks' },
      { role: 'ASSISTANT', content: 'Welcome' },
    ]);
  });

  it('grades an agent result, taking instructions from the system message', async () => {
    const api = gradeApi();
    const grader = new AutessaGrader({ client: api.client });
    const res = await grader.grade(
      { messages: [new SystemMessage('You track orders.'), new HumanMessage('Where is order 1042?'), new AIMessage('It shipped.')] },
      { expectedOutcome: 'Gives the status.', externalId: 'case-1' },
    );
    expect(res.passed).toBe(true);
    expect(api.calls[0]!.body).toEqual({
      agentInstructions: 'You track orders.',
      turns: [{ role: 'USER', content: 'Where is order 1042?' }, { role: 'ASSISTANT', content: 'It shipped.' }],
      expectedOutcome: 'Gives the status.',
      externalId: 'case-1',
    });
    await expect(grader.grade([new HumanMessage('Hi')])).rejects.toThrow(/agentInstructions/);
  });

  it('upper-cases the lower-case roles of toEvalCases cases', async () => {
    const api = gradeApi();
    await new AutessaGrader({ client: api.client }).gradeCase({ agentInstructions: 'Help.', turns: [{ role: 'user', content: 'Hi' }, { role: 'assistant', content: 'Hello' }], expectedOutcome: 'Greets.' });
    expect(api.calls[0]!.body.turns).toEqual([{ role: 'USER', content: 'Hi' }, { role: 'ASSISTANT', content: 'Hello' }]);
  });

  it('the callback grades an agent run with the run metadata', async () => {
    const api = gradeApi();
    const seen: unknown[] = [];
    const grading = new AutessaGradingCallback({ agentInstructions: 'You track orders.', client: api.client, onResult: (_r, turns) => seen.push(turns) });
    const model = new ScriptedModel([
      new AIMessage({ content: '', tool_calls: [{ id: 'c1', name: 'lookup_order', args: { orderId: '1042' } }] }),
      new AIMessage('Order 1042 has shipped.'),
    ]);
    const agent = createAgent({ model, tools: [lookupOrder] });
    await agent.invoke({ messages: [new HumanMessage('Where is order 1042?')] }, { callbacks: [grading], metadata: { expectedOutcome: 'Gives the status.', externalId: 'run-1' } });
    expect(grading.errors).toEqual([]);
    expect(grading.results).toHaveLength(1);
    const body = api.calls.find((c) => c.path === '/clients/evaluations/grade')!.body;
    expect(body.expectedOutcome).toBe('Gives the status.');
    expect(body.externalId).toBe('run-1');
    expect(body.turns.map((t: any) => t.role)).toEqual(['USER', 'TOOL_CALL', 'TOOL_RESULT', 'ASSISTANT']);
    expect(seen[0]).toEqual(body.turns);
  });

  it('the callback grades a plain chain, with the tools run inside it', async () => {
    const api = gradeApi();
    const grading = new AutessaGradingCallback({ agentInstructions: 'Answer questions.', expectedOutcome: 'Answers.', client: api.client });
    const weather = tool(async () => 'sunny', { name: 'weather', description: 'Weather for a city.', schema: z.object({ city: z.string() }) });
    const chain = ChatPromptTemplate.fromMessages([['human', '{question}']]).pipe(
      RunnableLambda.from(async (_p: unknown, config) => new AIMessage(`It is ${await weather.invoke({ city: 'Paris' }, config)}.`)),
    );
    await chain.invoke({ question: 'Weather in Paris?' }, { callbacks: [grading] });
    const body = api.calls.find((c) => c.path === '/clients/evaluations/grade')!.body;
    expect(body.turns).toEqual([
      { role: 'USER', content: 'Weather in Paris?' },
      { role: 'TOOL_CALL', toolName: 'weather', arguments: { city: 'Paris' } },
      { role: 'TOOL_RESULT', toolName: 'weather', result: 'sunny' },
      { role: 'ASSISTANT', content: 'It is sunny.' },
    ]);
    expect(body.expectedOutcome).toBe('Answers.');
  });

  it('the callback keeps grading errors unless asked to raise', async () => {
    const grading = new AutessaGradingCallback({ agentInstructions: 'Help.', client: gradeApi(new Response(JSON.stringify({ errors: ['bad turns'] }), { status: 400 })).client });
    await RunnableLambda.from(async () => 'ok').invoke('hi', { callbacks: [grading] });
    expect(grading.results).toEqual([]);
    expect(grading.errors).toHaveLength(1);
  });
});
