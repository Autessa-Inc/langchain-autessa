import { readFileSync, readdirSync } from 'node:fs';
import { join, resolve } from 'node:path';
import { describe, expect, it } from 'vitest';
import { createAgent } from 'langchain';
import { AIMessage, HumanMessage } from '@langchain/core/messages';
import { tool } from '@langchain/core/tools';
import { z } from 'zod';
import { autessaFirewallMiddleware } from '../src/index';
import { fakeAutessa } from './fakeAutessa';
import { ScriptedModel } from './scriptedModel';

// The README opens with which points the middleware checks, and claims none it doesn't. The examples
// send a subjectId and never use a fixed session (thread) id.

const js = resolve(__dirname, '..');
const readme = readFileSync(join(js, 'README.md'), 'utf8');
const POINTS = ['USER_INPUT', 'TOOL_DEFINITIONS', 'TOOL_CALL', 'TOOL_RESULT', 'FINAL_RESPONSE', 'VOICE'];

/** The body rows of the first table under `heading`: first column -> second column. */
function table(md: string, heading: string): Map<string, string> {
  const start = md.indexOf(heading);
  expect(start, `missing "${heading}"`).toBeGreaterThanOrEqual(0);
  const lines: string[] = [];
  for (const line of md.slice(start + heading.length).split(/\r?\n/)) {
    if (line.startsWith('|')) lines.push(line);
    else if (lines.length) break;
  }
  const rows = new Map<string, string>();
  for (const line of lines.slice(2)) {
    const cells = line.split('|').slice(1, -1).map((c) => c.trim());
    rows.set(cells[0]!, cells[1]!);
  }
  return rows;
}

/** The phases the middleware sends in a run that reaches every point: a tool call, its result, then a reply. */
async function phasesChecked(): Promise<Set<string>> {
  const api = fakeAutessa();
  const lookup = tool(async () => 'shipped', { name: 'lookup_order', description: 'Look up an order', schema: z.object({ id: z.string() }) });
  const model = new ScriptedModel([
    new AIMessage({ content: '', tool_calls: [{ id: 'c1', name: 'lookup_order', args: { id: '1042' } }] }),
    new AIMessage('It has shipped.'),
  ]);
  const agent = createAgent({ model, tools: [lookup], middleware: [autessaFirewallMiddleware({ client: api.client })] });
  await agent.invoke({ messages: [new HumanMessage('Where is order 1042?')] }, { configurable: { thread_id: 'readme-test' } });
  return new Set(api.phases());
}

describe('README: what the middleware checks', () => {
  const heading = '## What the firewall middleware checks';

  it('comes before the quickstart', () => {
    expect(readme.indexOf(heading)).toBeGreaterThan(0);
    expect(readme.indexOf(heading)).toBeLessThan(readme.indexOf('## Quickstart'));
  });

  it('lists every point, and each "Yes" is one the middleware checks and each "No" one it does not', async () => {
    const rows = table(readme, heading);
    const point = (cell: string) => cell.replace(/[`*]/g, '').split(' ')[0]!;
    expect([...rows.keys()].map(point)).toEqual(POINTS);
    const checked = await phasesChecked();
    for (const [cell, answer] of rows) {
      if (answer.startsWith('Yes')) expect(checked, `${cell} is claimed`).toContain(point(cell));
      else expect(checked, `${cell} is not claimed`).not.toContain(point(cell));
    }
  });

  it('has the table of features that need more than one line, with sessions and subjectId', () => {
    const rows = table(readme, '**Features that need more than one line**');
    const text = [...rows.values()].join('\n');
    expect(text).toContain('subjectId');
    expect(text).toContain('Never take it from the browser');
  });
});

describe('examples', () => {
  // A quoted literal right after `thread_id:` or `sessionId:` is a fixed session id. `'<...>'` placeholders are fine.
  const fixedId = /\b(thread_id|sessionId)\s*:\s*['"`](?!<)/;
  const examples = readdirSync(join(js, 'examples')).filter((f) => f.endsWith('.ts'));

  it.each(examples)('%s uses no fixed session id', (f) => {
    expect(readFileSync(join(js, 'examples', f), 'utf8')).not.toMatch(fixedId);
  });

  it('the agent example sends a subjectId and makes a thread id per conversation', () => {
    const src = readFileSync(join(js, 'examples', 'agent.ts'), 'utf8');
    expect(src).toMatch(/subjectId:\s*userId/);
    expect(src).toMatch(/thread_id:\s*threadId/);
    expect(src).toMatch(/threadId = randomUUID\(\)/);
  });

  it('the README code uses no fixed session id', () => {
    const code = [...readme.matchAll(/```ts\r?\n([\s\S]*?)```/g)].map((m) => m[1]).join('\n');
    expect(code).not.toMatch(fixedId);
    expect(code).toMatch(/subjectId/);
  });
});
