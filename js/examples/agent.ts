// A support agent that answers from your Drive, with the Autessa firewall on every step.
// Run: AUTESSA_API_KEY=... ANTHROPIC_API_KEY=... AUTESSA_DRIVE_ID=... DEMO_USER_ID=... npx tsx examples/agent.ts ["your question"]
import { randomUUID } from 'node:crypto';
import { createInterface } from 'node:readline';
import { ChatAnthropic } from '@langchain/anthropic';
import { createAgent } from 'langchain';
import { autessaFirewallMiddleware, AutessaToolkit } from '@autessa/langchain';

/** Asks in the terminal without echoing what is typed: a stand-in for your app's own masked input. */
function askMasked(prompt: string): Promise<string> {
  const rl = createInterface({ input: process.stdin, output: process.stdout, terminal: true });
  process.stdout.write(`${prompt} `);
  (rl as unknown as { _writeToOutput: (s: string) => void })._writeToOutput = () => {};
  return new Promise((resolve) => rl.question('', (answer) => (rl.close(), process.stdout.write('\n'), resolve(answer))));
}

const toolkit = await AutessaToolkit.fromApi({ only: ['drive_search', 'drive_read'] });

// Your own id for the person using the agent. In your app, take it from your sign-in, never from the request.
const userId = process.env.DEMO_USER_ID ?? 'demo-user';

const agent = createAgent({
  model: new ChatAnthropic({ model: 'claude-opus-5-5' }),
  tools: toolkit.getTools(),
  middleware: [
    autessaFirewallMiddleware({
      subjectId: userId,
      onVerdict: (e) => console.log(`[firewall] ${e.phase}: ${e.verdict.action}`),
      // "Ask to verify": the answer goes to Autessa's verify endpoint, never to the model.
      onChallenge: ({ prompt }) => askMasked(prompt ?? 'Please verify:'),
    }),
  ],
});

// One thread id per conversation, made here. In your app, your server makes it and keeps it with the conversation;
// never take it from the browser.
const threadId = randomUUID();

const result = await agent.invoke(
  { messages: [{ role: 'user', content: process.argv[2] ?? 'What is our refund policy? Two sentences.' }] },
  { configurable: { thread_id: threadId } },
);
console.log(result.messages.at(-1)?.content);
