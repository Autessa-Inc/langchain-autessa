import type { Firewall, InspectResponse } from '@autessa/firewall';
import { canFailOpen } from './shared';
import { MemorySessionStore, type SessionStore } from './store';

/**
 * What `onChallenge` is given when the firewall asks the person to verify. It never holds an answer.
 */
export interface ChallengeEvent {
  /** Where the challenge came from: the user's message, or a tool call the model asked for. */
  phase: 'USER_INPUT' | 'TOOL_CALL';
  sessionId: string;
  /** The challenge to answer. */
  challengeId: string;
  /** What to show the person, e.g. "Please enter the word of the day." */
  prompt?: string;
  /** The ways the person can answer (`WORD_OF_DAY`, `PASSPHRASE`, `TOTP`). */
  methods?: string[];
  /** The tool that is waiting (TOOL_CALL). */
  toolName?: string;
  /** The verdict that asked for the challenge. */
  verdict: InspectResponse;
}

/**
 * Shows your own (masked) input and returns what the person typed. Return `null`, `undefined` or `''` when the
 * person cancels. The answer goes straight to Autessa's verify endpoint and never to the model.
 */
export type OnChallenge = (event: ChallengeEvent) => Promise<string | null | undefined> | string | null | undefined;

/**
 * How a challenge ended. `passed`: the request that was waiting runs. `duress`: the person gave their duress word; to
 * them it is a pass like any other, but the request that was waiting doesn't run (the model gets `NOT_AVAILABLE`,
 * "That isn't available right now.", from the middleware).
 * `failed`: a wrong answer, a lock, a cancel, no hook, or verify couldn't run; the request stops as without a hook.
 */
export type ChallengeOutcome = 'passed' | 'duress' | 'failed';

/**
 * Sends one answer to `POST /clients/aaf/challenge/verify`. The only place this package sends an answer, so it can
 * move to the core SDK's challenge helper in one change. The duress word passes like the real word (`duress`); a wrong
 * answer or a lock is `failed`.
 */
export async function verifyAnswer(firewall: Firewall, challengeId: string, answer: string, signal?: AbortSignal): Promise<ChallengeOutcome> {
  const r = await firewall.challenge.verify({ challengeId, answer }, signal ? { signal } : {});
  if (r.status !== 'PASSED') return 'failed';
  return r.duress === true ? 'duress' : 'passed';
}

/**
 * For an enforced CHALLENGE: asks the app's hook for the answer and verifies it (see {@link ChallengeOutcome}).
 * `failed` with no hook, no challenge id, no answer, or a failed answer: the caller then stops the request as it does
 * without a hook.
 *
 * `timeout` limits the verify call only (not the time the person takes to answer). When verify can't run, the
 * error is thrown, or with `failOpen` (when Autessa can't answer: unreachable, timed out, 5xx or 429) the person
 * counts as not verified: the waiting request never runs unverified. A rejected key or request is always thrown.
 * An error thrown by the hook itself is always passed on.
 */
export async function completeChallenge(
  firewall: Firewall,
  hook: OnChallenge | undefined,
  event: Omit<ChallengeEvent, 'challengeId' | 'prompt' | 'methods'>,
  opts: { timeout?: number; failOpen?: boolean } = {},
): Promise<ChallengeOutcome> {
  const challenge = event.verdict.challenge;
  if (!hook || event.verdict.action !== 'CHALLENGE' || !challenge?.challengeId) return 'failed';
  const answer = await hook({
    ...event,
    challengeId: challenge.challengeId,
    ...(challenge.prompt ? { prompt: challenge.prompt } : {}),
    ...(challenge.methods ? { methods: [...challenge.methods] } : {}),
  });
  if (typeof answer !== 'string' || !answer) return 'failed';
  const signal = opts.timeout ? AbortSignal.timeout(opts.timeout) : undefined;
  try {
    return await verifyAnswer(firewall, challenge.challengeId, answer, signal);
  } catch (err) {
    if (opts.failOpen && canFailOpen(err, signal?.aborted)) return 'failed';
    throw err;
  }
}

/** How many guarded tools are remembered for one session (the oldest is forgotten first). */
const MAX_GUARDED_TOOLS = 100;

/**
 * Sessions where the person gave their duress word, as an Autessa agent keeps them: for the rest of the session a
 * challenge isn't asked again (the request gets `NOT_AVAILABLE`), and the tool the duress answer guarded never
 * runs, even when the firewall would now allow it. Kept in `store` under `autessa:duress:<sessionId>` as
 * `{"tools":[...]}`. The default store is in memory, in this middleware, and holds the most recent 1,000 sessions.
 * This memory is a second layer: the Autessa firewall itself refuses every later verification step in the session
 * after the duress word, wherever the next request comes from.
 */
export class DuressSessions {
  constructor(private readonly store: SessionStore = new MemorySessionStore(1000)) {}

  /** The tools guarded in `sessionId`, or `undefined` when the session had no duress answer. */
  private async tools(sessionId: string): Promise<string[] | undefined> {
    const raw = await this.store.get(`autessa:duress:${sessionId}`);
    if (raw === undefined || raw === null) return undefined;
    try {
      const tools = (JSON.parse(raw) as { tools?: unknown }).tools;
      return Array.isArray(tools) ? tools.filter((t): t is string => typeof t === 'string') : [];
    } catch {
      return []; // unreadable: still a session with a duress answer
    }
  }

  /** Marks `sessionId` as under duress; `toolName` is the tool the challenge guarded, when there was one. */
  async add(sessionId: string, toolName?: string): Promise<void> {
    const tools = (await this.tools(sessionId)) ?? [];
    if (toolName && !tools.includes(toolName)) tools.push(toolName);
    await this.store.set(`autessa:duress:${sessionId}`, JSON.stringify({ tools: tools.slice(-MAX_GUARDED_TOOLS) }));
  }

  async has(sessionId: string): Promise<boolean> {
    return (await this.tools(sessionId)) !== undefined;
  }

  /** True when `toolName` is a tool a duress answer guarded in `sessionId`: it doesn't run for the rest of the session. */
  async guards(sessionId: string, toolName: string): Promise<boolean> {
    return (await this.tools(sessionId))?.includes(toolName) ?? false;
  }
}
