import type { FirewallCantVerify, FirewallChallenge, Phase, VerificationOutcome, VerifyAnswer, VerifyQuestion } from '@autessa/firewall';

/** Which step a question is about. */
export interface QuestionContext {
  sessionId: string;
  subjectId?: string;
  phase: Phase;
  /** The tool call that waits, when it is about one. */
  toolCallId?: string;
}

/**
 * Asks the person to verify, outside the conversation: a masked field, a separate voice turn or the keypad. Return what
 * they answered, or `null` for never mind. The answer goes only to Autessa's verify endpoint. It is a secret, so never
 * put it in the messages, the agent's state or your logs.
 */
export type Ask = (question: VerifyQuestion, about: QuestionContext) => VerifyAnswer | Promise<VerifyAnswer>;

/** What `onVerification` gets: how verifying the person went for one step. It never has their answer. */
export interface VerificationEvent {
  phase: Phase;
  sessionId: string;
  toolName?: string;
  toolCallId?: string;
  /**
   * How asking ended, when they were asked: `PASSED`, `DECLINED`, `EXPIRED` or `LOCKED_OUT`. It doesn't say whether the
   * step went ahead, and a person who passed must never be told that they were stopped all the same.
   */
  verification?: VerificationOutcome;
  /** They have to verify and can't: `LOCKED_OUT`, `NO_METHOD`, `NO_SUBJECT` or `UNAVAILABLE`, with a sentence for your logs. */
  cantVerify?: FirewallCantVerify;
  /** When a lockout ends (an ISO time). */
  until?: string;
  /**
   * The question that is still open, when nobody was asked. Keep its `challengeId` with the chat on your server, call
   * `firewall.handleChallenge(challengeId, answer)` when they answer, and let the agent make the same call again.
   */
  challenge?: Partial<Pick<FirewallChallenge, 'prompt' | 'methods' | 'attemptsLeft' | 'expiresAt'>> & { challengeId: string };
}

/** The error a LangGraph interrupt is thrown as, also when the firewall wrapped it. Undefined for any other error. */
export function interruptIn(err: unknown): unknown {
  for (let e = err as { cause?: unknown; is_bubble_up?: unknown } | undefined, n = 0; e && n < 10; e = e.cause as typeof e, n++) {
    if (e.is_bubble_up === true) return e;
  }
  return undefined;
}
