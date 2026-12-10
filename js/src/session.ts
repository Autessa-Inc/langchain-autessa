import { randomUUID } from '@autessa/core';

/** What to do when a run has no conversation id: `refuse` throws, `per_call` checks each call as a new conversation. */
export type MissingSession = 'refuse' | 'per_call';

/** Thrown when there is no conversation id and `missingSession` is `refuse`. Not an `AutessaError`, so `failOpen` never hides it. */
export class MissingSessionError extends TypeError {
  constructor(passWhat: string) {
    super(
      'Autessa firewall needs a conversation id so holds, tries and approvals stay with one conversation. ' +
        `${passWhat} To check each call on its own instead, set missingSession: 'per_call'.`,
    );
    this.name = 'MissingSessionError';
  }
}

/** `value` if it is `refuse` or `per_call` (default `refuse`), else a `TypeError`. */
export function checkMissingSession(value: unknown): MissingSession {
  if (value === undefined) return 'refuse';
  if (value !== 'refuse' && value !== 'per_call') {
    throw new TypeError(`missingSession must be 'refuse' or 'per_call', not ${JSON.stringify(value)}.`);
  }
  return value;
}

let warned = false;

/** For `refuse`, throws. For `per_call`, `known` (an id kept for this run) or a new random id; a warning is logged once per process. */
export async function missingSessionId(mode: MissingSession, passWhat: string, known?: string): Promise<string> {
  if (mode !== 'per_call') throw new MissingSessionError(passWhat);
  if (!warned) {
    warned = true;
    console.warn(
      "Autessa firewall: no conversation id, so each call is checked as a new conversation; holds, tries and approvals won't carry across turns.",
    );
  }
  return known ?? randomUUID();
}

/** Lets a test see the warning again. */
export function resetMissingSessionWarning(): void {
  warned = false;
}
