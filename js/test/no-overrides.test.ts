import { describe, expect, it } from 'vitest';
import type { InspectRequest } from '@autessa/firewall';

describe('no inspect overrides', () => {
  it('InspectRequest has no `overrides` field', () => {
    const req: InspectRequest = {
      sessionId: 'chat-conv-1',
      phase: 'USER_INPUT',
      text: 'hi',
      // @ts-expect-error `overrides` was removed from the inspect API.
      overrides: { mode: 'MONITOR' },
    };
    expect(req.sessionId).toBe('chat-conv-1');
  });
});
