import { scenarioSessionId } from '@autessa/firewall/testing';

process.env['AUTESSA_FIREWALL_ID'] = 'fw_test';

/** Runs `work` in an app that has set no firewall id. */
export async function withoutFirewallId<T>(work: () => Promise<T> | T): Promise<T> {
  delete process.env['AUTESSA_FIREWALL_ID'];
  try {
    return await work();
  } finally {
    process.env['AUTESSA_FIREWALL_ID'] = 'fw_test';
  }
}

/** A fake Autessa API for tests: route by path and firewall phase, record every call except the session starts. */
export interface FakeCall {
  path: string;
  body: any;
  headers: Record<string, string>;
}

export type Verdicts = Partial<Record<string, any | ((body: any) => any)>>;

export function fakeAutessa(opts: { verdicts?: Verdicts; tools?: any[]; invoke?: (name: string, body: any) => any; search?: (path: string, body: any) => any; status?: number; route?: (path: string, body: any, url: URL) => unknown } = {}) {
  const calls: FakeCall[] = [];
  const fetchFn = async (input: RequestInfo | URL, init?: RequestInit): Promise<Response> => {
    const url = new URL(String(input));
    const headers: Record<string, string> = {};
    new Headers(init?.headers).forEach((v, k) => (headers[k] = v));
    const body = typeof init?.body === 'string' ? JSON.parse(init.body) : undefined;
    const start = url.pathname === '/clients/aaf/session/start';
    if (!start) calls.push({ path: url.pathname, body, headers });
    const json = (status: number, b: unknown) =>
      new Response(JSON.stringify(b), { status, headers: { 'content-type': 'application/json' } });
    if (opts.status) return json(opts.status, { errors: ['Firewall unavailable'] });
    const routed = opts.route?.(url.pathname, body, url);
    if (routed !== undefined) return routed instanceof Response ? routed : json(200, routed);
    if (start) return json(200, { sessionId: scenarioSessionId(body.conversationId, body.subjectId) });
    if (url.pathname === '/clients/aaf/inspect') {
      const v = opts.verdicts?.[body.phase];
      const out = typeof v === 'function' ? v(body) : v;
      return json(200, out ?? { action: 'ALLOW', enforced: true, findings: [] });
    }
    if (url.pathname === '/clients/agent-tools') return json(200, { tools: opts.tools ?? [] });
    if (url.pathname === '/clients/autessadb/search' || url.pathname === '/clients/autessadb-drive/search') {
      return json(200, opts.search ? opts.search(url.pathname, body) : { results: [] });
    }
    const m = url.pathname.match(/^\/clients\/agent-tools\/([^/]+)\/invoke$/);
    if (m) return json(200, opts.invoke ? opts.invoke(decodeURIComponent(m[1]!), body) : { output: {}, isError: false });
    return json(404, { errors: [`No fake for ${url.pathname}`] });
  };
  const phases = () => calls.filter((c) => c.path === '/clients/aaf/inspect').map((c) => c.body.phase);
  return { fetch: fetchFn as typeof fetch, calls, phases, client: { apiKey: 'key_test:secret_test', fetch: fetchFn as typeof fetch, sleep: async () => {} } };
}

/** The conversation id inside a signed session id the fake API made. */
export const conversationOf = (sessionId: string): string => decodeURIComponent(sessionId.split('.')[2]!);
