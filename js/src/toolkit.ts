import { BaseToolkit, tool, type StructuredToolInterface } from '@langchain/core/tools';
import {
  AutessaError,
  type AgentTool,
  type AutessaClient,
  type AutessaClientOptions,
  invokeAgentToolRaw,
  listAgentTools,
  randomUUID,
  resolveClient,
} from '@autessa/core';
import { Firewall, withheldToolNames } from '@autessa/firewall';

export interface AutessaToolkitOptions {
  client?: AutessaClient | AutessaClientOptions;
  /** Built-in feature tools, your company's tools, or both (default). */
  include?: ReadonlyArray<'builtin' | 'tenant'>;
  only?: readonly string[];
  exclude?: readonly string[];
  /** Ties tool runs to a conversation. */
  sessionId?: string;
  /** Check the definitions with the firewall when loading, under a fresh conversation id, and drop withheld tools. Default true. */
  inspectDefinitions?: boolean;
  policyName?: string;
  /** The Firewall that makes that check. Default: one built from `client`. */
  firewall?: Firewall;
}

/**
 * HTTP statuses Autessa uses when it rejects a tool call's input (a bad argument, an unknown id, a conflict):
 * the model can fix those, so it reads them. Key, permission, budget, rate-limit and server errors still throw.
 */
const INPUT_ERROR_STATUSES = new Set([400, 404, 409, 422]);

/**
 * Wraps one Autessa agent tool as a LangChain tool. Tool errors, and Autessa rejecting the call's input,
 * come back as `{"error": ...}` text the model can read.
 */
export function agentToolToLangChain(client: AutessaClient, t: AgentTool, sessionId?: string): StructuredToolInterface {
  return tool(
    async (input: Record<string, unknown>) => {
      let out: unknown;
      try {
        const res = await invokeAgentToolRaw(client, t.name, input ?? {}, sessionId ? { sessionId } : {});
        out = res.isError ? { error: res.output ?? 'The tool reported an error.' } : res.output;
      } catch (err) {
        if (!(err instanceof AutessaError) || !INPUT_ERROR_STATUSES.has(err.status)) throw err;
        out = { error: err.message };
      }
      return typeof out === 'string' ? out : JSON.stringify(out ?? null);
    },
    {
      name: t.name,
      description: t.description,
      schema: (t.inputSchema ?? { type: 'object', properties: {} }) as Record<string, unknown>,
    },
  ) as unknown as StructuredToolInterface;
}

/**
 * Autessa agent tools (table and Drive search, Drive read, SMS, email, approvals, and your
 * company's own tools) for LangChain agents.
 *
 *   const toolkit = await AutessaToolkit.fromApi({ only: ['drive_search', 'send_sms'] });
 *   const agent = createAgent({ model, tools: toolkit.getTools() });
 */
export class AutessaToolkit extends BaseToolkit {
  tools: StructuredToolInterface[];

  constructor(tools: StructuredToolInterface[]) {
    super();
    this.tools = tools;
  }

  /** Loads the tools this key may run. */
  static async fromApi(options: AutessaToolkitOptions = {}): Promise<AutessaToolkit> {
    const client = resolveClient(options.client, 'langchain');
    let list = await listAgentTools(client, options.include ? { include: options.include } : {});
    if (options.only) list = list.filter((t) => options.only!.includes(t.name));
    if (options.exclude) list = list.filter((t) => !options.exclude!.includes(t.name));
    if (options.inspectDefinitions !== false && list.length) {
      const defs = list.map((t) => ({ name: t.name, description: t.description, inputSchema: t.inputSchema, server: 'autessa' }));
      const verdict = await (options.firewall ?? new Firewall(client)).checkToolDefinitions(await randomUUID(), defs, {
        ...(options.policyName ? { policyName: options.policyName } : {}),
      });
      const blocked = withheldToolNames(verdict, defs);
      list = list.filter((t) => !blocked.has(t.name));
    }
    return new AutessaToolkit(list.map((t) => agentToolToLangChain(client, t, options.sessionId)));
  }
}
