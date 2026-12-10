import { BaseToolkit, tool, type StructuredToolInterface } from '@langchain/core/tools';
import type { AutessaClient, AutessaClientOptions } from '@autessa/core';
import { AutessaCards, CARD_TOOL_NAMES, cardTools, type CardTool, type CardToolsOptions } from '@autessa/cards';

export { CARD_TOOL_NAMES } from '@autessa/cards';

export interface AutessaCardToolsOptions extends CardToolsOptions {
  /** An Autessa client, or client options. Defaults to env `AUTESSA_API_KEY`: a key with "Pay with Agent Cards" and a card bound to it. */
  client?: AutessaClient | AutessaClientOptions;
  /** Use your own `AutessaCards` instance (tests, shared clients). Wins over `client`. */
  cards?: AutessaCards;
}

/** Wraps one Agent Cards tool as a LangChain tool. The model gets only the tool's model-safe text. */
export function cardToolToLangChain(t: CardTool): StructuredToolInterface {
  return tool(
    async (input: Record<string, unknown>, config?: { signal?: AbortSignal }) =>
      t.run(input ?? {}, config?.signal ? { signal: config.signal } : {}),
    { name: t.name, description: t.description, schema: t.inputSchema as Record<string, unknown> },
  ) as unknown as StructuredToolInterface;
}

/**
 * Autessa Agent Cards as LangChain tools. The model asks to pay (a purchase, a subscription or a bill);
 * Autessa checks the card's limits and your rules, and may ask a person to approve by push notification.
 * The model only ever sees short summaries, never a card number: read the approved card in your own code
 * with `cardDetails()` from `@autessa/cards`.
 *
 *   const cardTools = AutessaCardTools.fromApi();
 *   const agent = createAgent({ model, tools: cardTools.getTools() });
 */
export class AutessaCardTools extends BaseToolkit {
  tools: StructuredToolInterface[];

  constructor(tools: StructuredToolInterface[]) {
    super();
    this.tools = tools;
  }

  /** Makes the tools. Nothing is fetched until the model calls one. */
  static fromApi(options: AutessaCardToolsOptions = {}): AutessaCardTools {
    const { client, cards: given, ...toolOptions } = options;
    const cards = given ?? new AutessaCards(client);
    return new AutessaCardTools(cardTools(cards, toolOptions).map(cardToolToLangChain));
  }
}

/** The tool names, for `only` and `exclude`. */
export type AutessaCardToolName = (typeof CARD_TOOL_NAMES)[number];
