import { BaseChatModel } from '@langchain/core/language_models/chat_models';
import { AIMessage, type BaseMessage } from '@langchain/core/messages';
import type { ChatResult } from '@langchain/core/outputs';

/** A chat model that returns scripted replies and records what it was sent. */
export class ScriptedModel extends BaseChatModel {
  boundTools: string[] = [];
  constructor(
    readonly replies: AIMessage[],
    readonly calls: Array<{ messages: BaseMessage[]; tools: string[] }> = [],
  ) {
    super({});
  }
  _llmType(): string {
    return 'scripted';
  }
  override bindTools(tools: Array<{ name?: string }>, settings?: object): any {
    const m = new ScriptedModel(this.replies, this.calls);
    m.boundTools = tools.map((t) => String(t.name));
    return m.withConfig((settings ?? {}) as object); // as the real chat models do
  }
  async _generate(messages: BaseMessage[]): Promise<ChatResult> {
    this.calls.push({ messages, tools: this.boundTools });
    const reply = this.replies.shift() ?? new AIMessage('(no more replies)');
    return { generations: [{ text: typeof reply.content === 'string' ? reply.content : '', message: reply }] };
  }
}
