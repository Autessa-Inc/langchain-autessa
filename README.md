# langchain-autessa

The official Autessa integration for LangChain and LangGraph, in Python and TypeScript: an enterprise-grade AI firewall for production agents, connected to the Autessa platform with an Autessa API key.

Agents built on LangChain and LangGraph can be steered by what they read and can leak what they know.
For teams building those agents, Autessa adds a firewall middleware, a retriever over your Autessa tables and Drive, messaging and approval tools, Agent Cards tools that let an agent ask to pay, your deployed Autessa agents as Runnables and tools, a synthetic-data loader, and an evaluations grader and callback.

**Docs:** https://docs.autessa.com | **Get an API key:** https://builder.autessa.com/get-api-key | See your credits and limits in [Usage & limits](https://builder.autessa.com/company/usage).

| Language | Package | Start here |
|---|---|---|
| Python | `langchain-autessa` | [python/README.md](python/README.md) |
| TypeScript | `@autessa/langchain` | [js/README.md](js/README.md) |

## Install

Python:

```bash
pip install langchain-autessa langchain-anthropic
```

TypeScript:

```bash
npm install @autessa/langchain
```

See [js/README.md](js/README.md).

## Quickstart

```python
import uuid

from langchain.agents import create_agent
from langchain_anthropic import ChatAnthropic
from langchain_autessa import AutessaFirewallMiddleware

user_id = "user-123"  # your own id for the signed-in user, from your sign-in

agent = create_agent(
    model=ChatAnthropic(model="claude-opus-5-5"),
    tools=[],
    middleware=[AutessaFirewallMiddleware(subject_id=user_id)],
)
# One thread id per conversation, made by your server. Never take it from the browser.
config = {"configurable": {"thread_id": str(uuid.uuid4())}}
print(agent.invoke({"messages": [("user", "Where is my order?")]}, config))
```

Set `AUTESSA_API_KEY` and `ANTHROPIC_API_KEY` first. Each language's README has the full quickstart and options.

## License

Licensed under the Apache License 2.0.
