# langchain-autessa

Agents built on LangChain and LangGraph can be steered by what they read and can leak what they know.
For teams building those agents, Autessa adds a firewall middleware, a retriever over your Autessa tables and Drive, messaging and approval tools, Agent Cards tools that let an agent ask to pay, your deployed Autessa agents as Runnables and tools, a synthetic-data loader, and an evaluations grader and callback.

> Early release (0.x): APIs may change before 1.0. Not on PyPI yet: install the Python package from GitHub as shown below.

**Docs:** https://docs.autessa.com | **Get an API key:** https://builder.autessa.com/get-api-key | See your credits and limits in [Usage & limits](https://builder.autessa.com/company/usage).

| Language | Package | Start here |
|---|---|---|
| Python | `langchain-autessa` | [python/README.md](python/README.md) |
| TypeScript | `@autessa/langchain` | [js/README.md](js/README.md) |

## Install

The repos are private for now, so you need read access to them. Sign in first: `gh auth login`, then `gh auth setup-git`.

Python:

```bash
pip install "autessa-core @ git+https://github.com/Autessa-Inc/autessa-python#subdirectory=packages/autessa-core"
pip install "autessa-firewall @ git+https://github.com/Autessa-Inc/autessa-python#subdirectory=packages/autessa-firewall"
pip install "autessa-rag @ git+https://github.com/Autessa-Inc/autessa-python#subdirectory=packages/autessa-rag"
pip install "autessa-agents @ git+https://github.com/Autessa-Inc/autessa-python#subdirectory=packages/autessa-agents"
pip install "autessa-synth @ git+https://github.com/Autessa-Inc/autessa-python#subdirectory=packages/autessa-synth"
pip install "autessa-evals @ git+https://github.com/Autessa-Inc/autessa-python#subdirectory=packages/autessa-evals"
pip install "autessa-cards @ git+https://github.com/Autessa-Inc/autessa-python#subdirectory=packages/autessa-cards"
pip install "langchain-autessa @ git+https://github.com/Autessa-Inc/langchain-autessa#subdirectory=python" langchain-anthropic
```

TypeScript: pack from a clone; see [js/README.md](js/README.md).

After release: `pip install langchain-autessa langchain-anthropic` or `npm install @autessa/langchain`.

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
