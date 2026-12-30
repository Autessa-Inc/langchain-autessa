# Copyright 2026 Autessa, Inc.
# SPDX-License-Identifier: Apache-2.0
"""A Claude agent that answers from your Autessa Drive, with the Autessa firewall on every step.

An Autessa key has two parts, an id and a secret joined by a colon (`id:secret`); paste the whole thing.

    pip install langchain-autessa langchain-anthropic
    export AUTESSA_API_KEY="<your Autessa key>"
    export AUTESSA_FIREWALL_ID="fw_..."    # your external agent, under AI Application Firewall in Autessa
    export ANTHROPIC_API_KEY="<your Anthropic key>"
    export AUTESSA_DRIVE_ID="<drive id>" DEMO_USER_ID="<your user id>"
    python agent.py "What is our refund policy?"
"""

import getpass
import os
import sys
import uuid

from langchain.agents import create_agent
from langchain_anthropic import ChatAnthropic
from langchain_core.tools import tool

from langchain_autessa import AutessaFirewallMiddleware, AutessaRetriever

retriever = AutessaRetriever(drive=os.environ["AUTESSA_DRIVE_ID"], top_k=4)


@tool
def search_docs(query: str) -> str:
    """Search the company's documents and return the best passages with their sources."""
    docs = retriever.invoke(query)
    return "\n\n".join(f"[{d.metadata['source']}] {d.page_content}" for d in docs) or "Nothing found."


def report(event):
    if event.verdict.stops or event.verdict.action == "MONITOR":
        print(f"(firewall: {event.phase} -> {event.verdict.action})", file=sys.stderr)


# Your own id for the person using the agent. In your app, take it from your sign-in, never from the request.
user_id = os.environ.get("DEMO_USER_ID", "demo-user")

agent = create_agent(
    ChatAnthropic(model="claude-opus-5-5"),
    tools=[search_docs],
    system_prompt="Answer from the company's documents. Cite the source path.",
    # Verifying: the answer is typed without echo and goes to Autessa's verify endpoint, never to the model.
    middleware=[
        AutessaFirewallMiddleware(
            subject_id=user_id,
            on_verdict=report,
            ask=lambda q: getpass.getpass((q.prompt or "Please verify:") + " "),
        )
    ],
)

# One thread id per conversation, made here. In your app, your server makes it and keeps it with the conversation;
# never take it from the browser.
thread_id = str(uuid.uuid4())

question = sys.argv[1] if len(sys.argv) > 1 else "What is our refund policy?"
result = agent.invoke({"messages": [{"role": "user", "content": question}]}, {"configurable": {"thread_id": thread_id}})
print(result["messages"][-1].content)
