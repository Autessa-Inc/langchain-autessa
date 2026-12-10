# Copyright 2026 Autessa, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Tests for AutessaCardTools against mocked HTTP and a scripted model (no network). All data is synthetic."""

from __future__ import annotations

import json

import httpx
import pytest
import respx
from langchain.agents import create_agent
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from autessa.cards import AsyncAutessaCards, AutessaCards
from autessa.core import PermissionDeniedError
from langchain_autessa import CARD_TOOL_NAMES, AutessaCardTools

BASE = "https://api.test"
KEY = "kid:sec"
CARD = "0b6f3c1e-8a2d-4c57-9e10-2f4a6b8c0d11"
CARD2 = "1c7a4d2f-9b3e-4d68-8f21-3a5b7c9d1e22"
REQ = "7d3e5a10-2b4c-4e8f-9a61-0c5d2f7b8e94"
VENDOR = "5a9c1d2e-3f40-4b51-8c62-7d83e94f0a15"
NUMBER = "4242424242424242"


def _intent(status, **extra):
    body = {"id": REQ, "cardId": CARD, "type": "PURCHASE", "status": status, "merchantName": "Staples",
            "amountCents": 4250, "currency": "usd"}
    body.update(extra)
    return httpx.Response(200, json={"request": body})


def _toolkit(**opts):
    return AutessaCardTools.from_api(
        cards=AutessaCards(KEY, base_url=BASE), async_cards=AsyncAutessaCards(KEY, base_url=BASE), **opts
    )


def _tool(toolkit, name):
    return next(t for t in toolkit.get_tools() if t.name == name)


def _call(tool, args):
    return tool.invoke({"type": "tool_call", "name": tool.name, "args": args, "id": "c1"})


def test_the_tools_and_their_arguments():
    toolkit = _toolkit()
    assert tuple(t.name for t in toolkit.get_tools()) == CARD_TOOL_NAMES
    purchase = _tool(toolkit, "request_purchase")
    assert {"merchant", "amountCents", "reason", "items", "cardId"} <= set(purchase.args)
    assert purchase.description.startswith("Ask to buy something once.")
    assert set(_tool(toolkit, "check_payment_request").args) == {"requestId"}
    assert [t.name for t in _toolkit(only=["request_purchase", "check_payment_request"]).get_tools()] == [
        "request_purchase", "check_payment_request"]
    assert "pay_bill" not in [t.name for t in _toolkit(exclude=["pay_bill"]).get_tools()]


@respx.mock
def test_purchase_uses_the_keys_only_card_and_returns_a_summary():
    respx.post(f"{BASE}/clients/cards/cards").mock(return_value=httpx.Response(200, json={"cards": [{"id": CARD, "name": "Ops"}]}))
    create = respx.post(f"{BASE}/clients/cards/intents").mock(return_value=_intent("PENDING_APPROVAL"))
    seen = []
    msg = _call(_tool(_toolkit(on_request=lambda r: seen.append(r.status)), "request_purchase"), {
        "merchant": "Staples", "amountCents": 4250, "reason": "Printer paper",
        "items": [{"name": "Paper", "quantity": 5, "unitPriceCents": 850}]})
    assert isinstance(msg, ToolMessage)
    assert msg.content == (f"Waiting for a person to approve: purchase of $42.50 at Staples. A person was asked to approve "
                           f"it. Request {REQ}. Call check_payment_request with this request id to wait for the decision.")
    assert msg.artifact["id"] == REQ and msg.artifact["status"] == "PENDING_APPROVAL"
    assert seen == ["PENDING_APPROVAL"]
    assert json.loads(create.calls.last.request.content) == {
        "cardId": CARD, "type": "PURCHASE", "merchantName": "Staples", "amountCents": 4250, "currency": "usd",
        "items": [{"name": "Paper", "quantity": 5, "unitPriceCents": 850}], "reason": "Printer paper"}


@respx.mock
def test_several_cards_need_a_card_id_and_the_model_is_told():
    respx.post(f"{BASE}/clients/cards/cards").mock(
        return_value=httpx.Response(200, json={"cards": [{"id": CARD, "name": "Ops"}, {"id": CARD2, "name": "Travel"}]}))
    msg = _call(_tool(_toolkit(), "request_purchase"), {"merchant": "Staples", "amountCents": 100, "reason": "Pens"})
    assert msg.content == ("Couldn't ask to make a purchase: This key has more than one card: pass \"cardId\" "
                           "(see list_payment_cards).")
    assert msg.artifact is None
    route = respx.post(f"{BASE}/clients/cards/intents").mock(return_value=_intent("APPROVED"))
    _call(_tool(_toolkit(card_id=CARD2), "request_purchase"), {"merchant": "Staples", "amountCents": 100, "reason": "Pens"})
    assert json.loads(route.calls.last.request.content)["cardId"] == CARD2


@respx.mock
def test_subscription_bill_cancel_cards_balance_and_vendors():
    create = respx.post(f"{BASE}/clients/cards/intents").mock(return_value=_intent(
        "APPROVED", type="BILL_PAY", merchantName=None, vendorId=VENDOR, amountCents=48000, invoiceRef="INV-1"))
    respx.post(f"{BASE}/clients/cards/intents/cancel").mock(return_value=_intent("CANCELED"))
    respx.post(f"{BASE}/clients/cards/cards").mock(return_value=httpx.Response(200, json={"cards": [{"id": CARD, "name": "Ops", "status": "ACTIVE"}]}))
    respx.post(f"{BASE}/clients/cards/balance").mock(return_value=httpx.Response(200, json={"spendableCents": 20000, "leftTodayCents": 20000}))
    respx.post(f"{BASE}/clients/cards/vendors").mock(return_value=httpx.Response(200, json={"vendors": [{"id": VENDOR, "name": "Acme", "status": "ACTIVE", "accountLast4": "6789"}]}))
    respx.post(f"{BASE}/clients/cards/vendors/propose").mock(return_value=httpx.Response(200, json={"vendor": {"id": VENDOR, "name": "Acme", "status": "PENDING_DETAILS"}}))
    tk = _toolkit(card_id=CARD)

    _call(_tool(tk, "request_subscription"), {"merchant": "Figma", "amountPerCycleCents": 1500, "cadence": "MONTHLY", "reason": "Seat"})
    assert json.loads(create.calls.last.request.content)["cadence"] == "MONTHLY"
    bill = _call(_tool(tk, "pay_bill"), {"vendorId": VENDOR, "amountCents": 48000, "invoiceRef": "INV-1"})
    assert bill.content == f"Approved: bill payment of $480.00 for invoice INV-1. The payment was sent. Request {REQ}."
    assert _call(_tool(tk, "cancel_payment_request"), {"requestId": REQ}).content == (
        f"Canceled: purchase of $42.50 at Staples. Request {REQ}.")
    assert _call(_tool(tk, "list_payment_cards"), {}).content == (
        f"Cards you may pay with:\n- Ops (id {CARD}): ACTIVE, a single-use card per purchase, bill pay off.")
    assert _call(_tool(tk, "card_balance"), {}).content == (
        "Can pay up to $200.00 in one payment right now. Left on the card: $200.00 today.")
    assert _call(_tool(tk, "list_vendors"), {}).content == (
        f"Vendors:\n- Acme (id {VENDOR}): ready to pay, account ••••6789, never paid before (the first payment needs "
        "a person's approval).")
    assert _call(_tool(tk, "propose_vendor"), {"name": "Acme"}).content.startswith(f"Suggested Acme (id {VENDOR}).")


@respx.mock
def test_check_waits_then_says_to_call_again():
    get = respx.post(f"{BASE}/clients/cards/intents/get").mock(return_value=_intent("PENDING_APPROVAL"))
    msg = _call(_tool(_toolkit(check_wait_seconds=0), "check_payment_request"), {"requestId": REQ})
    assert msg.content.endswith("It is still waiting: call check_payment_request again with the same request id.")
    assert json.loads(get.calls.last.request.content) == {"id": REQ}
    get.mock(return_value=_intent("DECLINED", declineReason="Over the per-payment cap"))
    assert _call(_tool(_toolkit(), "check_payment_request"), {"requestId": REQ}).content == (
        f"Declined: purchase of $42.50 at Staples. Reason: Over the per-payment cap. Request {REQ}. Do not ask for the "
        "same payment again unless something changes; tell the user why it was declined.")
    assert json.loads(get.calls.last.request.content)["waitSeconds"] == 60


@respx.mock
def test_errors_the_model_can_fix_come_back_as_text_others_raise():
    route = respx.post(f"{BASE}/clients/cards/intents").mock(
        return_value=httpx.Response(422, json={"errors": ["The card provider refused this merchant."]}))
    tk = _toolkit(card_id=CARD)
    args = {"merchant": "Staples", "amountCents": 100, "reason": "Pens"}
    assert _call(_tool(tk, "request_purchase"), args).content == (
        "Couldn't ask to make a purchase: The card provider refused this merchant.")
    route.mock(return_value=httpx.Response(403, json={"errors": ["This card isn't bound to this key."]}))
    with pytest.raises(PermissionDeniedError):
        _call(_tool(tk, "request_purchase"), args)


class _ToolModel(GenericFakeChatModel):
    def bind_tools(self, tools, **kwargs):  # noqa: ANN001
        return self


@respx.mock
async def test_agent_loop_never_shows_the_model_a_card_number():
    respx.post(f"{BASE}/clients/cards/intents").mock(return_value=_intent("PENDING_APPROVAL"))
    respx.post(f"{BASE}/clients/cards/intents/get").mock(
        return_value=_intent("APPROVED", cardSummary=f"card ready {NUMBER}"))  # even a server slip is hidden
    card = respx.post(f"{BASE}/clients/cards/intents/card").mock(return_value=httpx.Response(200, json={"number": NUMBER}))
    model = _ToolModel(messages=iter([
        AIMessage("", tool_calls=[{"name": "request_purchase", "id": "c1",
                                   "args": {"merchant": "Staples", "amountCents": 4250, "reason": "Paper"}}]),
        AIMessage("", tool_calls=[{"name": "check_payment_request", "id": "c2", "args": {"requestId": REQ}}]),
        AIMessage("Approved. Checking out now."),
    ]))
    agent = create_agent(model, tools=_toolkit(card_id=CARD).get_tools())
    result = await agent.ainvoke({"messages": [HumanMessage("Buy printer paper at Staples.")]})
    tool_msgs = [m for m in result["messages"] if isinstance(m, ToolMessage)]
    assert len(tool_msgs) == 2 and tool_msgs[-1].artifact["status"] == "APPROVED"
    for m in result["messages"]:
        assert NUMBER not in str(m.content)
    assert not card.called
