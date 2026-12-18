# Copyright 2026 Autessa, Inc.
# SPDX-License-Identifier: Apache-2.0
"""The firewall client takes no ``overrides`` on inspect."""

from __future__ import annotations

import inspect

import pytest

from autessa.firewall import AsyncFirewall, Firewall


@pytest.mark.parametrize("client", [Firewall, AsyncFirewall])
def test_inspect_takes_no_overrides(client):
    assert "overrides" not in inspect.signature(client.inspect).parameters
