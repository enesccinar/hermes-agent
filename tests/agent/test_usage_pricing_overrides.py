"""pricing.overrides in config.yaml: the user's own prices for routes no price source knows.

End to end against the sandboxed HERMES_HOME (tests/conftest.py): each test writes a real config.yaml
and goes through load_config like a running agent does.
"""
import json
import os
from decimal import Decimal
from pathlib import Path

import pytest

from agent.usage_pricing import CanonicalUsage, estimate_usage_cost, get_pricing_entry

ROUTER = "http://127.0.0.1:20128/v1"
OPUS = {"model": "dev-architect", "base_url": ROUTER, "input": 4, "output": 20, "cache_read": 0.2, "cache_write": 5}


@pytest.fixture
def write_config(monkeypatch):
    # The local router's /models has no prices; never reach the network either way.
    monkeypatch.setattr("agent.usage_pricing.fetch_endpoint_model_metadata", lambda *_a, **_k: {})

    def write(overrides):
        path = Path(os.environ["HERMES_HOME"]) / "config.yaml"
        path.write_text(json.dumps({"pricing": {"overrides": overrides}}))  # JSON is valid YAML
        return path

    return write


def usage(**kw):
    return CanonicalUsage(**{"input_tokens": 0, "output_tokens": 0, "cache_read_tokens": 0, "cache_write_tokens": 0, **kw})


def test_local_router_alias_is_unknown_without_an_override(write_config):
    write_config([])
    result = estimate_usage_cost("dev-architect", usage(input_tokens=1000), provider="custom", base_url=ROUTER)
    assert result.status == "unknown"


def test_override_prices_every_bucket(write_config):
    write_config([OPUS])
    u = usage(input_tokens=2, output_tokens=572, cache_read_tokens=55_194, cache_write_tokens=1_895)
    result = estimate_usage_cost("dev-architect", u, provider="custom", base_url=ROUTER)
    expected = (Decimal(2) * 4 + Decimal(572) * 20 + Decimal(55_194) * Decimal("0.2") + Decimal(1_895) * 5) / Decimal(1_000_000)
    assert result.status == "estimated"
    assert result.source == "user_override"
    assert result.amount_usd == expected
    assert result.pricing_version == "config:pricing.overrides"


def test_glob_first_match_and_base_url_trailing_slash(write_config):
    write_config([{"model": "dev-main", "base_url": ROUTER + "/", "input": 3, "output": 15},
                  {"model": "dev-*", "input": 99, "output": 99}])
    entry = get_pricing_entry("dev-main", provider="custom", base_url=ROUTER)
    assert (entry.input_cost_per_million, entry.output_cost_per_million) == (Decimal(3), Decimal(15))
    entry = get_pricing_entry("dev-worker", provider="custom", base_url=ROUTER)
    assert entry.input_cost_per_million == Decimal(99)


def test_base_url_must_match_when_given(write_config):
    write_config([OPUS])
    assert get_pricing_entry("dev-architect", provider="custom", base_url="http://127.0.0.1:9999/v1") is None
    assert get_pricing_entry("dev-architect", provider="custom", base_url=None) is None


def test_missing_rate_stays_unknown_not_free(write_config):
    write_config([{"model": "dev-architect", "input": 4, "output": 20}])
    result = estimate_usage_cost("dev-architect", usage(input_tokens=10, cache_read_tokens=100),
                                 provider="custom", base_url=ROUTER)
    assert result.status == "unknown"
    assert result.source == "user_override"
    ok = estimate_usage_cost("dev-architect", usage(input_tokens=1_000_000), provider="custom", base_url=ROUTER)
    assert ok.amount_usd == Decimal(4)


@pytest.mark.parametrize("bad", [
    {"input": 4},                                   # no model
    {"model": "", "input": 4},                      # empty model
    {"model": "dev-architect", "input": -1},        # negative
    {"model": "dev-architect", "input": "lots"},    # not a number
    {"model": "dev-architect", "input": True},      # bool is not a price
    {"model": "dev-architect", "input": "NaN"},     # not finite
    {"model": "dev-architect"},                     # no rates at all
    "dev-architect: 4",                             # not a mapping
])
def test_malformed_entries_are_skipped(write_config, bad):
    write_config([bad, {"model": "dev-*", "input": 7, "output": 7}])
    entry = get_pricing_entry("dev-architect", provider="custom", base_url=ROUTER)
    assert entry.input_cost_per_million == Decimal(7)


def test_override_wins_over_bundled_prices(write_config):
    write_config([{"model": "deepseek-chat", "input": 1, "output": 1}])
    entry = get_pricing_entry("deepseek-chat", provider="deepseek", base_url="https://api.deepseek.com/v1")
    assert entry.source == "user_override"
    assert entry.input_cost_per_million == Decimal(1)


def test_non_list_overrides_are_ignored(write_config):
    path = write_config([])
    path.write_text(json.dumps({"pricing": {"overrides": {"model": "dev-architect", "input": 4}}}))
    assert get_pricing_entry("dev-architect", provider="custom", base_url=ROUTER) is None
