"""Live order-path state safety: 5xx, unparsable responses, exit confirmation, wallet.

Every test here asserts the same invariant from a different failure: an order
whose outcome is unknown is submitted exactly once, trading locks, and the
ledger is aligned with the exchange's portfolio before anything else is sent.
"""

from __future__ import annotations

import asyncio
import dataclasses
import json
from collections.abc import AsyncIterator, Callable
from types import SimpleNamespace
from typing import Any, cast

import httpx
import pydantic
import pytest
from glimpse_markets import (
    AsyncClient,
    GlimpseServerError,
    GlimpseValidationError,
)
from glimpse_markets.models import (
    EnterMultiTopicMultiLegResponse,
    EnterMultiTopicTopicResult,
    PortfolioListResponse,
)
from glimpse_markets.money import Millisats, PriceUnits

from glimpse_quant_bot.config import Settings
from glimpse_quant_bot.execution import ExecutionRouter, _reported_error, key_paths
from glimpse_quant_bot.external_feeds import MarketDataHub
from glimpse_quant_bot.ledger import Ledger
from glimpse_quant_bot.lmsr_optimizer import CostQuote
from glimpse_quant_bot.strategy import GlimpseQuantStrategy, parse_wallet_millisats
from glimpse_quant_bot.types import BasketPlan, Mode, RecordKind

from .conftest import NOW
from .test_risk_reconciler import (
    BANKROLL,
    OPTION_ID,
    TOPIC_ID,
    FakeExchange,
    build,
    contracts_held,
    make_plan,
)

EXPECTED_EXIT = CostQuote(Millisats(260_000), Millisats(5_200), "local")
"""Gross 260,000 msat, commission 5,200 msat: the sale nets 254,800 msat."""


def validation_error() -> pydantic.ValidationError:
    """A real pydantic error, as the SDK raises on a 2xx body it cannot parse."""
    try:
        EnterMultiTopicMultiLegResponse.model_validate({"results": "not-a-list"})
    except pydantic.ValidationError as exc:
        return exc
    raise AssertionError("expected a ValidationError")


def decode_error() -> json.JSONDecodeError:
    try:
        json.loads("<html>502 Bad Gateway</html>")
    except json.JSONDecodeError as exc:
        return exc
    raise AssertionError("expected a JSONDecodeError")


def adopted_at_expected_cost(ledger: Ledger) -> None:
    position = ledger.positions("live")[(TOPIC_ID, OPTION_ID)]
    assert position.contracts == pytest.approx(10.0)
    assert position.cost_basis_millisats == 204_000, "adopted at the expected, nonzero cost"
    assert ledger.cash_millisats("live", BANKROLL) == int(BANKROLL) - 204_000


# --- entries: 5xx and unparsable 2xx are ambiguous in live mode ---------------


@pytest.mark.parametrize(
    "error",
    [
        pytest.param(GlimpseServerError(502, "BAD_GATEWAY"), id="5xx"),
        pytest.param(validation_error(), id="validation-error"),
        pytest.param(decode_error(), id="json-decode-error"),
    ],
)
async def test_live_entry_that_landed_behind_an_unreadable_reply_is_adopted(
    settings: Settings, ledger: Ledger, error: Exception
) -> None:
    exchange, risk, router, invalidations = build(settings, ledger)
    exchange.enter_error = error
    exchange.fill_before_failing = True

    assert await router.enter(make_plan()) is None

    assert len(exchange.enter_calls) == 1, "never resubmitted"
    assert exchange.portfolio_calls == 1, "reconciled against the portfolio"
    adopted_at_expected_cost(ledger)
    assert not risk.locked
    assert invalidations
    notes = [r.note for r in ledger.records("live", kinds=[RecordKind.RISK_EVENT])]
    assert any("NOT retried" in note for note in notes)
    reconcile = ledger.records("live", kinds=[RecordKind.RECONCILE])[-1]
    assert ledger.payload(reconcile.record_id)["landed"] is True


async def test_live_5xx_entry_that_did_not_land_leaves_the_ledger_flat(
    settings: Settings, ledger: Ledger
) -> None:
    exchange, risk, router, _ = build(settings, ledger)
    exchange.enter_error = GlimpseServerError(503, "UNAVAILABLE")

    assert await router.enter(make_plan()) is None

    assert len(exchange.enter_calls) == 1
    assert exchange.portfolio_calls == 1
    assert contracts_held(ledger) == 0.0
    assert ledger.records("live", kinds=[RecordKind.ADJUSTMENT]) == []
    assert not risk.locked


async def test_live_4xx_is_a_clean_rejection(settings: Settings, ledger: Ledger) -> None:
    exchange, risk, router, invalidations = build(settings, ledger)
    exchange.enter_error = GlimpseValidationError(400, "BAD_REQUEST")

    assert await router.enter(make_plan()) is None

    assert exchange.portfolio_calls == 0, "a 4xx is not ambiguous"
    assert not risk.locked
    assert invalidations, "the position cache is still invalidated after a sent request"


@pytest.mark.parametrize(
    "error",
    [
        pytest.param(GlimpseServerError(502, "BAD_GATEWAY"), id="5xx"),
        pytest.param(validation_error(), id="validation-error"),
    ],
)
async def test_paper_failures_never_lock_or_reconcile(
    settings: Settings, ledger: Ledger, error: Exception
) -> None:
    exchange, risk, router, _ = build(settings, ledger, mode="dry_run")
    exchange.enter_error = error

    assert await router.enter(make_plan()) is None, "an estimate failure is not a crash"

    assert exchange.portfolio_calls == 0
    assert not risk.locked
    assert ledger.positions("dry_run") == {}
    assert ledger.records("dry_run", kinds=[RecordKind.RISK_EVENT]), "the failure is recorded"


async def test_live_basket_5xx_reconciles_every_leg_once(
    settings: Settings, ledger: Ledger
) -> None:
    exchange, risk, router, _ = build(settings, ledger)
    exchange.enter_error = GlimpseServerError(502, "BAD_GATEWAY")
    exchange.fill_before_failing = True
    leg = make_plan()
    basket = BasketPlan(
        topic_id=TOPIC_ID,
        legs=(leg,),
        cost_millisats=leg.cost_millisats,
        commission_millisats=leg.commission_millisats,
        expected_profit_millisats=leg.expected_profit_millisats,
        robust_growth=0.0,
        rationale="test basket",
    )

    assert await router.enter_baskets([basket]) == []

    assert len(exchange.enter_calls) == 1
    assert exchange.portfolio_calls == 1
    adopted_at_expected_cost(ledger)
    assert not risk.locked


# --- exits: booked only on a confirmed, readable fill -------------------------


async def open_position(
    settings: Settings, ledger: Ledger, **router_options: Any
) -> tuple[FakeExchange, ExecutionRouter, Any]:
    exchange, risk, router, _ = build(settings, ledger)
    if router_options:
        router = ExecutionRouter(
            cast(AsyncClient, exchange), ledger, risk, "live", **router_options
        )
    assert await router.enter(make_plan()) is not None
    position = ledger.positions("live")[(TOPIC_ID, OPTION_ID)]
    return exchange, router, position


def replace_exit(exchange: FakeExchange, response: Any, *, sells: bool) -> None:
    """Make the live exit return ``response``; ``sells`` says if the sale executed."""

    async def exit_consolidated(
        topic_id: int, option_id: int, shares: float | None = None, *, dry_run: bool | None = None
    ) -> Any:
        exchange.exit_calls.append((topic_id, option_id, shares, dry_run))
        if sells:
            exchange.holdings.pop((topic_id, option_id), None)
        return response

    exchange.exit_consolidated = exit_consolidated  # type: ignore[method-assign]


@pytest.mark.parametrize(
    ("response", "sells"),
    [
        pytest.param({"success": False, "message": "MARKET_CLOSED"}, False, id="success-false"),
        pytest.param({"success": True, "error": "INSUFFICIENT_SHARES"}, False, id="error-string"),
        pytest.param({"success": True, "message": {}}, True, id="no-proceeds-but-sold"),
        pytest.param(None, True, id="null-body-but-sold"),
        pytest.param({"total_proceeds_millisats": "n/a"}, False, id="unreadable-proceeds"),
    ],
)
async def test_unconfirmed_live_exit_books_nothing_and_reconciles(
    settings: Settings, ledger: Ledger, response: Any, sells: bool
) -> None:
    exchange, router, position = await open_position(settings, ledger)
    portfolio_calls = exchange.portfolio_calls
    replace_exit(exchange, response, sells=sells)

    record = await router.exit(position, 10.0, EXPECTED_EXIT, PriceUnits(29.0), 0.30, "tp")

    assert record is None
    assert len(exchange.exit_calls) == 1, "an unconfirmed exit is never resubmitted"
    assert exchange.portfolio_calls == portfolio_calls + 1
    assert ledger.records("live", kinds=[RecordKind.EXIT]) == [], "no exit booked on a guess"
    if sells:
        # The exchange sold: the reconcile removes the position at the expected net.
        assert contracts_held(ledger) == 0.0
        assert ledger.cash_millisats("live", BANKROLL) == int(BANKROLL) - 204_000 + 254_800
    else:
        assert contracts_held(ledger) == pytest.approx(10.0), "the position is not deleted"
        assert ledger.cash_millisats("live", BANKROLL) == int(BANKROLL) - 204_000


async def test_live_exit_5xx_is_ambiguous(settings: Settings, ledger: Ledger) -> None:
    exchange, router, position = await open_position(settings, ledger)
    exchange.exit_error = GlimpseServerError(500, "INTERNAL")
    exchange.holdings.clear()  # the sale executed before the error

    assert await router.exit(position, 10.0, EXPECTED_EXIT, PriceUnits(29.0), 0.3, "tp") is None
    assert len(exchange.exit_calls) == 1
    assert contracts_held(ledger) == 0.0
    assert ledger.cash_millisats("live", BANKROLL) == int(BANKROLL) - 204_000 + 254_800


@pytest.mark.parametrize(
    ("response", "options", "basis"),
    [
        pytest.param(
            {
                "success": True,
                "message": {"total_proceeds_millisats": 260_000, "commission_millisats": 5_200},
            },
            {},
            "gross (inferred from commission)",
            id="gross-inferred",
        ),
        pytest.param(
            {"success": True, "total_proceeds_millisats": 254_800, "commission_millisats": 5_200},
            {},
            "net (inferred from commission)",
            id="net-inferred",
        ),
        pytest.param(
            {"proceeds_millisats": 254_800},
            {"exit_proceeds_are_net": True},
            "net (configured)",
            id="net-configured-no-commission",
        ),
        pytest.param(
            {"proceeds_millisats": "254800", "total_commission_millisats": 5_200},
            {"exit_proceeds_are_net": True},
            "net (configured)",
            id="net-configured-string",
        ),
        pytest.param(
            {"proceeds_millisats": 260_000.0, "total_commission_millisats": 5_200},
            {"exit_proceeds_are_net": False},
            "gross (configured)",
            id="gross-configured",
        ),
    ],
)
async def test_confirmed_live_exit_books_net_proceeds_exactly_once(
    settings: Settings, ledger: Ledger, response: Any, options: dict[str, Any], basis: str
) -> None:
    exchange, router, position = await open_position(settings, ledger, **options)
    replace_exit(exchange, response, sells=True)

    record = await router.exit(position, 10.0, EXPECTED_EXIT, PriceUnits(29.0), 0.3, "tp")

    assert record is not None
    assert record.cash_flow_millisats == 254_800, "commission is subtracted once, not twice"
    assert record.realized_pnl_millisats == 254_800 - 204_000
    assert ledger.cash_millisats("live", BANKROLL) == int(BANKROLL) - 204_000 + 254_800
    assert basis in record.note
    assert "response keys:" in record.note
    assert "254800" not in record.note, "keys only, no values"
    assert "260000" not in record.note


def test_key_paths_lists_names_not_values() -> None:
    assert key_paths({"a": {"b": 1}, "c": [{"d": 2}]}) == ["a", "a.b", "c", "c[].d"]


@pytest.mark.parametrize(
    ("response", "cash_flow"),
    [
        # Slippage: the fill differs from the 260,000 estimate; the commission
        # (2% of the actual gross) still tells gross from net.
        pytest.param(
            {"total_proceeds_millisats": 255_000, "commission_millisats": 5_100},
            249_900,
            id="gross-below-estimate",
        ),
        pytest.param(
            {"total_proceeds_millisats": 259_700, "commission_millisats": 5_300},
            259_700,
            id="net-above-estimate",
        ),
    ],
)
async def test_gross_net_inference_survives_slippage(
    settings: Settings, ledger: Ledger, response: Any, cash_flow: int
) -> None:
    exchange, router, position = await open_position(settings, ledger)
    replace_exit(exchange, response, sells=True)
    record = await router.exit(position, 10.0, EXPECTED_EXIT, PriceUnits(29.0), 0.3, "tp")
    assert record is not None
    assert record.cash_flow_millisats == cash_flow


@pytest.mark.parametrize(
    "response",
    [
        pytest.param({"total_proceeds_millisats": 260_000}, id="no-commission"),
        pytest.param(
            {"total_proceeds_millisats": 200_000, "commission_millisats": 5_200},
            id="neither-reading-fits",
        ),
        pytest.param(
            {"total_proceeds_millisats": 49_500, "commission_millisats": 990},
            id="commission-too-small-to-tell",
        ),
    ],
)
async def test_unknown_proceeds_basis_is_ambiguous_not_guessed(
    settings: Settings, ledger: Ledger, response: Any
) -> None:
    exchange, router, position = await open_position(settings, ledger)
    replace_exit(exchange, response, sells=True)
    assert await router.exit(position, 10.0, EXPECTED_EXIT, PriceUnits(29.0), 0.3, "tp") is None
    assert len(exchange.exit_calls) == 1
    assert ledger.records("live", kinds=[RecordKind.EXIT]) == []
    assert contracts_held(ledger) == 0.0, "reconciled at the expected net instead"
    assert ledger.cash_millisats("live", BANKROLL) == int(BANKROLL) - 204_000 + 254_800


@pytest.mark.parametrize(
    ("payload", "error"),
    [
        ({"error": "INSUFFICIENT_SHARES"}, "INSUFFICIENT_SHARES"),
        ({"message": {"errors": ["closed", ""]}}, "closed"),
        ({"errors": [{"detail": "bad leg"}]}, "bad leg"),
        ({"error": None, "errors": []}, None),
        ({"error": False, "errors": {}}, None),
        ({"error": "  "}, None),
        ({"message": {"legs": [{"error": "deep diagnostic"}]}}, None),
        ({"message": {"inner": {"error": "too deep"}}}, None),
        (None, None),
        (["error"], None),
    ],
)
def test_reported_error_reads_only_text_near_the_top(payload: Any, error: str | None) -> None:
    assert _reported_error(payload) == error


# --- live entry replies that do not say what happened ---------------------------


def replace_enter(exchange: FakeExchange, response: EnterMultiTopicMultiLegResponse) -> None:
    """Live entries fill every leg but reply with ``response``."""

    async def enter_multi_topic_multi_leg(topics: list[Any], *, dry_run: bool | None = None) -> Any:
        exchange.enter_calls.append((topics, dry_run))
        for group in topics:
            for leg in group.legs:
                key = (group.topic_id, leg.option_id)
                exchange.holdings[key] = exchange.holdings.get(key, 0.0) + leg.contracts
        return response

    exchange.enter_multi_topic_multi_leg = enter_multi_topic_multi_leg  # type: ignore[method-assign]


@pytest.mark.parametrize(
    "response",
    [
        pytest.param(EnterMultiTopicMultiLegResponse(), id="results-null"),
        pytest.param(EnterMultiTopicMultiLegResponse(results=[]), id="results-empty"),
    ],
)
async def test_live_entry_reply_without_an_outcome_is_ambiguous(
    settings: Settings, ledger: Ledger, response: EnterMultiTopicMultiLegResponse
) -> None:
    exchange, risk, router, _ = build(settings, ledger)
    replace_enter(exchange, response)

    assert await router.enter(make_plan()) is None
    assert len(exchange.enter_calls) == 1
    assert exchange.portfolio_calls == 1
    adopted_at_expected_cost(ledger)
    assert not risk.locked


async def test_live_entry_outcome_error_is_a_clean_rejection(
    settings: Settings, ledger: Ledger
) -> None:
    exchange, risk, router, invalidations = build(settings, ledger)
    response = EnterMultiTopicMultiLegResponse(
        results=[EnterMultiTopicTopicResult(topic_id=TOPIC_ID, error="TOPIC_CLOSED")]
    )
    replace_enter(exchange, response)
    exchange.holdings.clear()

    async def rejects(topics: list[Any], *, dry_run: bool | None = None) -> Any:
        exchange.enter_calls.append((topics, dry_run))
        return response

    exchange.enter_multi_topic_multi_leg = rejects  # type: ignore[method-assign]

    assert await router.enter(make_plan()) is None
    assert exchange.portfolio_calls == 0
    assert not risk.locked
    assert invalidations, "caches dropped after any attempt"


async def test_live_basket_missing_group_is_reconciled_after_booking_the_rest(
    settings: Settings, ledger: Ledger
) -> None:
    exchange, risk, router, _ = build(settings, ledger)
    other_topic = TOPIC_ID + 1
    first, second = make_plan(), dataclasses.replace(make_plan(), topic_id=other_topic)
    baskets = [
        BasketPlan(
            topic_id=leg.topic_id,
            legs=(leg,),
            cost_millisats=leg.cost_millisats,
            commission_millisats=leg.commission_millisats,
            expected_profit_millisats=leg.expected_profit_millisats,
            robust_growth=0.0,
            rationale="test basket",
        )
        for leg in (first, second)
    ]
    replace_enter(
        exchange,
        EnterMultiTopicMultiLegResponse(
            results=[
                EnterMultiTopicTopicResult(
                    topic_id=TOPIC_ID,
                    trade_id="t-1",
                    total_cost_millisats=Millisats(200_000),
                    commission_millisats=Millisats(4_000),
                )
            ]
        ),
    )

    records = await router.enter_baskets(baskets)

    assert len(records) == 1, "the confirmed group is booked from its outcome"
    assert exchange.portfolio_calls == 1, "the missing group is reconciled"
    positions = ledger.positions("live")
    assert positions[(TOPIC_ID, OPTION_ID)].cost_basis_millisats == 204_000
    assert positions[(other_topic, OPTION_ID)].cost_basis_millisats == 204_000
    assert not risk.locked


async def test_undecodable_live_reply_is_ambiguous(settings: Settings, ledger: Ledger) -> None:
    exchange, risk, router, _ = build(settings, ledger)
    exchange.enter_error = httpx.DecodingError("bad gzip")
    exchange.fill_before_failing = True

    assert await router.enter(make_plan()) is None
    assert exchange.portfolio_calls == 1
    adopted_at_expected_cost(ledger)
    assert not risk.locked


# --- cancellation and concurrent tasks ------------------------------------------


def blocking_enter(exchange: FakeExchange, release: asyncio.Event) -> asyncio.Event:
    """Live entries fill, then wait for ``release`` before replying."""
    started = asyncio.Event()
    original = exchange.enter_multi_topic_multi_leg

    async def enter_multi_topic_multi_leg(topics: list[Any], *, dry_run: bool | None = None) -> Any:
        result = await original(topics, dry_run=dry_run)
        started.set()
        await release.wait()
        return result

    exchange.enter_multi_topic_multi_leg = enter_multi_topic_multi_leg  # type: ignore[method-assign]
    return started


async def test_cancelled_live_order_locks_and_is_reconciled_at_its_intent_cost(
    settings: Settings, ledger: Ledger
) -> None:
    exchange, risk, router, _ = build(settings, ledger)
    started = blocking_enter(exchange, asyncio.Event())

    task = asyncio.create_task(router.enter(make_plan()))
    await started.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert risk.locked, "outcome unknown: trading locks"
    assert risk.inflight == 0
    assert len(risk.pending) == 1
    assert ledger.positions("live") == {}

    report = await risk.reconcile(cast(AsyncClient, exchange))
    assert report.ok
    adopted_at_expected_cost(ledger)
    assert list(risk.pending) == [], "resolved by the reconcile"
    assert risk.lock_reason is None


async def test_paper_cancellation_does_not_lock(settings: Settings, ledger: Ledger) -> None:
    exchange, risk, router, _ = build(settings, ledger, mode="dry_run")
    started = blocking_enter(exchange, asyncio.Event())
    task = asyncio.create_task(router.enter(make_plan()))
    await started.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert not risk.locked
    assert risk.pending == ()


async def test_reconcile_waits_for_an_in_flight_order_and_never_double_books(
    settings: Settings, ledger: Ledger
) -> None:
    exchange, risk, router, _ = build(settings, ledger)
    release = asyncio.Event()
    started = blocking_enter(exchange, release)

    order = asyncio.create_task(router.enter(make_plan()))
    await started.wait()
    # The exchange already holds the fill; the reply has not arrived.
    reconcile = asyncio.create_task(risk.reconcile(cast(AsyncClient, exchange)))
    await asyncio.sleep(0.12)
    assert not reconcile.done(), "reconcile waits for the in-flight reply"
    assert exchange.portfolio_calls == 0
    assert risk.locked, "no new order may start meanwhile"

    release.set()
    assert await order is not None
    report = await reconcile
    assert report.ok
    assert report.discrepancies == (), "the fill was booked once, from its reply"
    position = ledger.positions("live")[(TOPIC_ID, OPTION_ID)]
    assert position.contracts == pytest.approx(10.0)
    assert ledger.cash_millisats("live", BANKROLL) == int(BANKROLL) - 204_000


async def test_reconcile_stays_locked_when_an_order_never_returns(
    settings: Settings, ledger: Ledger
) -> None:
    exchange, risk, router, _ = build(settings, ledger)
    release = asyncio.Event()
    started = blocking_enter(exchange, release)
    order = asyncio.create_task(router.enter(make_plan()))
    await started.wait()

    report = await risk.reconcile(cast(AsyncClient, exchange), idle_timeout=0.1)
    assert not report.ok
    assert risk.locked
    assert exchange.portfolio_calls == 0

    release.set()
    await order


async def test_submissions_counter_counts_every_attempt(settings: Settings, ledger: Ledger) -> None:
    exchange, _, router, _ = build(settings, ledger)
    assert router.submissions == 0
    assert await router.enter(make_plan()) is not None
    exchange.enter_error = GlimpseValidationError(422, "BAD_LEG")
    assert await router.enter(make_plan()) is None
    assert router.submissions == 2, "fills and rejections both count"


# --- reconcile survives an unparsable portfolio --------------------------------


async def test_unparsable_portfolio_keeps_trading_locked(
    settings: Settings, ledger: Ledger
) -> None:
    exchange, risk, router, _ = build(settings, ledger)
    exchange.enter_error = GlimpseServerError(502, "BAD_GATEWAY")
    exchange.fill_before_failing = True
    try:
        PortfolioListResponse.model_validate({"message": "garbage"})
    except pydantic.ValidationError as exc:
        exchange.portfolio_error = exc

    assert await router.enter(make_plan()) is None  # must not raise
    assert risk.locked
    assert not risk.entries_allowed
    report = await risk.reconcile(cast(AsyncClient, exchange))
    assert not report.ok
    assert risk.locked

    exchange.portfolio_error = None
    assert (await risk.reconcile(cast(AsyncClient, exchange))).ok
    assert risk.lock_reason is None
    assert len(exchange.enter_calls) == 1


# --- wallet ------------------------------------------------------------------


@pytest.mark.parametrize(
    ("payload", "key", "unit", "expected"),
    [
        ({"balance": 123}, None, None, None),
        ({"available_balance": 123}, None, None, None),
        ({"data": {"balance_millisats": 5_000}}, None, None, 5_000),
        ({"data": [{"available_balance_millisats": "7000"}]}, None, None, 7_000),
        ({"balance": 123}, "balance", "sat", 123_000),
        ({"balance": 123}, "balance", "msat", 123),
        ({"wallet": {"sats": 2.5}}, "sats", "sat", 2_500),
        ({"x_millisats": 9}, "x_millisats", None, 9),
        ({"balance_millisats": True}, None, None, None),
        ({"balance_millisats": -5}, None, None, None),
        ({"balance_millisats": "nan"}, None, None, None),
        ([], None, None, None),
    ],
)
def test_wallet_is_read_only_from_unambiguous_keys(
    payload: Any, key: str | None, unit: Any, expected: int | None
) -> None:
    assert parse_wallet_millisats(payload, key, unit) == expected


def test_wallet_settings_must_name_a_unit(make_settings: Callable[..., Settings]) -> None:
    with pytest.raises(pydantic.ValidationError):
        make_settings(wallet_key="balance")
    with pytest.raises(pydantic.ValidationError):
        make_settings(wallet_unit="sat")
    assert make_settings(wallet_key="balance_millisats").wallet_unit is None
    assert make_settings(wallet_key="balance", wallet_unit="sat").wallet_key == "balance"


class FakeWalletClient:
    def __init__(self, payload: Any) -> None:
        self.payload = payload
        self.calls = 0

    async def wallet_balance(self) -> Any:
        self.calls += 1
        return self.payload


@pytest.fixture
async def live_strategy_factory(
    make_settings: Callable[..., Settings], ledger: Ledger
) -> AsyncIterator[Callable[..., tuple[GlimpseQuantStrategy, FakeWalletClient]]]:
    hubs: list[MarketDataHub] = []

    def build_live(
        payload: Any, mode: Mode = "live", **overrides: object
    ) -> tuple[GlimpseQuantStrategy, FakeWalletClient]:
        settings = make_settings(**overrides)
        hub = MarketDataHub(settings.assets, enable_websocket=False)
        hubs.append(hub)
        strategy = GlimpseQuantStrategy(settings, mode, ledger=ledger, hub=hub, clock=lambda: NOW)
        client = FakeWalletClient(payload)
        strategy.client = cast(AsyncClient, client)
        strategy.positions = SimpleNamespace(invalidate=lambda: None)  # type: ignore[assignment]
        return strategy, client

    yield build_live
    for hub in hubs:
        await hub.close()


async def test_unreadable_wallet_blocks_live_entries(
    live_strategy_factory: Callable[..., tuple[GlimpseQuantStrategy, FakeWalletClient]],
) -> None:
    strategy, client = live_strategy_factory({"balance": 123})
    await strategy._poll_wallet()
    assert not await strategy._live_entries_ready()

    client.payload = {"available_balance_millisats": 50_000_000}
    await strategy._poll_wallet()
    assert await strategy._live_entries_ready()
    assert int(strategy._cash()) == 50_000_000


async def test_configured_wallet_key_unblocks_entries(
    live_strategy_factory: Callable[..., tuple[GlimpseQuantStrategy, FakeWalletClient]],
) -> None:
    strategy, _ = live_strategy_factory(
        {"balance": 40_000}, wallet_key="balance", wallet_unit="sat"
    )
    await strategy._poll_wallet()
    assert await strategy._live_entries_ready()
    assert int(strategy._cash()) == 40_000_000


async def test_a_live_fill_invalidates_the_wallet_and_repolls_once(
    live_strategy_factory: Callable[..., tuple[GlimpseQuantStrategy, FakeWalletClient]],
) -> None:
    strategy, client = live_strategy_factory({"balance_millisats": 50_000_000})
    await strategy._poll_wallet()
    assert client.calls == 1

    strategy._after_trade()
    client.payload = {"balance_millisats": 49_796_000}
    assert await strategy._live_entries_ready()
    assert client.calls == 2, "one re-poll after the fill"
    assert int(strategy._cash()) == 49_796_000
    assert await strategy._live_entries_ready()
    assert client.calls == 2, "no further polls until the next trade"


async def test_a_wallet_that_stops_parsing_blocks_entries_again(
    live_strategy_factory: Callable[..., tuple[GlimpseQuantStrategy, FakeWalletClient]],
) -> None:
    strategy, client = live_strategy_factory({"balance_millisats": 50_000_000})
    await strategy._poll_wallet()
    strategy._after_trade()
    client.payload = {"balance": 49_796}
    assert not await strategy._live_entries_ready()


async def test_equity_is_not_marked_on_a_stale_wallet(
    live_strategy_factory: Callable[..., tuple[GlimpseQuantStrategy, FakeWalletClient]],
) -> None:
    strategy, client = live_strategy_factory({"balance_millisats": 50_000_000})
    marks: list[int] = []

    async def no_positions(now: float) -> dict[Any, Any]:
        return {}

    strategy._open_positions = no_positions  # type: ignore[method-assign]

    def update_equity(equity: Millisats, now: float | None = None) -> bool:
        marks.append(int(equity))
        return False

    strategy.risk.update_equity = update_equity  # type: ignore[method-assign]
    await strategy._poll_wallet()
    strategy._after_trade()

    client.payload = {"balance": 1}  # the re-poll cannot be read
    await strategy._mark_and_exit(NOW)
    assert marks == [], "no mark from a pre-trade wallet"

    client.payload = {"balance_millisats": 49_796_000}
    await strategy._mark_and_exit(NOW)
    assert marks == [49_796_000]


async def test_paper_mode_never_needs_a_wallet(
    live_strategy_factory: Callable[..., tuple[GlimpseQuantStrategy, FakeWalletClient]],
) -> None:
    strategy, client = live_strategy_factory({}, mode="dry_run")
    strategy._after_trade()
    assert await strategy._live_entries_ready()
    assert client.calls == 0
