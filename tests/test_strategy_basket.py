"""Strategy-level routing of multi-bucket Kelly entries (``enable_basket_entries``).

Offline: the ``/trades/estimate`` client and the execution router are stand-ins;
the optimiser, the risk gatekeeper and the ledger are the real ones.
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Callable, Sequence
from dataclasses import dataclass
from types import SimpleNamespace
from typing import cast

import numpy as np
import pytest
from glimpse_markets import AsyncClient, TradeLeg, TradeType
from glimpse_markets.money import Millisats

from glimpse_quant_bot.config import Settings
from glimpse_quant_bot.execution import ExecutionRouter
from glimpse_quant_bot.external_feeds import MarketDataHub
from glimpse_quant_bot.forecaster import EnsembleForecast
from glimpse_quant_bot.ledger import Ledger, PositionKey
from glimpse_quant_bot.lmsr import LmsrBook
from glimpse_quant_bot.lmsr_optimizer import LocalEstimator, ServerEstimator, SlippageOptimizer
from glimpse_quant_bot.risk_manager import RiskManager
from glimpse_quant_bot.strategy import GlimpseQuantStrategy
from glimpse_quant_bot.types import (
    BasketPlan,
    LedgerRecord,
    Position,
    RecordKind,
    TopicMeta,
    TradePlan,
)

from .conftest import NOW
from .test_lmsr_optimizer import BANKROLL
from .test_robust_kelly import model_tilted


class FakeEstimateClient:
    """Answers ``estimate_trade`` from the local replica (no network)."""

    def __init__(self, book: LmsrBook, settings: Settings) -> None:
        self._local = LocalEstimator(
            lambda _topic_id: book,
            settings.fee_rate,
            Millisats(settings.min_buy_commission_millisats),
        )
        self._book = book
        self.estimates: list[list[tuple[int, float]]] = []

    async def estimate_trade(
        self, topic_id: int, trade_type: TradeType | str, legs: list[TradeLeg]
    ) -> SimpleNamespace:
        assert TradeType(trade_type) is TradeType.BUY
        pairs = [(int(leg.option_id), float(leg.contracts)) for leg in legs]
        self.estimates.append(pairs)
        quote = self._local.buy(self._book, pairs)
        return SimpleNamespace(
            total_cost_millisats=int(quote.amount_millisats),
            commission_millisats=int(quote.commission_millisats),
        )


def fill_record(plan: TradePlan) -> LedgerRecord:
    """A stand-in fill (not written to the ledger)."""
    return LedgerRecord(
        record_id=0,
        ts=NOW,
        mode="dry_run",
        kind=RecordKind.ENTRY,
        topic_id=plan.topic_id,
        option_id=plan.option_id,
        bucket_name=plan.bucket_name,
        contracts=plan.contracts,
        cash_flow_millisats=Millisats(-int(plan.all_in_millisats)),
        commission_millisats=plan.commission_millisats,
        exec_price=plan.exec_price,
        model_probability=plan.model_probability,
        market_price=plan.market_price,
        realized_pnl_millisats=Millisats(0),
        trade_id=None,
        note="recorded",
    )


class RecordingRouter(ExecutionRouter):
    """Records what would be sent; never talks to the exchange."""

    def __init__(self, client: AsyncClient, ledger: Ledger, risk: RiskManager) -> None:
        super().__init__(client, ledger, risk, "dry_run")
        self.singles: list[TradePlan] = []
        self.baskets: list[BasketPlan] = []

    async def enter(self, plan: TradePlan) -> LedgerRecord | None:
        self.singles.append(plan)
        return fill_record(plan)

    async def enter_baskets(self, baskets: Sequence[BasketPlan]) -> list[LedgerRecord]:
        self.baskets.extend(baskets)
        return [fill_record(leg) for basket in baskets for leg in basket.legs]


@dataclass
class Harness:
    strategy: GlimpseQuantStrategy
    client: FakeEstimateClient
    router: RecordingRouter
    ledger: Ledger


@pytest.fixture
async def harness_factory(
    make_settings: Callable[..., Settings], book: LmsrBook, ledger: Ledger
) -> AsyncIterator[Callable[..., Harness]]:
    hubs: list[MarketDataHub] = []

    def build(**overrides: object) -> Harness:
        settings = make_settings(**{"enable_basket_entries": True, **overrides})
        hub = MarketDataHub(settings.assets, enable_websocket=False)
        hubs.append(hub)
        strategy = GlimpseQuantStrategy(
            settings, "dry_run", ledger=ledger, hub=hub, clock=lambda: NOW
        )
        client = FakeEstimateClient(book, settings)
        strategy.client = cast(AsyncClient, client)
        router = RecordingRouter(cast(AsyncClient, client), ledger, strategy.risk)
        strategy._router = router
        return Harness(strategy, client, router, ledger)

    yield build
    for hub in hubs:
        await hub.close()


def forecast_for(topic: TopicMeta, probabilities: dict[int, float]) -> EnsembleForecast:
    return EnsembleForecast(
        topic_id=topic.topic_id,
        asset=topic.asset,
        ts=NOW,
        spot=65_000.0,
        horizon_seconds=7200.0,
        sigma=0.01,
        probabilities=probabilities,
        components={},
        weights={},
        disagreement=0.0,
        kelly_multiplier=1.0,
        ambiguity=0.0,
    )


async def try_basket(
    harness: Harness,
    topic: TopicMeta,
    book: LmsrBook,
    probabilities: dict[int, float],
    positions: dict[PositionKey, Position] | None = None,
) -> bool:
    return await harness.strategy._try_basket(
        topic,
        book,
        forecast_for(topic, probabilities),
        BANKROLL,
        BANKROLL,
        positions or {},
        NOW,
    )


def events(ledger: Ledger, kind: RecordKind) -> list[LedgerRecord]:
    return ledger.records("dry_run", [kind])


async def test_one_leg_plan_takes_the_gated_single_route(
    harness_factory: Callable[..., Harness], topic: TopicMeta, book: LmsrBook
) -> None:
    harness = harness_factory()
    model = {200: float(book.probabilities()[199]) + 0.2}
    assert await try_basket(harness, topic, book, model)
    assert harness.router.baskets == []
    assert len(harness.router.singles) == 1
    leg = harness.router.singles[0]
    assert leg.option_id == 200
    assert float(leg.net_edge_points) >= harness.strategy.settings.min_net_edge_points
    assert harness.client.estimates == [[(200, leg.contracts)]]  # one confirmation
    assert int(leg.cost_millisats) == int(book.buy_cost([(200, leg.contracts)]))
    rows = events(harness.ledger, RecordKind.ESTIMATE)
    assert len(rows) == 1  # the confirmed quote, logged once
    assert harness.ledger.payload(rows[0].record_id)["legs"] == [[200, leg.contracts]]
    assert harness.strategy.fills == 1


async def test_one_leg_plan_below_the_net_edge_gate_is_rejected_and_logged(
    harness_factory: Callable[..., Harness], topic: TopicMeta, book: LmsrBook
) -> None:
    harness = harness_factory(min_net_edge_points=60.0)
    model = {200: float(book.probabilities()[199]) + 0.2}
    assert not await try_basket(harness, topic, book, model)
    assert harness.router.singles == []
    assert harness.router.baskets == []
    rows = events(harness.ledger, RecordKind.ESTIMATE)
    assert len(rows) == 1
    assert rows[0].note.startswith("basket rejected: one-leg basket net edge")
    payload = harness.ledger.payload(rows[0].record_id)
    assert len(payload["legs"]) == 1
    assert payload["cost_millisats"] > 0


async def test_multi_leg_plan_goes_through_check_basket(
    harness_factory: Callable[..., Harness], topic: TopicMeta, book: LmsrBook
) -> None:
    harness = harness_factory()
    assert await try_basket(harness, topic, book, model_tilted(topic, book))
    assert harness.router.singles == []
    assert len(harness.router.baskets) == 1
    plan = harness.router.baskets[0]
    assert len(plan.legs) > 1
    assert harness.strategy.fills == len(plan.legs)
    estimate = events(harness.ledger, RecordKind.ESTIMATE)
    assert len(estimate) == 1
    assert harness.ledger.payload(estimate[0].record_id)["cost_millisats"] == int(
        plan.cost_millisats
    )


async def test_check_basket_block_is_logged_and_nothing_is_sent(
    harness_factory: Callable[..., Harness], topic: TopicMeta, book: LmsrBook
) -> None:
    harness = harness_factory(max_open_positions=1)
    elsewhere = Position(9_999, 1, "x", 1.0, Millisats(10_000), 0.5)
    blocked = await try_basket(
        harness, topic, book, model_tilted(topic, book), {(9_999, 1): elsewhere}
    )
    assert not blocked
    assert harness.router.singles == []
    assert harness.router.baskets == []
    risk_rows = events(harness.ledger, RecordKind.RISK_EVENT)
    assert len(risk_rows) == 1
    assert risk_rows[0].note.startswith("basket blocked: ")
    assert "open positions is the maximum" in risk_rows[0].note


async def test_rejected_plan_without_a_quote_writes_no_estimate_row(
    harness_factory: Callable[..., Harness], topic: TopicMeta, book: LmsrBook
) -> None:
    """No +EV bucket: the solve returns nothing, no estimate is requested."""
    harness = harness_factory()
    flat = {o: float(w) for o, w in zip(book.option_ids, book.probabilities(), strict=True)}
    assert np.isclose(sum(flat.values()), 1.0)
    assert not await try_basket(harness, topic, book, flat)
    assert harness.client.estimates == []
    assert events(harness.ledger, RecordKind.ESTIMATE) == []


class FailingRouter(RecordingRouter):
    """Every attempt reaches the exchange and fails (a 4xx or an ambiguous reply)."""

    async def enter(self, plan: TradePlan) -> LedgerRecord | None:
        self.submissions += 1
        self.singles.append(plan)
        return None

    async def enter_baskets(self, baskets: Sequence[BasketPlan]) -> list[LedgerRecord]:
        self.submissions += 1
        self.baskets.extend(baskets)
        return []


@pytest.mark.parametrize("basket_entries", [True, False])
async def test_a_failed_attempt_ends_the_evaluation(
    harness_factory: Callable[..., Harness],
    topic: TopicMeta,
    book: LmsrBook,
    basket_entries: bool,
) -> None:
    """After any submission positions and cash are stale: no second order this pass."""
    harness = harness_factory(enable_basket_entries=basket_entries)
    strategy = harness.strategy
    router = FailingRouter(cast(AsyncClient, harness.client), harness.ledger, strategy.risk)
    strategy._router = router
    strategy._optimizer = SlippageOptimizer(
        strategy.settings, ServerEstimator(cast(AsyncClient, harness.client))
    )
    strategy.universe.topics[topic.topic_id] = topic
    strategy.universe.books[topic.topic_id] = book
    market = book.probabilities()
    model = {option_id: float(market[option_id - 1]) + 0.25 for option_id in (199, 200, 201)}

    async def forecast(*_args: object) -> EnsembleForecast:
        return forecast_for(topic, model)

    strategy._forecaster.forecast = forecast  # type: ignore[method-assign,assignment]

    await strategy._evaluate(topic, NOW)

    assert router.submissions == 1
    assert len(router.singles) + len(router.baskets) == 1
    assert strategy.fills == 0
