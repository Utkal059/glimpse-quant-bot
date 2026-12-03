"""One quote currency for spot (research doc, bug #3).

Binance quotes in USDT, Coinbase and Kraken in USD. The fixture uses the basis
measured on 2026-12-03: USDT/USD = 0.99873, so Binance prints 12.7 bp above
the USD price, and the two USD venues sit 5 bp apart.
"""

from __future__ import annotations

import math
import statistics
import time
from collections.abc import AsyncIterator, Callable
from typing import Any

import httpx
import pytest
from pydantic import ValidationError

from glimpse_quant_bot.config import Settings
from glimpse_quant_bot.external_feeds import (
    BinanceSpot,
    CoinbaseSpot,
    FeedError,
    KrakenSpot,
    MarketDataHub,
    SpotQuote,
    convert_quote,
)
from glimpse_quant_bot.types import AssetType

USD_PRICE = 100_000.0
USDT_USD = 0.99873
BINANCE = USD_PRICE / USDT_USD  # +12.7 bp in USDT terms
COINBASE = USD_PRICE * (1 + 2.5e-4)
KRAKEN = USD_PRICE * (1 - 2.5e-4)
BTC = AssetType.BTC


def bp(a: float, b: float) -> float:
    return 1.0e4 * abs(a / b - 1.0)


class _Fake:
    """Mixin: a canned ticker and USDT/USD rate, with call counters."""

    price: float | None
    rate: float | None
    ticker_calls: int
    rate_calls: int

    def setup(self, price: float | None, rate: float | None) -> None:
        self.price, self.rate = price, rate
        self.ticker_calls = self.rate_calls = 0

    async def ticker(self, asset: AssetType) -> float:
        self.ticker_calls += 1
        if self.price is None:
            raise FeedError("down")
        return self.price

    async def usdt_usd(self) -> float:
        self.rate_calls += 1
        if self.rate is None:
            raise FeedError("no USDT pair")
        return self.rate


class FakeBinance(_Fake, BinanceSpot):
    pass


class FakeCoinbase(_Fake, CoinbaseSpot):
    pass


class FakeKraken(_Fake, KrakenSpot):
    pass


Factory = Callable[..., MarketDataHub]


@pytest.fixture
async def make_hub() -> AsyncIterator[Factory]:
    hubs: list[MarketDataHub] = []

    def build(
        binance: float | None = BINANCE,
        coinbase: float | None = COINBASE,
        kraken: float | None = KRAKEN,
        rate: float | None = USDT_USD,
        **options: Any,
    ) -> MarketDataHub:
        hub = MarketDataHub([BTC], enable_websocket=False, **options)
        http = hub._http
        venues: tuple[FakeBinance | FakeCoinbase | FakeKraken, ...] = (
            FakeBinance(http),
            FakeCoinbase(http),
            FakeKraken(http),
        )
        for venue, price in zip(venues, (binance, coinbase, kraken), strict=True):
            venue.setup(price, None if isinstance(venue, FakeBinance) else rate)
        hub._venues = venues
        hubs.append(hub)
        return hub

    yield build
    for hub in hubs:
        await hub.close()


def fakes(hub: MarketDataHub) -> list[_Fake]:
    return [venue for venue in hub._venues if isinstance(venue, _Fake)]


async def test_all_venues_are_converted_to_usd_before_the_median(make_hub: Factory) -> None:
    quote = await make_hub().spot(BTC)
    assert quote.quote == "USD"
    assert quote.basis_adjusted
    assert quote.price == pytest.approx(USD_PRICE, rel=1e-9)
    assert quote.usdt_usd == pytest.approx(USDT_USD)
    assert quote.usd_to_quote == 1.0
    assert set(quote.sources) == {"binance", "coinbase", "kraken"}
    assert quote.basis_bps == pytest.approx(1.0e4 * (BINANCE / USD_PRICE - 1.0))


@pytest.mark.parametrize("dropped", ["coinbase", "kraken"])
async def test_losing_a_usd_venue_moves_the_anchor_less_than_3bp(
    make_hub: Factory, dropped: str
) -> None:
    full = (await make_hub().spot(BTC)).price
    partial = (await make_hub(**{dropped: None}).spot(BTC)).price
    assert bp(partial, full) < 3.0
    assert bp(partial, USD_PRICE) < 3.0
    # The unconverted median (the old behaviour) sat > 5 bp above the USD price.
    usd = KRAKEN if dropped == "coinbase" else COINBASE
    assert bp(statistics.median([BINANCE, usd]), USD_PRICE) > 5.0


async def test_the_rate_is_fetched_once_per_ttl(make_hub: Factory) -> None:
    hub = make_hub()
    for _ in range(5):
        await hub._spot(BTC)  # bypass the 2 s spot cache: convert every time
    rate_calls = [venue.rate_calls for venue in fakes(hub) if venue.rate is not None]
    assert rate_calls == [1, 1], "one USDT/USD fetch per source under the 60 s TTL"


async def test_a_2pct_bad_print_is_still_rejected_after_conversion(make_hub: Factory) -> None:
    quote = await make_hub(coinbase=USD_PRICE * 1.02).spot(BTC)
    assert "coinbase" not in quote.sources
    assert quote.price == pytest.approx(statistics.median([USD_PRICE, KRAKEN]), rel=1e-9)


async def test_without_a_rate_only_usd_venues_are_used(make_hub: Factory) -> None:
    quote = await make_hub(rate=None).spot(BTC)
    assert quote.basis_adjusted
    assert set(quote.sources) == {"coinbase", "kraken"}
    assert quote.price == pytest.approx(USD_PRICE, rel=1e-9)


@pytest.mark.parametrize("rate", [0.5, 1.2, math.nan])
async def test_an_implausible_rate_is_treated_as_missing(make_hub: Factory, rate: float) -> None:
    quote = await make_hub(rate=rate).spot(BTC)
    assert quote.usdt_usd is None
    assert set(quote.sources) == {"coinbase", "kraken"}


async def test_only_binance_and_no_rate_is_flagged_unadjusted(make_hub: Factory) -> None:
    quote = await make_hub(coinbase=None, kraken=None, rate=None).spot(BTC)
    assert not quote.basis_adjusted
    assert quote.price == pytest.approx(BINANCE)
    assert quote.sources == ("binance",)


async def test_usdt_settlement_moves_the_anchor_up_by_the_basis(make_hub: Factory) -> None:
    usd = await make_hub().spot(BTC)
    usdt = await make_hub(settlement_quote="USDT").spot(BTC)
    assert usdt.quote == "USDT"
    assert usdt.basis_adjusted
    assert 1.0e4 * (usdt.price / usd.price - 1.0) == pytest.approx(12.7, abs=0.2)
    assert usdt.usd_to_quote == pytest.approx(1.0 / USDT_USD)


async def test_usdt_settlement_without_a_rate_uses_binance_and_cannot_convert_usd(
    make_hub: Factory,
) -> None:
    quote = await make_hub(settlement_quote="USDT", rate=None).spot(BTC)
    assert quote.sources == ("binance",)
    assert quote.basis_adjusted
    assert quote.usd_to_quote is None


async def test_failed_rate_fetches_never_touch_a_venue_breaker(make_hub: Factory) -> None:
    hub = make_hub(rate=None)
    for _ in range(6):
        hub._cache = type(hub._cache)()  # no stale rate to fall back on
        hub._usdt_retry_at = 0.0  # no backoff: ask every time
        await hub._spot(BTC)
    assert [venue._failures for venue in hub._venues] == [0, 0, 0]
    assert all(venue.healthy for venue in hub._venues)


async def test_a_failed_rate_is_not_refetched_on_every_spot_refresh(make_hub: Factory) -> None:
    hub = make_hub(rate=None)
    for _ in range(5):
        await hub._spot(BTC)
    rate_calls = [venue.rate_calls for venue in fakes(hub) if not isinstance(venue, FakeBinance)]
    assert rate_calls == [1, 1], "one attempt, then a retry backoff"


async def test_rate_sources_with_an_open_breaker_are_skipped(make_hub: Factory) -> None:
    hub = make_hub()
    kraken = next(venue for venue in fakes(hub) if isinstance(venue, FakeKraken))
    kraken._open_until = time.monotonic() + 60.0
    quote = await hub._spot(BTC)
    assert kraken.rate_calls == 0
    assert quote.usdt_usd == pytest.approx(USDT_USD), "Coinbase alone supplies the rate"


async def test_one_bad_usd_print_without_a_rate_keeps_the_good_one(make_hub: Factory) -> None:
    quote = await make_hub(coinbase=USD_PRICE * 1.03, rate=None).spot(BTC)
    assert quote.sources == ("kraken",)
    assert quote.price == pytest.approx(KRAKEN)


async def test_two_inconsistent_prices_are_a_feed_error_not_a_crash(make_hub: Factory) -> None:
    hub = make_hub(binance=None, coinbase=USD_PRICE * 1.03, rate=None)
    with pytest.raises(FeedError):
        await hub.spot(BTC)


def test_convert_quote_round_trips() -> None:
    assert convert_quote(BINANCE, "USDT", "USD", USDT_USD) == pytest.approx(USD_PRICE)
    assert convert_quote(USD_PRICE, "USD", "USDT", USDT_USD) == pytest.approx(BINANCE)
    assert convert_quote(USD_PRICE, "USD", "USD", USDT_USD) == USD_PRICE


def test_spot_quote_defaults_are_usd() -> None:
    quote = SpotQuote(price=1.0, sources=("x",), ts=0.0)
    assert quote.usd_to_quote == 1.0
    assert quote.basis_adjusted


async def test_kraken_falls_back_to_the_usdtusd_pair() -> None:
    asked: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        pair = request.url.params["pair"]
        asked.append(pair)
        if pair == "USDTZUSD":
            return httpx.Response(200, json={"error": ["EQuery:Unknown asset pair"]})
        return httpx.Response(
            200, json={"error": [], "result": {"USDTUSD": {"b": ["0.9986"], "a": ["0.9988"]}}}
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        rate = await KrakenSpot(http).usdt_usd()
    assert asked == ["USDTZUSD", "USDTUSD"]
    assert rate == pytest.approx(0.9987)


def test_rate_bounds_must_bracket_parity(make_settings: Callable[..., Settings]) -> None:
    with pytest.raises(ValidationError):
        make_settings(usdt_rate_bounds=(1.01, 1.05))
    with pytest.raises(ValidationError):
        make_settings(usdt_rate_bounds=(0.0, 1.05))
    assert make_settings(usdt_rate_bounds=(0.9, 1.1)).usdt_rate_bounds == (0.9, 1.1)


def test_hub_for_settings_carries_the_knobs(make_settings: Callable[..., Settings]) -> None:
    settings = make_settings(settlement_quote="USDT", usdt_rate_ttl_seconds=30.0)
    hub = MarketDataHub.for_settings(settings, enable_websocket=False)
    assert hub._settlement_quote == "USDT"
    assert hub._usdt_rate_ttl == 30.0


# --- the forecast side -----------------------------------------------------------


def _forecast_inputs(make_settings: Callable[..., Settings]) -> tuple[Any, ...]:
    from glimpse_quant_bot.backtester import synthetic_dataset
    from glimpse_quant_bot.forecaster import fit_slow

    settings = make_settings(garch_paths=400)
    data = synthetic_dataset(seed=5, n_topics=1)
    topic = next(iter(data.topics.values())).meta
    now = float(topic.end_time_utc - 2 * 3600)
    closed = [bar for bar in data.candles[topic.asset] if bar.ts + 3600 <= now]
    return settings, topic, fit_slow(topic.asset, closed, settings, now), closed[-1].close, now


def test_unadjusted_spot_widens_the_kl_radius(make_settings: Callable[..., Settings]) -> None:
    from glimpse_quant_bot.forecaster import FastInputs, build_forecast

    settings, topic, slow, spot, now = _forecast_inputs(make_settings)
    clean = build_forecast(
        topic, slow, FastInputs(spot, None, None, None, ("t",), now), now, settings
    )
    flagged = build_forecast(
        topic,
        slow,
        FastInputs(spot, None, None, None, ("t",), now, basis_adjusted=False, basis_bps=12.7),
        now,
        settings,
    )
    assert flagged.ambiguity - clean.ambiguity == pytest.approx(settings.basis_ambiguity_nats)
    assert flagged.diagnostics["basis_unadjusted"] == 1.0
    assert flagged.diagnostics["spot_basis_bps"] == pytest.approx(12.7)
    assert flagged.probabilities == clean.probabilities, "only the radius changes"


def test_deribit_forward_is_converted_into_the_spot_currency() -> None:
    from .test_options_density import FORWARD, flat, surface_for

    surface = surface_for(flat(0.6))
    t = 2.0 / (365.0 * 24.0)
    usd = surface.forward(FORWARD, t)
    usdt = surface.forward(FORWARD / USDT_USD, t, 1.0 / USDT_USD)
    assert usdt == pytest.approx(usd / USDT_USD, rel=1e-12), "same carry in either currency"
    # Without conversion the USD forward against a USDT spot would add a bogus carry.
    assert bp(surface.forward(FORWARD / USDT_USD, t), usdt) > 0.0
