"""Walk-forward replay on a synthetic world with a known data-generating process."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from pathlib import Path

import numpy as np
import pytest

from glimpse_quant_bot.backtester import (
    BacktestData,
    Backtester,
    BacktestResult,
    BacktestTopic,
    book_from_snapshot,
    load_dataset,
    performance_metrics,
    save_dataset,
    synthetic_dataset,
    weights_from_quotes,
)
from glimpse_quant_bot.config import Settings
from glimpse_quant_bot.forecaster import (
    FastInputs,
    SkewStudentT,
    build_forecast,
    fit_gjr_garch,
    fit_har,
    fit_slow,
    garman_klass_variance,
    har_variance_path,
    jensen_shannon,
)
from glimpse_quant_bot.ledger import PositionKey
from glimpse_quant_bot.lmsr import GLIMPSE_ALPHA, LmsrBook, book_from_prices
from glimpse_quant_bot.recorder import ShareSnapshot, merge_snapshot, snapshot_from_book
from glimpse_quant_bot.scoring import MARKET, POOL
from glimpse_quant_bot.types import Position, RecordKind

N_TOPICS = 8


@pytest.fixture(scope="module")
def backtest_settings() -> Settings:
    # 20 sats is the liquidity-calibrated floor; fewer simulation paths keep the test fast.
    return Settings(_env_file=None, min_expected_gain_sats=20.0, garch_paths=800)


async def run(settings: Settings, mispriced: bool, seed: int = 11) -> BacktestResult:
    data = synthetic_dataset(seed=seed, n_topics=N_TOPICS, mispriced=mispriced)
    return await Backtester(settings, data).run()


async def test_replay_profits_from_mispriced_buckets(
    backtest_settings: Settings, tmp_path: Path
) -> None:
    """Stale, over-wide LS-LMSR quotes: positive P&L and ROI after all fees.

    The recording is written to disk and read back through the SDK's
    ``MarketRecorder.load`` so the test covers the real NDJSON path.
    """
    data = synthetic_dataset(seed=11, n_topics=N_TOPICS, mispriced=True)
    paths = save_dataset(data, tmp_path)
    loaded = load_dataset(paths["prices"], paths["meta"], paths["candles"], paths["spot"])
    assert set(loaded.topics) == set(data.topics)
    assert sum(len(e) for e in loaded.price_events.values()) == sum(
        len(e) for e in data.price_events.values()
    )

    result = await Backtester(backtest_settings, loaded).run()

    assert result.entries >= 20
    assert int(result.pnl_millisats) > 0
    assert result.roi > 0.0
    assert int(result.ending_equity_millisats) > int(result.starting_millisats)
    assert result.win_rate > 0.5
    assert result.sharpe > 0.0
    assert result.sortino > 0.0
    assert 0.0 <= result.max_drawdown < backtest_settings.daily_drawdown_limit
    assert int(result.commission_millisats) > 0, "fees must be charged"
    # Convergence exits fire: most positions are closed before binary settlement.
    assert result.exits > result.settlements
    # P&L is fully explained by the ledger rows (nothing is marked to model at the end).
    realised = sum(int(record.realized_pnl_millisats) for record in result.records)
    assert realised == int(result.pnl_millisats)


async def test_profit_is_robust_across_random_worlds(backtest_settings: Settings) -> None:
    outcomes = [await run(backtest_settings, mispriced=True, seed=seed) for seed in (3, 29)]
    assert all(int(result.pnl_millisats) > 0 for result in outcomes)
    assert all(result.roi > 0.0 for result in outcomes)


async def test_no_edge_means_almost_no_trading(backtest_settings: Settings) -> None:
    """Control: when the market is correctly priced the bot must mostly stand aside."""
    mispriced = await run(backtest_settings, mispriced=True)
    control = await run(backtest_settings, mispriced=False)
    assert control.entries <= max(3, mispriced.entries // 20)
    assert abs(control.roi) < 0.01


async def test_gain_floor_is_respected(make_settings: Callable[..., Settings]) -> None:
    """With a 250-sat floor every fill must have had at least 250 sats of expected gain."""
    settings = make_settings(garch_paths=800, min_expected_gain_sats=250.0)
    data = synthetic_dataset(seed=11, n_topics=4, mispriced=True, width_inflation=3.0)
    result = await Backtester(settings, data).run()
    entries = [record for record in result.records if record.kind is RecordKind.ENTRY]
    for record in entries:
        assert record.model_probability is not None
        assert record.exec_price is not None
        edge_points = 98.0 * record.model_probability - float(record.exec_price)
        assert edge_points * record.contracts >= 250.0 - 1e-6


async def test_replay_is_deterministic(backtest_settings: Settings) -> None:
    first = await run(backtest_settings, mispriced=True)
    second = await run(backtest_settings, mispriced=True)
    assert first.pnl_millisats == second.pnl_millisats
    assert first.equity_curve == second.equity_curve


def test_performance_metrics() -> None:
    flat = [(i * 300, 100_000_000) for i in range(10)]
    assert performance_metrics(flat, 300) == (0.0, 0.0, 0.0)

    curve = [(0, 100), (300, 110), (600, 99), (900, 121)]
    sharpe, sortino, max_drawdown = performance_metrics(curve, 300)
    returns = np.array([0.10, -0.10, 121 / 99 - 1])
    annualise = math.sqrt(365 * 86400 / 300)
    assert sharpe == pytest.approx(returns.mean() / returns.std() * annualise)
    assert sortino == pytest.approx(returns.mean() / 0.10 * annualise)
    assert max_drawdown == pytest.approx(0.10)

    # Two points: no Sharpe/Sortino yet, but the drawdown is already real.
    assert performance_metrics([(0, 100), (300, 95)], 300) == pytest.approx((0.0, 0.0, 0.05))
    assert performance_metrics([], 300) == (0.0, 0.0, 0.0)


# --- forecaster components exercised by the replay ---------------------------


def test_har_forecast_tracks_the_volatility_level() -> None:
    data = synthetic_dataset(seed=5, n_topics=2, hourly_vol=0.005)
    candles = next(iter(data.candles.values()))
    variance = garman_klass_variance(candles)
    fit = fit_har(variance, day=24, week=168)
    assert not fit.fallback
    path = har_variance_path(fit, 24)
    hourly_sigma = math.sqrt(float(path.mean()))
    assert hourly_sigma == pytest.approx(0.005, rel=0.25)
    # Too little history -> exponentially weighted fallback, still a sane level.
    short = fit_har(variance[:100], day=24, week=168)
    assert short.fallback
    assert math.sqrt(float(har_variance_path(short, 5).mean())) == pytest.approx(0.005, rel=0.35)


def test_gjr_garch_fit_is_stationary_and_standardises_residuals() -> None:
    rng = np.random.default_rng(1)
    returns = rng.standard_t(6, 900) * 0.004
    fit = fit_gjr_garch(returns)
    assert 0.0 <= fit.persistence < 1.0
    assert fit.omega > 0.0
    assert fit.next_variance > 0.0
    assert float(fit.residuals.mean()) == pytest.approx(0.0, abs=1e-9)
    assert float(fit.residuals.std()) == pytest.approx(1.0, abs=1e-9)


def test_skew_student_t_is_a_standardised_distribution() -> None:
    grid = np.linspace(-40.0, 40.0, 400_001)
    for gamma in (0.8, 1.0, 1.25):
        cdf = SkewStudentT(nu=6.0, gamma=gamma).cdf(grid)
        assert float(np.min(np.diff(cdf))) >= 0.0
        assert cdf[0] == pytest.approx(0.0, abs=1e-4)
        assert cdf[-1] == pytest.approx(1.0, abs=1e-4)
        density = np.gradient(cdf, grid)
        mean = float(np.sum(grid * density) * (grid[1] - grid[0]))
        variance = float(np.sum((grid - mean) ** 2 * density) * (grid[1] - grid[0]))
        assert mean == pytest.approx(0.0, abs=5e-3)
        assert variance == pytest.approx(1.0, abs=3e-2)
    # gamma < 1 is left-skewed: more mass far below the mean than far above it.
    left = SkewStudentT(nu=6.0, gamma=0.8)
    assert float(left.cdf(np.array([-2.5]))[0]) > 1.0 - float(left.cdf(np.array([2.5]))[0])


def test_ensemble_probabilities_sum_to_one_and_reweight(
    make_settings: Callable[..., Settings],
) -> None:
    settings = make_settings(garch_paths=800)
    data = synthetic_dataset(seed=5, n_topics=1)
    topic = next(iter(data.topics.values())).meta
    candles = data.candles[topic.asset]
    now = float(topic.end_time_utc - 2 * 3600)
    closed = [bar for bar in candles if bar.ts + 3600 <= now]
    slow = fit_slow(topic.asset, closed, settings, now)
    spot = closed[-1].close
    forecast = build_forecast(
        topic, slow, FastInputs(spot, 0.4, 0.0005, None, ("test",), now), now, settings
    )
    # BTC has listed options, but no surface was supplied: the weights renormalise 60/40.
    assert forecast.weights == pytest.approx({"har_microstructure": 0.6, "gjr_garch": 0.4})
    assert sum(forecast.probabilities.values()) == pytest.approx(1.0, abs=1e-12)
    assert min(forecast.probabilities.values()) >= 0.0
    assert 0.0 <= forecast.disagreement <= 1.0
    assert settings.kelly_disagreement_floor <= forecast.kelly_multiplier <= 1.0
    # The distribution is centred on spot with roughly the right width.
    mids = {b.option_id: 0.5 * (b.lo + b.hi) for b in topic.buckets}
    mean = sum(mids[oid] * p for oid, p in forecast.probabilities.items())
    assert mean == pytest.approx(spot, rel=0.002)
    assert forecast.sigma == pytest.approx(0.005 * math.sqrt(2.0), rel=0.3)


def test_jensen_shannon_bounds() -> None:
    p = np.array([0.5, 0.5, 0.0, 0.0])
    q = np.array([0.0, 0.0, 0.5, 0.5])
    assert jensen_shannon([p, p], [0.5, 0.5]) == pytest.approx(0.0, abs=1e-12)
    assert jensen_shannon([p, q], [0.5, 0.5]) == pytest.approx(1.0)
    assert jensen_shannon([p], [1.0]) == 0.0


# --- share-vector replay, settlement and out-of-sample scores ---------------------


def _with_share_snapshots(data: BacktestData, depth: float) -> BacktestData:
    """Attach a share vector to every quoted instant (a book of depth ``depth``)."""
    for topic_id, events in data.price_events.items():
        meta = data.topics[topic_id].meta
        option_ids = [bucket.option_id for bucket in meta.buckets]
        by_ts: dict[int, dict[int, float]] = {}
        for ts, option_id, price in events:
            by_ts.setdefault(ts, {})[option_id] = price
        rows: list[ShareSnapshot] = []
        for ts, quoted in sorted(by_ts.items()):
            prices = [quoted.get(option_id, 0.0) for option_id in option_ids]
            book = book_from_prices(topic_id, option_ids, prices, depth, alpha=GLIMPSE_ALPHA)
            rows.append(snapshot_from_book(book, float(ts), source="ws"))
        data.share_snapshots[topic_id] = rows
    return data


def test_book_from_snapshot_is_exact_and_differs_from_the_constant_b_fallback() -> None:
    option_ids = list(range(1, 501))
    rng = np.random.default_rng(4)
    shares = 40.0 + rng.gamma(0.3, 30.0, size=500)  # a book that has traded
    exact = LmsrBook.from_shares(9, option_ids, shares.tolist(), alpha=GLIMPSE_ALPHA, ts=1.0)
    merged: dict[int, float] = {}
    snapshot = ShareSnapshot(
        1.0, 9, tuple(option_ids), tuple(float(v) for v in shares), GLIMPSE_ALPHA
    )
    merge_snapshot(merged, snapshot, option_ids)
    replayed = book_from_snapshot(9, option_ids, merged, GLIMPSE_ALPHA, 1.0)
    assert replayed is not None
    assert np.array_equal(replayed.prices(), exact.prices())
    assert replayed.liquidity == pytest.approx(GLIMPSE_ALPHA * float(shares.sum()), rel=1e-15)
    assert replayed.buy_cost([(250, 10.0)]) == exact.buy_cost([(250, 10.0)])

    # The price-only fallback cannot know b(q): rounded quotes under b = 35 misprice.
    quotes = np.round(exact.prices(), 2)
    fallback = book_from_prices(9, option_ids, quotes.tolist(), 35.0, alpha=GLIMPSE_ALPHA)
    assert fallback.liquidity == pytest.approx(35.0)
    assert exact.liquidity != pytest.approx(35.0, rel=0.01)
    assert fallback.buy_cost([(250, 10.0)]) != exact.buy_cost([(250, 10.0)])

    # An incomplete share state is not a book.
    del merged[17]
    assert book_from_snapshot(9, option_ids, merged, GLIMPSE_ALPHA, 1.0) is None
    assert book_from_snapshot(9, option_ids, None, GLIMPSE_ALPHA, 1.0) is None


def test_shares_ndjson_round_trips_through_the_dataset(tmp_path: Path) -> None:
    data = _with_share_snapshots(synthetic_dataset(seed=2, n_topics=2), depth=20.0)
    paths = save_dataset(data, tmp_path)
    assert paths["shares"].exists()
    loaded = load_dataset(
        paths["prices"], paths["meta"], paths["candles"], paths["spot"], paths["shares"]
    )
    assert set(loaded.share_snapshots) == set(data.share_snapshots)
    for topic_id, rows in data.share_snapshots.items():
        assert loaded.share_snapshots[topic_id] == rows


async def test_old_recordings_without_shares_still_load_and_run(
    backtest_settings: Settings, tmp_path: Path
) -> None:
    data = synthetic_dataset(seed=11, n_topics=2, mispriced=True)
    paths = save_dataset(data, tmp_path)
    assert not paths["shares"].exists()
    legacy = load_dataset(paths["prices"], paths["meta"], paths["candles"], paths["spot"])
    explicit = load_dataset(
        paths["prices"], paths["meta"], paths["candles"], paths["spot"], paths["shares"]
    )
    assert legacy.share_snapshots == explicit.share_snapshots == {}
    first = await Backtester(backtest_settings, legacy).run()
    second = await Backtester(backtest_settings, explicit).run()
    assert first.exact_book_steps == 0
    assert first.fallback_book_steps > 0
    assert first.equity_curve == second.equity_curve
    assert first.pnl_millisats == second.pnl_millisats


async def test_replay_prefers_recorded_shares(backtest_settings: Settings) -> None:
    """Share snapshots drive the replay book (exact b(q)); the market score follows them."""
    priced = synthetic_dataset(seed=11, n_topics=3, mispriced=True)
    shared = _with_share_snapshots(synthetic_dataset(seed=11, n_topics=3, mispriced=True), 12.0)
    from_prices = await Backtester(backtest_settings, priced).run()
    from_shares = await Backtester(backtest_settings, shared).run()
    assert from_shares.exact_book_steps > 0
    assert from_shares.fallback_book_steps == 0
    assert from_prices.exact_book_steps == 0
    # A b = 12 book is about three times shallower than the b = 35 fallback: a different replay.
    assert from_shares.equity_curve != from_prices.equity_curve
    # Same quotes, so the market's own forecast scores almost identically.
    assert from_shares.scores[MARKET].log_score == pytest.approx(
        from_prices.scores[MARKET].log_score, abs=0.05
    )


async def test_replay_reports_out_of_sample_scores(backtest_settings: Settings) -> None:
    result = await run(backtest_settings, mispriced=True)
    assert {POOL, MARKET} <= set(result.scores)
    assert len(result.scores) >= 4, "pool, market and at least two components"
    pool = result.scores[POOL]
    assert pool.n == N_TOPICS
    assert pool.paired == N_TOPICS
    for score in result.scores.values():
        assert math.isfinite(score.log_score)
        assert 0.0 <= score.brier <= 2.0
        assert score.rps >= 0.0
        assert 0.0 <= score.pit_ks <= 1.0
    assert pool.skill is not None
    assert math.isfinite(pool.skill)
    assert result.scores[MARKET].skill is None
    assert result.unsettled == 0
    assert result.unscored == 0


class _UnknownWinner(Backtester):
    def _winner(self, topic: BacktestTopic) -> int | None:
        return None


async def test_unknown_winner_is_not_booked_as_a_loss(backtest_settings: Settings) -> None:
    data = synthetic_dataset(seed=11, n_topics=N_TOPICS, mispriced=True)
    known = await Backtester(backtest_settings, data).run()
    unknown = await _UnknownWinner(backtest_settings, data).run()
    assert known.settlements > 0, "the baseline holds positions to expiry"
    assert unknown.settlements == 0
    assert not [r for r in unknown.records if r.kind is RecordKind.SETTLEMENT]
    assert unknown.unsettled > 0
    assert unknown.scores == {}
    assert unknown.unscored == N_TOPICS


# --- price-only fallback: the exact inverse of the LS-LMSR overround ----------


def test_weights_from_quotes_inverts_the_ls_lmsr_overround() -> None:
    """``w_i = p_i / 100 - (sum p / 100 - 1) / n`` recovers a known book's probabilities."""
    option_ids = list(range(1, 501))
    centre = np.arange(500) - 250.0
    shares = 40.0 + 120.0 * np.exp(-0.5 * (centre / 12.0) ** 2)  # a traded, peaked book
    book = LmsrBook.from_shares(9, option_ids, shares.tolist(), alpha=GLIMPSE_ALPHA)
    quotes = book.prices()
    assert float(quotes.sum()) / 100.0 > 1.5, "the overround is large on 500 buckets"
    recovered = weights_from_quotes(quotes.tolist())
    assert np.max(np.abs(recovered - book.probabilities())) < 1.0e-9
    # Rebuilt from 100 w, the fallback book's softmax is the venue's w ...
    rebuilt = book_from_prices(9, option_ids, (100.0 * recovered).tolist(), 35.0)
    assert np.max(np.abs(rebuilt.probabilities() - book.probabilities())) < 1.0e-9
    # ... whereas normalising the raw quotes flattens it toward uniform.
    naive = book_from_prices(9, option_ids, quotes.tolist(), 35.0)
    mode = int(np.argmax(book.probabilities()))
    assert naive.probabilities()[mode] < 0.8 * book.probabilities()[mode]
    # Rounded quotes stay close and are clipped at zero, never negative.
    rounded = weights_from_quotes(np.round(quotes, 2).tolist())
    assert float(np.min(rounded)) >= 0.0
    assert np.max(np.abs(rounded - book.probabilities())) < 1.0e-3
    # Quotes without an overround are plain probabilities.
    assert np.allclose(weights_from_quotes([25.0, 75.0]), [0.25, 0.75])
    assert weights_from_quotes([]).size == 0


# --- settlement only from fresh data; scoring only on live data --------------


def _cut_recording(data: BacktestData, cut: int, interval: int) -> BacktestData:
    """The same world, but the recording stopped at ``cut`` and nothing was resolved."""
    return BacktestData(
        topics={tid: BacktestTopic(topic.meta, None) for tid, topic in data.topics.items()},
        price_events={
            tid: [event for event in events if event[0] <= cut]
            for tid, events in data.price_events.items()
        },
        candles={
            asset: [bar for bar in bars if bar.ts + interval <= cut]
            for asset, bars in data.candles.items()
        },
        spot={
            asset: [point for point in points if point[0] <= cut]
            for asset, points in data.spot.items()
        },
    )


async def test_topic_ending_after_the_recording_is_unsettled_and_unscored(
    backtest_settings: Settings,
) -> None:
    data = synthetic_dataset(seed=11, n_topics=N_TOPICS, mispriced=True)
    last_end = max(topic.meta.end_time_utc for topic in data.topics.values())
    cut = last_end - 7200
    late = {tid for tid, topic in data.topics.items() if topic.meta.end_time_utc > cut}
    assert len(late) == 2
    stopped = _cut_recording(data, cut, backtest_settings.candle_interval_seconds)
    result = await Backtester(backtest_settings, stopped).run()

    settled = {r.topic_id for r in result.records if r.kind is RecordKind.SETTLEMENT}
    assert settled, "topics that ended inside the recording settle from fresh spot"
    assert not settled & late, "a stale spot sample must not settle a late topic"
    net: dict[tuple[int | None, int | None], float] = {}
    for r in result.records:
        if r.topic_id in late and r.kind in (RecordKind.ENTRY, RecordKind.EXIT):
            sign = 1.0 if r.kind is RecordKind.ENTRY else -1.0
            key = (r.topic_id, r.option_id)
            net[key] = net.get(key, 0.0) + sign * r.contracts
    still_held = [key for key, contracts in net.items() if contracts > 1.0e-9]
    assert result.unsettled == len(still_held), "open late positions stay at cost basis"
    assert result.unscored == len(late), "late topics are not scored against stale spot"
    assert result.scores[POOL].n == N_TOPICS - len(late)
    assert result.scores[MARKET].n == N_TOPICS - len(late)


async def test_scored_forecasts_lie_inside_the_trading_window(
    backtest_settings: Settings,
) -> None:
    result = await run(backtest_settings, mispriced=True)
    leads = result.score_lead_seconds
    assert len(leads) == result.scores[POOL].n == N_TOPICS
    upper = backtest_settings.max_horizon_hours * 3600.0
    assert all(backtest_settings.min_seconds_to_expiry <= lead <= upper for lead in leads)


# --- the replay book is the recorded book plus the bot's own fills ------------


Step = tuple[int, dict[int, LmsrBook], dict[int, LmsrBook], dict[PositionKey, Position]]


class _BookProbe(Backtester):
    """Captures every step's books so a test can check them against the recording."""

    def __init__(self, settings: Settings, data: BacktestData) -> None:
        super().__init__(settings, data)
        self.steps: list[Step] = []

    def _observe_books(
        self,
        ts: int,
        books: Mapping[int, LmsrBook],
        market_books: Mapping[int, LmsrBook],
        positions: Mapping[PositionKey, Position],
    ) -> None:
        self.steps.append((ts, dict(books), dict(market_books), dict(positions)))


def _partial_share_rows(data: BacktestData, seed: int) -> BacktestData:
    """Keep each topic's first snapshot as a full REST row; later rows become partial deltas.

    Each later row keeps a random half of its options and is stamped one second
    after the replay step it belongs to, so it is visible only from the next step.
    """
    rng = np.random.default_rng(seed)
    for topic_id, rows in data.share_snapshots.items():
        first = rows[0]
        partial = [
            ShareSnapshot(first.ts, topic_id, first.option_ids, first.shares, first.alpha, "rest")
        ]
        for row in rows[1:]:
            keep = rng.random(len(row.option_ids)) < 0.5
            partial.append(
                ShareSnapshot(
                    row.ts + 1.0,
                    topic_id,
                    tuple(oid for oid, k in zip(row.option_ids, keep, strict=True) if k),
                    tuple(value for value, k in zip(row.shares, keep, strict=True) if k),
                    row.alpha,
                    "ws",
                )
            )
        data.share_snapshots[topic_id] = partial
    return data


async def test_replay_book_is_the_merged_recorded_book_plus_own_fills(
    backtest_settings: Settings,
) -> None:
    data = _partial_share_rows(
        _with_share_snapshots(synthetic_dataset(seed=11, n_topics=3, mispriced=True), 12.0),
        seed=5,
    )
    probe = _BookProbe(backtest_settings, data)
    result = await probe.run()
    assert result.exact_book_steps > 0
    assert result.fallback_book_steps == 0

    checked = 0
    with_fills = 0
    for ts, books, market_books, positions in probe.steps:
        for topic_id, market in market_books.items():
            option_ids = [bucket.option_id for bucket in data.topics[topic_id].meta.buckets]
            merged: dict[int, float] = {}
            for row in data.share_snapshots[topic_id]:
                if row.ts <= ts:
                    merged.update(zip(row.option_ids, row.shares, strict=True))
            expected = LmsrBook.from_shares(
                topic_id,
                option_ids,
                [merged[option_id] for option_id in option_ids],
                alpha=GLIMPSE_ALPHA,
                ts=float(ts),
            )
            assert np.array_equal(market.shares, expected.shares)
            assert market.liquidity == expected.liquidity
            own = [
                (option_id, position.contracts)
                for (held_topic, option_id), position in positions.items()
                if held_topic == topic_id
            ]
            replayed = expected.applied(own) if own else expected
            assert np.array_equal(books[topic_id].shares, replayed.shares)
            checked += 1
            with_fills += bool(own)
    assert checked > 0
    assert with_fills > 0, "the bot traded, so its fills were applied on top of the book"
