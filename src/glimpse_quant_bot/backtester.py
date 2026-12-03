"""Walk-forward replay engine over ``MarketRecorder`` NDJSON recordings.

The replay drives the *same* components as live trading -- ``build_forecast``,
``SlippageOptimizer``, ``RiskManager``, ``evaluate_exit`` and the append-only
``Ledger`` -- so a backtest exercises the production decision path, not a
re-implementation of it. Only two things are substituted:

* prices come from a recording instead of the WebSocket, and
* fills are priced by the exact local LS-LMSR replica instead of the server.

Walk-forward discipline: at replay time ``t`` the models are fitted on candles
that had *closed* before ``t`` and see the spot price at ``t``; nothing from the
future is visible. The bot's own fills are added to the reconstructed book, so
buying the same mispricing twice gets progressively more expensive, as it would
live.

Inputs (all plain files, see :func:`save_dataset`):

``prices.ndjson``
    Rows ``{"ts", "topic_id", "option_id", "price"}`` exactly as written by the
    SDK's ``MarketRecorder(persist_path=...)``; loaded with ``MarketRecorder.load``.
``meta.json``
    Topic metadata the price feed does not carry: asset, expiry, bucket ranges
    and, when known, the resolved option.
``candles.ndjson`` / ``spot.ndjson``
    History of the underlying asset.
``shares.ndjson`` (optional)
    Full LS-LMSR share vectors written by the ``record`` command
    (:mod:`glimpse_quant_bot.recorder`). Older recordings without it still load.

Book reconstruction. When share snapshots exist, a topic's book at step ``t``
is ``LmsrBook.from_shares(q)`` of the latest snapshot at or before ``t``
(partial WebSocket rows merged per option), so the replay uses the venue's own
depth ``b(q) = alpha sum_j q_j``, per topic and growing through its life.
Without a snapshot, a price-only recording falls back to
:func:`glimpse_quant_bot.lmsr.book_from_prices` under an assumed depth
``b = backtest_liquidity_b`` and the venue-wide ``alpha = GLIMPSE_ALPHA`` (not
``2 / (n ln n)`` of the bucket count: the venue runs one alpha for every
market, see ``lmsr.GLIMPSE_ALPHA``). ``b`` is not identifiable from rounded
quotes, which is why the fallback must assume it.

The quotes are *not* the softmax weights. LS-LMSR prices carry the entropy
overround (Othman et al. 2013, "A practical liquidity-sensitive automated
market maker", ACM TEAC 1(3), eq. for the LS-LMSR price; Othman's thesis ch. 6,
Props. 15-16)::

    p_i = 100 [ w_i + alpha H(w) ],     sum_i p_i = 100 (1 + n alpha H(w))

so normalising the quotes flattens ``w`` toward uniform. When every bucket is
quoted the replay first applies the exact inverse (docs/QUANT_RESEARCH_UPGRADES.md
section 3.3.1)::

    w_i = p_i / 100 - (sum_j p_j / 100 - 1) / n

(:func:`weights_from_quotes`, clipped at zero for rounded quotes) and rebuilds
the book from ``100 w``, so the replay prices and the ``"market"`` reference
are the venue's own ``w`` rather than the flattened quotes.

Settlement. Without a ``resolved_option_id`` the winner is the bucket holding
the settlement price: the latest spot sample at or before expiry, or else the
close of a candle that closed at or before expiry, and only when that sample is
at most ``SETTLE_MAX_STALENESS_SECONDS`` old at expiry. A topic whose winner
cannot be determined this way -- typically one that ends after the recording
stopped -- is *not* booked as a loss: its positions stay open at cost basis
and are counted in ``BacktestResult.unsettled``.

Scoring. At each topic's settlement the last forecast built inside the trading
window (``min_seconds_to_expiry <= T - t <= max_horizon_hours``) and no later
than the topic's last recorded price or share event is scored out of sample,
pooled and per component, together with the market's own book probabilities
at that same step, with the proper scoring rules of
:mod:`glimpse_quant_bot.scoring` (log score, Brier, RPS, randomised PIT and
reliability). Forecasts built on frozen data after a recording stopped are
never scored. ``BacktestResult.scores`` is keyed ``"pool"``, each component
name and ``"market"``; ``BacktestResult.score_lead_seconds`` holds the lead
time of each scored forecast.
"""

from __future__ import annotations

import json
import math
from bisect import bisect_right
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import numpy.typing as npt
import structlog
from glimpse_markets.forecasting.recorder import MarketRecorder
from glimpse_markets.money import Millisats

from glimpse_quant_bot.calibration import OnlineCalibrator, PendingForecast, calibration_prior
from glimpse_quant_bot.config import Settings
from glimpse_quant_bot.external_feeds import Candle
from glimpse_quant_bot.forecaster import (
    EnsembleForecast,
    FastInputs,
    ForecastError,
    SlowFit,
    build_forecast,
    build_signals,
    fit_slow,
)
from glimpse_quant_bot.ledger import Ledger, PositionKey
from glimpse_quant_bot.lmsr import GLIMPSE_ALPHA, PAYOUT_POINTS, LmsrBook, book_from_prices
from glimpse_quant_bot.lmsr_optimizer import LocalEstimator, SlippageOptimizer, evaluate_exit
from glimpse_quant_bot.recorder import (
    SHARES_FILENAME,
    ShareSnapshot,
    merge_snapshot,
    read_share_snapshots,
)
from glimpse_quant_bot.risk_manager import RiskManager
from glimpse_quant_bot.scoring import MARKET, POOL, ModelScore, ScoreBook
from glimpse_quant_bot.types import (
    AssetType,
    Bucket,
    LedgerRecord,
    Mode,
    Position,
    RecordKind,
    TopicMeta,
)

log = structlog.get_logger(__name__)

FloatArray = npt.NDArray[np.float64]

YEAR_SECONDS = 365.0 * 86400.0
MIN_RECORDED_PRICE = 0.01
SCORE_SEED = 20_240_101
"""Seed of the randomised-PIT draws, so a replay's scores are reproducible."""
SETTLE_MAX_STALENESS_SECONDS = 120
"""A spot sample (or candle close) older than this at expiry cannot settle a topic."""
PriceEvent = tuple[int, int, float]
"""``(ts, option_id, price)``."""


@dataclass(frozen=True, slots=True)
class BacktestTopic:
    meta: TopicMeta
    resolved_option_id: int | None = None


@dataclass(slots=True)
class BacktestData:
    topics: dict[int, BacktestTopic] = field(default_factory=dict)
    price_events: dict[int, list[PriceEvent]] = field(default_factory=dict)
    candles: dict[AssetType, list[Candle]] = field(default_factory=dict)
    spot: dict[AssetType, list[tuple[int, float]]] = field(default_factory=dict)
    share_snapshots: dict[int, list[ShareSnapshot]] = field(default_factory=dict)
    """Per topic, share vectors sorted by ``ts`` (empty for price-only recordings)."""


@dataclass(frozen=True, slots=True)
class BacktestResult:
    starting_millisats: Millisats
    ending_equity_millisats: Millisats
    pnl_millisats: Millisats
    roi: float
    sharpe: float
    sortino: float
    max_drawdown: float
    win_rate: float
    entries: int
    exits: int
    settlements: int
    commission_millisats: Millisats
    equity_curve: tuple[tuple[int, int], ...]
    records: tuple[LedgerRecord, ...]
    scores: Mapping[str, ModelScore] = field(default_factory=dict)
    """Out-of-sample proper scores keyed ``"pool"``, each component and ``"market"``."""
    unsettled: int = 0
    """Positions left open because their topic's winner could not be determined."""
    unscored: int = 0
    """Expired topics with a forecast but no determinable winner (not scored)."""
    exact_book_steps: int = 0
    """Topic-steps whose book came from a recorded share vector (exact ``b(q)``)."""
    fallback_book_steps: int = 0
    """Topic-steps whose book was rebuilt from prices under an assumed depth."""
    score_lead_seconds: tuple[int, ...] = ()
    """Seconds to expiry of each scored forecast, in scoring order."""


# ---------------------------------------------------------------------------
# Dataset I/O
# ---------------------------------------------------------------------------


def save_dataset(
    data: BacktestData,
    directory: Path | str,
    include_prices: bool = True,
    include_shares: bool = True,
) -> dict[str, Path]:
    """Write a dataset in the on-disk format :func:`load_dataset` reads.

    ``include_prices=False`` leaves ``prices.ndjson`` alone and
    ``include_shares=False`` leaves ``shares.ndjson`` alone -- used by the
    ``record`` command, which streams both files while recording.
    ``shares.ndjson`` is written only when the dataset holds share snapshots.
    """
    root = Path(directory)
    root.mkdir(parents=True, exist_ok=True)
    paths = {
        "prices": root / "prices.ndjson",
        "meta": root / "meta.json",
        "candles": root / "candles.ndjson",
        "spot": root / "spot.ndjson",
        "shares": root / SHARES_FILENAME,
    }
    if include_shares and data.share_snapshots:
        snapshots = sorted(
            (snapshot for rows in data.share_snapshots.values() for snapshot in rows),
            key=lambda snapshot: (snapshot.ts, snapshot.topic_id),
        )
        with paths["shares"].open("w", encoding="utf-8") as handle:
            for snapshot in snapshots:
                handle.write(json.dumps(snapshot.to_row()) + "\n")
    if include_prices:
        with paths["prices"].open("w", encoding="utf-8") as handle:
            rows = [
                (ts, topic_id, option_id, price)
                for topic_id, events in data.price_events.items()
                for ts, option_id, price in events
            ]
            for ts, topic_id, option_id, price in sorted(rows):
                handle.write(
                    json.dumps(
                        {"ts": ts, "topic_id": topic_id, "option_id": option_id, "price": price}
                    )
                    + "\n"
                )
    meta = {
        "topics": [
            {
                "topic_id": topic.meta.topic_id,
                "batch_id": topic.meta.batch_id,
                "title": topic.meta.title,
                "asset": topic.meta.asset.value,
                "end_time_utc": topic.meta.end_time_utc,
                "resolved_option_id": topic.resolved_option_id,
                "buckets": [
                    {"option_id": b.option_id, "name": b.name, "lo": b.lo, "hi": b.hi}
                    for b in topic.meta.buckets
                ],
            }
            for topic in data.topics.values()
        ]
    }
    paths["meta"].write_text(json.dumps(meta), encoding="utf-8")
    with paths["candles"].open("w", encoding="utf-8") as handle:
        for asset, bars in data.candles.items():
            for bar in bars:
                handle.write(
                    json.dumps(
                        {
                            "asset": asset.value,
                            "ts": bar.ts,
                            "open": bar.open,
                            "high": bar.high,
                            "low": bar.low,
                            "close": bar.close,
                            "volume": bar.volume,
                        }
                    )
                    + "\n"
                )
    with paths["spot"].open("w", encoding="utf-8") as handle:
        for asset, points in data.spot.items():
            for ts, price in points:
                handle.write(json.dumps({"asset": asset.value, "ts": ts, "price": price}) + "\n")
    return paths


def _read_ndjson(path: Path) -> list[dict[str, object]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def load_dataset(
    prices_path: Path | str,
    meta_path: Path | str,
    candles_path: Path | str,
    spot_path: Path | str | None = None,
    shares_path: Path | str | None = None,
) -> BacktestData:
    """Load a recording. Prices go through the SDK's ``MarketRecorder.load``.

    ``shares_path`` is optional: a missing file (older recordings) leaves
    ``share_snapshots`` empty and the replay falls back to price reconstruction.
    Share rows of topics absent from ``meta.json`` are ignored.
    """
    data = BacktestData()
    meta = json.loads(Path(meta_path).read_text(encoding="utf-8"))
    for raw in meta["topics"]:
        buckets = tuple(
            Bucket(int(b["option_id"]), str(b["name"]), float(b["lo"]), float(b["hi"]))
            for b in raw["buckets"]
        )
        topic = TopicMeta(
            topic_id=int(raw["topic_id"]),
            batch_id=str(raw.get("batch_id") or ""),
            title=str(raw.get("title") or ""),
            asset=AssetType(raw["asset"]),
            end_time_utc=int(raw["end_time_utc"]),
            buckets=buckets,
        )
        resolved = raw.get("resolved_option_id")
        data.topics[topic.topic_id] = BacktestTopic(
            topic, None if resolved is None else int(resolved)
        )

    recorder = MarketRecorder(max_points_per_series=10_000_000)
    recorder.load(prices_path)
    for topic_id, loaded in data.topics.items():
        events: list[PriceEvent] = []
        for bucket in loaded.meta.buckets:
            events.extend(
                (int(ts), bucket.option_id, float(price))
                for ts, price in recorder.series_for(topic_id, bucket.option_id)
            )
        events.sort()
        data.price_events[topic_id] = events

    for row in _read_ndjson(Path(candles_path)):
        data.candles.setdefault(AssetType(str(row["asset"])), []).append(
            Candle(
                ts=int(str(row["ts"])),
                open=float(str(row["open"])),
                high=float(str(row["high"])),
                low=float(str(row["low"])),
                close=float(str(row["close"])),
                volume=float(str(row["volume"])),
            )
        )
    for bars in data.candles.values():
        bars.sort(key=lambda bar: bar.ts)
    if spot_path is not None and Path(spot_path).exists():
        for row in _read_ndjson(Path(spot_path)):
            data.spot.setdefault(AssetType(str(row["asset"])), []).append(
                (int(str(row["ts"])), float(str(row["price"])))
            )
        for points in data.spot.values():
            points.sort()
    if shares_path is not None and Path(shares_path).exists():
        for snapshot in read_share_snapshots(shares_path):
            if snapshot.topic_id in data.topics:
                data.share_snapshots.setdefault(snapshot.topic_id, []).append(snapshot)
        for rows in data.share_snapshots.values():
            rows.sort(key=lambda snapshot: snapshot.ts)  # stable: file order breaks ties
    return data


# ---------------------------------------------------------------------------
# Replay
# ---------------------------------------------------------------------------


def book_from_snapshot(
    topic_id: int,
    option_ids: Sequence[int],
    shares: Mapping[int, float] | None,
    alpha: float,
    ts: float,
) -> LmsrBook | None:
    """``LmsrBook.from_shares`` of the merged share state, or ``None`` if incomplete.

    The book is exact only when every bucket has a recorded share count, the
    counts are non-negative and their sum is positive (``b(q) > 0``).
    """
    if not shares:
        return None
    values = [shares.get(option_id) for option_id in option_ids]
    complete = [value for value in values if value is not None]
    if len(complete) != len(values) or min(complete) < 0.0 or sum(complete) <= 0.0:
        return None
    return LmsrBook.from_shares(topic_id, option_ids, complete, alpha=alpha, ts=ts)


def weights_from_quotes(prices: Sequence[float]) -> FloatArray:
    """Softmax weights ``w`` of a fully quoted LS-LMSR book (exact inverse of its prices).

    LS-LMSR quotes ``p_i = 100 [w_i + alpha H(w)]`` (Othman et al. 2013, ACM TEAC
    1(3); thesis ch. 6), so ``sum p / 100 - 1 = n alpha H(w)`` and::

        w_i = p_i / 100 - (sum_j p_j / 100 - 1) / n

    exactly (docs/QUANT_RESEARCH_UPGRADES.md section 3.3.1), with no need for
    ``alpha`` or ``b``. Rounded quotes can put a far-tail ``w_i`` slightly below
    zero, so the result is clipped at zero (not renormalised). Quotes summing to
    at most 100 carry no overround and are returned as ``p / 100``.
    """
    scaled = np.asarray(prices, dtype=np.float64) / PAYOUT_POINTS
    if scaled.size == 0:
        return scaled
    overround = max(float(scaled.sum()) - 1.0, 0.0) / scaled.size
    result: FloatArray = np.maximum(scaled - overround, 0.0)
    return result


def performance_metrics(
    equity_curve: Sequence[tuple[int, int]], step_seconds: int
) -> tuple[float, float, float]:
    """``(sharpe, sortino, max_drawdown)`` of an equity curve.

    Sharpe and Sortino are computed on per-step returns and annualised with
    ``sqrt(steps per year)`` (zero risk-free rate).
    """
    equity = np.array([value for _, value in equity_curve], dtype=np.float64)
    if equity.size == 0:
        return 0.0, 0.0, 0.0
    peak = np.maximum.accumulate(equity)
    max_drawdown = float(np.max((peak - equity) / peak))
    if equity.size < 3:
        # Too few returns for a meaningful Sharpe/Sortino, but a drawdown is
        # already real after two points and must not be reported as zero.
        return 0.0, 0.0, max_drawdown
    returns = np.diff(equity) / equity[:-1]
    annualise = math.sqrt(YEAR_SECONDS / step_seconds)
    spread = float(returns.std())
    sharpe = float(returns.mean()) / spread * annualise if spread > 0.0 else 0.0
    downside = returns[returns < 0.0]
    downside_spread = math.sqrt(float((downside**2).mean())) if downside.size else 0.0
    sortino = float(returns.mean()) / downside_spread * annualise if downside_spread > 0.0 else 0.0
    return sharpe, sortino, max_drawdown


class Backtester:
    def __init__(
        self,
        settings: Settings,
        data: BacktestData,
        step_seconds: int = 300,
        refit_seconds: int = 3600,
    ) -> None:
        self._settings = settings
        self._data = data
        self._step = step_seconds
        self._refit = refit_seconds
        self._now = 0.0
        self._mode: Mode = "dry_run"

    def _clock(self) -> float:
        return self._now

    def _spot_at(self, asset: AssetType, ts: int) -> float | None:
        points = self._data.spot.get(asset)
        if points:
            index = bisect_right(points, (ts, math.inf)) - 1
            if index >= 0:
                return points[index][1]
        interval = self._settings.candle_interval_seconds
        closed = [bar for bar in self._data.candles.get(asset, []) if bar.ts + interval <= ts]
        return closed[-1].close if closed else None

    def _closed_candles(self, asset: AssetType, ts: int) -> list[Candle]:
        interval = self._settings.candle_interval_seconds
        bars = [bar for bar in self._data.candles.get(asset, []) if bar.ts + interval <= ts]
        return bars[-self._settings.candle_history :]

    def _settlement_price(self, asset: AssetType, end: int) -> float | None:
        """Spot at expiry, only from a sample at most ``SETTLE_MAX_STALENESS_SECONDS`` old.

        The latest spot sample at or before ``end`` is used when fresh enough;
        otherwise the close of the latest candle that closed in
        ``[end - SETTLE_MAX_STALENESS_SECONDS, end]``. ``None`` when neither
        exists, e.g. for a topic that ends after the recording stopped.
        """
        oldest = end - SETTLE_MAX_STALENESS_SECONDS
        points = self._data.spot.get(asset)
        if points:
            index = bisect_right(points, (end, math.inf)) - 1
            if index >= 0 and points[index][0] >= oldest:
                return points[index][1]
        interval = self._settings.candle_interval_seconds
        fresh = [
            bar for bar in self._data.candles.get(asset, []) if oldest <= bar.ts + interval <= end
        ]
        return fresh[-1].close if fresh else None

    def _winner(self, topic: BacktestTopic) -> int | None:
        if topic.resolved_option_id is not None:
            return topic.resolved_option_id
        final = self._settlement_price(topic.meta.asset, topic.meta.end_time_utc)
        if final is None:
            return None
        for bucket in topic.meta.buckets:
            if bucket.lo < final <= bucket.hi:
                return bucket.option_id
        return None

    async def run(self) -> BacktestResult:
        settings = self._settings
        data = self._data
        ledger = Ledger(":memory:", clock=self._clock)
        risk = RiskManager(settings, ledger, self._mode, clock=self._clock)
        books: dict[int, LmsrBook] = {}
        local = LocalEstimator(
            books.get, settings.fee_rate, Millisats(settings.min_buy_commission_millisats)
        )
        optimizer = SlippageOptimizer(settings, local)
        starting = settings.bankroll_millisats

        share_events = {
            tid: rows for tid, rows in data.share_snapshots.items() if rows and tid in data.topics
        }
        opens = {tid: events[0][0] for tid, events in data.price_events.items() if events}
        for tid, rows in share_events.items():
            first = math.floor(rows[0].ts)
            opens[tid] = min(opens.get(tid, first), first)
        if not opens:
            raise ValueError("the recording contains no prices")
        start = min(opens.values())
        end = max(topic.meta.end_time_utc for topic in data.topics.values())
        # Last instant each topic has recorded market data: a forecast built
        # after it rests on frozen inputs and is never scored.
        last_data: dict[int, float] = {
            tid: float(events[-1][0]) for tid, events in data.price_events.items() if events
        }
        for tid, rows in share_events.items():
            last_data[tid] = max(last_data.get(tid, -math.inf), max(row.ts for row in rows))
        # Book rebuild order: the price feed's topic order first (as before), then
        # topics known only from share snapshots.
        topic_order = [
            *data.price_events,
            *(tid for tid in share_events if tid not in data.price_events),
        ]
        cursors = dict.fromkeys(opens, 0)
        latest: dict[int, dict[int, float]] = {tid: {} for tid in opens}
        share_cursors = dict.fromkeys(share_events, 0)
        latest_shares: dict[int, dict[int, float]] = {tid: {} for tid in share_events}
        share_alpha: dict[int, float] = {}
        market_books: dict[int, LmsrBook] = {}
        last_forecasts: dict[int, tuple[EnsembleForecast, LmsrBook, int]] = {}
        score_leads: list[int] = []
        scorebook = ScoreBook(reference=MARKET, seed=SCORE_SEED)
        unsettled: set[PositionKey] = set()
        unscored = 0
        exact_steps = 0
        fallback_steps = 0
        slow_fits: dict[AssetType, SlowFit] = {}
        equity_curve: list[tuple[int, int]] = []
        calibrator = (
            OnlineCalibrator(
                prior=calibration_prior(settings),
                eta=settings.calibration_eta,
                share=settings.calibration_share,
                min_resolved=settings.calibration_min_resolved,
            )
            if settings.enable_calibration
            else None
        )

        for ts in range(start, end + self._step, self._step):
            self._now = float(ts)
            positions = ledger.positions(self._mode)

            # 1. Binary settlement of every position whose market has ended.
            #    A topic whose winner is unknown is not a loss: it stays open at
            #    cost basis and is counted as unsettled.
            for (topic_id, option_id), position in positions.items():
                topic = data.topics[topic_id]
                if ts < topic.meta.end_time_utc or (topic_id, option_id) in unsettled:
                    continue
                winner = self._winner(topic)
                if winner is None:
                    unsettled.add((topic_id, option_id))
                    log.warning("backtest.unsettled", topic_id=topic_id, option_id=option_id, ts=ts)
                    continue
                ledger.record_settlement(
                    self._mode,
                    position,
                    won=option_id == winner,
                    fee_rate=settings.fee_rate,
                    note=f"resolved to option {winner}",
                )
            positions = ledger.positions(self._mode)
            if calibrator is not None:
                for topic_id in [
                    tid for tid, pending in calibrator.pending.items() if pending.end_time_utc <= ts
                ]:
                    winner = self._winner(data.topics[topic_id])
                    if winner is None:
                        calibrator.pending.pop(topic_id, None)
                    else:
                        calibrator.resolve(topic_id, winner)
            for topic_id in [
                tid for tid in last_forecasts if data.topics[tid].meta.end_time_utc <= ts
            ]:
                forecast, market_book, lead = last_forecasts.pop(topic_id)
                if self._score(scorebook, data.topics[topic_id], forecast, market_book):
                    score_leads.append(lead)
                else:
                    unscored += 1

            # 2. Rebuild each active book from the recording plus our own fills.
            books.clear()
            market_books.clear()
            for topic_id in topic_order:
                loaded = data.topics.get(topic_id)
                if loaded is None:
                    continue
                meta = loaded.meta
                option_ids = [bucket.option_id for bucket in meta.buckets]
                events = data.price_events.get(topic_id, [])
                cursor = cursors.get(topic_id, 0)
                while cursor < len(events) and events[cursor][0] <= ts:
                    latest[topic_id][events[cursor][1]] = events[cursor][2]
                    cursor += 1
                if topic_id in cursors:
                    cursors[topic_id] = cursor
                snapshots = share_events.get(topic_id)
                if snapshots is not None:
                    share_cursor = share_cursors[topic_id]
                    while share_cursor < len(snapshots) and snapshots[share_cursor].ts <= ts:
                        merge_snapshot(latest_shares[topic_id], snapshots[share_cursor], option_ids)
                        share_alpha[topic_id] = snapshots[share_cursor].alpha
                        share_cursor += 1
                    share_cursors[topic_id] = share_cursor
                if ts >= meta.end_time_utc:
                    continue
                book = book_from_snapshot(
                    topic_id,
                    option_ids,
                    latest_shares.get(topic_id),
                    share_alpha.get(topic_id, GLIMPSE_ALPHA),
                    float(ts),
                )
                if book is not None:
                    exact_steps += 1
                elif latest.get(topic_id):
                    quoted = latest[topic_id]
                    prices = [quoted.get(option_id, 0.0) for option_id in option_ids]
                    if all(option_id in quoted for option_id in option_ids):
                        # Undo the alpha H(w) overround so the softmax is the venue's w.
                        prices = (PAYOUT_POINTS * weights_from_quotes(prices)).tolist()
                    book = book_from_prices(
                        topic_id,
                        option_ids,
                        prices,
                        settings.backtest_liquidity_b,
                        alpha=GLIMPSE_ALPHA,
                        ts=float(ts),
                    )
                    fallback_steps += 1
                else:
                    continue
                market_books[topic_id] = book
                own = [
                    (option_id, position.contracts)
                    for (held_topic, option_id), position in positions.items()
                    if held_topic == topic_id
                ]
                books[topic_id] = book.applied(own) if own else book
            self._observe_books(ts, books, market_books, positions)

            # 3. Walk-forward model state: only candles closed before `ts`.
            for asset in {data.topics[topic_id].meta.asset for topic_id in books}:
                current = slow_fits.get(asset)
                if current is None or ts - current.fitted_at >= self._refit:
                    candles = self._closed_candles(asset, ts)
                    if len(candles) >= 30:
                        slow_fits[asset] = fit_slow(asset, candles, settings, float(ts))

            # 4. Exits first (free up bankroll), then entries.
            for topic_id in sorted(books, key=lambda tid: data.topics[tid].meta.end_time_utc):
                meta = data.topics[topic_id].meta
                slow = slow_fits.get(meta.asset)
                spot = self._spot_at(meta.asset, ts)
                if slow is None or spot is None:
                    continue
                fast = FastInputs(spot, None, None, None, ("recording",), float(ts))
                key = OnlineCalibrator.key_for(meta.asset.value, meta.batch_id)
                view = calibrator.view(key) if calibrator is not None else None
                try:
                    forecast = build_forecast(meta, slow, fast, float(ts), settings, view)
                except ForecastError:
                    continue
                remaining = meta.seconds_to_expiry(float(ts))
                in_window = (
                    settings.min_seconds_to_expiry
                    <= remaining
                    <= settings.max_horizon_hours * 3600.0
                )
                if in_window and ts <= last_data.get(topic_id, -math.inf):
                    # Scored: the last forecast the bot could have traded on,
                    # built while the topic still had live market data.
                    last_forecasts[topic_id] = (
                        forecast,
                        market_books[topic_id],
                        meta.end_time_utc - ts,
                    )
                if (
                    calibrator is not None
                    and meta.seconds_to_expiry(float(ts)) >= settings.calibration_min_lead_seconds
                ):
                    calibrator.record(
                        topic_id,
                        PendingForecast(
                            key=key,
                            components=forecast.components,
                            pooled_raw=forecast.untempered,
                            option_ids=tuple(bucket.option_id for bucket in meta.buckets),
                            end_time_utc=meta.end_time_utc,
                            batch_id=meta.batch_id,
                        ),
                    )
                book = books[topic_id]

                for (held_topic, option_id), position in ledger.positions(self._mode).items():
                    if held_topic != topic_id:
                        continue
                    quote = local.sell(book, [(option_id, position.contracts)])
                    net = Millisats(int(quote.amount_millisats) - int(quote.commission_millisats))
                    probability = forecast.probability(option_id)
                    decision = evaluate_exit(
                        position, probability, book.price(option_id), net, settings
                    )
                    if decision.should_exit:
                        ledger.record_exit(
                            self._mode,
                            position,
                            position.contracts,
                            quote.amount_millisats,
                            quote.commission_millisats,
                            market_price=book.price(option_id),
                            model_probability=probability,
                            note=f"{decision.reason}: {decision.detail}",
                        )
                        book = book.applied([(option_id, position.contracts)], sign=-1.0)
                        books[topic_id] = book

                if not in_window:
                    continue
                if not risk.entries_allowed:
                    continue
                candidates = [
                    signal
                    for signal in build_signals(meta, book, forecast)
                    if float(signal.edge_points) >= settings.min_raw_edge_points
                ][: settings.max_candidates_per_topic]
                for signal in candidates:
                    held = ledger.positions(self._mode)
                    cash = ledger.cash_millisats(self._mode, starting)
                    equity = Millisats(int(cash) + self._liquidation_value(held, books, local))
                    budget = risk.entry_budget(topic_id, signal.option_id, equity, cash, held)
                    if int(budget) <= 0:
                        continue
                    result = await optimizer.optimize(
                        signal,
                        book=book,
                        bankroll=equity,
                        max_cost=budget,
                        kelly_multiplier=forecast.kelly_multiplier,
                        ambiguity=forecast.ambiguity,
                    )
                    plan = result.plan
                    if plan is None:
                        continue
                    if not risk.check_entry(plan, meta, equity, cash, held, float(ts)).approved:
                        continue
                    risk.note_order(plan.topic_id, plan.option_id, float(ts))
                    ledger.record_entry(
                        self._mode,
                        plan,
                        plan.cost_millisats,
                        plan.commission_millisats,
                        note="backtest fill on the local LS-LMSR replica",
                    )
                    book = book.applied([(plan.option_id, plan.contracts)])
                    books[topic_id] = book
                    break

            # 5. Mark to liquidation value and feed the drawdown breaker.
            held = ledger.positions(self._mode)
            cash = ledger.cash_millisats(self._mode, starting)
            equity_value = int(cash) + self._liquidation_value(held, books, local)
            risk.update_equity(Millisats(equity_value), float(ts))
            equity_curve.append((ts, equity_value))

        summary = ledger.summary(self._mode, starting)
        ending = equity_curve[-1][1]
        sharpe, sortino, max_drawdown = performance_metrics(equity_curve, self._step)
        records = tuple(
            ledger.records(
                self._mode, kinds=[RecordKind.ENTRY, RecordKind.EXIT, RecordKind.SETTLEMENT]
            )
        )
        ledger.close()
        return BacktestResult(
            starting_millisats=starting,
            ending_equity_millisats=Millisats(ending),
            pnl_millisats=Millisats(ending - int(starting)),
            roi=(ending - int(starting)) / int(starting),
            sharpe=sharpe,
            sortino=sortino,
            max_drawdown=max_drawdown,
            win_rate=summary.win_rate,
            entries=summary.entries,
            exits=summary.exits,
            settlements=summary.settlements,
            commission_millisats=summary.commission_millisats,
            equity_curve=tuple(equity_curve),
            records=records,
            scores=scorebook.summary(),
            unsettled=len(unsettled),
            unscored=unscored,
            exact_book_steps=exact_steps,
            fallback_book_steps=fallback_steps,
            score_lead_seconds=tuple(score_leads),
        )

    def _observe_books(
        self,
        ts: int,
        books: Mapping[int, LmsrBook],
        market_books: Mapping[int, LmsrBook],
        positions: Mapping[PositionKey, Position],
    ) -> None:
        """Hook run once per step after the books are rebuilt (no-op; for tests).

        ``market_books`` are the recorded books at ``ts``; ``books`` are the same
        with ``positions`` (the bot's own holdings) applied on top.
        """

    def _score(
        self,
        scorebook: ScoreBook,
        topic: BacktestTopic,
        forecast: EnsembleForecast,
        market: LmsrBook,
    ) -> bool:
        """Score the last in-window forecast and the market book against the winner.

        Buckets are put in ascending strike order (the ranked scores need it).
        Returns ``False`` when the winner is unknown or not one of the buckets.
        """
        winner = self._winner(topic)
        ordered = sorted(topic.meta.buckets, key=lambda bucket: (bucket.lo, bucket.hi))
        option_ids = [bucket.option_id for bucket in ordered]
        if winner is None or winner not in option_ids:
            return False
        market_probabilities = market.probabilities()
        candidates: dict[str, list[float]] = {
            POOL: [forecast.probability(option_id) for option_id in option_ids],
            MARKET: [
                float(market_probabilities[market.index_of(option_id)]) for option_id in option_ids
            ],
        }
        for name, component in forecast.components.items():
            key = name if name not in candidates else f"component:{name}"
            candidates[key] = [component.get(option_id, 0.0) for option_id in option_ids]
        usable = {
            name: values
            for name, values in candidates.items()
            if all(math.isfinite(value) and value >= 0.0 for value in values) and sum(values) > 0.0
        }
        scorebook.add(topic.meta.topic_id, usable, option_ids.index(winner))
        return True

    @staticmethod
    def _liquidation_value(
        positions: dict[PositionKey, Position], books: dict[int, LmsrBook], local: LocalEstimator
    ) -> int:
        total = 0
        for (topic_id, option_id), position in positions.items():
            book = books.get(topic_id)
            if book is None or option_id not in book:
                total += int(position.cost_basis_millisats)
                continue
            quote = local.sell(book, [(option_id, position.contracts)])
            total += int(quote.amount_millisats) - int(quote.commission_millisats)
        return total


# ---------------------------------------------------------------------------
# Synthetic data
# ---------------------------------------------------------------------------


def _lognormal_bucket_probabilities(
    buckets: Sequence[Bucket], centre: float, sigma: float
) -> np.ndarray:
    from scipy.special import ndtr

    lows = np.array([bucket.lo for bucket in buckets])
    highs = np.array([bucket.hi for bucket in buckets])
    scale = max(sigma, 1.0e-6)

    def cdf(prices: np.ndarray) -> np.ndarray:
        return np.asarray(ndtr((np.log(prices / centre) + 0.5 * scale**2) / scale))

    mass = np.maximum(cdf(highs) - cdf(lows), 0.0)
    return np.asarray(mass / mass.sum())


def synthetic_dataset(
    seed: int = 11,
    n_topics: int = 12,
    mispriced: bool = True,
    step_seconds: int = 300,
    hourly_vol: float = 0.005,
    history_hours: int = 400,
    topic_life_hours: int = 3,
    stale_lag_seconds: int = 2700,
    width_inflation: float = 1.5,
    start_ts: int = 1_800_000_000,
) -> BacktestData:
    """A self-contained BTC-like world with a known data-generating process.

    The underlying follows a driftless geometric Brownian motion. Each hourly
    topic quotes 100 buckets. With ``mispriced=True`` the market's distribution
    is *stale* (centred on the spot ``stale_lag_seconds`` ago) and *too wide*
    (volatility inflated by ``width_inflation``), and converges to the correct
    distribution as expiry approaches -- the pattern a calibrated model can
    harvest. With ``mispriced=False`` the market is always correctly priced
    and there is nothing to harvest; this is the control case.
    """
    rng = np.random.default_rng(seed)
    per_hour = 3600 // step_seconds
    test_hours = n_topics + topic_life_hours
    n_steps = (history_hours + test_hours) * per_hour
    step_vol = hourly_vol / math.sqrt(per_hour)
    log_path = np.concatenate([[0.0], np.cumsum(rng.normal(0.0, step_vol, n_steps))])
    prices = 60_000.0 * np.exp(log_path - log_path[history_hours * per_hour])
    origin = start_ts - history_hours * 3600

    def price_at(ts: int) -> float:
        index = min(max((ts - origin) // step_seconds, 0), n_steps)
        return float(prices[index])

    data = BacktestData()
    candles: list[Candle] = []
    for hour in range(history_hours + test_hours):
        window = prices[hour * per_hour : (hour + 1) * per_hour + 1]
        candles.append(
            Candle(
                ts=origin + hour * 3600,
                open=float(window[0]),
                high=float(np.max(window)),
                low=float(np.min(window)),
                close=float(window[-1]),
                volume=1.0,
            )
        )
    data.candles[AssetType.BTC] = candles
    data.spot[AssetType.BTC] = [
        (origin + i * step_seconds, float(prices[i]))
        for i in range(history_hours * per_hour, n_steps + 1)
    ]

    buckets = tuple(
        Bucket(
            i + 1, f"{50_000 + 200 * i}-{50_200 + 200 * i}", 50_000.0 + 200 * i, 50_200.0 + 200 * i
        )
        for i in range(100)
    )
    for index in range(n_topics):
        topic_id = 1000 + index
        open_ts = start_ts + index * 3600
        end_ts = open_ts + topic_life_hours * 3600
        meta = TopicMeta(
            topic_id, "synthetic", f"Synthetic BTC {index}", AssetType.BTC, end_ts, buckets
        )
        final = price_at(end_ts)
        winner = next((b.option_id for b in buckets if b.lo < final <= b.hi), None)
        data.topics[topic_id] = BacktestTopic(meta, winner)
        events: list[PriceEvent] = []
        for ts in range(open_ts, end_ts, step_seconds):
            hours_left = (end_ts - ts) / 3600.0
            true_sigma = hourly_vol * math.sqrt(hours_left)
            true = _lognormal_bucket_probabilities(buckets, price_at(ts), true_sigma)
            if mispriced:
                progress = (ts - open_ts) / (end_ts - open_ts)
                blend = progress**2
                stale = _lognormal_bucket_probabilities(
                    buckets, price_at(ts - stale_lag_seconds), true_sigma * width_inflation
                )
                quoted = (1.0 - blend) * stale + blend * true
            else:
                quoted = true
            events.extend(
                (ts, bucket.option_id, round(100.0 * float(quoted[i]), 4))
                for i, bucket in enumerate(buckets)
                if 100.0 * quoted[i] >= MIN_RECORDED_PRICE
            )
        data.price_events[topic_id] = events
    return data
