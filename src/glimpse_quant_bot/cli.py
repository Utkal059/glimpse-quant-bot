"""Command-line interface.

    glimpse-quant-bot run            stream-driven trading loop (paper unless armed)
    glimpse-quant-bot demo-trades    one-shot scan + paper trades -> Markdown report
    glimpse-quant-bot record         record the live feed for later backtests
    glimpse-quant-bot backtest       walk-forward replay of a recording
    glimpse-quant-bot report         ledger summary and recent fills
    glimpse-quant-bot reconcile      align the live ledger with the exchange
    glimpse-quant-bot serve          Quant Terminal API + WebSocket (paper-first)

Real orders require BOTH ``--live`` on ``run`` and ``GLIMPSE_LIVE_TRADING=true``
in the environment. ``serve`` needs ``--allow-live``, the same environment flag
and a typed arming step in the UI. Every other command is read-only or paper-only.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import logging
import math
import statistics
import sys
import time
from collections.abc import Container, Mapping, Sequence
from pathlib import Path
from typing import Any

import structlog
import websockets
from dotenv import load_dotenv
from glimpse_markets import AsyncClient, StrategyRunner
from glimpse_markets.forecasting.recorder import MarketRecorder
from glimpse_markets.models import BatchMarketsPageResponse, MarketUpdate
from glimpse_markets.ratelimit import AsyncRateLimiter
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from glimpse_quant_bot.backtester import (
    BacktestData,
    Backtester,
    BacktestResult,
    BacktestTopic,
    load_dataset,
    save_dataset,
    synthetic_dataset,
)
from glimpse_quant_bot.config import LiveTradingNotArmedError, Settings, load_settings
from glimpse_quant_bot.demo import run_demo, write_report
from glimpse_quant_bot.external_feeds import FeedError, MarketDataHub
from glimpse_quant_bot.ledger import Ledger
from glimpse_quant_bot.recorder import (
    RECORD_POLL_SECONDS,
    SHARES_FILENAME,
    ShareRecorder,
    pump,
    update_topic_id,
)
from glimpse_quant_bot.risk_manager import RiskManager
from glimpse_quant_bot.scoring import MARKET, POOL, ModelScore
from glimpse_quant_bot.strategy import GlimpseQuantStrategy, discover_batches, load_batch_topics
from glimpse_quant_bot.types import AssetType, Mode, RecordKind, TopicMeta

console = Console()
log = structlog.get_logger(__name__)


def configure_logging(settings: Settings) -> None:
    level = getattr(logging, settings.log_level.upper(), logging.INFO)
    renderer: Any = (
        structlog.processors.JSONRenderer()
        if settings.log_json
        else structlog.dev.ConsoleRenderer(colors=False)
    )
    structlog.configure(
        processors=[
            structlog.processors.add_log_level,
            structlog.processors.TimeStamper(fmt="iso", utc=True),
            renderer,
        ],
        wrapper_class=structlog.make_filtering_bound_logger(level),
        logger_factory=structlog.PrintLoggerFactory(file=sys.stderr),
    )


def make_client(settings: Settings, mode: Mode) -> AsyncClient:
    """Build the SDK client. ``dry_run`` is on unless the mode is explicitly live."""
    load_dotenv()
    return AsyncClient.from_env(
        dry_run=mode != "live",
        rate_limiter=AsyncRateLimiter(max_requests=settings.glimpse_requests_per_minute),
    )


def _apply_overrides(args: argparse.Namespace) -> Settings:
    overrides: dict[str, Any] = {}
    if getattr(args, "min_expected_gain_sats", None) is not None:
        overrides["min_expected_gain_sats"] = args.min_expected_gain_sats
    if getattr(args, "data_dir", None) is not None:
        overrides["data_dir"] = Path(args.data_dir)
    if getattr(args, "max_horizon_hours", None) is not None:
        overrides["max_horizon_hours"] = args.max_horizon_hours
    return load_settings(**overrides)


def _sats(millisats: int) -> str:
    return f"{millisats / 1000:,.1f}"


def print_ledger_report(ledger: Ledger, settings: Settings, mode: Mode, limit: int = 15) -> None:
    summary = ledger.summary(mode, settings.bankroll_millisats)
    table = Table(title=f"Ledger summary ({mode})", show_header=False)
    table.add_column("metric")
    table.add_column("value", justify="right")
    table.add_row("Starting bankroll (sats)", _sats(int(summary.starting_millisats)))
    table.add_row("Cash (sats)", _sats(int(summary.cash_millisats)))
    table.add_row("Open cost basis (sats)", _sats(int(summary.open_cost_basis_millisats)))
    table.add_row("Realised P&L (sats)", _sats(int(summary.realized_pnl_millisats)))
    table.add_row("Realised ROI", f"{100 * summary.roi:.3f}%")
    table.add_row("Fees paid (sats)", _sats(int(summary.commission_millisats)))
    table.add_row(
        "Entries / exits / settlements",
        f"{summary.entries} / {summary.exits} / {summary.settlements}",
    )
    table.add_row("Win rate (closed)", f"{100 * summary.win_rate:.1f}%")
    table.add_row("Open positions", str(summary.open_positions))
    console.print(table)

    fills = ledger.records(
        mode, kinds=[RecordKind.ENTRY, RecordKind.EXIT, RecordKind.SETTLEMENT], limit=limit
    )
    if not fills:
        console.print("No fills recorded yet.")
        return
    recent = Table(title=f"Last {len(fills)} fills")
    for column in (
        "id",
        "kind",
        "topic",
        "bucket",
        "contracts",
        "cash flow (sats)",
        "price",
        "P&L (sats)",
    ):
        recent.add_column(column, justify="right")
    for record in fills:
        recent.add_row(
            str(record.record_id),
            record.kind.value,
            str(record.topic_id),
            record.bucket_name or "",
            f"{record.contracts:g}",
            _sats(int(record.cash_flow_millisats)),
            "-" if record.exec_price is None else f"{float(record.exec_price):.2f}",
            _sats(int(record.realized_pnl_millisats)),
        )
    console.print(recent)


# --- run --------------------------------------------------------------------


async def cmd_run(args: argparse.Namespace) -> int:
    settings = _apply_overrides(args)
    configure_logging(settings)
    try:
        mode = settings.resolve_mode(args.live)
    except LiveTradingNotArmedError as exc:
        console.print(f"[bold red]{exc}[/bold red]")
        return 2
    banner = (
        "[bold red]LIVE TRADING -- real Bitcoin at risk[/bold red]"
        if mode == "live"
        else "[bold green]DRY RUN -- paper trading, no orders are placed[/bold green]"
    )
    console.print(Panel(banner, title="glimpse-quant-bot"))

    client = make_client(settings, mode)
    strategy = GlimpseQuantStrategy(settings, mode)
    deadline = time.monotonic() + args.duration if args.duration else None
    backoff = 2.0
    try:
        while True:
            runner = StrategyRunner(
                strategy, client=client, tick_interval=settings.tick_interval_seconds
            )
            try:
                if deadline is None:
                    await runner.run()
                else:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        break
                    await asyncio.wait_for(runner.run(), timeout=remaining)
            except TimeoutError:
                break
            except (websockets.WebSocketException, OSError) as exc:
                log.warning("run.stream_dropped", error=repr(exc), retry_in=backoff)
            else:
                log.warning("run.stream_ended", retry_in=backoff)
            await asyncio.sleep(backoff)
            backoff = min(60.0, backoff * 2.0)
    finally:
        print_ledger_report(strategy.ledger, settings, mode)
        await strategy.close()
        await client.close()
    return 0


# --- demo-trades ------------------------------------------------------------


async def cmd_demo_trades(args: argparse.Namespace) -> int:
    settings = _apply_overrides(args)
    configure_logging(settings)
    console.print(
        Panel("[bold green]DRY RUN -- no orders are placed[/bold green]", title="demo-trades")
    )
    ledger_path = settings.data_dir / f"demo-{int(time.time())}.sqlite"
    ledger = Ledger(ledger_path, settings.data_dir / "demo-audit.ndjson")
    client = make_client(settings, "dry_run")
    try:
        report = await run_demo(
            settings,
            client,
            ledger,
            max_trades=args.max_trades,
            topics_per_batch=args.topics_per_batch,
        )
    finally:
        await client.close()
    target = write_report(report, args.out)
    executed = sum(1 for candidate in report.candidates if candidate.record is not None)
    console.print(
        f"Scanned {report.topics_scanned} markets, priced {len(report.candidates)} candidates, "
        f"executed {executed} paper trades."
    )
    print_ledger_report(ledger, settings, "dry_run")
    ledger.close()
    console.print(f"Report written to [bold]{target}[/bold]; ledger at {ledger_path}")
    return 0


# --- record -----------------------------------------------------------------


RESOLVED_PAGE_LIMIT = 20
"""At most this many resolved-markets requests are made per batch."""
RESOLVED_MAX_IDLE_PAGES = 2
"""Page-style paging stops after this many consecutive pages that add no topic."""
RESOLVED_MARKETS_PATH = "/api/v1/nmarket/v2/batches/{batch_id}/resolved-markets"
EARLY_REFRESH_GAP_SECONDS = 10.0
"""An update from an unknown topic may pull the next universe refresh this close."""


async def _resolved_page(
    client: AsyncClient, batch_id: str, page: int | None = None, offset: int | None = None
) -> BatchMarketsPageResponse:
    """One resolved-markets page, by SDK ``page`` or by raw ``offset``.

    The SDK method only sends ``page`` / ``page_size``; the sibling
    active-markets endpoint is known to expect ``limit`` / ``offset`` instead
    (ARCHITECTURE section 11), so the offset style uses the client's own
    rate-limited GET on the same public, read-only endpoint.
    """
    if offset is None:
        return await client.batch_resolved_markets_page(batch_id, page=page)
    data = await client._get(
        RESOLVED_MARKETS_PATH.format(batch_id=batch_id), params={"offset": offset}
    )
    return BatchMarketsPageResponse.model_validate(data)


async def _resolved_options(client: AsyncClient, topics: Sequence[TopicMeta]) -> dict[int, int]:
    """Winners of the recorded topics, paging each batch's resolved markets.

    Which paging style the endpoint honours is unverified, so both are handled.
    The first request carries no paging argument (the server's first page). If
    a page reports ``next_offset``, paging follows the offsets. Otherwise it
    asks for ``page = 1, 2, ...``: a 1-based server repeats the first page at
    ``page = 1``, a 0-based one does not, and a server that ignores ``page``
    repeats it every time, so paging stops after ``RESOLVED_MAX_IDLE_PAGES``
    consecutive pages that add no new topic. It also stops once every recorded
    topic of the batch is found, when a page is empty or says there is no more,
    and after ``RESOLVED_PAGE_LIMIT`` requests.
    """
    winners: dict[int, int] = {}
    wanted: dict[str, set[int]] = {}
    for topic in topics:
        if topic.batch_id:
            wanted.setdefault(topic.batch_id, set()).add(topic.topic_id)
    for batch_id in sorted(wanted):
        seen: set[int] = set()
        idle = 0
        page_number = 0
        offset: int | None = None
        page = await _resolved_page(client, batch_id)
        for request in range(1, RESOLVED_PAGE_LIMIT + 1):
            markets = page.markets or []
            for market in markets:
                if market.topic_id is not None and market.resolved_option_id is not None:
                    winners[market.topic_id] = market.resolved_option_id
            new = {market.topic_id for market in markets if market.topic_id is not None} - seen
            seen |= new
            idle = 0 if new else idle + 1
            if (
                wanted[batch_id] <= winners.keys()
                or not markets
                or idle >= RESOLVED_MAX_IDLE_PAGES
                or request == RESOLVED_PAGE_LIMIT
            ):
                break
            if page.next_offset is not None and page.next_offset != offset:
                offset = page.next_offset
                page = await _resolved_page(client, batch_id, offset=offset)
                continue
            if offset is not None or not page.has_more:
                break
            page_number += 1
            page = await _resolved_page(client, batch_id, page=page_number)
    return winners


class EarlyRefreshGate:
    """Decides whether an update from an unlisted topic may pull a universe refresh.

    The stream is unfiltered, and ``load_batch_topics`` lists only topics inside
    the tradable window, so most unknown topics can never be added. Each unknown
    topic may trigger one early refresh; if the refresh that follows does not
    list it, it is ignored from then on (the periodic refresh still picks it up
    if it is listed later).
    """

    __slots__ = ("_ignored", "_pending")

    def __init__(self) -> None:
        self._pending: set[int] = set()
        self._ignored: set[int] = set()

    def should_pull(self, topic_id: int) -> bool:
        if topic_id in self._ignored:
            return False
        self._pending.add(topic_id)
        return True

    def after_refresh(self, listed: Container[int]) -> None:
        self._ignored.update(tid for tid in self._pending if tid not in listed)
        self._pending.clear()


async def cmd_record(args: argparse.Namespace) -> int:
    """Record prices (SDK format), full share vectors, spot and candles.

    The stream is drained by :func:`glimpse_quant_bot.recorder.pump`, which keeps
    one pending read alive through quiet spells, so recording stops only at
    ``--duration`` (a dropped connection is retried until then). Each batch's
    active-markets page is re-read every ``--refresh-interval`` seconds: it adds
    topics that appear after the start and writes a ``rest`` share snapshot of
    every book (the first refresh is the starting book of every topic).
    """
    settings = _apply_overrides(args)
    configure_logging(settings)
    out_dir = (
        Path(args.out) if args.out else settings.recordings_dir / time.strftime("%Y%m%d-%H%M%S")
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    recorder = MarketRecorder(
        max_points_per_series=1_000_000, persist_path=out_dir / "prices.ndjson"
    )
    shares = ShareRecorder(out_dir / SHARES_FILENAME)
    client = make_client(settings, "dry_run")
    hub = MarketDataHub.for_settings(settings, enable_websocket=False)
    data = BacktestData()
    topics: dict[int, TopicMeta] = {}
    batches: dict[str, AssetType] = {}
    updates = 0
    deadline = time.monotonic() + args.duration
    next_spot = 0.0
    next_refresh = 0.0
    early = EarlyRefreshGate()

    async def refresh_universe() -> None:
        now = time.time()
        for batch_id, asset in batches.items():
            for topic, book in await load_batch_topics(client, batch_id, asset, settings, now):
                topics.setdefault(topic.topic_id, topic)
                shares.write_book(book, ts=now, source="rest")
        early.after_refresh(topics)

    async def periodic() -> None:
        nonlocal next_spot, next_refresh
        if time.monotonic() >= next_refresh:
            next_refresh = time.monotonic() + args.refresh_interval
            try:
                await refresh_universe()
            except Exception as exc:  # a failed refresh must not end the recording
                log.warning("record.refresh_failed", error=repr(exc))
        if time.monotonic() >= next_spot:
            next_spot = time.monotonic() + args.spot_interval
            for asset in settings.assets:
                with contextlib.suppress(FeedError):
                    quote = await hub.spot(asset)
                    data.spot.setdefault(asset, []).append((int(quote.ts), quote.price))
        shares.maybe_flush()

    async def on_update(update: MarketUpdate) -> None:
        nonlocal updates, next_refresh
        topic_id = update_topic_id(update)
        if topic_id is None:
            return
        if topic_id not in topics:
            batch_id = update.batch_id or (update.data.batch_id if update.data else None)
            if batch_id in batches and early.should_pull(topic_id):
                next_refresh = min(next_refresh, time.monotonic() + EARLY_REFRESH_GAP_SECONDS)
            return
        if update.topic_id is None:
            update = update.model_copy(update={"topic_id": topic_id})
        recorder.record(update)
        shares.write_update(topic_id, update.data, ts=time.time())
        updates += 1

    console.print(f"Recording for {args.duration:.0f} s into {out_dir} ...")
    try:
        batches.update(await discover_batches(client, settings))
        backoff = 2.0
        while time.monotonic() < deadline:
            try:
                async with client.stream_market_updates() as stream:
                    stats = await pump(
                        stream.__aiter__(),
                        deadline,
                        on_update,
                        between=periodic,
                        poll_seconds=RECORD_POLL_SECONDS,
                    )
                if stats.reason == "deadline":
                    break
                log.warning("record.stream_ended", retry_in=backoff)
            except (websockets.WebSocketException, OSError) as exc:
                log.warning("record.stream_dropped", error=repr(exc), retry_in=backoff)
            await asyncio.sleep(max(0.0, min(backoff, deadline - time.monotonic())))
            backoff = min(60.0, backoff * 2.0)
        shares.flush()
        for asset in settings.assets:
            with contextlib.suppress(FeedError):
                data.candles[asset] = list(
                    await hub.candles(
                        asset, settings.candle_interval_seconds, settings.candle_history
                    )
                )
        winners = await _resolved_options(client, list(topics.values()))
        for topic_id, topic in topics.items():
            data.topics[topic_id] = BacktestTopic(topic, winners.get(topic_id))
        save_dataset(data, out_dir, include_prices=False, include_shares=False)
    finally:
        shares.close()
        await hub.close()
        await client.close()
    console.print(
        f"Recorded {updates} market updates and {shares.rows_written} share snapshots "
        f"across {len(topics)} topics. "
        f"Backtest with: glimpse-quant-bot backtest --data-dir {out_dir}"
    )
    return 0


# --- backtest ---------------------------------------------------------------


def print_backtest(result: BacktestResult) -> None:
    table = Table(title="Backtest result", show_header=False)
    table.add_column("metric")
    table.add_column("value", justify="right")
    table.add_row("Starting bankroll (sats)", _sats(int(result.starting_millisats)))
    table.add_row("Ending equity (sats)", _sats(int(result.ending_equity_millisats)))
    table.add_row("Net P&L (sats)", _sats(int(result.pnl_millisats)))
    table.add_row("ROI", f"{100 * result.roi:.3f}%")
    table.add_row("Sharpe (annualised)", f"{result.sharpe:.2f}")
    table.add_row("Sortino (annualised)", f"{result.sortino:.2f}")
    table.add_row("Max drawdown", f"{100 * result.max_drawdown:.3f}%")
    table.add_row("Win rate (closed trades)", f"{100 * result.win_rate:.1f}%")
    table.add_row(
        "Entries / exits / settlements", f"{result.entries} / {result.exits} / {result.settlements}"
    )
    table.add_row("Fees paid (sats)", _sats(int(result.commission_millisats)))
    table.add_row("Unsettled positions (winner unknown)", str(result.unsettled))
    table.add_row(
        "Book steps exact / price fallback",
        f"{result.exact_book_steps} / {result.fallback_book_steps}",
    )
    console.print(table)
    print_scores(result.scores, result.unscored, result.score_lead_seconds)


def _fmt(value: float | None, digits: int = 3) -> str:
    return "-" if value is None or not math.isfinite(value) else f"{value:.{digits}f}"


def lead_summary(leads: Sequence[int]) -> dict[str, float] | None:
    """Min / median / max lead (seconds to expiry) of the scored forecasts."""
    if not leads:
        return None
    ordered = sorted(leads)
    return {
        "min": float(ordered[0]),
        "median": float(statistics.median(ordered)),
        "max": float(ordered[-1]),
    }


def _fmt_lead(leads: Sequence[int]) -> str:
    summary = lead_summary(leads)
    if summary is None:
        return "lead unknown"
    return (
        f"lead {summary['min'] / 60:.0f}/{summary['median'] / 60:.0f}/"
        f"{summary['max'] / 60:.0f} min (min/median/max)"
    )


def print_scores(
    scores: Mapping[str, ModelScore], unscored: int = 0, leads: Sequence[int] = ()
) -> None:
    """Compact out-of-sample scores table (losses: lower is better; skill: higher).

    Each topic is scored on its last forecast inside the trading window; the
    title carries the lead time of those forecasts.
    """
    if not scores:
        console.print("No settled topic had a forecast to score.")
        return
    table = Table(
        title=(
            "Out-of-sample scores, last in-window forecast, "
            f"{_fmt_lead(leads)} (losses; skill = nats vs market)"
        )
    )
    for column in (
        "model",
        "n",
        "log score",
        "log se",
        "Brier",
        "RPS",
        "PIT KS",
        "skill",
        "skill se",
    ):
        table.add_column(column, justify="right", no_wrap=column == "model")
    ordered = sorted(scores, key=lambda name: (name != POOL, name == MARKET, name))
    for name in ordered:
        score = scores[name]
        table.add_row(
            name,
            str(score.n),
            _fmt(score.log_score),
            _fmt(score.log_score_se),
            _fmt(score.brier),
            _fmt(score.rps),
            _fmt(score.pit_ks),
            _fmt(score.skill),
            _fmt(score.skill_se),
        )
    console.print(table)
    if unscored:
        console.print(
            f"{unscored} expired topic(s) had no determinable winner and were not scored."
        )


def _finite_or_none(value: float | None) -> float | None:
    return value if value is not None and math.isfinite(value) else None


def scores_payload(scores: Mapping[str, ModelScore]) -> dict[str, dict[str, Any]]:
    """JSON-safe scores (non-finite values become ``null``)."""
    return {
        name: {
            "n": score.n,
            "log_score": _finite_or_none(score.log_score),
            "log_score_se": _finite_or_none(score.log_score_se),
            "brier": _finite_or_none(score.brier),
            "brier_se": _finite_or_none(score.brier_se),
            "rps": _finite_or_none(score.rps),
            "rps_se": _finite_or_none(score.rps_se),
            "pit_ks": _finite_or_none(score.pit_ks),
            "skill_vs_market": _finite_or_none(score.skill),
            "skill_se": _finite_or_none(score.skill_se),
            "paired": score.paired,
            "reliability": [
                {
                    "lo": row.lo,
                    "hi": row.hi,
                    "count": row.count,
                    "mean_forecast": _finite_or_none(row.mean_forecast),
                    "observed_frequency": _finite_or_none(row.observed_frequency),
                }
                for row in score.reliability
            ],
        }
        for name, score in scores.items()
    }


async def cmd_backtest(args: argparse.Namespace) -> int:
    settings = _apply_overrides(args)
    configure_logging(settings)
    if args.synthetic:
        data = synthetic_dataset(seed=args.seed, mispriced=not args.control)
        console.print(
            "Synthetic recording: "
            + ("correctly priced market (control)" if args.control else "stale, over-wide market")
        )
    elif args.data_dir:
        root = Path(args.data_dir)
        data = load_dataset(
            root / "prices.ndjson",
            root / "meta.json",
            root / "candles.ndjson",
            root / "spot.ndjson",
            root / SHARES_FILENAME,
        )
    else:
        console.print("[red]Pass --synthetic or --data-dir DIR[/red]")
        return 2
    result = await Backtester(settings, data, step_seconds=args.step_seconds).run()
    print_backtest(result)
    if args.json:
        payload = {
            "pnl_sats": int(result.pnl_millisats) / 1000,
            "roi": result.roi,
            "sharpe": result.sharpe,
            "sortino": result.sortino,
            "max_drawdown": result.max_drawdown,
            "win_rate": result.win_rate,
            "entries": result.entries,
            "exits": result.exits,
            "settlements": result.settlements,
            "unsettled": result.unsettled,
            "unscored": result.unscored,
            "exact_book_steps": result.exact_book_steps,
            "fallback_book_steps": result.fallback_book_steps,
            "score_lead_seconds": lead_summary(result.score_lead_seconds),
            "scores": scores_payload(result.scores),
        }
        Path(args.json).write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return 0


# --- report / reconcile -----------------------------------------------------


async def cmd_report(args: argparse.Namespace) -> int:
    settings = _apply_overrides(args)
    ledger_path = Path(args.ledger) if args.ledger else settings.ledger_path
    if not ledger_path.exists():
        console.print(f"No ledger at {ledger_path}. Run `glimpse-quant-bot run` first.")
        return 1
    ledger = Ledger(ledger_path)
    print_ledger_report(ledger, settings, "live" if args.live else "dry_run", limit=args.limit)
    ledger.close()
    return 0


async def cmd_reconcile(args: argparse.Namespace) -> int:
    settings = _apply_overrides(args)
    configure_logging(settings)
    if settings.glimpse_api_key is None:
        console.print(
            "[red]GLIMPSE_API_KEY is required: reconcile reads your live portfolio.[/red]"
        )
        return 2
    ledger = Ledger(settings.ledger_path, settings.audit_path)
    risk = RiskManager(settings, ledger, "live")
    client = make_client(settings, "dry_run")
    try:
        report = await risk.reconcile(client)
    finally:
        await client.close()
    if not report.ok:
        console.print(f"[red]{report.note}[/red]")
        ledger.close()
        return 1
    table = Table(title="Reconciliation: ledger vs portfolio_active()")
    for column in ("topic", "option", "ledger contracts", "exchange contracts"):
        table.add_column(column, justify="right")
    for item in report.discrepancies:
        table.add_row(
            str(item.topic_id),
            str(item.option_id),
            f"{item.ledger_contracts:g}",
            f"{item.actual_contracts:g}",
        )
    console.print(table if report.discrepancies else "Ledger and exchange agree.")
    console.print(report.note)
    ledger.close()
    return 0


# --- entry point --------------------------------------------------------------


_LOOPBACK = frozenset({"127.0.0.1", "localhost", "::1"})


async def cmd_serve(args: argparse.Namespace) -> int:
    """Run the Quant Terminal control plane and the engine in one event loop."""
    try:
        import uvicorn

        from glimpse_quant_bot.server import (
            EngineController,
            create_app,
            glimpse_venue,
            simulated_venue,
        )
        from glimpse_quant_bot.server.api import DEFAULT_HOSTS, DEFAULT_ORIGINS
        from glimpse_quant_bot.server.controller import configure_logging as configure_tap
        from glimpse_quant_bot.server.simulation import SimulatedWorld
        from glimpse_quant_bot.server.telemetry import TelemetryHub
    except ImportError as exc:
        console.print(
            f"[red]The terminal server needs extra packages ({exc.name}).[/red] "
            'Install them with: pip install -e ".[server]"'
        )
        return 2
    if args.demo and args.allow_live:
        console.print("[red]--demo runs the simulated venue, which can never trade live.[/red]")
        return 2

    load_dotenv()
    base: dict[str, Any] = {}
    data_dir = args.data_dir or ("data/terminal-demo" if args.demo else None)
    if data_dir is not None:
        base["data_dir"] = Path(data_dir)
    if args.demo:
        # Every simulated world numbers its topics from scratch, so a paper ledger
        # from an earlier run would point at markets that no longer exist (or at
        # different ones under the same id). Each demo run gets its own ledger.
        stamp = time.strftime("%Y%m%d-%H%M%S", time.gmtime())
        base["data_dir"] = Path(data_dir or "data/terminal-demo") / f"sim-{stamp}"
    if args.min_expected_gain_sats is not None:
        base["min_expected_gain_sats"] = args.min_expected_gain_sats
    if args.max_horizon_hours is not None:
        base["max_horizon_hours"] = args.max_horizon_hours

    def settings_factory(**overrides: Any) -> Settings:
        return load_settings(**{**base, **overrides})

    settings = settings_factory()
    telemetry = TelemetryHub()
    configure_tap(settings, telemetry)
    venue = simulated_venue(SimulatedWorld(settings.assets)) if args.demo else glimpse_venue()
    autostart = args.demo if args.autostart is None else bool(args.autostart)
    controller = EngineController(
        settings_factory=settings_factory,
        venue=venue,
        allow_live=bool(args.allow_live),
        autostart=autostart,
        telemetry=telemetry,
    )
    hosts = [*DEFAULT_HOSTS, *args.allowed_host]
    if args.host not in _LOOPBACK:
        console.print(
            f"[yellow]Binding {args.host}: the control plane has no login. Keep the port on "
            "a trusted network (docker-compose publishes it on 127.0.0.1 only).[/yellow]"
        )
    app = create_app(
        controller,
        allowed_origins=[*DEFAULT_ORIGINS, *args.cors_origin],
        allowed_hosts=hosts,
    )
    console.print(
        Panel.fit(
            "\n".join(
                [
                    f"API        http://{args.host}:{args.port}/api/health",
                    f"Telemetry  ws://{args.host}:{args.port}/ws/telemetry",
                    f"Venue      {venue.name}{' (paper only)' if args.demo else ''}",
                    f"Ledger     {settings.ledger_path}",
                    f"Live       {'armable from the UI' if args.allow_live else 'disabled'}",
                ]
            ),
            title="Glimpse Quant Terminal",
        )
    )
    config = uvicorn.Config(
        app,
        host=args.host,
        port=args.port,
        log_level="warning",
        access_log=False,
        ws_max_size=65_536,
        lifespan="on",
    )
    await uvicorn.Server(config).serve()
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="glimpse-quant-bot",
        description="Probability-calibration and LS-LMSR execution engine for Glimpse markets.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    def common(command: argparse.ArgumentParser) -> None:
        command.add_argument("--data-dir", help="directory for the ledger and recordings")
        command.add_argument(
            "--min-expected-gain-sats",
            type=float,
            help="override the minimum expected profit per trade (default 25)",
        )
        command.add_argument("--max-horizon-hours", type=float, help="override the horizon cap")

    run = sub.add_parser("run", help="run the trading loop (paper unless armed for live)")
    common(run)
    run.add_argument(
        "--live",
        action="store_true",
        help="place REAL orders; also requires GLIMPSE_LIVE_TRADING=true",
    )
    run.add_argument("--duration", type=float, help="stop after this many seconds")
    run.set_defaults(handler=cmd_run)

    demo = sub.add_parser("demo-trades", help="scan live markets and write example paper trades")
    common(demo)
    demo.add_argument("--max-trades", type=int, default=5)
    demo.add_argument("--topics-per-batch", type=int, default=3)
    demo.add_argument("--out", default="examples/sample_trades.md")
    demo.set_defaults(handler=cmd_demo_trades)

    record = sub.add_parser("record", help="record the live feed into a backtest dataset")
    common(record)
    record.add_argument("--duration", type=float, default=3600.0)
    record.add_argument("--spot-interval", type=float, default=30.0)
    record.add_argument(
        "--refresh-interval",
        type=float,
        default=60.0,
        help="seconds between active-markets snapshots (new topics + full share vectors)",
    )
    record.add_argument("--out", help="output directory (default: data/recordings/<timestamp>)")
    record.set_defaults(handler=cmd_record)

    backtest = sub.add_parser("backtest", help="walk-forward replay of a recording")
    common(backtest)
    backtest.add_argument(
        "--synthetic", action="store_true", help="use the built-in synthetic world"
    )
    backtest.add_argument(
        "--control", action="store_true", help="synthetic: correctly priced market"
    )
    backtest.add_argument("--seed", type=int, default=11)
    backtest.add_argument("--step-seconds", type=int, default=300)
    backtest.add_argument("--json", help="also write the metrics to this JSON file")
    backtest.set_defaults(handler=cmd_backtest)

    report = sub.add_parser("report", help="ledger summary and recent fills")
    common(report)
    report.add_argument("--ledger", help="path to a ledger file (default: data/ledger.sqlite)")
    report.add_argument(
        "--live", action="store_true", help="show live fills instead of paper fills"
    )
    report.add_argument("--limit", type=int, default=15)
    report.set_defaults(handler=cmd_report)

    reconcile = sub.add_parser("reconcile", help="align the live ledger with the exchange")
    common(reconcile)
    reconcile.set_defaults(handler=cmd_reconcile)

    serve = sub.add_parser("serve", help="Quant Terminal API + WebSocket (paper-first)")
    common(serve)
    serve.add_argument("--host", default="127.0.0.1", help="bind address (default loopback)")
    serve.add_argument("--port", type=int, default=8000)
    serve.add_argument(
        "--demo",
        action="store_true",
        help="simulated Glimpse venue: no network, no API key, paper only",
    )
    serve.add_argument(
        "--allow-live",
        action="store_true",
        help="let the UI arm live trading (still needs GLIMPSE_LIVE_TRADING=true + API key)",
    )
    serve.add_argument(
        "--autostart",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="start the paper engine on boot (default: on for --demo, off otherwise)",
    )
    serve.add_argument(
        "--cors-origin",
        action="append",
        default=[],
        help="extra browser origin allowed to call the API (repeatable)",
    )
    serve.add_argument(
        "--allowed-host",
        action="append",
        default=[],
        help="extra Host header value to accept (repeatable)",
    )
    serve.set_defaults(handler=cmd_serve)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return int(asyncio.run(args.handler(args)))
    except KeyboardInterrupt:
        console.print("Interrupted.")
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
