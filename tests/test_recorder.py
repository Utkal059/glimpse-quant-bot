"""Share-vector recording, the lull-proof stream pump and the ``record`` command.

Everything is offline: the Glimpse client, the stream and the spot feed are
fakes, and the stream's quiet spells are a few hundred milliseconds with the
record loop's poll interval patched down to match.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import time
from collections.abc import AsyncIterator, Callable
from pathlib import Path
from types import TracebackType
from typing import Any

import pytest
from glimpse_markets.models import (
    BatchMarketItemV2,
    BatchMarketsPageResponse,
    MarketUpdate,
    MarketUpdateData,
    MarketUpdateQuote,
)

from glimpse_quant_bot import cli
from glimpse_quant_bot.backtester import load_dataset
from glimpse_quant_bot.config import Settings
from glimpse_quant_bot.external_feeds import FeedError
from glimpse_quant_bot.lmsr import GLIMPSE_ALPHA, LmsrBook
from glimpse_quant_bot.recorder import (
    SHARES_FILENAME,
    ShareRecorder,
    ShareSnapshot,
    merge_snapshot,
    pump,
    read_share_snapshots,
    snapshot_from_book,
    snapshot_from_update,
    update_topic_id,
)
from glimpse_quant_bot.types import AssetType, Bucket, TopicMeta

NOW = 1_800_000_000.0


def _update(
    topic_id: int | None, shares: list[float], data_topic: int | None = None
) -> MarketUpdate:
    quotes = [
        MarketUpdateQuote(option_id=i + 1, yes_price=100.0 / len(shares), shares=value)
        for i, value in enumerate(shares)
    ]
    return MarketUpdate(
        type="market_update",
        topic_id=topic_id,
        batch_id="batch-1",
        data=MarketUpdateData(
            topic_id=data_topic if data_topic is not None else topic_id,
            batch_id="batch-1",
            alpha=GLIMPSE_ALPHA,
            pot_size=1234.5,
            timestamp=1_799_999_999,
            quotes=quotes,
        ),
    )


# --- share snapshots ----------------------------------------------------------


def test_snapshot_from_update_maps_sdk_fields() -> None:
    update = _update(7, [40.0, 41.5, 39.0])
    assert update.data is not None
    snapshot = snapshot_from_update(7, update.data, NOW)
    assert snapshot is not None
    assert snapshot.option_ids == (1, 2, 3)
    assert snapshot.shares == (40.0, 41.5, 39.0)
    assert snapshot.alpha == GLIMPSE_ALPHA
    assert snapshot.source == "ws"
    assert snapshot.server_ts == 1_799_999_999
    assert snapshot.pot_size == 1234.5
    # No share counts in the update: nothing to persist.
    bare = MarketUpdateData(topic_id=7, quotes=[MarketUpdateQuote(option_id=1, yes_price=50.0)])
    assert snapshot_from_update(7, bare, NOW) is None
    # A missing or non-positive alpha falls back to the venue-wide constant.
    no_alpha = MarketUpdateData(
        topic_id=7, alpha=0.0, quotes=[MarketUpdateQuote(option_id=1, shares=3.0)]
    )
    fallback = snapshot_from_update(7, no_alpha, NOW)
    assert fallback is not None
    assert fallback.alpha == GLIMPSE_ALPHA


def test_topic_id_falls_back_to_the_payload() -> None:
    assert update_topic_id(_update(None, [1.0, 2.0], data_topic=9)) == 9
    assert update_topic_id(_update(4, [1.0, 2.0], data_topic=9)) == 4
    assert update_topic_id(MarketUpdate(type="ping")) is None


def test_share_rows_round_trip_through_one_file_handle(tmp_path: Path) -> None:
    path = tmp_path / SHARES_FILENAME
    ticks = iter(range(100))
    book = LmsrBook.from_shares(5, [10, 11, 12], [40.0, 55.0, 40.0], ts=NOW)
    with ShareRecorder(path, flush_seconds=10.0, clock=lambda: float(next(ticks))) as writer:
        update = _update(5, [40.0, 56.0, 40.0])
        writer.write_book(book, ts=NOW, source="rest")
        assert writer.write_update(5, update.data, ts=NOW + 1.5)
        assert not writer.write_update(5, None, ts=NOW + 2.0)
        assert writer.rows_written == 2
    rows = read_share_snapshots(path)
    assert rows[0] == snapshot_from_book(book, NOW)
    assert rows[0].source == "rest"
    assert rows[1].ts == NOW + 1.5
    assert rows[1].shares == (40.0, 56.0, 40.0)
    for line in path.read_text(encoding="utf-8").splitlines():
        assert set(json.loads(line)) >= {
            "ts",
            "topic_id",
            "option_ids",
            "shares",
            "alpha",
            "source",
        }
    with pytest.raises(RuntimeError):
        writer.write_book(book, ts=NOW)


def test_partial_snapshots_merge_per_option() -> None:
    latest: dict[int, float] = {}
    full = ShareSnapshot(NOW, 1, (1, 2, 3), (40.0, 40.0, 40.0), GLIMPSE_ALPHA, "rest")
    delta = ShareSnapshot(NOW + 1, 1, (2, 99), (47.0, 5.0), GLIMPSE_ALPHA)
    merge_snapshot(latest, full, [1, 2, 3])
    merge_snapshot(latest, delta, [1, 2, 3])
    assert latest == {1: 40.0, 2: 47.0, 3: 40.0}  # option 99 is not a bucket of the topic
    with pytest.raises(ValueError, match="same length"):
        ShareSnapshot(NOW, 1, (1, 2), (1.0,), GLIMPSE_ALPHA)


# --- the pump -----------------------------------------------------------------


async def _with_lull(pause: float) -> AsyncIterator[int]:
    yield 1
    await asyncio.sleep(pause)  # the feed sends nothing while nobody trades
    yield 2
    await asyncio.sleep(3600.0)
    yield 3


async def test_pump_survives_a_lull_longer_than_the_poll_timeout() -> None:
    received: list[int] = []
    ticks = 0

    async def handle(item: int) -> None:
        received.append(item)

    async def between() -> None:
        nonlocal ticks
        ticks += 1

    started = time.monotonic()
    stats = await pump(
        _with_lull(0.3),
        deadline=started + 1.5,  # 1.2 s of slack after the lull: no tight timing
        handle=handle,
        between=between,
        poll_seconds=0.05,  # the old loop gave up on the first timeout
    )
    elapsed = time.monotonic() - started
    assert received == [1, 2]
    assert stats.received == 2
    assert stats.reason == "deadline"
    assert 1.45 <= elapsed < 5.0
    assert ticks >= 6, "periodic work keeps running during the lull"


async def test_pump_reports_the_end_of_the_stream() -> None:
    async def finite() -> AsyncIterator[int]:
        for item in range(3):
            yield item

    seen: list[int] = []

    async def handle(item: int) -> None:
        seen.append(item)

    stats = await pump(finite(), time.monotonic() + 5.0, handle, poll_seconds=0.05)
    assert seen == [0, 1, 2]
    assert stats.reason == "stream_end"
    with pytest.raises(ValueError, match="poll_seconds"):
        await pump(finite(), time.monotonic() + 1.0, handle, poll_seconds=0.0)


# --- the record command, end to end on fakes ----------------------------------


def _topic(topic_id: int) -> TopicMeta:
    buckets = tuple(
        Bucket(
            i + 1, f"{60_000 + 100 * i}-{60_100 + 100 * i}", 60_000.0 + 100 * i, 60_100.0 + 100 * i
        )
        for i in range(3)
    )
    return TopicMeta(
        topic_id, "batch-1", f"BTC {topic_id}", AssetType.BTC, int(NOW) + 3600, buckets
    )


class _FakeStream:
    def __init__(self, messages: Callable[[], AsyncIterator[MarketUpdate]]) -> None:
        self._messages = messages

    async def __aenter__(self) -> _FakeStream:
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        return None

    def __aiter__(self) -> AsyncIterator[MarketUpdate]:
        return self._messages()


class _FakeClient:
    def __init__(self, messages: Callable[[], AsyncIterator[MarketUpdate]]) -> None:
        self._messages = messages
        self.streams = 0

    def stream_market_updates(self) -> _FakeStream:
        self.streams += 1
        return _FakeStream(self._messages)

    async def batch_resolved_markets_page(
        self, batch_id: str, page: int | None = None, page_size: int | None = None
    ) -> BatchMarketsPageResponse:
        return BatchMarketsPageResponse(batch_id=batch_id, markets=[], has_more=False)

    async def close(self) -> None:
        return None


class _FakeHub:
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        return None

    @classmethod
    def for_settings(cls, *args: Any, **kwargs: Any) -> _FakeHub:
        return cls()

    async def spot(self, asset: AssetType) -> Any:
        raise FeedError("offline test")

    async def candles(self, asset: AssetType, interval: int, limit: int) -> Any:
        raise FeedError("offline test")

    async def close(self) -> None:
        return None


@pytest.fixture
def record_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> dict[str, Any]:
    """The record command on fakes, ordered by events rather than by sleep timing.

    Topic 2 is listed only by refreshes that run after its first update was
    handled (so that update is deterministically skipped), and the stream
    sends topic 2's second update only once a refresh has listed it.
    """
    refreshes = {"count": 0}
    first_topic_two_handled = False
    topic_two_listed = asyncio.Event()

    async def load_batch_topics(
        client: Any, batch_id: str, asset: AssetType, settings: Settings, now: float
    ) -> list[tuple[TopicMeta, LmsrBook]]:
        refreshes["count"] += 1
        ids = [1, 2] if first_topic_two_handled else [1]
        if 2 in ids:
            topic_two_listed.set()
        return [
            (_topic(tid), LmsrBook.from_shares(tid, [1, 2, 3], [40.0, 40.0, 40.0], ts=now))
            for tid in ids
        ]

    async def discover_batches(client: Any, settings: Settings) -> dict[str, AssetType]:
        return {"batch-1": AssetType.BTC}

    async def messages() -> AsyncIterator[MarketUpdate]:
        nonlocal first_topic_two_handled
        yield _update(1, [40.0, 45.0, 40.0])
        yield _update(2, [40.0, 40.0, 43.0])  # not yet known: skipped
        # The pump asks for the next item only after handling the previous one.
        first_topic_two_handled = True
        await asyncio.sleep(0.5)  # a lull 10x the poll interval
        yield _update(None, [41.0, 45.0, 40.0], data_topic=1)
        await topic_two_listed.wait()
        yield _update(2, [40.0, 40.0, 48.0])  # known by now
        await asyncio.sleep(3600.0)

    client = _FakeClient(messages)
    settings = Settings(_env_file=None, data_dir=tmp_path / "data")
    monkeypatch.setattr(cli, "make_client", lambda settings, mode: client)
    monkeypatch.setattr(cli, "_apply_overrides", lambda args: settings)
    monkeypatch.setattr(cli, "configure_logging", lambda settings: None)
    monkeypatch.setattr(cli, "MarketDataHub", _FakeHub)
    monkeypatch.setattr(cli, "discover_batches", discover_batches)
    monkeypatch.setattr(cli, "load_batch_topics", load_batch_topics)
    monkeypatch.setattr(cli, "RECORD_POLL_SECONDS", 0.05)
    return {"client": client, "refreshes": refreshes, "out": tmp_path / "rec"}


async def test_record_survives_lulls_adds_new_topics_and_persists_shares(
    record_env: dict[str, Any],
) -> None:
    out: Path = record_env["out"]
    args = argparse.Namespace(duration=2.0, spot_interval=30.0, refresh_interval=0.15, out=str(out))
    started = time.monotonic()
    assert await cli.cmd_record(args) == 0
    elapsed = time.monotonic() - started
    assert 1.95 <= elapsed < 8.0, "stops at the duration, not at the first lull"
    assert record_env["client"].streams == 1

    rows = read_share_snapshots(out / SHARES_FILENAME)
    rest = [row for row in rows if row.source == "rest"]
    ws = [row for row in rows if row.source == "ws"]
    assert rest[0].topic_id == 1, "starting book first"
    assert rest[0].shares == (40.0, 40.0, 40.0)
    assert {row.topic_id for row in rest} == {1, 2}
    assert [(row.topic_id, row.shares) for row in ws] == [
        (1, (40.0, 45.0, 40.0)),
        (1, (41.0, 45.0, 40.0)),  # topic id recovered from the payload
        (2, (40.0, 40.0, 48.0)),
    ]

    data = load_dataset(
        out / "prices.ndjson",
        out / "meta.json",
        out / "candles.ndjson",
        out / "spot.ndjson",
        out / SHARES_FILENAME,
    )
    assert set(data.topics) == {1, 2}
    assert {tid for tid, events in data.price_events.items() if events} == {1, 2}
    assert {row.source for row in data.share_snapshots[2]} == {"rest", "ws"}
    stamps = [row.ts for row in data.share_snapshots[1]]
    assert stamps == sorted(stamps)


# --- resolved-markets paging: both parameter styles ---------------------------


RESOLVED_ROWS = [(topic_id, topic_id % 3 + 1) for topic_id in range(11, 17)]
"""Six resolved topics, two per page; the wanted topic 15 sits on the third page."""


class _ResolvedServer:
    """A fake resolved-markets endpoint in one of the paging styles it might use."""

    def __init__(self, style: str, rows: list[tuple[int, int]], per_page: int = 2) -> None:
        self.style = style
        self.pages = [rows[i : i + per_page] for i in range(0, len(rows), per_page)]
        self.per_page = per_page
        self.calls: list[tuple[str, int | None]] = []

    def _page(self, index: int, offset: int | None = None) -> BatchMarketsPageResponse:
        rows = self.pages[index] if index < len(self.pages) else []
        more = index < len(self.pages) - 1
        next_offset = (index + 1) * self.per_page if offset is not None and more else None
        return BatchMarketsPageResponse(
            batch_id="batch-1",
            markets=[
                BatchMarketItemV2(topic_id=tid, resolved_option_id=winner, is_resolved=True)
                for tid, winner in rows
            ],
            has_more=True if self.style == "ignores_page" else more,
            offset=offset,
            next_offset=next_offset,
        )

    async def batch_resolved_markets_page(
        self, batch_id: str, page: int | None = None, page_size: int | None = None
    ) -> BatchMarketsPageResponse:
        self.calls.append(("page", page))
        if self.style == "offset":
            return self._page(0, offset=0)  # page is not a parameter it knows
        if self.style == "one_based":
            return self._page(max((page or 1) - 1, 0))
        if self.style == "zero_based":
            return self._page(page or 0)
        return self._page(0)  # ignores_page

    async def _get(self, path: str, params: dict[str, Any] | None = None) -> Any:
        assert path == cli.RESOLVED_MARKETS_PATH.format(batch_id="batch-1")
        assert self.style == "offset", "offsets are only followed when the server sends them"
        offset = int((params or {})["offset"])
        self.calls.append(("offset", offset))
        return self._page(offset // self.per_page, offset=offset).model_dump()


@pytest.mark.parametrize("style", ["one_based", "zero_based", "offset"])
async def test_resolved_paging_finds_a_topic_on_page_three(style: str) -> None:
    server = _ResolvedServer(style, RESOLVED_ROWS)
    winners = await cli._resolved_options(server, [_topic(11), _topic(15)])  # type: ignore[arg-type]
    assert winners[11] == 11 % 3 + 1
    assert winners[15] == 15 % 3 + 1
    assert server.calls[0] == ("page", None), "the first request carries no paging argument"
    assert len(server.calls) <= 4


async def test_resolved_paging_stops_when_the_server_ignores_page() -> None:
    server = _ResolvedServer("ignores_page", RESOLVED_ROWS)
    winners = await cli._resolved_options(server, [_topic(15)])  # type: ignore[arg-type]
    assert 15 not in winners
    assert set(winners) == {11, 12}, "the first page is still used"
    assert len(server.calls) == 1 + cli.RESOLVED_MAX_IDLE_PAGES, "no 20 identical requests"


async def test_resolved_paging_single_page_server() -> None:
    server = _ResolvedServer("zero_based", RESOLVED_ROWS[:2])
    winners = await cli._resolved_options(server, [_topic(11), _topic(12), _topic(99)])  # type: ignore[arg-type]
    assert winners == {11: 11 % 3 + 1, 12: 12 % 3 + 1}
    assert server.calls == [("page", None)], "a page without more rows ends the search"


# --- early refreshes on unknown topics --------------------------------------


def test_early_refresh_gate_ignores_topics_a_refresh_did_not_list() -> None:
    gate = cli.EarlyRefreshGate()
    assert gate.should_pull(7)
    assert gate.should_pull(8)
    gate.after_refresh({1, 8})  # 8 was listed, 7 is outside the tradable window
    assert not gate.should_pull(7), "a topic no refresh can add stops pulling refreshes"
    assert not gate.should_pull(7)
    assert gate.should_pull(8)
    assert gate.should_pull(9)
    gate.after_refresh({1})
    assert not gate.should_pull(9)
