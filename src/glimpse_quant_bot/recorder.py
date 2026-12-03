"""Share-vector recording for exact LS-LMSR replay, and a lull-proof stream pump.

Why shares and not prices. The SDK's ``MarketRecorder`` persists only the
rounded 0-100 quote of each bucket. On LS-LMSR the price is
``p_i = 100 (w_i + alpha H(w))`` with ``w = softmax(q / b(q))`` and
``b(q) = alpha sum_j q_j`` (Othman et al. 2010; lmsr.py), so the quote vector
fixes ``w`` only up to rounding and says nothing about the depth ``b``: every
``q + c 1`` has the same ``w`` but a different ``b``. ``b`` is therefore not
identifiable from quotes (docs/QUANT_RESEARCH_UPGRADES.md section 3.3.1), and a
replay from prices must assume one. Every Glimpse source already carries the
full share vector, so we persist it: replaying ``LmsrBook.from_shares(q)``
reproduces the venue's cost function, prices and ``b(q)`` exactly, per topic
and growing through the topic's life.

``shares.ndjson`` rows (one JSON object per line)::

    {"ts": float, "topic_id": int, "option_ids": [int, ...], "shares": [float, ...],
     "alpha": float, "source": "ws" | "rest", "server_ts": int | null, "pot_size": float | null}

``ts`` is the local receive time in seconds (the same clock as the SDK's
``prices.ndjson``). A ``ws`` row may list only some buckets; replay merges rows
per option, so a partial update acts as a delta on the last full snapshot.

Field mapping, from ``glimpse_markets/models.py`` of the installed SDK:

* WebSocket: ``MarketUpdate.topic_id`` (models.py:390) falling back to
  ``MarketUpdateData.topic_id`` (models.py:374); ``MarketUpdateData.alpha``,
  ``.pot_size``, ``.timestamp`` and ``.quotes`` (models.py:373-381); each
  ``MarketUpdateQuote.option_id`` and ``.shares`` (models.py:358-363).
* REST: ``BatchMarketItemV2.outcomes`` (models.py:67-83) of
  ``batch_active_markets_page``, each ``BatchOutcomeSlim.option_id`` and
  ``.shares`` (models.py:33-36), already turned into an ``LmsrBook`` by
  ``strategy.build_topic``.

The record loop. ``asyncio.wait_for(iterator.__anext__(), t)`` *cancels* the
pending ``__anext__`` on timeout, which closes the async generator: the next
``__anext__`` raises ``StopAsyncIteration`` and recording silently ends at the
first quiet spell (the feed only sends on trades). :func:`pump` keeps one
pending ``__anext__`` task alive across timeouts and never cancels it before
the deadline.
"""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import AsyncIterator, Awaitable, Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import TracebackType
from typing import IO, Any, Literal, TypeVar

from glimpse_markets.models import MarketUpdate, MarketUpdateData

from glimpse_quant_bot.lmsr import GLIMPSE_ALPHA, LmsrBook

T = TypeVar("T")
ShareSource = Literal["ws", "rest"]
SHARES_FILENAME = "shares.ndjson"
DEFAULT_FLUSH_SECONDS = 1.0
RECORD_POLL_SECONDS = 5.0
"""How often the record loop wakes up without an update to do its periodic work."""


@dataclass(frozen=True, slots=True)
class ShareSnapshot:
    """One persisted share vector (possibly partial) of one topic."""

    ts: float
    topic_id: int
    option_ids: tuple[int, ...]
    shares: tuple[float, ...]
    alpha: float
    source: ShareSource = "ws"
    server_ts: int | None = None
    pot_size: float | None = None

    def __post_init__(self) -> None:
        if len(self.option_ids) != len(self.shares):
            raise ValueError("option_ids and shares must have the same length")

    def to_row(self) -> dict[str, Any]:
        return {
            "ts": self.ts,
            "topic_id": self.topic_id,
            "option_ids": list(self.option_ids),
            "shares": list(self.shares),
            "alpha": self.alpha,
            "source": self.source,
            "server_ts": self.server_ts,
            "pot_size": self.pot_size,
        }

    @classmethod
    def from_row(cls, row: dict[str, Any]) -> ShareSnapshot:
        source = str(row.get("source") or "ws")
        if source not in ("ws", "rest"):
            raise ValueError(f"unknown share-row source {source!r}")
        alpha = row.get("alpha")
        server_ts = row.get("server_ts")
        pot_size = row.get("pot_size")
        return cls(
            ts=float(row["ts"]),
            topic_id=int(row["topic_id"]),
            option_ids=tuple(int(value) for value in row["option_ids"]),
            shares=tuple(float(value) for value in row["shares"]),
            alpha=float(alpha) if alpha is not None and float(alpha) > 0.0 else GLIMPSE_ALPHA,
            source="rest" if source == "rest" else "ws",
            server_ts=None if server_ts is None else int(server_ts),
            pot_size=None if pot_size is None else float(pot_size),
        )


def update_topic_id(update: MarketUpdate) -> int | None:
    """``update.topic_id``, falling back to ``update.data.topic_id``."""
    if update.topic_id is not None:
        return update.topic_id
    return update.data.topic_id if update.data is not None else None


def snapshot_from_update(topic_id: int, data: MarketUpdateData, ts: float) -> ShareSnapshot | None:
    """The share vector carried by one WebSocket ``market_update``, if any."""
    pairs = [
        (int(quote.option_id), float(quote.shares))
        for quote in data.quotes or []
        if quote.option_id is not None and quote.shares is not None
    ]
    if not pairs:
        return None
    alpha = data.alpha if data.alpha is not None and data.alpha > 0.0 else GLIMPSE_ALPHA
    return ShareSnapshot(
        ts=ts,
        topic_id=topic_id,
        option_ids=tuple(option_id for option_id, _ in pairs),
        shares=tuple(shares for _, shares in pairs),
        alpha=float(alpha),
        source="ws",
        server_ts=data.timestamp,
        pot_size=data.pot_size,
    )


def snapshot_from_book(book: LmsrBook, ts: float, source: ShareSource = "rest") -> ShareSnapshot:
    """A full snapshot of an ``LmsrBook`` (e.g. a REST active-markets page)."""
    return ShareSnapshot(
        ts=ts,
        topic_id=book.topic_id,
        option_ids=book.option_ids,
        shares=tuple(float(value) for value in book.shares),
        alpha=book.alpha,
        source=source,
    )


def read_share_snapshots(path: Path | str) -> list[ShareSnapshot]:
    """Every row of a ``shares.ndjson`` file, in file order."""
    with Path(path).open(encoding="utf-8") as handle:
        return [ShareSnapshot.from_row(json.loads(line)) for line in handle if line.strip()]


class ShareRecorder:
    """Appends :class:`ShareSnapshot` rows to one NDJSON file.

    One file handle for the whole recording, flushed at most every
    ``flush_seconds`` (and on close), instead of one ``open()`` per row.
    """

    def __init__(
        self,
        path: Path | str,
        flush_seconds: float = DEFAULT_FLUSH_SECONDS,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._handle: IO[str] | None = self.path.open("a", encoding="utf-8")
        self._flush_seconds = flush_seconds
        self._clock = clock
        self._last_flush = clock()
        self.rows_written = 0

    def write(self, snapshot: ShareSnapshot) -> None:
        if self._handle is None:
            raise RuntimeError("the share recorder is closed")
        self._handle.write(json.dumps(snapshot.to_row()) + "\n")
        self.rows_written += 1
        self.maybe_flush()

    def write_update(self, topic_id: int, data: MarketUpdateData | None, ts: float) -> bool:
        """Persist the shares of one WebSocket update; ``False`` if it carried none."""
        if data is None:
            return False
        snapshot = snapshot_from_update(topic_id, data, ts)
        if snapshot is None:
            return False
        self.write(snapshot)
        return True

    def write_book(self, book: LmsrBook, ts: float, source: ShareSource = "rest") -> None:
        self.write(snapshot_from_book(book, ts, source))

    def maybe_flush(self) -> None:
        if self._handle is not None and self._clock() - self._last_flush >= self._flush_seconds:
            self.flush()

    def flush(self) -> None:
        if self._handle is not None:
            self._handle.flush()
            self._last_flush = self._clock()

    def close(self) -> None:
        if self._handle is not None:
            self._handle.flush()
            self._handle.close()
            self._handle = None

    def __enter__(self) -> ShareRecorder:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()


@dataclass(frozen=True, slots=True)
class PumpStats:
    received: int
    reason: Literal["deadline", "stream_end"]


async def _next_item(iterator: AsyncIterator[T]) -> T:
    return await iterator.__anext__()


async def pump(
    source: AsyncIterator[T],
    deadline: float,
    handle: Callable[[T], Awaitable[None]],
    between: Callable[[], Awaitable[None]] | None = None,
    poll_seconds: float = RECORD_POLL_SECONDS,
    clock: Callable[[], float] = time.monotonic,
) -> PumpStats:
    """Feed every item of ``source`` to ``handle`` until ``deadline`` (on ``clock``).

    ``between`` runs before every wait, i.e. after each item and at least every
    ``poll_seconds`` during a lull. A quiet stream never ends the pump: the one
    pending ``__anext__`` survives each timeout. Only the deadline or the
    source's own end stops it.
    """
    if poll_seconds <= 0.0:
        raise ValueError("poll_seconds must be positive")
    pending: asyncio.Task[T] | None = None
    received = 0
    try:
        while True:
            if between is not None:
                await between()
            remaining = deadline - clock()
            if remaining <= 0.0:
                return PumpStats(received, "deadline")
            if pending is None:
                pending = asyncio.ensure_future(_next_item(source))
            done, _ = await asyncio.wait({pending}, timeout=min(poll_seconds, remaining))
            if not done:
                continue
            finished, pending = pending, None
            try:
                item = finished.result()
            except StopAsyncIteration:
                return PumpStats(received, "stream_end")
            received += 1
            await handle(item)
    finally:
        if pending is not None:
            if not pending.done():
                pending.cancel()
                await asyncio.wait({pending}, timeout=1.0)
            if pending.done() and not pending.cancelled():
                pending.exception()  # retrieved, so asyncio does not log it as lost


def merge_snapshot(
    latest: dict[int, float], snapshot: ShareSnapshot, option_ids: Sequence[int]
) -> None:
    """Fold one (possibly partial) snapshot into a topic's per-option share state."""
    known = set(option_ids)
    latest.update(
        (option_id, shares)
        for option_id, shares in zip(snapshot.option_ids, snapshot.shares, strict=True)
        if option_id in known
    )
