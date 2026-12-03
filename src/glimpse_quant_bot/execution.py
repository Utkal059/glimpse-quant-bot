"""Execution router: the only module that calls a trade-mutating SDK method.

Invariants enforced here:

* **Dry run by default.** Every call passes ``dry_run`` explicitly from the
  router's mode, so a client that was accidentally built with
  ``dry_run=False`` still cannot place an order unless the mode is ``"live"``.
* **Buy-only entries** through ``enter_multi_topic_multi_leg``; exits through
  ``exit_consolidated`` with an explicit share count.
* **Zero blind retries.** ``GlimpseAmbiguousTradeStateError`` locks trading and
  hands over to :meth:`RiskManager.reconcile`. The order is never resubmitted
  by this module.
* **Ambiguous means anything short of a readable answer.** The SDK raises
  ``GlimpseAmbiguousTradeStateError`` only for transport failures. In live
  mode a 5xx (``GlimpseServerError``) or a 2xx body that cannot be parsed
  (``pydantic.ValidationError`` / ``json.JSONDecodeError``, both
  ``ValueError``) on a trade-mutating call is treated the same way: the order
  may have executed, so trading locks and the portfolio is reconciled. A 4xx
  is a clean rejection. In paper mode nothing can land, so these are plain
  failures. A live entry reply without a per-group outcome is ambiguous too.
* **Cancellation is ambiguous.** A live order cancelled mid-flight locks
  trading and leaves its intent pending for the next reconcile.
* **An exit is booked only when the response confirms it**: no ``success:
  false``, no error string, and a proceeds field whose gross/net basis is
  configured or can be read off the reported commission. Anything else is
  ambiguous.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Sequence
from typing import Any, TypeVar

import httpx
import structlog
from glimpse_markets import (
    AsyncClient,
    DryRunTradeResult,
    EnterMultiTopicLegGroup,
    GlimpseAmbiguousTradeStateError,
    GlimpseAPIError,
    GlimpseAuthenticationError,
    GlimpseServerError,
    GlimpseTradingNotEligibleError,
    TradeLeg,
)
from glimpse_markets.money import Millisats, PriceUnits

from glimpse_quant_bot.ledger import Ledger
from glimpse_quant_bot.lmsr_optimizer import CostQuote
from glimpse_quant_bot.risk_manager import RiskManager, TradeIntent
from glimpse_quant_bot.types import (
    BasketPlan,
    LedgerRecord,
    Mode,
    Position,
    RecordKind,
    Side,
    TradePlan,
)

log = structlog.get_logger(__name__)

T = TypeVar("T")


class _Failed:
    """Sentinel: the request failed or is ambiguous (a reply may legitimately be ``None``)."""


FAILED = _Failed()

ENTER_PATH = "/api/v1/nmarket/enter-multi-topic-multi-leg"
EXIT_PATH = "/api/v1/nmarket/exit-consolidated"
"""SDK paths of the two mutating calls (``glimpse_markets/async_client.py``)."""

_PROCEEDS_KEYS = ("total_proceeds_millisats", "proceeds_millisats", "total_cost_millisats")
_COMMISSION_KEYS = ("total_commission_millisats", "commission_millisats")
_TRADE_ID_KEYS = ("trade_id", "bet_slip_uuid", "uuid")
_ERROR_KEYS = ("error", "errors")
GROSS_NET_TOLERANCE_MILLISATS = 1_000
"""An unlabelled proceeds figure is read as gross or net only when exactly one
reading agrees with the reported commission (``commission = fee_rate x gross``)
to within this many millisats (one sat)."""


def _find(payload: Any, keys: tuple[str, ...]) -> Any:
    """Depth-first search of a loosely specified JSON response for the first of ``keys``."""
    if isinstance(payload, dict):
        for key in keys:
            if payload.get(key) is not None:
                return payload[key]
        for value in payload.values():
            found = _find(value, keys)
            if found is not None:
                return found
    elif isinstance(payload, list):
        for value in payload:
            found = _find(value, keys)
            if found is not None:
                return found
    return None


def key_paths(payload: Any, prefix: str = "", limit: int = 40) -> list[str]:
    """Dotted key names of a JSON payload, values omitted (safe to log)."""
    paths: list[str] = []
    if isinstance(payload, dict):
        for key, value in payload.items():
            path = f"{prefix}.{key}" if prefix else str(key)
            paths.append(path)
            paths.extend(key_paths(value, path, limit))
    elif isinstance(payload, list) and payload:
        paths.extend(key_paths(payload[0], f"{prefix}[]", limit))
    return paths[:limit]


def _as_millisats(value: Any) -> int | None:
    """A non-negative integer millisat amount from a JSON number or numeric string."""
    if isinstance(value, bool):
        return None
    try:
        amount = float(value)
    except (TypeError, ValueError):
        return None
    if amount != amount or amount in (float("inf"), float("-inf")):
        return None
    return abs(round(amount))


def _error_text(value: Any, depth: int = 0) -> str | None:
    """Text of an error value: a non-empty string, or strings inside a list/dict."""
    if isinstance(value, str):
        return value.strip() or None
    if depth < 2 and isinstance(value, list | dict):
        items = value.values() if isinstance(value, dict) else value
        texts = [t for t in (_error_text(v, depth + 1) for v in items) if t]
        return "; ".join(texts) or None
    return None


def _reported_error(payload: Any) -> str | None:
    """An error message at the top level of the response or one object below it.

    Only text counts: ``"error": null``, ``false``, ``0``, ``[]`` or ``{}`` are
    not errors, and keys nested deeper (per-item diagnostics) are ignored.
    """
    if not isinstance(payload, dict):
        return None
    nodes = [payload, *(v for v in payload.values() if isinstance(v, dict))]
    for node in nodes:
        for key in _ERROR_KEYS:
            text = _error_text(node.get(key))
            if text:
                return text
    return None


class ExecutionRouter:
    def __init__(
        self,
        client: AsyncClient,
        ledger: Ledger,
        risk: RiskManager,
        mode: Mode,
        on_trade: Callable[[], None] | None = None,
        exit_proceeds_are_net: bool | None = None,
        sell_fee_rate: float = 0.02,
    ) -> None:
        self._client = client
        self._ledger = ledger
        self._risk = risk
        self._mode: Mode = mode
        self._on_trade = on_trade
        self._exit_proceeds_are_net = exit_proceeds_are_net
        self._sell_fee_rate = sell_fee_rate
        self.submissions = 0
        """Trade-mutating requests sent (any outcome); callers use it to cap
        themselves at one attempt per decision."""

    @property
    def dry_run(self) -> bool:
        return self._mode != "live"

    def _after_trade(self) -> None:
        if self._on_trade is not None:
            self._on_trade()

    async def _ambiguous(
        self, intent: TradeIntent | Sequence[TradeIntent], exc: GlimpseAmbiguousTradeStateError
    ) -> None:
        """Lock, reconcile against the exchange, and never resubmit."""
        intents = [intent] if isinstance(intent, TradeIntent) else list(intent)
        first = intents[0]
        self._risk.lock(f"ambiguous trade state on {exc.path}")
        # Kept until a reconcile succeeds, so a failed portfolio read here does
        # not lose the intent (the order would otherwise be adopted at zero cost).
        self._risk.add_pending(intents)
        self._ledger.record_event(
            self._mode,
            RecordKind.RISK_EVENT,
            f"GlimpseAmbiguousTradeStateError on {exc.path}; order NOT retried",
            payload={
                "side": first.side.value,
                "contracts": first.contracts if len(intents) == 1 else None,
                "legs": [
                    {"topic_id": i.topic_id, "option_id": i.option_id, "contracts": i.contracts}
                    for i in intents
                ],
                "error": repr(exc.original),
            },
            topic_id=first.topic_id,
            option_id=first.option_id,
        )
        self._after_trade()
        report = await self._risk.reconcile(self._client, intents if len(intents) > 1 else first)
        self._after_trade()
        log.warning(
            "execution.ambiguous_resolved", ok=report.ok, landed=report.landed, note=report.note
        )

    def _api_failure(
        self, action: str, exc: GlimpseAPIError, topic_id: int, option_id: int
    ) -> None:
        self._ledger.record_event(
            self._mode,
            RecordKind.RISK_EVENT,
            f"{action} rejected by API: {exc}",
            topic_id=topic_id,
            option_id=option_id,
        )
        log.error("execution.api_error", action=action, error=str(exc))
        if isinstance(exc, GlimpseAuthenticationError | GlimpseTradingNotEligibleError):
            self._risk.lock(f"account cannot trade: {exc}")

    async def _submit(
        self,
        request: Awaitable[T],
        intent: TradeIntent | Sequence[TradeIntent],
        action: str,
        path: str,
        topic_id: int,
        option_id: int,
    ) -> T | _Failed:
        """Send one trade-mutating request; ``FAILED`` if it failed or is ambiguous.

        Live mode: transport failures, 5xx, undecodable or unparsable 2xx
        bodies, and cancellation all lock and reconcile (the order may have
        landed). 4xx is a clean rejection. The request is never resubmitted.
        The risk manager counts the request as in flight until it returns, so a
        concurrent reconcile waits for its reply to be booked.
        """
        self.submissions += 1
        self._risk.begin_order()
        try:
            try:
                return await request
            finally:
                self._risk.end_order()
        except asyncio.CancelledError:
            if not self.dry_run:
                intents = [intent] if isinstance(intent, TradeIntent) else list(intent)
                self._risk.lock(f"order cancelled in flight on {path}")
                self._risk.add_pending(intents)
                self._ledger.record_event(
                    self._mode,
                    RecordKind.RISK_EVENT,
                    f"{action} cancelled in flight on {path}; outcome unknown, "
                    "trading locked until the next reconcile",
                    topic_id=topic_id,
                    option_id=option_id,
                )
                self._after_trade()
            raise
        except GlimpseAmbiguousTradeStateError as exc:
            await self._ambiguous(intent, exc)
        except GlimpseServerError as exc:
            if self.dry_run:
                self._api_failure(action, exc, topic_id, option_id)
            else:
                await self._ambiguous(intent, GlimpseAmbiguousTradeStateError(path, exc))
        except GlimpseAPIError as exc:
            self._api_failure(action, exc, topic_id, option_id)
            self._after_trade()
        except (ValueError, httpx.HTTPError) as exc:
            # pydantic.ValidationError, json.JSONDecodeError, UnicodeDecodeError
            # and httpx.DecodingError: a reply arrived but cannot be read.
            if self.dry_run:
                self._ledger.record_event(
                    self._mode,
                    RecordKind.RISK_EVENT,
                    f"{action}: unreadable response from {path}: {exc!r}",
                    topic_id=topic_id,
                    option_id=option_id,
                )
                log.error("execution.unreadable_response", action=action, error=repr(exc))
            else:
                await self._ambiguous(intent, GlimpseAmbiguousTradeStateError(path, exc))
        return FAILED

    def _live_exit_fill(
        self, result: Any, expected: CostQuote
    ) -> tuple[Millisats, Millisats, str | None, str] | str:
        """Gross proceeds, commission, trade id and a note, or why it is unconfirmed.

        The exit endpoint returns untyped JSON. A fill is accepted only if the
        response carries no ``success: false``, no error and a proceeds field.
        ``ledger.record_exit`` books ``proceeds - commission``, so the proceeds
        passed on must be *gross*. Whether the server reports gross or net is
        undocumented: ``exit_proceeds_are_net`` decides when configured.
        Otherwise the reported commission decides (the sell commission is
        ``fee_rate x gross``, which holds under slippage, unlike the pre-trade
        estimate); with no commission, or no reading that fits, it is unconfirmed.
        """
        if isinstance(result, dict) and result.get("success") is False:
            return "response says success=false"
        error = _reported_error(result)
        if error is not None:
            return f"response reports an error: {error}"
        reported = _as_millisats(_find(result, _PROCEEDS_KEYS))
        if reported is None:
            return "no readable proceeds field in the response"
        raw_commission = _find(result, _COMMISSION_KEYS)
        reported_commission = _as_millisats(raw_commission)
        if raw_commission is not None and reported_commission is None:
            return "unreadable commission field in the response"
        rate = self._sell_fee_rate
        if self._exit_proceeds_are_net is not None:
            is_net = self._exit_proceeds_are_net
            basis = "configured"
            if reported_commission is not None:
                commission = reported_commission
            elif is_net:
                commission = round(reported * rate / (1 - rate)) if rate < 1 else 0
            else:
                commission = round(reported * rate)
        elif reported_commission is None or rate <= 0:
            return "proceeds basis unknown (no commission reported); set GQB_EXIT_PROCEEDS_ARE_NET"
        else:
            commission = reported_commission
            implied_gross = commission / rate
            gap_gross = abs(reported - implied_gross)
            gap_net = abs(reported + commission - implied_gross)
            tolerance = GROSS_NET_TOLERANCE_MILLISATS
            if min(gap_gross, gap_net) > tolerance or max(gap_gross, gap_net) <= tolerance:
                return (
                    "proceeds basis unclear (neither or both readings fit the commission); "
                    "set GQB_EXIT_PROCEEDS_ARE_NET"
                )
            is_net = gap_net < gap_gross
            basis = "inferred from commission"
        gross = reported + commission if is_net else reported
        found_id = _find(result, _TRADE_ID_KEYS)
        note = (
            f"live fill; proceeds read as {'net' if is_net else 'gross'} ({basis}); "
            f"response keys: {', '.join(key_paths(result))}"
        )
        return (
            Millisats(gross),
            Millisats(commission),
            None if found_id is None else str(found_id),
            note,
        )

    async def enter(self, plan: TradePlan) -> LedgerRecord | None:
        """Buy ``plan.contracts`` of one bucket. Returns the fill, or ``None``."""
        if self._risk.locked:
            return None
        if plan.side is not Side.BUY:
            raise ValueError("entries are buy-only")
        intent = TradeIntent(
            side=Side.BUY,
            topic_id=plan.topic_id,
            option_id=plan.option_id,
            bucket_name=plan.bucket_name,
            contracts=plan.contracts,
            expected_cash_flow_millisats=Millisats(-int(plan.all_in_millisats)),
            model_probability=plan.model_probability,
        )
        group = EnterMultiTopicLegGroup(
            topic_id=plan.topic_id,
            legs=[TradeLeg(option_id=plan.option_id, contracts=plan.contracts)],
        )
        self._risk.note_order(plan.topic_id, plan.option_id)
        result = await self._submit(
            self._client.enter_multi_topic_multi_leg([group], dry_run=self.dry_run),
            intent,
            "entry",
            ENTER_PATH,
            plan.topic_id,
            plan.option_id,
        )
        if isinstance(result, _Failed):
            return None

        trade_id: str | None = None
        if isinstance(result, DryRunTradeResult):
            estimate = result.estimates[0]
            cost = Millisats(abs(int(estimate.total_cost_millisats or plan.cost_millisats)))
            commission = Millisats(int(estimate.commission_millisats or 0))
            note = "paper fill priced by /trades/estimate"
        else:
            outcomes = result.results or []
            outcome = outcomes[0] if outcomes else None
            if outcome is None:
                # A 2xx without an outcome says nothing about whether it filled.
                await self._ambiguous(
                    intent,
                    GlimpseAmbiguousTradeStateError(
                        ENTER_PATH, ValueError("2xx reply without a per-group result")
                    ),
                )
                return None
            if outcome.error:
                error = str(outcome.error)
                self._ledger.record_event(
                    self._mode,
                    RecordKind.RISK_EVENT,
                    f"entry failed at the exchange: {error}",
                    topic_id=plan.topic_id,
                    option_id=plan.option_id,
                )
                log.error("execution.entry_failed", topic_id=plan.topic_id, error=error)
                self._after_trade()
                return None
            cost = Millisats(abs(int(outcome.total_cost_millisats or plan.cost_millisats)))
            commission = Millisats(int(outcome.commission_millisats or plan.commission_millisats))
            trade_id = outcome.trade_id
            note = "live fill"

        record = self._ledger.record_entry(self._mode, plan, cost, commission, trade_id, note)
        self._after_trade()
        log.info(
            "execution.entry",
            mode=self._mode,
            topic_id=plan.topic_id,
            bucket=plan.bucket_name,
            contracts=plan.contracts,
            cost_sats=int(cost) / 1000,
            commission_sats=int(commission) / 1000,
        )
        return record

    async def enter_baskets(self, baskets: Sequence[BasketPlan]) -> list[LedgerRecord]:
        """Send several multi-leg baskets (one group per topic) as ONE request.

        Each group's reported cost and commission are split across its legs in
        proportion to the plan's Aumann-Shapley shares and booked as ordinary
        entries. An ambiguous failure locks and reconciles every leg at once.
        """
        if self._risk.locked or not baskets:
            return []
        intents = [
            TradeIntent(
                side=Side.BUY,
                topic_id=leg.topic_id,
                option_id=leg.option_id,
                bucket_name=leg.bucket_name,
                contracts=leg.contracts,
                expected_cash_flow_millisats=Millisats(-int(leg.all_in_millisats)),
                model_probability=leg.model_probability,
            )
            for basket in baskets
            for leg in basket.legs
        ]
        groups = [
            EnterMultiTopicLegGroup(
                topic_id=basket.topic_id,
                legs=[
                    TradeLeg(option_id=leg.option_id, contracts=leg.contracts)
                    for leg in basket.legs
                ],
            )
            for basket in baskets
        ]
        self._risk.note_basket([(i.topic_id, i.option_id) for i in intents])
        result = await self._submit(
            self._client.enter_multi_topic_multi_leg(groups, dry_run=self.dry_run),
            intents,
            "basket entry",
            ENTER_PATH,
            baskets[0].topic_id,
            baskets[0].legs[0].option_id,
        )
        if isinstance(result, _Failed):
            return []

        records: list[LedgerRecord] = []
        unknown: list[TradeIntent] = []
        for index, basket in enumerate(baskets):
            trade_id: str | None = None
            if isinstance(result, DryRunTradeResult):
                estimate = result.estimates[index] if index < len(result.estimates) else None
                total = estimate.total_cost_millisats if estimate is not None else None
                fee = estimate.commission_millisats if estimate is not None else None
                note = "paper basket fill priced by /trades/estimate"
            else:
                outcomes = result.results or []
                outcome = next(
                    (o for o in outcomes if o.topic_id == basket.topic_id),
                    outcomes[index] if index < len(outcomes) else None,
                )
                if outcome is None:
                    # Unknown fill: reconciled below, after the confirmed groups are booked.
                    unknown.extend(
                        i
                        for i in intents
                        if i.topic_id == basket.topic_id
                        and any(i.option_id == leg.option_id for leg in basket.legs)
                    )
                    continue
                if outcome.error:
                    error = str(outcome.error)
                    self._ledger.record_event(
                        self._mode,
                        RecordKind.RISK_EVENT,
                        f"basket entry failed at the exchange: {error}",
                        topic_id=basket.topic_id,
                    )
                    continue
                total, fee, trade_id = (
                    outcome.total_cost_millisats,
                    outcome.commission_millisats,
                    outcome.trade_id,
                )
                note = "live basket fill"
            cost_total = abs(int(total)) if total is not None else int(basket.cost_millisats)
            fee_total = int(fee) if fee is not None else int(basket.commission_millisats)
            planned = max(int(basket.cost_millisats), 1)
            allocated_cost = allocated_fee = 0
            for leg_index, leg in enumerate(basket.legs):
                last = leg_index == len(basket.legs) - 1
                share = int(leg.cost_millisats) / planned
                leg_cost = cost_total - allocated_cost if last else round(cost_total * share)
                leg_fee = fee_total - allocated_fee if last else round(fee_total * share)
                allocated_cost += leg_cost
                allocated_fee += leg_fee
                records.append(
                    self._ledger.record_entry(
                        self._mode,
                        leg,
                        Millisats(leg_cost),
                        Millisats(leg_fee),
                        trade_id,
                        f"{note}; {basket.rationale}",
                    )
                )
            log.info(
                "execution.basket_entry",
                mode=self._mode,
                topic_id=basket.topic_id,
                legs=len(basket.legs),
                cost_sats=cost_total / 1000,
                commission_sats=fee_total / 1000,
            )
        self._after_trade()
        if unknown:
            await self._ambiguous(
                unknown,
                GlimpseAmbiguousTradeStateError(
                    ENTER_PATH, ValueError("2xx reply without a result for every group")
                ),
            )
        return records

    async def exit(
        self,
        position: Position,
        contracts: float,
        expected: CostQuote,
        market_price: PriceUnits,
        model_probability: float,
        reason: str,
    ) -> LedgerRecord | None:
        """Sell ``contracts`` of an open position. Returns the fill, or ``None``."""
        if self._risk.locked:
            return None
        expected_net = int(expected.amount_millisats) - int(expected.commission_millisats)
        intent = TradeIntent(
            side=Side.SELL,
            topic_id=position.topic_id,
            option_id=position.option_id,
            bucket_name=position.bucket_name,
            contracts=contracts,
            expected_cash_flow_millisats=Millisats(expected_net),
            model_probability=model_probability,
        )
        self._risk.note_order(position.topic_id, position.option_id)
        result = await self._submit(
            self._client.exit_consolidated(
                position.topic_id, position.option_id, shares=contracts, dry_run=self.dry_run
            ),
            intent,
            "exit",
            EXIT_PATH,
            position.topic_id,
            position.option_id,
        )
        if isinstance(result, _Failed):
            return None

        trade_id: str | None = None
        if isinstance(result, DryRunTradeResult):
            estimate = result.estimates[0]
            proceeds = Millisats(
                abs(int(estimate.total_cost_millisats or expected.amount_millisats))
            )
            commission = Millisats(int(estimate.commission_millisats or 0))
            note = f"{reason}; paper fill priced by /trades/estimate"
        else:
            fill = self._live_exit_fill(result, expected)
            if isinstance(fill, str):
                # The sale may or may not have executed: never book a guess.
                await self._ambiguous(
                    intent, GlimpseAmbiguousTradeStateError(EXIT_PATH, ValueError(fill))
                )
                return None
            proceeds, commission, trade_id, detail = fill
            note = f"{reason}; {detail}"

        record = self._ledger.record_exit(
            self._mode,
            position,
            contracts,
            proceeds,
            commission,
            market_price=market_price,
            model_probability=model_probability,
            trade_id=trade_id,
            note=note,
        )
        self._after_trade()
        log.info(
            "execution.exit",
            mode=self._mode,
            topic_id=position.topic_id,
            bucket=position.bucket_name,
            contracts=contracts,
            reason=reason,
            realized_sats=int(record.realized_pnl_millisats) / 1000,
        )
        return record
