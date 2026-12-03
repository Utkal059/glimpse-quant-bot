"""LS-LMSR nonlinear slippage optimiser and fractional-Kelly sizer.

LS-LMSR prices are convex in the quantity bought: each extra contract costs
more than the last, sharply so on thin markets (the depth ``b`` of live Glimpse
topics is only a few dozen contracts). Quoted edge therefore says little about
tradeable edge. For every candidate bucket the optimiser prices a ladder of
sizes and picks the one that maximises expected net profit in millisats,

    max_k   k * 100 * p_model * (1 - fee)  -  [ C(q + k e_i) - C(q) + commission(k) ]

subject to a minimum net edge per contract, a minimum absolute expected gain,
the fractional-Kelly budget and the risk manager's caps.

Two pricing sources are combined. The local replica in
:mod:`glimpse_quant_bot.lmsr` is exact and free, so it screens the whole ladder
(plus the analytically optimal size) without touching the rate limit; the free
``/trades/estimate`` endpoint then confirms the best few sizes against the
server's own book, and the final decision is taken on server numbers only.

Belief shrinkage toward the market (``enable_belief_shrinkage``)
----------------------------------------------------------------
Beygelzimer, Langford and Pennock (2012), eq. 3: lambda-fractional Kelly on a
binary contract equals full Kelly at the belief

    p~ = lambda p + (1 - lambda) w,     w = book.probabilities()

(``w`` = softmax(q / b), *not* the prices, which carry ``alpha H`` and fees).
On the LS-LMSR the same blend is the growth-optimal target under linear
impact (research doc 3.3.3). Whenever the flag is on, at every ``lambda``
including 1, sizing uses ``p~``, the KL radius is set to zero (one
uncertainty mechanism) and ``kelly_fraction`` only caps the stake, so the
stake is continuous and non-decreasing in ``lambda`` on all of ``[0, 1]``
(at ``lambda = 1`` it is full Kelly at ``p``, capped). Today's sizing is the
flag *off*; ``lambda = 0`` never trades, because ``98 w - 102 (w + alpha H) < 0``.

Simultaneous multi-bucket Kelly
-------------------------------
:class:`MultiBucketKellyOptimizer` is the entry point for joint sizing across
contiguous +EV buckets of one topic: it solves the capped, holdings-aware
KL-robust log-utility problem of :func:`robust_kelly.optimize_basket`, prices
the legs exactly on the replica, confirms them with the cost estimator and
returns a :class:`BasketPlan` priced on the confirmed numbers.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Literal, Protocol

from glimpse_markets import AsyncClient, TradeLeg, TradeType
from glimpse_markets.money import Millisats, PriceUnits

from glimpse_quant_bot.config import Settings
from glimpse_quant_bot.lmsr import (
    MILLISATS_PER_POINT,
    Leg,
    LmsrBook,
    buy_commission,
    max_contracts_below_price,
    sell_commission,
)
from glimpse_quant_bot.robust_kelly import (
    BasketLeg,
    BasketSolution,
    aumann_shapley_costs,
    optimize_basket,
    robust_kelly_fraction,
)
from glimpse_quant_bot.types import (
    PAYOUT_PRICE,
    BasketPlan,
    BucketSignal,
    LadderPoint,
    Position,
    Side,
    TradePlan,
    millisats_to_price_points,
    price_points_to_millisats,
)

MAX_SERVER_LADDER_POINTS = 8


class EstimateError(RuntimeError):
    """The pricing source could not quote the requested trade."""


@dataclass(frozen=True, slots=True)
class CostQuote:
    """A priced trade. ``amount_millisats`` is the cost of a buy or the gross
    proceeds of a sell; commission is reported separately in both cases."""

    amount_millisats: Millisats
    commission_millisats: Millisats
    source: Literal["server", "local"]


class CostEstimator(Protocol):
    async def quote_buy(self, topic_id: int, legs: Sequence[Leg]) -> CostQuote: ...

    async def quote_sell(self, topic_id: int, legs: Sequence[Leg]) -> CostQuote: ...


class ServerEstimator:
    """Prices trades through Glimpse's side-effect-free ``/trades/estimate``."""

    def __init__(self, client: AsyncClient) -> None:
        self._client = client

    async def _estimate(
        self, topic_id: int, trade_type: TradeType, legs: Sequence[Leg]
    ) -> CostQuote:
        response = await self._client.estimate_trade(
            topic_id,
            trade_type,
            [TradeLeg(option_id=option_id, contracts=contracts) for option_id, contracts in legs],
        )
        if response.total_cost_millisats is None:
            raise EstimateError(f"estimate for topic {topic_id} returned no cost")
        return CostQuote(
            amount_millisats=Millisats(abs(int(response.total_cost_millisats))),
            commission_millisats=Millisats(int(response.commission_millisats or 0)),
            source="server",
        )

    async def quote_buy(self, topic_id: int, legs: Sequence[Leg]) -> CostQuote:
        return await self._estimate(topic_id, TradeType.BUY, legs)

    async def quote_sell(self, topic_id: int, legs: Sequence[Leg]) -> CostQuote:
        return await self._estimate(topic_id, TradeType.SELL, legs)


class LocalEstimator:
    """Prices trades on the local LS-LMSR replica (backtests and pre-screening)."""

    def __init__(
        self,
        book_for: Callable[[int], LmsrBook | None],
        fee_rate: float,
        min_buy_commission: Millisats,
    ) -> None:
        self._book_for = book_for
        self._fee_rate = fee_rate
        self._min_buy_commission = min_buy_commission

    def _book(self, topic_id: int) -> LmsrBook:
        book = self._book_for(topic_id)
        if book is None:
            raise EstimateError(f"no local book for topic {topic_id}")
        return book

    def buy(self, book: LmsrBook, legs: Sequence[Leg]) -> CostQuote:
        cost = book.buy_cost(legs)
        return CostQuote(
            amount_millisats=cost,
            commission_millisats=buy_commission(cost, self._fee_rate, self._min_buy_commission),
            source="local",
        )

    def sell(self, book: LmsrBook, legs: Sequence[Leg]) -> CostQuote:
        proceeds = book.sell_proceeds(legs)
        return CostQuote(
            amount_millisats=proceeds,
            commission_millisats=sell_commission(proceeds, self._fee_rate),
            source="local",
        )

    async def quote_buy(self, topic_id: int, legs: Sequence[Leg]) -> CostQuote:
        return self.buy(self._book(topic_id), legs)

    async def quote_sell(self, topic_id: int, legs: Sequence[Leg]) -> CostQuote:
        return self.sell(self._book(topic_id), legs)


def settlement_value(probability: float, fee_rate: float) -> PriceUnits:
    """Expected settlement value of one contract in price points, net of the
    settlement fee: ``100 * p * (1 - fee)``."""
    return PriceUnits(float(PAYOUT_PRICE) * probability * (1.0 - fee_rate))


def kelly_fraction(probability: float, all_in_price: PriceUnits, fee_rate: float) -> float:
    """Full-Kelly bankroll fraction for a binary contract.

    A contract bought at ``c`` pays ``pi = 100 (1 - fee)`` with probability ``p``
    and nothing otherwise, so the net odds are ``(pi - c) / c`` and

        f* = (p * pi - c) / (pi - c),   floored at zero.
    """
    payout = float(PAYOUT_PRICE) * (1.0 - fee_rate)
    price = float(all_in_price)
    if price <= 0.0 or price >= payout:
        return 0.0
    return max(0.0, (probability * payout - price) / (payout - price))


def belief_shrinkage_active(settings: Settings) -> bool:
    """The shrinkage regime (``p~``, ``eps = 0``, ``kelly_fraction`` as a cap) applies
    whenever the flag is on, ``lambda = 1`` included: switching it off at
    ``lambda = 1`` would make the stake jump down there (not monotone in ``lambda``)."""
    return settings.enable_belief_shrinkage


def shrink_belief(model_probability: float, market_weight: float, lam: float) -> float:
    """``p~ = lambda p + (1 - lambda) w`` (Beygelzimer, Langford and Pennock 2012, eq. 3)."""
    return lam * model_probability + (1.0 - lam) * market_weight


def shrink_toward_market(
    book: LmsrBook, probabilities: Mapping[int, float], lam: float
) -> dict[int, float]:
    """:func:`shrink_belief` for every bucket of ``book``, with ``w = book.probabilities()``."""
    weights = book.probabilities()
    return {
        option_id: shrink_belief(probabilities.get(option_id, 0.0), float(weights[i]), lam)
        for i, option_id in enumerate(book.option_ids)
    }


def ladder_point(
    contracts: float, quote: CostQuote, probability: float, fee_rate: float
) -> LadderPoint:
    """Economics of buying ``contracts`` at a quoted cost."""
    all_in = Millisats(int(quote.amount_millisats) + int(quote.commission_millisats))
    exec_price = millisats_to_price_points(all_in, contracts)
    fair = settlement_value(probability, fee_rate)
    expected_value = price_points_to_millisats(fair, contracts)
    return LadderPoint(
        contracts=contracts,
        cost_millisats=quote.amount_millisats,
        commission_millisats=quote.commission_millisats,
        exec_price=exec_price,
        net_edge_points=PriceUnits(float(fair) - float(exec_price)),
        expected_profit_millisats=Millisats(int(expected_value) - int(all_in)),
        source=quote.source,
    )


@dataclass(frozen=True, slots=True)
class OptimizationResult:
    plan: TradePlan | None
    ladder: tuple[LadderPoint, ...]
    """Every server-confirmed rung (or local rungs when the screen rejected early)."""
    local_ladder: tuple[LadderPoint, ...]
    rejection: str | None


class SlippageOptimizer:
    """Chooses the contract count ``k*`` that maximises expected net profit."""

    def __init__(self, settings: Settings, estimator: CostEstimator) -> None:
        self._settings = settings
        self._estimator = estimator
        self._local = LocalEstimator(
            lambda _topic_id: None,
            settings.fee_rate,
            Millisats(settings.min_buy_commission_millisats),
        )

    def candidate_sizes(self, signal: BucketSignal, book: LmsrBook | None) -> list[float]:
        """The configured ladder plus, when the book is known, sizes around the
        analytic optimum (where the marginal all-in price reaches fair value)."""
        settings = self._settings
        sizes = {size for size in settings.ladder if size <= settings.ladder_max_contracts}
        if book is not None and signal.option_id in book:
            fair = settlement_value(signal.model_probability, settings.fee_rate)
            limit = PriceUnits(float(fair) / (1.0 + settings.fee_rate))
            optimum = max_contracts_below_price(
                book, signal.option_id, limit, upper=settings.ladder_max_contracts
            )
            for scale in (0.5, 0.75, 1.0):
                size = float(int(optimum * scale))
                if 1.0 <= size <= settings.ladder_max_contracts:
                    sizes.add(size)
        return sorted(sizes)

    def _passes(self, point: LadderPoint, budget: Millisats) -> str | None:
        settings = self._settings
        if int(point.all_in_millisats) > int(budget):
            return "cost exceeds the Kelly / risk budget"
        if float(point.net_edge_points) < settings.min_net_edge_points:
            return (
                f"net edge {float(point.net_edge_points):.2f} below "
                f"{settings.min_net_edge_points:.2f} points"
            )
        if int(point.expected_profit_millisats) < int(settings.min_expected_gain_millisats):
            return (
                f"expected gain {int(point.expected_profit_millisats) / 1000:.1f} sats below "
                f"{settings.min_expected_gain_sats:.0f} sats"
            )
        return None

    async def optimize(
        self,
        signal: BucketSignal,
        *,
        book: LmsrBook | None,
        bankroll: Millisats,
        max_cost: Millisats,
        kelly_multiplier: float = 1.0,
        full_server_ladder: bool = False,
        ambiguity: float = 0.0,
    ) -> OptimizationResult:
        """``ambiguity`` is the KL radius ``eps``: the Kelly fraction is evaluated at
        the KL lower confidence bound ``p_lo(eps)`` (exact worst case; see
        :mod:`glimpse_quant_bot.robust_kelly`). ``0`` reproduces plain Kelly.
        With belief shrinkage active the bucket is sized at ``p~`` with ``eps = 0``
        and ``kelly_fraction * kelly_multiplier`` as a cap on the full-Kelly stake."""
        settings = self._settings
        shrunk = book is not None and signal.option_id in book and belief_shrinkage_active(settings)
        if shrunk and book is not None:
            weight = float(book.probabilities()[book.index_of(signal.option_id)])
            belief = shrink_belief(
                signal.model_probability, weight, settings.belief_shrinkage_lambda
            )
            signal = replace(
                signal,
                model_probability=belief,
                edge_points=PriceUnits(100.0 * belief - float(signal.market_price)),
            )
            ambiguity = 0.0
        probability = signal.model_probability
        if float(signal.edge_points) < settings.min_raw_edge_points:
            return OptimizationResult(None, (), (), "raw edge below threshold")

        marginal_all_in = PriceUnits(float(signal.market_price) * (1.0 + settings.fee_rate))
        if ambiguity > 0.0:
            payout = float(PAYOUT_PRICE) * (1.0 - settings.fee_rate)
            full_kelly = robust_kelly_fraction(
                probability, float(marginal_all_in), payout, ambiguity
            )
        else:
            full_kelly = kelly_fraction(probability, marginal_all_in, settings.fee_rate)
        if shrunk:
            # Full Kelly at the shrunk belief; kelly_fraction is only a stake cap.
            fraction = min(full_kelly, settings.kelly_fraction * kelly_multiplier)
        else:
            fraction = settings.kelly_fraction * kelly_multiplier * full_kelly
        budget = Millisats(min(int(max_cost), int(int(bankroll) * fraction)))
        if int(budget) <= 0:
            reason = (
                "edge is not robust to the model's KL ambiguity"
                if ambiguity > 0.0 and full_kelly <= 0.0
                else "no Kelly or risk budget for this bucket"
            )
            return OptimizationResult(None, (), (), reason)

        sizes = self.candidate_sizes(signal, book)
        local_points: list[LadderPoint] = []
        if book is not None and signal.option_id in book:
            local_points = [
                ladder_point(
                    size,
                    self._local.buy(book, [(signal.option_id, size)]),
                    probability,
                    settings.fee_rate,
                )
                for size in sizes
            ]

        if full_server_ladder or not local_points:
            confirm = sizes[:MAX_SERVER_LADDER_POINTS]
        else:
            viable = [point for point in local_points if self._passes(point, budget) is None]
            if not viable:
                best = max(local_points, key=lambda point: int(point.expected_profit_millisats))
                reason = self._passes(best, budget) or "no viable size"
                return OptimizationResult(None, (), tuple(local_points), f"local screen: {reason}")
            viable.sort(key=lambda point: int(point.expected_profit_millisats), reverse=True)
            confirm = sorted(point.contracts for point in viable[: settings.server_confirm_points])

        server_points: list[LadderPoint] = []
        for size in confirm:
            quote = await self._estimator.quote_buy(signal.topic_id, [(signal.option_id, size)])
            point = ladder_point(size, quote, probability, settings.fee_rate)
            server_points.append(point)
            if int(point.all_in_millisats) > int(budget) and not full_server_ladder:
                break

        feasible = [point for point in server_points if self._passes(point, budget) is None]
        if not feasible:
            best = max(server_points, key=lambda point: int(point.expected_profit_millisats))
            return OptimizationResult(
                None,
                tuple(server_points),
                tuple(local_points),
                self._passes(best, budget) or "no viable size",
            )

        chosen = max(feasible, key=lambda point: int(point.expected_profit_millisats))
        plan = TradePlan(
            topic_id=signal.topic_id,
            option_id=signal.option_id,
            bucket_name=signal.name,
            side=Side.BUY,
            contracts=chosen.contracts,
            cost_millisats=chosen.cost_millisats,
            commission_millisats=chosen.commission_millisats,
            exec_price=chosen.exec_price,
            market_price=signal.market_price,
            model_probability=probability,
            net_edge_points=chosen.net_edge_points,
            expected_profit_millisats=chosen.expected_profit_millisats,
            kelly_fraction=fraction,
            budget_millisats=budget,
            ladder=tuple(server_points),
            rationale=(
                f"model {100.0 * probability:.1f} vs market {float(signal.market_price):.1f}; "
                f"k*={chosen.contracts:g} of {len(server_points)} confirmed sizes maximises "
                f"expected profit at {float(chosen.exec_price):.2f} all-in"
            ),
        )
        return OptimizationResult(plan, tuple(server_points), tuple(local_points), None)


@dataclass(frozen=True, slots=True)
class ExitDecision:
    should_exit: bool
    reason: Literal["take_profit", "invalidation", "hold"]
    detail: str


def evaluate_exit(
    position: Position,
    model_probability: float,
    market_price: PriceUnits,
    net_proceeds: Millisats,
    settings: Settings,
) -> ExitDecision:
    """Active convergence exit rules.

    * **Invalidation** -- the model's probability has fallen more than
      ``invalidation_drop_points`` below the average entry price: the thesis is
      gone, cut the position.
    * **Take profit** -- the market has converged to within
      ``take_profit_gap_points`` of the model *and* selling now nets more than
      was paid: the remaining edge no longer pays for the variance of holding
      to a binary settlement, so bank it and recycle the bankroll.
    """
    model_points = 100.0 * model_probability
    entry = float(position.entry_price)
    if model_points < entry - settings.invalidation_drop_points:
        return ExitDecision(
            True,
            "invalidation",
            f"model {model_points:.1f} is more than {settings.invalidation_drop_points:.1f} "
            f"points below entry {entry:.1f}",
        )
    converged = float(market_price) >= model_points - settings.take_profit_gap_points
    if converged and int(net_proceeds) > int(position.cost_basis_millisats):
        return ExitDecision(
            True,
            "take_profit",
            f"market {float(market_price):.1f} converged to model {model_points:.1f}; "
            f"net proceeds {int(net_proceeds) / 1000:.1f} sats exceed cost "
            f"{int(position.cost_basis_millisats) / 1000:.1f} sats",
        )
    return ExitDecision(False, "hold", "edge remains")


def basket_plan(
    solution: BasketSolution,
    names: Mapping[int, str],
    settings: Settings,
    *,
    cost_millisats: Millisats | None = None,
    commission_millisats: Millisats | None = None,
) -> BasketPlan:
    """Turn a :class:`BasketSolution` into per-leg :class:`TradePlan` objects.

    Leg costs are the Aumann-Shapley shares of the basket cost (exact additive
    split of ``C(q + delta) - C(q)``); commission is split in proportion. When
    the server quoted the basket (``cost_millisats`` / ``commission_millisats``),
    its totals replace the local ones and the shares are rescaled to match.
    """
    local_cost = sum(leg.cost_points for leg in solution.legs)
    total_cost = (
        int(cost_millisats)
        if cost_millisats is not None
        else round(solution.cost_points * MILLISATS_PER_POINT)
    )
    total_commission = (
        int(commission_millisats)
        if commission_millisats is not None
        else round(solution.commission_points * MILLISATS_PER_POINT)
    )
    fair_total = 0
    legs: list[TradePlan] = []
    allocated_cost = allocated_commission = 0
    for index, leg in enumerate(solution.legs):
        last = index == len(solution.legs) - 1
        share = leg.cost_points / local_cost if local_cost > 0.0 else 1.0 / len(solution.legs)
        leg_cost = total_cost - allocated_cost if last else round(total_cost * share)
        leg_commission = (
            total_commission - allocated_commission if last else round(total_commission * share)
        )
        allocated_cost += leg_cost
        allocated_commission += leg_commission
        quote = CostQuote(Millisats(leg_cost), Millisats(leg_commission), "local")
        point = ladder_point(leg.contracts, quote, leg.model_probability, settings.fee_rate)
        fair_total += int(point.expected_profit_millisats) + leg_cost + leg_commission
        legs.append(
            TradePlan(
                topic_id=solution.topic_id,
                option_id=leg.option_id,
                bucket_name=names.get(leg.option_id, str(leg.option_id)),
                side=Side.BUY,
                contracts=leg.contracts,
                cost_millisats=point.cost_millisats,
                commission_millisats=point.commission_millisats,
                exec_price=point.exec_price,
                market_price=PriceUnits(leg.market_price),
                model_probability=leg.model_probability,
                net_edge_points=point.net_edge_points,
                expected_profit_millisats=point.expected_profit_millisats,
                kelly_fraction=0.0,
                budget_millisats=Millisats(
                    round(solution.sub_bankroll_points * MILLISATS_PER_POINT)
                ),
                ladder=(point,),
                rationale=f"leg of a {len(solution.legs)}-leg robust-Kelly basket",
            )
        )
    expected = fair_total - total_cost - total_commission
    return BasketPlan(
        topic_id=solution.topic_id,
        legs=tuple(legs),
        cost_millisats=Millisats(total_cost),
        commission_millisats=Millisats(total_commission),
        expected_profit_millisats=Millisats(expected),
        robust_growth=solution.robust_growth,
        rationale=(
            f"{len(legs)}-leg basket, worst-case log growth {solution.robust_growth:.2e} "
            f"(nominal {solution.nominal_growth:.2e}, lambda* {solution.worst_case_lambda:.3g})"
        ),
    )


def basket_plan_from_legs(
    book: LmsrBook,
    legs: Sequence[Leg],
    probabilities: Mapping[int, float],
    names: Mapping[int, str],
    settings: Settings,
) -> BasketPlan:
    """Price fixed legs on the local replica (e.g. a cover-arbitrage group)."""
    fee = settings.fee_rate
    prices = book.prices()
    shares = aumann_shapley_costs(book, legs)
    raw = float(shares.sum())
    commission = max(settings.min_buy_commission_millisats / MILLISATS_PER_POINT, fee * raw)
    pi = float(PAYOUT_PRICE) * (1.0 - fee)
    expected = sum(pi * probabilities.get(o, 0.0) * k for o, k in legs) - raw - commission
    solution = BasketSolution(
        topic_id=book.topic_id,
        legs=tuple(
            BasketLeg(
                option_id=option_id,
                contracts=contracts,
                model_probability=probabilities.get(option_id, 0.0),
                market_price=float(prices[book.index_of(option_id)]),
                cost_points=float(share),
            )
            for (option_id, contracts), share in zip(legs, shares, strict=True)
        ),
        cost_points=raw,
        commission_points=commission,
        expected_profit_points=expected,
        robust_growth=0.0,
        nominal_growth=0.0,
        worst_case_lambda=math.inf,
        sub_bankroll_points=0.0,
    )
    return basket_plan(solution, names, settings)


# ---------------------------------------------------------------------------
# Simultaneous multi-bucket Kelly
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class MultiBucketResult:
    plan: BasketPlan | None
    """Sized multi-leg plan priced on the confirmed quote; ``None`` when rejected."""
    solution: BasketSolution | None
    local_quote: CostQuote | None
    """Exact replica price of the legs (``LmsrBook.buy_cost``)."""
    confirmed_quote: CostQuote | None
    """The estimator's price of the same legs (``/trades/estimate`` live and paper)."""
    rejection: str | None


class MultiBucketKellyOptimizer:
    """Joint log-utility sizing across the +EV buckets of one topic.

    Solves (research doc 3.3.2, with the item 17 corrections)::

        max_delta  sum_j p_j ln W_j,   W_j = s (E - V) - K(c) + pi (s h_j + delta_j)
        K(c) = max(c + 1 sat, 1.02 c),   c = C(q + delta) - C(q),   pi = 98
        s.t.  K_i(delta) <= 0.15 E - cb_i  (Aumann-Shapley share, holdings included)
              K(delta)  <= min(0.35 E - cb_topic, cash),   0 <= delta_i <= ladder_max

    worst case over ``KL(p' || p) <= eps`` when ``eps > 0``, through
    :func:`glimpse_quant_bot.robust_kelly.optimize_basket`. ``s = kappa m``
    (fractional Kelly as a sub-bankroll of the same fraction of every asset);
    with belief shrinkage on ``p`` is replaced by ``p~``, ``eps = 0``, ``s = 1``
    and ``kappa m E`` only caps ``K``. ``V`` is the liquidation value of this
    topic's holdings ``h`` (sell proceeds net of commission, as the strategy
    marks them in ``E``): their worth is counted once, through the settlement
    payoff ``pi s h_j``, so in an outcome where they lose the sub-account holds
    exactly ``s (E - V) - K`` (cash and other topics' marks, less the spend).
    The item 17 form ``W0 = s E`` would count it twice.

    The legs are then priced exactly on the replica and confirmed with the cost
    estimator (``/trades/estimate`` in live and paper modes). The plan is
    rejected if the two disagree by more than ``tolerance_millisats_per_leg``
    per leg on cost or commission, or if the expected profit on the confirmed
    price is below ``min_expected_gain``; a one-leg plan must also clear
    ``min_net_edge_points``, like any single-bucket entry. Disabled unless
    ``enable_basket_entries``; the plan still has to pass
    :meth:`RiskManager.check_basket` (``check_entry`` on every leg), or the full
    :meth:`RiskManager.check_entry` when it has one leg.
    """

    def __init__(
        self,
        settings: Settings,
        estimator: CostEstimator,
        *,
        tolerance_millisats_per_leg: int = 1,
    ) -> None:
        self._settings = settings
        self._estimator = estimator
        self._tolerance = tolerance_millisats_per_leg
        self._local = LocalEstimator(
            lambda _topic_id: None,
            settings.fee_rate,
            Millisats(settings.min_buy_commission_millisats),
        )

    def solve(
        self,
        book: LmsrBook,
        probabilities: Mapping[int, float],
        *,
        positions: Mapping[tuple[int, int], Position],
        equity: Millisats,
        cash: Millisats,
        kelly_multiplier: float = 1.0,
        ambiguity: float = 0.0,
    ) -> BasketSolution | None:
        """The capped, holdings-aware joint optimum on the local replica (no I/O)."""
        settings = self._settings
        equity_msat = int(equity)
        if equity_msat <= 0:
            return None
        topic_id = book.topic_id
        held_topic = 0
        held_value = 0
        bucket_basis: dict[int, int] = {}
        holdings: dict[int, float] = {}
        for (held_topic_id, option_id), position in positions.items():
            if held_topic_id != topic_id:
                continue
            basis = int(position.cost_basis_millisats)
            held_topic += basis
            bucket_basis[option_id] = bucket_basis.get(option_id, 0) + basis
            if option_id in book:
                holdings[option_id] = holdings.get(option_id, 0.0) + position.contracts
                exit_quote = self._local.sell(book, [(option_id, position.contracts)])
                held_value += int(exit_quote.amount_millisats) - int(
                    exit_quote.commission_millisats
                )
            else:  # marked at cost by the strategy and not settled by this book
                held_value += basis
        room = min(int(equity_msat * settings.max_topic_fraction) - held_topic, int(cash))
        stake_cap = settings.kelly_fraction * kelly_multiplier
        belief: Mapping[int, float]
        if belief_shrinkage_active(settings):
            belief = shrink_toward_market(book, probabilities, settings.belief_shrinkage_lambda)
            eps = 0.0
            scale = 1.0
            room = min(room, int(equity_msat * stake_cap))
        else:
            belief = probabilities
            eps = ambiguity
            scale = stake_cap
        # W0 = s (E - V): the holdings' worth enters only through their payoff s pi h_j.
        sub_bankroll = scale * (equity_msat - held_value) / MILLISATS_PER_POINT
        # Headroom for millisat rounding of the leg split and the estimate tolerance.
        slack = 2 * settings.basket_max_legs * max(self._tolerance, 1)
        budget = (room - slack) / MILLISATS_PER_POINT
        if budget <= 0.0 or sub_bankroll <= 0.0:
            return None
        bucket_cap = int(equity_msat * settings.max_bucket_fraction)
        leg_caps = {
            option_id: (bucket_cap - bucket_basis.get(option_id, 0) - slack) / MILLISATS_PER_POINT
            for option_id in book.option_ids
        }
        return optimize_basket(
            book,
            belief,
            sub_bankroll_points=sub_bankroll,
            max_cost_points=budget,
            fee_rate=settings.fee_rate,
            ambiguity=eps,
            max_legs=settings.basket_max_legs,
            min_leg_contracts=settings.basket_min_leg_contracts,
            max_leg_contracts=settings.ladder_max_contracts,
            payout_points=float(PAYOUT_PRICE),
            min_commission_points=settings.min_buy_commission_millisats / MILLISATS_PER_POINT,
            holdings=holdings,
            holdings_scale=scale,
            leg_cap_points=leg_caps,
        )

    async def optimize(
        self,
        book: LmsrBook,
        probabilities: Mapping[int, float],
        names: Mapping[int, str],
        *,
        positions: Mapping[tuple[int, int], Position],
        equity: Millisats,
        cash: Millisats,
        kelly_multiplier: float = 1.0,
        ambiguity: float = 0.0,
    ) -> MultiBucketResult:
        """Solve, price exactly, confirm with the estimator and build the plan."""
        settings = self._settings
        if not settings.enable_basket_entries:
            return MultiBucketResult(None, None, None, None, "basket entries are disabled")
        solution = self.solve(
            book,
            probabilities,
            positions=positions,
            equity=equity,
            cash=cash,
            kelly_multiplier=kelly_multiplier,
            ambiguity=ambiguity,
        )
        if solution is None:
            return MultiBucketResult(None, None, None, None, "no basket improves on holding cash")
        legs = solution.leg_tuples
        local = self._local.buy(book, legs)
        confirmed = await self._estimator.quote_buy(book.topic_id, legs)
        tolerance = self._tolerance * len(legs)
        cost_gap = abs(int(confirmed.amount_millisats) - int(local.amount_millisats))
        fee_gap = abs(int(confirmed.commission_millisats) - int(local.commission_millisats))
        if cost_gap > tolerance or fee_gap > tolerance:
            return MultiBucketResult(
                None,
                solution,
                local,
                confirmed,
                f"estimate disagrees with the replica by {cost_gap} msat cost / "
                f"{fee_gap} msat commission (tolerance {tolerance} msat)",
            )
        plan = basket_plan(
            solution,
            names,
            settings,
            cost_millisats=confirmed.amount_millisats,
            commission_millisats=confirmed.commission_millisats,
        )
        if int(plan.expected_profit_millisats) < int(settings.min_expected_gain_millisats):
            return MultiBucketResult(
                None,
                solution,
                local,
                confirmed,
                f"basket expected gain {int(plan.expected_profit_millisats) / 1000:.1f} sats "
                f"below {settings.min_expected_gain_sats:.0f} sats",
            )
        if len(plan.legs) == 1 and (
            float(plan.legs[0].net_edge_points) < settings.min_net_edge_points
        ):
            # A lone trade is a single-bucket entry: it keeps the single path's gate.
            return MultiBucketResult(
                None,
                solution,
                local,
                confirmed,
                f"one-leg basket net edge {float(plan.legs[0].net_edge_points):.2f} below "
                f"{settings.min_net_edge_points:.2f} points",
            )
        return MultiBucketResult(plan, solution, local, confirmed, None)
