"""Vectorised LS-LMSR screen, the capped joint multi-bucket Kelly solve and belief shrinkage."""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Mapping, Sequence

import numpy as np
import pytest
from glimpse_markets.money import Millisats, PriceUnits

from glimpse_quant_bot.config import Settings
from glimpse_quant_bot.ledger import Ledger
from glimpse_quant_bot.lmsr import (
    Leg,
    LmsrBook,
    buy_commission,
    buy_cost_matrix,
    buy_cost_vector,
    cost,
    price_after_buy_matrix,
)
from glimpse_quant_bot.lmsr_optimizer import (
    CostQuote,
    LocalEstimator,
    MultiBucketKellyOptimizer,
    SlippageOptimizer,
    basket_plan,
    kelly_fraction,
    shrink_belief,
    shrink_toward_market,
)
from glimpse_quant_bot.risk_manager import RiskManager
from glimpse_quant_bot.robust_kelly import optimize_basket
from glimpse_quant_bot.types import Position, TopicMeta

from .conftest import NOW
from .test_lmsr_optimizer import BANKROLL, signal_for
from .test_robust_kelly import model_tilted

PI = 98.0
FEE = 0.02
SIZES = (0.01, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 100.0)


def log_growth(
    book: LmsrBook,
    probabilities: Mapping[int, float],
    legs: Sequence[Leg],
    w0: float,
    holdings: Mapping[int, float] | None = None,
    holdings_scale: float = 1.0,
) -> float:
    """Independent ``E[ln(W / W0)]`` over every bucket, with the true commission rule."""
    delta = np.zeros_like(book.shares)
    for option_id, contracts in legs:
        delta[book.index_of(option_id)] += contracts
    raw = cost(book.shares + delta, book.alpha) - cost(book.shares, book.alpha)
    spend = raw + max(1.0, FEE * raw) if raw > 0.0 else 0.0
    held = np.zeros_like(book.shares)
    for option_id, contracts in (holdings or {}).items():
        held[book.index_of(option_id)] += contracts
    p = np.array([probabilities.get(option_id, 0.0) for option_id in book.option_ids])
    pay = PI * (delta + holdings_scale * held)
    rest = max(0.0, 1.0 - float(p.sum()))
    return float(p @ np.log1p((pay - spend) / w0)) + rest * math.log1p(-spend / w0)


class OffsetEstimator(LocalEstimator):
    """A stand-in ``/trades/estimate`` whose quote is off by ``offset`` millisats."""

    def __init__(
        self, book: LmsrBook, settings: Settings, offset: int = 0, commission_offset: int = 0
    ) -> None:
        super().__init__(
            lambda _topic_id: book,
            settings.fee_rate,
            Millisats(settings.min_buy_commission_millisats),
        )
        self.offset = offset
        self.commission_offset = commission_offset
        self.calls: list[list[Leg]] = []

    async def quote_buy(self, topic_id: int, legs: Sequence[Leg]) -> CostQuote:
        self.calls.append(list(legs))
        quote = await super().quote_buy(topic_id, legs)
        return CostQuote(
            Millisats(int(quote.amount_millisats) + self.offset),
            Millisats(int(quote.commission_millisats) + self.commission_offset),
            "server",
        )


def names_of(topic: TopicMeta) -> dict[int, str]:
    return {bucket.option_id: bucket.name for bucket in topic.buckets}


# --- vectorised screen -------------------------------------------------------


def test_buy_cost_matrix_matches_the_exact_path_on_every_bucket(book: LmsrBook) -> None:
    matrix = buy_cost_matrix(book, None, SIZES)
    assert matrix.shape == (len(SIZES), 500)
    base = cost(book.shares, book.alpha)
    for row, k in enumerate(SIZES):
        for i, option_id in enumerate(book.option_ids):
            shifted = book.shares.copy()
            shifted[i] += k
            exact = cost(shifted, book.alpha) - base
            assert abs(float(matrix[row, i]) - exact) < 1e-6
            assert round(float(matrix[row, i]) * 1000.0) == int(book.buy_cost([(option_id, k)]))
    # Raw share vectors work too, and the element-wise form agrees.
    assert np.array_equal(buy_cost_matrix(book.shares, book.alpha, SIZES), matrix)
    picks = np.array([0, 199, 201, 499])
    vector = buy_cost_vector(book.shares, book.alpha, picks, [1.0, 20.0, 5.0, 100.0])
    assert np.allclose(vector, matrix[[2, 6, 4, 7], picks], rtol=0.0, atol=1e-9)


def test_price_after_buy_matrix_matches_the_book(book: LmsrBook) -> None:
    prices = price_after_buy_matrix(book, None, SIZES)
    for row, k in enumerate(SIZES):
        for i in range(0, 500, 9):
            exact = float(book.price_after_buy(book.option_ids[i], k))
            assert float(prices[row, i]) == pytest.approx(exact, abs=1e-9)


def test_buy_cost_matrix_is_stable_for_huge_sizes(book: LmsrBook) -> None:
    sizes = [1.0e3, 1.0e5, 1.0e7]
    matrix = buy_cost_matrix(book, None, sizes)
    assert np.all(np.isfinite(matrix))
    assert np.all(np.diff(matrix, axis=0) > 0.0)  # cost increases with size
    # Buying k of one bucket costs at most 100 k (prices never exceed 100 (1 + alpha ln n)).
    assert np.all(matrix <= 100.0 * np.asarray(sizes)[:, None] * 1.01)


def test_buy_cost_matrix_prices_500_buckets_by_8_sizes_under_2_ms(book: LmsrBook) -> None:
    for _ in range(5):
        buy_cost_matrix(book, None, SIZES)
    timings = []
    for _ in range(50):
        start = time.perf_counter()
        buy_cost_matrix(book, None, SIZES)
        timings.append(time.perf_counter() - start)
    assert float(np.median(timings)) < 2.0e-3


def test_raw_shares_need_alpha(book: LmsrBook) -> None:
    with pytest.raises(ValueError, match="alpha"):
        buy_cost_matrix(book.shares, None, [1.0])
    with pytest.raises(ValueError, match="non-negative"):
        buy_cost_matrix(book, None, [-1.0])


# --- joint solve ---------------------------------------------------------------


def random_book_and_model(seed: int) -> tuple[LmsrBook, dict[int, float]]:
    rng = np.random.default_rng(seed)
    shares = np.full(500, 60.0 + 40.0 * rng.random())
    centre = int(rng.integers(40, 460))
    shares[centre - 4 : centre + 5] += rng.uniform(250.0, 700.0, 9)
    book = LmsrBook.from_shares(1, list(range(1, 501)), shares.tolist())
    w = book.probabilities()
    tilt = np.ones(500)
    tilt[centre - 5 : centre + 6] = np.exp(rng.normal(0.0, 0.5, 11))
    model = w * tilt
    model /= model.sum()
    return book, {option_id: float(model[i]) for i, option_id in enumerate(book.option_ids)}


RANDOM_BOOKS = 200


@pytest.mark.parametrize("seed", range(RANDOM_BOOKS))
def test_joint_optimum_beats_every_single_bucket_optimum(seed: int) -> None:
    """Research doc item 17: joint >= best single on 200 random books under the same
    caps. The singles are every bucket with positive marginal all-in edge
    ``pi p - (1 + f) price`` -- the joint solve's own support rule, and a superset
    of the buckets the production per-contract gate (net edge >= 2.5 points at the
    executed price, which implies a positive marginal edge) can ever trade -- so the
    assertion is at least as strong as against the gated singles."""
    book, model = random_book_and_model(seed)
    w0 = 35_000.0
    kwargs = {
        "sub_bankroll_points": w0,
        "max_cost_points": 3_000.0,
        "fee_rate": FEE,
        "ambiguity": 0.0,
        "leg_cap_points": dict.fromkeys(book.option_ids, 1_200.0),
    }
    joint = optimize_basket(book, model, **kwargs)  # type: ignore[arg-type]
    prices = book.prices()
    singles = []
    for i, option_id in enumerate(book.option_ids):
        if PI * model[option_id] - (1.0 + FEE) * float(prices[i]) <= 0.0:
            continue
        single = optimize_basket(book, {option_id: model[option_id]}, **kwargs)  # type: ignore[arg-type]
        if single is not None:
            singles.append(log_growth(book, model, single.leg_tuples, w0))
    if joint is None:
        assert not singles
        return
    joint_growth = log_growth(book, model, joint.leg_tuples, w0)
    assert joint_growth == pytest.approx(joint.nominal_growth, abs=1e-12)
    assert joint_growth >= max(singles, default=0.0) - 1e-9
    for leg in joint.legs:
        assert leg.cost_points * (joint.all_in_points / joint.cost_points) <= 1_200.0
    assert joint.all_in_points <= 3_000.0


async def test_joint_plan_beats_the_production_single_path(
    make_settings: Callable[..., Settings], topic: TopicMeta, book: LmsrBook, ledger: Ledger
) -> None:
    settings = make_settings(enable_basket_entries=True, min_expected_gain_sats=5.0)
    model = model_tilted(topic, book)
    joint = MultiBucketKellyOptimizer(settings, OffsetEstimator(book, settings)).solve(
        book, model, positions={}, equity=BANKROLL, cash=BANKROLL
    )
    assert joint is not None
    w0 = int(BANKROLL) / 1000.0 * settings.kelly_fraction
    risk = RiskManager(settings, ledger, "dry_run", clock=lambda: NOW)
    single = SlippageOptimizer(settings, OffsetEstimator(book, settings))
    single_growths = []
    for option_id in (199, 200, 201, 202, 203):
        signal = signal_for(topic, book, option_id, model[option_id])
        budget = risk.entry_budget(topic.topic_id, option_id, BANKROLL, BANKROLL, {})
        result = await single.optimize(signal, book=book, bankroll=BANKROLL, max_cost=budget)
        if result.plan is not None:
            legs = [(option_id, result.plan.contracts)]
            single_growths.append(log_growth(book, model, legs, w0))
    assert single_growths
    assert log_growth(book, model, joint.leg_tuples, w0) > max(single_growths)


def test_caps_are_hard_bounds_including_holdings(
    make_settings: Callable[..., Settings], topic: TopicMeta, book: LmsrBook, ledger: Ledger
) -> None:
    settings = make_settings(enable_basket_entries=True, kelly_fraction=1.0)
    equity = Millisats(5_000_000)  # 5,000 sats: 750 per bucket, 1,750 per topic
    held = Position(topic.topic_id, 201, "x", 5.0, Millisats(600_000), 0.36)
    positions = {(topic.topic_id, 201): held}
    model = model_tilted(topic, book)
    optimizer = MultiBucketKellyOptimizer(settings, OffsetEstimator(book, settings))
    solution = optimizer.solve(book, model, positions=positions, equity=equity, cash=equity)
    assert solution is not None
    scale = solution.all_in_points / solution.cost_points
    spent = {leg.option_id: leg.cost_points * scale for leg in solution.legs}
    for option_id, all_in in spent.items():
        basis = 600.0 if option_id == 201 else 0.0
        assert all_in + basis <= 750.0
    # The cap on the held bucket binds as a bound (within a few rounding steps) ...
    assert spent[201] + 600.0 >= 749.0
    # ... without throwing the other legs away.
    assert {200, 202} <= set(spent)
    assert solution.all_in_points <= 1_750.0 - 600.0
    plan = basket_plan(solution, names_of(topic), settings)
    decision = RiskManager(settings, ledger, "dry_run", clock=lambda: NOW).check_basket(
        plan, topic, equity, equity, positions, NOW
    )
    assert decision.approved, decision.reasons
    # Cash is a hard bound too.
    poor = optimizer.solve(book, model, positions=positions, equity=equity, cash=Millisats(400_000))
    assert poor is not None
    assert poor.all_in_points <= 400.0


def test_holdings_reduce_the_held_leg(topic: TopicMeta, book: LmsrBook) -> None:
    model = model_tilted(topic, book)
    sizes = []
    for held in (0.0, 10.0, 30.0, 60.0):
        solution = optimize_basket(
            book,
            model,
            sub_bankroll_points=35_000.0,
            max_cost_points=20_000.0,
            fee_rate=FEE,
            ambiguity=0.0,
            holdings={201: held},
        )
        assert solution is not None
        sizes.append(dict(solution.leg_tuples).get(201, 0.0))
    assert sizes == sorted(sizes, reverse=True)
    assert sizes[-1] < sizes[0]


@pytest.mark.parametrize("shrink", [False, True])
def test_held_value_is_counted_once(
    make_settings: Callable[..., Settings], topic: TopicMeta, book: LmsrBook, shrink: bool
) -> None:
    """``E = cash + V(h)``; the solve uses ``W0 = s (E - V)``, so in the no-trade
    "rest" outcome (every held bucket loses) the sub-account holds exactly ``s cash``,
    and the reported growth is the independent ``E ln W`` against that base."""
    settings = make_settings(
        enable_basket_entries=True,
        enable_belief_shrinkage=shrink,
        belief_shrinkage_lambda=0.8,
        max_bucket_fraction=1.0,
        max_topic_fraction=1.0,
    )
    held = Position(topic.topic_id, 199, "x", 40.0, Millisats(500_000), 0.38)
    positions = {(topic.topic_id, 199): held}
    local = LocalEstimator(lambda _topic_id: book, FEE, Millisats(1000))
    exit_quote = local.sell(book, [(199, 40.0)])
    value = int(exit_quote.amount_millisats) - int(exit_quote.commission_millisats)
    cash = Millisats(10_000_000)
    equity = Millisats(int(cash) + value)
    model = model_tilted(topic, book)
    solution = MultiBucketKellyOptimizer(settings, OffsetEstimator(book, settings)).solve(
        book, model, positions=positions, equity=equity, cash=cash
    )
    assert solution is not None
    s = 1.0 if shrink else settings.kelly_fraction
    assert solution.sub_bankroll_points == pytest.approx(s * int(cash) / 1000.0, rel=1e-12)
    belief = shrink_toward_market(book, model, 0.8) if shrink else model
    w0 = solution.sub_bankroll_points
    growth = log_growth(book, belief, solution.leg_tuples, w0, {199: 40.0}, s)
    baseline = log_growth(book, belief, [], w0, {199: 40.0}, s)
    assert growth - baseline == pytest.approx(solution.nominal_growth, abs=1e-12)


def test_proportional_branch_rounding_away_still_tries_the_fee_floor(
    topic: TopicMeta, book: LmsrBook
) -> None:
    """Doc 3.3.2: when the (1 + f) c optimum rounds below one contract, c* < m / f
    and the c + m branch (marginal cost c', not 1.02 c') must still be compared."""
    price = float(book.prices()[199])
    for bump in (0.0065, 0.0075, 0.009):
        p = 1.02 * price / PI + bump
        solution = optimize_basket(
            book,
            {200: p},
            sub_bankroll_points=35_000.0,
            max_cost_points=20_000.0,
            fee_rate=FEE,
            ambiguity=0.0,
        )
        assert solution is not None, bump
        assert solution.fee_branch == "floor"
        assert solution.leg_tuples[0][1] >= 1.0
        assert solution.cost_points < 50.0
        assert solution.nominal_growth > 0.0
        assert solution.nominal_growth == pytest.approx(
            log_growth(book, {200: p}, solution.leg_tuples, 35_000.0)
            - log_growth(book, {200: p}, [], 35_000.0),
            abs=1e-12,
        )


def test_one_leg_optima_are_kept(topic: TopicMeta, book: LmsrBook) -> None:
    model = model_tilted(topic, book)
    solution = optimize_basket(
        book, model, sub_bankroll_points=35_000.0, max_cost_points=60.0, fee_rate=FEE, ambiguity=0.0
    )
    assert solution is not None
    assert len(solution.legs) == 1


@pytest.mark.parametrize(
    ("budget", "branch"),
    [(45.0, "floor"), (50.5, "floor"), (60.0, "proportional"), (300.0, "proportional")],
)
def test_fee_floor_branch_near_50_sats(
    topic: TopicMeta, book: LmsrBook, budget: float, branch: str
) -> None:
    model = model_tilted(topic, book)
    solution = optimize_basket(
        book,
        model,
        sub_bankroll_points=35_000.0,
        max_cost_points=budget,
        fee_rate=FEE,
        ambiguity=0.0,
    )
    assert solution is not None
    assert solution.fee_branch == branch
    assert solution.all_in_points <= budget
    exact = book.buy_cost(solution.leg_tuples)
    commission = buy_commission(exact, FEE, Millisats(1000))
    assert int(commission) >= 1000
    if branch == "floor":
        assert solution.cost_points < 50.0
        assert solution.commission_points == 1.0
        assert int(commission) == 1000
    else:
        assert solution.cost_points >= 50.0
        assert solution.commission_points == pytest.approx(FEE * solution.cost_points)


def test_fee_floor_beats_the_naive_proportional_branch(topic: TopicMeta, book: LmsrBook) -> None:
    """Under a 45-sat budget the (1 + f) c branch would spend 44.1 sats of cost and
    then pay the 1-sat minimum, overshooting; the c + m branch fits exactly."""
    model = model_tilted(topic, book)
    solution = optimize_basket(
        book, model, sub_bankroll_points=35_000.0, max_cost_points=45.0, fee_rate=FEE, ambiguity=0.0
    )
    assert solution is not None
    assert solution.cost_points + 1.0 <= 45.0
    assert solution.cost_points > 44.0 - 0.2  # uses (almost) the whole budget


def test_huge_bankroll_still_finds_the_basket(topic: TopicMeta, book: LmsrBook) -> None:
    model = model_tilted(topic, book)
    for w0 in (3.5e8, 1.0e9):
        solution = optimize_basket(
            book, model, sub_bankroll_points=w0, max_cost_points=1e6, fee_rate=FEE, ambiguity=0.0
        )
        assert solution is not None
        assert solution.robust_growth > 0.0
        assert solution.expected_profit_points > 0.0


def test_preselection_keeps_the_best_single_bucket_trades(topic: TopicMeta, book: LmsrBook) -> None:
    model = model_tilted(topic, book)
    solution = optimize_basket(
        book,
        model,
        sub_bankroll_points=35_000.0,
        max_cost_points=20_000.0,
        fee_rate=FEE,
        ambiguity=0.0,
        max_legs=2,
    )
    assert solution is not None
    assert {leg.option_id for leg in solution.legs} <= {201, 202}


# --- plan, confirmation and gating --------------------------------------------


async def test_plan_is_millisat_exact_and_confirmed(
    make_settings: Callable[..., Settings], topic: TopicMeta, book: LmsrBook
) -> None:
    settings = make_settings(enable_basket_entries=True)
    estimator = OffsetEstimator(book, settings)
    result = await MultiBucketKellyOptimizer(settings, estimator).optimize(
        book,
        model_tilted(topic, book),
        names_of(topic),
        positions={},
        equity=BANKROLL,
        cash=BANKROLL,
    )
    plan = result.plan
    assert plan is not None
    assert result.rejection is None
    assert estimator.calls == [plan.leg_tuples]  # one confirmation request
    exact = book.buy_cost(plan.leg_tuples)
    assert int(plan.cost_millisats) == int(exact)
    assert int(plan.commission_millisats) == int(buy_commission(exact, FEE, Millisats(1000)))
    assert sum(int(leg.cost_millisats) for leg in plan.legs) == int(plan.cost_millisats)
    assert sum(int(leg.all_in_millisats) for leg in plan.legs) == int(plan.all_in_millisats)
    assert int(plan.expected_profit_millisats) >= int(settings.min_expected_gain_millisats)
    for leg in plan.legs:
        assert isinstance(leg.cost_millisats, int)
        assert isinstance(float(leg.exec_price), float)


@pytest.mark.parametrize(("extra", "accepted"), [(0, True), (1, True), (None, False)])
async def test_server_disagreement_rejects_the_plan(
    make_settings: Callable[..., Settings],
    topic: TopicMeta,
    book: LmsrBook,
    extra: int | None,
    accepted: bool,
) -> None:
    settings = make_settings(enable_basket_entries=True)
    model = model_tilted(topic, book)
    probe = MultiBucketKellyOptimizer(settings, OffsetEstimator(book, settings)).solve(
        book, model, positions={}, equity=BANKROLL, cash=BANKROLL
    )
    assert probe is not None
    legs = len(probe.legs)
    offset = legs if extra == 1 else (0 if extra == 0 else legs + 1)
    result = await MultiBucketKellyOptimizer(
        settings, OffsetEstimator(book, settings, offset=offset)
    ).optimize(book, model, names_of(topic), positions={}, equity=BANKROLL, cash=BANKROLL)
    assert (result.plan is not None) is accepted
    if accepted:
        assert result.plan is not None
        assert int(result.plan.cost_millisats) == int(book.buy_cost(probe.leg_tuples)) + offset
    else:
        assert result.rejection is not None
        assert "disagrees" in result.rejection


@pytest.mark.parametrize(("extra", "accepted"), [(0, True), (None, False)])
async def test_server_commission_disagreement_rejects_the_plan(
    make_settings: Callable[..., Settings],
    topic: TopicMeta,
    book: LmsrBook,
    extra: int | None,
    accepted: bool,
) -> None:
    """The commission gap is checked on its own: an exact cost with a commission
    off by ``tolerance + 1`` msat is rejected."""
    settings = make_settings(enable_basket_entries=True)
    model = model_tilted(topic, book)
    probe = MultiBucketKellyOptimizer(settings, OffsetEstimator(book, settings)).solve(
        book, model, positions={}, equity=BANKROLL, cash=BANKROLL
    )
    assert probe is not None
    gap = len(probe.legs) if extra == 0 else len(probe.legs) + 1
    estimator = OffsetEstimator(book, settings, commission_offset=gap)
    result = await MultiBucketKellyOptimizer(settings, estimator).optimize(
        book, model, names_of(topic), positions={}, equity=BANKROLL, cash=BANKROLL
    )
    assert (result.plan is not None) is accepted
    assert result.confirmed_quote is not None
    assert result.local_quote is not None
    assert int(result.confirmed_quote.amount_millisats) == int(result.local_quote.amount_millisats)
    if accepted:
        assert result.plan is not None
        exact = book.buy_cost(probe.leg_tuples)
        assert (
            int(result.plan.commission_millisats)
            == int(buy_commission(exact, FEE, Millisats(1000))) + gap
        )
    else:
        assert result.rejection is not None
        assert f"0 msat cost / {gap} msat commission" in result.rejection


async def test_one_leg_plans_keep_the_per_contract_net_edge_gate(
    make_settings: Callable[..., Settings], topic: TopicMeta, book: LmsrBook
) -> None:
    """A lone leg is a single-bucket entry: ``min_net_edge_points`` applies to it."""
    weights = book.probabilities()
    model = {200: float(weights[199]) + 0.2}
    loose = make_settings(enable_basket_entries=True)
    accepted = await MultiBucketKellyOptimizer(loose, OffsetEstimator(book, loose)).optimize(
        book, model, names_of(topic), positions={}, equity=BANKROLL, cash=BANKROLL
    )
    assert accepted.plan is not None
    assert len(accepted.plan.legs) == 1
    edge = float(accepted.plan.legs[0].net_edge_points)
    assert edge >= loose.min_net_edge_points
    strict = make_settings(enable_basket_entries=True, min_net_edge_points=edge + 0.5)
    rejected = await MultiBucketKellyOptimizer(strict, OffsetEstimator(book, strict)).optimize(
        book, model, names_of(topic), positions={}, equity=BANKROLL, cash=BANKROLL
    )
    assert rejected.plan is None
    assert rejected.rejection is not None
    assert "one-leg basket net edge" in rejected.rejection
    # Multi-leg baskets are judged on their total, not per leg.
    tilted = model_tilted(topic, book)
    basket = await MultiBucketKellyOptimizer(strict, OffsetEstimator(book, strict)).optimize(
        book, tilted, names_of(topic), positions={}, equity=BANKROLL, cash=BANKROLL
    )
    assert basket.plan is not None
    assert len(basket.plan.legs) > 1


async def test_gain_threshold_and_default_gate(
    make_settings: Callable[..., Settings], topic: TopicMeta, book: LmsrBook
) -> None:
    model = model_tilted(topic, book)
    default = make_settings()
    off = await MultiBucketKellyOptimizer(default, OffsetEstimator(book, default)).optimize(
        book, model, names_of(topic), positions={}, equity=BANKROLL, cash=BANKROLL
    )
    assert off.plan is None
    assert off.rejection == "basket entries are disabled"
    greedy = make_settings(enable_basket_entries=True, min_expected_gain_sats=10_000.0)
    result = await MultiBucketKellyOptimizer(greedy, OffsetEstimator(book, greedy)).optimize(
        book, model, names_of(topic), positions={}, equity=BANKROLL, cash=BANKROLL
    )
    assert result.plan is None
    assert result.rejection is not None
    assert "expected gain" in result.rejection


# --- belief shrinkage --------------------------------------------------------------


def test_belief_blend_is_fractional_kelly_on_a_binary_contract() -> None:
    """Beygelzimer, Langford and Pennock eq. 3, at fixed odds and no fees."""
    for p, c, lam in ((0.4, 25.0, 0.6), (0.7, 55.0, 0.3), (0.2, 12.0, 0.9)):
        blended = kelly_fraction(shrink_belief(p, c / 100.0, lam), PriceUnits(c), 0.0)
        assert blended == pytest.approx(lam * kelly_fraction(p, PriceUnits(c), 0.0), rel=1e-12)


async def test_flag_off_reproduces_todays_decisions(
    make_settings: Callable[..., Settings], topic: TopicMeta, book: LmsrBook
) -> None:
    """Today's sizing is the flag off, whatever ``lambda`` is configured."""
    base = make_settings(enable_basket_entries=True)
    off = make_settings(
        enable_basket_entries=True, enable_belief_shrinkage=False, belief_shrinkage_lambda=0.3
    )
    off_one = make_settings(
        enable_basket_entries=True, enable_belief_shrinkage=False, belief_shrinkage_lambda=1.0
    )
    model = model_tilted(topic, book)
    for option_id, bump in ((200, 0.15), (201, 0.10), (202, 0.04)):
        p = float(book.probabilities()[option_id - 1]) + bump
        signal = signal_for(topic, book, option_id, p)
        outcomes = []
        for settings in (base, off, off_one):
            result = await SlippageOptimizer(settings, OffsetEstimator(book, settings)).optimize(
                signal,
                book=book,
                bankroll=BANKROLL,
                max_cost=Millisats(15_000_000),
                ambiguity=2.0e-4,
            )
            outcomes.append(result)
        assert outcomes[0] == outcomes[1] == outcomes[2]
    baskets = []
    for settings in (base, off, off_one):
        joint = await MultiBucketKellyOptimizer(settings, OffsetEstimator(book, settings)).optimize(
            book,
            model,
            names_of(topic),
            positions={},
            equity=BANKROLL,
            cash=BANKROLL,
            ambiguity=2.0e-4,
        )
        baskets.append(joint.plan)
    assert baskets[0] is not None
    assert baskets[0] == baskets[1] == baskets[2]


async def test_lambda_zero_never_trades(
    make_settings: Callable[..., Settings], topic: TopicMeta, book: LmsrBook
) -> None:
    settings = make_settings(
        enable_basket_entries=True,
        enable_belief_shrinkage=True,
        belief_shrinkage_lambda=0.0,
        min_raw_edge_points=0.0,
        min_net_edge_points=0.0,
        min_expected_gain_sats=0.0,
    )
    weights = book.probabilities()
    optimizer = SlippageOptimizer(settings, OffsetEstimator(book, settings))
    for option_id in (1, 150, 198, 200, 202, 350, 500):
        signal = signal_for(topic, book, option_id, min(0.99, float(weights[option_id - 1]) + 0.4))
        result = await optimizer.optimize(
            signal, book=book, bankroll=BANKROLL, max_cost=Millisats(15_000_000)
        )
        assert result.plan is None
    rng = np.random.default_rng(7)
    for _ in range(5):
        raw = rng.dirichlet(np.full(500, 0.3))
        model = {option_id: float(raw[i]) for i, option_id in enumerate(book.option_ids)}
        result_basket = await MultiBucketKellyOptimizer(
            settings, OffsetEstimator(book, settings)
        ).optimize(book, model, names_of(topic), positions={}, equity=BANKROLL, cash=BANKROLL)
        assert result_basket.plan is None


async def test_shrinkage_uses_the_blended_belief_and_grows_with_lambda(
    make_settings: Callable[..., Settings], topic: TopicMeta, book: LmsrBook
) -> None:
    model = model_tilted(topic, book)
    weights = book.probabilities()
    blended = shrink_toward_market(book, model, 0.6)
    assert blended[201] == pytest.approx(0.6 * model[201] + 0.4 * float(weights[200]))
    assert sum(blended.values()) == pytest.approx(1.0)

    settings = make_settings(
        enable_belief_shrinkage=True, belief_shrinkage_lambda=0.6, min_expected_gain_sats=5.0
    )
    p = float(weights[199]) + 0.2
    signal = signal_for(topic, book, 200, p)
    result = await SlippageOptimizer(settings, OffsetEstimator(book, settings)).optimize(
        signal, book=book, bankroll=BANKROLL, max_cost=Millisats(15_000_000), ambiguity=0.05
    )
    assert result.plan is not None
    assert result.plan.model_probability == pytest.approx(0.6 * p + 0.4 * float(weights[199]))
    assert result.plan.kelly_fraction <= settings.kelly_fraction


LAMBDAS = (0.0, 0.2, 0.4, 0.6, 0.8, 0.95, 0.99, 0.999, 1.0)


async def test_stake_is_non_decreasing_in_lambda_through_one(
    make_settings: Callable[..., Settings], topic: TopicMeta, book: LmsrBook
) -> None:
    """Research doc item 15: trade size non-decreasing in ``lambda`` on [0, 1],
    across the ``lambda = 1`` end (the regime does not switch off there), for the
    joint basket and the single-bucket budget, with the default KL radius passed in."""
    model = model_tilted(topic, book)
    weights = book.probabilities()
    signal = signal_for(topic, book, 200, float(weights[199]) + 0.2)
    basket_spend, single_budget = [], []
    for lam in LAMBDAS:
        shrunk = make_settings(
            enable_basket_entries=True, enable_belief_shrinkage=True, belief_shrinkage_lambda=lam
        )
        solution = MultiBucketKellyOptimizer(shrunk, OffsetEstimator(book, shrunk)).solve(
            book, model, positions={}, equity=BANKROLL, cash=BANKROLL, ambiguity=2.0e-4
        )
        basket_spend.append(0.0 if solution is None else solution.all_in_points)
        result = await SlippageOptimizer(shrunk, OffsetEstimator(book, shrunk)).optimize(
            signal, book=book, bankroll=BANKROLL, max_cost=Millisats(15_000_000), ambiguity=2.0e-4
        )
        single_budget.append(0 if result.plan is None else int(result.plan.budget_millisats))
    assert basket_spend == sorted(basket_spend)
    assert single_budget == sorted(single_budget)
    assert basket_spend[0] == 0.0
    assert single_budget[0] == 0
    # At lambda = 1 the flag-on stake is full Kelly at p (eps = 0), capped by kappa m.
    on_one = make_settings(enable_belief_shrinkage=True, belief_shrinkage_lambda=1.0)
    full = kelly_fraction(
        signal.model_probability, PriceUnits(float(signal.market_price) * 1.02), FEE
    )
    result = await SlippageOptimizer(on_one, OffsetEstimator(book, on_one)).optimize(
        signal, book=book, bankroll=BANKROLL, max_cost=Millisats(15_000_000), ambiguity=2.0e-4
    )
    assert result.plan is not None
    assert result.plan.kelly_fraction == pytest.approx(min(full, on_one.kelly_fraction))
    assert result.plan.model_probability == pytest.approx(signal.model_probability)
