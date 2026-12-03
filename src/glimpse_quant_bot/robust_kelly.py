"""Distributionally robust Kelly sizing and the multi-leg corridor basket.

Ambiguity set: every distribution within KL radius ``eps`` of the model,
``U = {p' : KL(p' || p) <= eps}``, and the bettor maximises worst-case log growth.

Single binary contract (exact, closed form)
-------------------------------------------
A long contract bought at all-in price ``c`` pays ``pi`` with probability ``p'``.
For any stake ``f > 0`` the log growth ``p' ln(1 + f b) + (1 - p') ln(1 - f)`` is
increasing in ``p'``, so the worst case in ``U`` is the *same* for every ``f``:
the KL lower confidence bound

    p_lo(eps) = min { q <= p : q ln(q/p) + (1-q) ln((1-q)/(1-p)) <= eps },

and the robust Kelly fraction is just Kelly evaluated there:

    f_rob = max(0, (p_lo pi - c) / (pi - c)).

For small edges this is the Sharpe-shrunk fraction
``f_rob ~= f_Kelly (1 - sqrt(2 eps) / SR)`` with per-bet Sharpe
``SR = (p pi - c) / (pi sqrt(p (1 - p)))`` -- bets with a thin Sharpe ratio are
cut hardest, which a fixed fractional-Kelly multiplier cannot do.

Basket on mutually exclusive buckets (one topic)
------------------------------------------------
Buying ``delta`` contracts on a support ``S`` of buckets costs ``c(delta) =
C(q + delta) - C(q)`` on the LS-LMSR plus commission, i.e. an all-in

    K(c) = max(c + m, (1 + f) c),     m = 1 sat,  f = 0.02,

and wealth in outcome ``j`` (bucket ``j`` wins, a held bucket outside ``S`` wins,
or "none of these" with the remaining mass) is

    W_j = W0 - K + pi (s h_j + delta_j),     pi = 100 (1 - f) = 98,

where ``h_j`` are contracts already held and ``s = W0 / E`` puts their payoff
on the sub-bankroll's fractional scale (research doc 3.3.2 and item 17). ``c``
is convex, so ``K`` is convex, ``W_j`` is affine minus convex and ``G =
sum p_j ln W_j`` is concave away from the jump of ``K`` at ``delta = 0``. By
Lagrangian duality for the KL ball (Hu and Hong 2013), the worst-case log
growth is a one-dimensional concave sup:

    G_eps(delta) = sup_{lambda > 0}  -lambda ln sum_j p_j W_j^{-1/lambda}  -  lambda eps,

i.e. the best CRRA certainty equivalent (relative risk aversion ``1 + 1/lambda``)
minus a penalty -- robustness *is* endogenous risk aversion. ``(delta, lambda)``
is jointly concave, so L-BFGS-B over ``(delta, ln lambda)`` with the analytic
gradient converges to the global optimum:

    a_j = p_j W_j^{-1/lambda} / Z                    (worst-case distribution)
    dG/ddelta_i = pi a_i / W_i - K_i sum_j a_j / W_j,  K_i = (1 + fee) price_i(q + delta)
    dG/dlambda  = -ln Z - (sum_j a_j ln W_j) / lambda - eps

``W0`` is the *sub-bankroll* ``kappa * equity`` (fractional Kelly as a separate
log-utility account, exact rather than a post-hoc scaling of stakes). The
solver works with ``W0 * log1p((W_j - W0) / W0)`` so that the objective is in
points and stays resolvable at any bankroll.

Constraints, as hard bounds inside the solve
--------------------------------------------
* **Topic / cash budget** ``K <= B``: by strong duality (concave objective,
  convex constraint, Slater at ``delta = 0``) the constrained optimum maximises
  ``W0 G - mu K`` for the ``mu >= 0`` at which ``K = B``; ``mu`` is found by
  root-finding on the monotone spend ``K(delta*(mu))``.
* **Bucket cap** ``K_i <= 0.15 E - cb_i`` per leg (``cb_i`` = cost basis already
  held there): a box bound ``delta_i <= k_i`` from the standalone all-in cost
  (vectorised in :func:`glimpse_quant_bot.lmsr.buy_cost_vector`), then checked
  against the leg's Aumann-Shapley share of ``K`` and tightened on the
  offending leg only.
* **Fee floor**: the kink of ``K`` sits at ``c = m / f = 50`` sats. The problem
  is solved on the ``(1 + f) c`` branch (which bounds ``K`` from below, so its
  optimum is global when ``c* >= 50``); otherwise the ``c + m`` branch with
  ``c <= 50`` and no trade are compared on the true objective.

Cost attribution (Aumann-Shapley)
---------------------------------
Because ``C`` is path-independent, ``C(q + delta) - C(q) = sum_i delta_i
int_0^1 p_i(q + t delta) dt`` exactly; Gauss-Legendre quadrature of that
integral splits the basket's cost across legs for the ledger.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
import numpy.typing as npt
from scipy.optimize import brentq, minimize, minimize_scalar

from glimpse_quant_bot.lmsr import (
    LmsrBook,
    buy_cost_matrix,
    buy_cost_vector,
    cost,
    marginal_prices,
)

FloatArray = npt.NDArray[np.float64]

IntArray = npt.NDArray[np.int64]
FeeBranch = Literal["proportional", "floor"]

LAMBDA_BOUNDS = (1.0e-4, 1.0e4)
CAP_MARGIN_POINTS = 0.01
"""Headroom (10 msat) kept under every cap for millisat rounding of the split."""
SCREEN_SIZES = 16
"""Sizes per bucket in the vectorised preselection screen."""


# ---------------------------------------------------------------------------
# Binary contracts
# ---------------------------------------------------------------------------


def kl_bernoulli(q: float, p: float) -> float:
    """``KL(Bern(q) || Bern(p))`` in nats."""
    total = 0.0
    if q > 0.0:
        total += q * math.log(q / p)
    if q < 1.0:
        total += (1.0 - q) * math.log((1.0 - q) / (1.0 - p))
    return total


def kl_lower_probability(p: float, eps: float) -> float:
    """Smallest ``q <= p`` with ``KL(q || p) <= eps`` (the KL lower confidence bound)."""
    if eps <= 0.0 or p <= 0.0:
        return max(p, 0.0)
    if p >= 1.0:
        return math.exp(-eps)
    if kl_bernoulli(0.0, p) <= eps:
        return 0.0
    return float(brentq(lambda q: kl_bernoulli(q, p) - eps, 0.0, p, xtol=1.0e-14))


def robust_kelly_fraction(
    probability: float, all_in_price: float, payout: float, eps: float
) -> float:
    """Exact worst-case-over-KL-ball Kelly fraction of a binary contract."""
    if all_in_price <= 0.0 or all_in_price >= payout:
        return 0.0
    p_lo = kl_lower_probability(probability, eps)
    return max(0.0, (p_lo * payout - all_in_price) / (payout - all_in_price))


def sharpe_shrinkage(probability: float, all_in_price: float, payout: float, eps: float) -> float:
    """Small-edge approximation ``f_rob / f_Kelly ~= 1 - sqrt(2 eps) / SR``."""
    edge = probability * payout - all_in_price
    spread = payout * math.sqrt(max(probability * (1.0 - probability), 1.0e-18))
    if edge <= 0.0:
        return 0.0
    return max(0.0, 1.0 - math.sqrt(2.0 * max(eps, 0.0)) * spread / edge)


# ---------------------------------------------------------------------------
# Worst-case log growth over a KL ball
# ---------------------------------------------------------------------------


def _dual_terms(probs: FloatArray, log_w: FloatArray, lam: float) -> tuple[float, FloatArray]:
    """``ln Z`` and the worst-case weights ``a`` for ``Z = sum p W^{-1/lambda}``."""
    z = np.where(probs > 0.0, np.log(np.maximum(probs, 1.0e-300)) - log_w / lam, -np.inf)
    peak = float(np.max(z))
    e = np.exp(z - peak)
    total = float(e.sum())
    weights: FloatArray = e / total
    return peak + math.log(total), weights


def robust_log_growth(probs: FloatArray, wealth: FloatArray, eps: float) -> tuple[float, float]:
    """``(G_eps, lambda*)``: worst-case expected ``ln W`` over ``KL(p' || p) <= eps``.

    ``eps = 0`` returns the nominal ``E_p[ln W]`` and ``lambda = inf``.
    """
    if np.any(wealth <= 0.0):
        return -math.inf, 0.0
    return _robust_from_log(probs, np.log(wealth), eps)


def _robust_from_log(probs: FloatArray, log_w: FloatArray, eps: float) -> tuple[float, float]:
    """:func:`robust_log_growth` from ``ln W`` (so callers can pass ``log1p`` values)."""
    nominal = float(probs @ log_w)
    if eps <= 0.0:
        return nominal, math.inf

    def negative(u: float) -> float:
        lam = math.exp(u)
        log_z, _ = _dual_terms(probs, log_w, lam)
        return lam * log_z + lam * eps

    lo, hi = (math.log(bound) for bound in LAMBDA_BOUNDS)
    result = minimize_scalar(negative, bounds=(lo, hi), method="bounded")
    lam = math.exp(float(result.x))
    value = -float(result.fun)
    worst = float(np.min(log_w[probs > 0.0]))
    return float(np.clip(value, worst, nominal)), lam


# ---------------------------------------------------------------------------
# Corridor basket on one topic
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class BasketLeg:
    option_id: int
    contracts: float
    model_probability: float
    market_price: float
    """Marginal price before the basket, in points."""
    cost_points: float
    """Aumann-Shapley share of the basket's LS-LMSR cost (excl. commission)."""


@dataclass(frozen=True, slots=True)
class BasketSolution:
    topic_id: int
    legs: tuple[BasketLeg, ...]
    cost_points: float
    """``C(q + delta) - C(q)``, excluding commission."""
    commission_points: float
    expected_profit_points: float
    robust_growth: float
    """Worst-case expected log growth of the sub-bankroll over not trading
    (holdings included in both)."""
    nominal_growth: float
    worst_case_lambda: float
    sub_bankroll_points: float
    fee_branch: FeeBranch = "proportional"
    """Which side of the commission kink ``c = m / f`` the solution sits on."""

    @property
    def all_in_points(self) -> float:
        return self.cost_points + self.commission_points

    @property
    def leg_tuples(self) -> list[tuple[int, float]]:
        return [(leg.option_id, leg.contracts) for leg in self.legs]


def aumann_shapley_costs(
    book: LmsrBook, legs: Sequence[tuple[int, float]], nodes: int = 16
) -> FloatArray:
    """Per-leg cost ``delta_i int_0^1 p_i(q + t delta) dt`` (points); sums to the exact cost."""
    delta = np.zeros_like(book.shares)
    index = np.array([book.index_of(option_id) for option_id, _ in legs])
    delta[index] = [contracts for _, contracts in legs]
    t, w = np.polynomial.legendre.leggauss(nodes)
    t = 0.5 * (t + 1.0)
    w = 0.5 * w
    integral = np.zeros(index.size)
    for ti, wi in zip(t, w, strict=True):
        integral += wi * marginal_prices(book.shares + ti * delta, book.alpha)[index]
    shares: FloatArray = delta[index] * integral
    exact = cost(book.shares + delta, book.alpha) - cost(book.shares, book.alpha)
    total = float(shares.sum())
    if total > 0.0:
        shares = shares * (exact / total)
    return shares


def all_in_points(raw_cost_points: float, fee_rate: float, min_commission_points: float) -> float:
    """``K(c) = max(c + m, (1 + f) c)`` for a trade of LS-LMSR cost ``c > 0``; ``0`` for none."""
    if raw_cost_points <= 0.0:
        return 0.0
    return raw_cost_points + max(min_commission_points, fee_rate * raw_cost_points)


@dataclass(slots=True)
class _BasketProblem:
    """State shared by the branch solves of :func:`optimize_basket`.

    Outcomes are the support buckets (in order), then held buckets outside the
    support, then "none of these". ``held`` is the payoff ``pi s h_j`` of the
    existing holdings in each outcome, in points.
    """

    book: LmsrBook
    support: IntArray
    probs: FloatArray
    held: FloatArray
    w0: float
    pi: float
    eps: float
    fee_rate: float
    min_commission: float
    base_cost: float
    caps: FloatArray
    """All-in cap per support leg in points (``inf`` when uncapped)."""
    max_leg: float

    @property
    def legs(self) -> int:
        return int(self.support.size)

    def raw_cost(self, delta: FloatArray) -> float:
        shifted = self.book.shares.copy()
        shifted[self.support] += delta
        return cost(shifted, self.book.alpha) - self.base_cost

    def log_wealth(self, delta: FloatArray, spend: float) -> FloatArray | None:
        """``ln(W_j / W0) = log1p((pi (s h_j + delta_j) - K) / W0)``; ``None`` if ruinous."""
        gains = self.held - spend
        gains[: self.legs] += self.pi * delta
        rel = gains / self.w0
        if bool(np.any(rel <= -1.0)):
            return None
        result: FloatArray = np.log1p(rel)
        return result

    def growth(self, log_w: FloatArray) -> tuple[float, float, float]:
        """``(robust, nominal, lambda*)`` expected ``ln(W / W0)``."""
        robust, lam = _robust_from_log(self.probs, log_w, self.eps)
        return robust, float(self.probs @ log_w), lam

    def objective(
        self, x: FloatArray, slope: float, floor: float, mu: float
    ) -> tuple[float, FloatArray]:
        """Negative of ``W0 G(delta) - mu K(delta)`` on the branch ``K = slope c + floor``,
        and its gradient in ``(delta, ln lambda)``."""
        n = self.legs
        delta, u = x[:n], float(x[n])
        shifted = self.book.shares.copy()
        shifted[self.support] += delta
        spend = slope * (cost(shifted, self.book.alpha) - self.base_cost) + floor
        grad_k = slope * marginal_prices(shifted, self.book.alpha)[self.support]
        log_w = self.log_wealth(delta, spend)
        if log_w is None:
            return 1.0e6 * self.w0, np.concatenate([grad_k, [0.0]])
        if self.eps <= 0.0:
            a = self.probs
            value = float(self.probs @ log_w)
            d_u = 0.0
        else:
            lam = math.exp(u)
            log_z, a = _dual_terms(self.probs, log_w, lam)
            value = -lam * log_z - lam * self.eps
            d_u = (-log_z - float(a @ log_w) / lam - self.eps) * lam
        inv = a / np.exp(log_w)
        d_delta = self.pi * inv[:n] - grad_k * float(inv.sum()) - mu * grad_k
        total = self.w0 * value - mu * spend
        return -total, -np.concatenate([d_delta, [self.w0 * d_u]])

    def leg_all_in(self, delta: FloatArray) -> FloatArray:
        """Each leg's Aumann-Shapley share of the true all-in ``K`` (points)."""
        out = np.zeros(self.legs)
        live = np.flatnonzero(delta > 0.0)
        if live.size == 0:
            return out
        ids = self.book.option_ids
        legs = [(ids[int(self.support[i])], float(delta[i])) for i in live]
        shares = aumann_shapley_costs(self.book, legs)
        raw = float(shares.sum())
        if raw > 0.0:
            out[live] = shares * (all_in_points(raw, self.fee_rate, self.min_commission) / raw)
        return out

    def solve(
        self, slope: float, floor: float, budget: float, upper: FloatArray, x_start: FloatArray
    ) -> FloatArray:
        """Maximise ``G`` on one fee branch subject to ``slope c + floor <= budget``."""
        n = self.legs
        bounds = [(0.0, float(ub)) for ub in upper] + [
            (math.log(LAMBDA_BOUNDS[0]), math.log(LAMBDA_BOUNDS[1]))
        ]
        start = x_start.copy()
        start[:n] = np.clip(start[:n], 0.0, upper)

        def inner(mu: float, x0: FloatArray) -> FloatArray:
            result = minimize(
                self.objective,
                x0,
                args=(slope, floor, mu),
                jac=True,
                method="L-BFGS-B",
                bounds=bounds,
                options={"ftol": 1.0e-15, "gtol": 1.0e-12, "maxiter": 2000},
            )
            return np.asarray(result.x, dtype=np.float64)

        def spend(x: FloatArray) -> float:
            return slope * self.raw_cost(x[:n]) + floor

        x = inner(0.0, start)
        if spend(x) <= budget:
            return x
        lo, hi = 0.0, 1.0
        x_hi = inner(hi, x)
        while spend(x_hi) > budget and hi < 1.0e12:
            lo, hi = hi, hi * 4.0
            x_hi = inner(hi, x_hi)
        if spend(x_hi) > budget:
            return np.append(np.zeros(n), 0.0)
        feasible_mu, feasible_x = hi, x_hi

        def excess(mu: float) -> float:
            nonlocal feasible_mu, feasible_x
            xm = inner(mu, feasible_x)
            gap = spend(xm) - budget
            if gap <= 0.0 and mu <= feasible_mu:
                feasible_mu, feasible_x = mu, xm
            return gap

        brentq(excess, lo, hi, xtol=1.0e-12 * hi, rtol=1.0e-10, maxiter=200)
        return feasible_x

    def solve_capped(
        self, slope: float, floor: float, budget: float, upper: FloatArray, x_start: FloatArray
    ) -> FloatArray:
        """:meth:`solve`, then move each capped leg's box bound onto its cap measured
        by the leg's Aumann-Shapley share of the joint all-in: tighten the legs
        that break it, relax those held at a (conservative standalone) bound
        below it, and solve again. Other legs are left free."""
        bound = upper.copy()
        x = self.solve(slope, floor, budget, bound, x_start)
        limit = self.caps - CAP_MARGIN_POINTS
        capped = np.isfinite(limit) & (bound > 0.0)
        for _ in range(12):
            delta = x[: self.legs]
            share = self.leg_all_in(delta)
            over = capped & (share > limit)
            slack = (
                capped
                & ~over
                & (delta >= bound - 1.0e-7)
                & (bound < self.max_leg)
                & (share > 0.0)
                & (share < limit * (1.0 - 1.0e-5))
            )
            if not bool(np.any(over | slack)):
                break
            ratio = np.where(over | slack, limit / np.maximum(share, 1.0e-300), 1.0)
            bound = np.where(
                over | slack,
                np.clip(delta * ratio * (1.0 - 1.0e-6), 0.0, self.max_leg),
                bound,
            )
            x = self.solve(slope, floor, budget, bound, x)
        return x

    def finalise(
        self,
        slope: float,
        floor: float,
        budget: float,
        upper: FloatArray,
        x_start: FloatArray,
        min_leg: float,
    ) -> FloatArray | None:
        """Solve one branch, round down to 0.01 contracts, re-optimise the surviving
        legs once and enforce the leg caps on the rounded legs."""
        n = self.legs
        x = self.solve_capped(slope, floor, budget, upper, x_start)
        delta = np.floor(x[:n] * 100.0) / 100.0
        small = delta < min_leg
        if bool(np.all(small)):
            return None
        if bool(np.any(small)):
            bound = np.where(small, 0.0, upper)
            x[:n] = np.where(small, 0.0, x[:n])
            x = self.solve_capped(slope, floor, budget, bound, x)
            delta = np.floor(x[:n] * 100.0) / 100.0
            delta[delta < min_leg] = 0.0
        limit = self.caps - CAP_MARGIN_POINTS
        for _ in range(50):
            share = self.leg_all_in(delta)
            over = share > limit
            if not bool(np.any(over)):
                break
            # Scale the offending legs onto their cap, at least one 0.01 tick each.
            scaled = np.floor(delta[over] * (limit[over] / share[over]) * 100.0) / 100.0
            delta[over] = np.maximum(np.minimum(scaled, delta[over] - 0.01), 0.0)
            delta[delta < min_leg] = 0.0
        if bool(np.any(self.leg_all_in(delta) > limit)) or not bool(np.any(delta > 0.0)):
            return None
        return delta


def _preselect(
    book: LmsrBook,
    candidates: IntArray,
    p_all: FloatArray,
    pi: float,
    fee_rate: float,
    min_commission: float,
    max_legs: int,
    min_leg: float,
    max_leg: float,
) -> IntArray:
    """The ``max_legs`` candidates with the largest best single-bucket expected profit
    ``max_k pi p_i k - K(C_i(k))`` over a geometric size grid (vectorised screen)."""
    if candidates.size <= max_legs:
        return candidates
    sizes = np.geomspace(max(min_leg, 1.0e-2), max(max_leg, min_leg), SCREEN_SIZES)
    raw = buy_cost_matrix(book.shares, book.alpha, sizes)[:, candidates]
    all_in = raw + np.maximum(min_commission, fee_rate * raw)
    profit = pi * p_all[candidates][None, :] * sizes[:, None] - all_in
    order = np.argsort(-profit.max(axis=0), kind="stable")
    chosen: IntArray = candidates[order[:max_legs]]
    return chosen


def _standalone_bounds(
    book: LmsrBook,
    support: IntArray,
    caps: FloatArray,
    max_leg: float,
    fee_rate: float,
    min_commission: float,
) -> FloatArray:
    """Largest ``k_i <= max_leg`` with standalone all-in ``K(C_i(k_i)) <= cap_i - margin``
    (vectorised bisection; the cost is increasing in ``k``)."""
    upper = np.full(support.size, float(max_leg))
    capped = np.flatnonzero(np.isfinite(caps))
    if capped.size == 0:
        return upper
    idx = support[capped]
    limit = caps[capped] - CAP_MARGIN_POINTS

    def all_in(k: FloatArray) -> FloatArray:
        raw = buy_cost_vector(book.shares, book.alpha, idx, k)
        result: FloatArray = np.where(
            k > 0.0, raw + np.maximum(min_commission, fee_rate * raw), 0.0
        )
        return result

    top = np.full(idx.size, float(max_leg))
    fits = all_in(top) <= limit
    lo, hi = np.zeros(idx.size), top.copy()
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        ok = all_in(mid) <= limit
        lo = np.where(ok, mid, lo)
        hi = np.where(ok, hi, mid)
    upper[capped] = np.where(fits, top, lo)
    return upper


def optimize_basket(
    book: LmsrBook,
    probabilities: Mapping[int, float],
    *,
    sub_bankroll_points: float,
    max_cost_points: float,
    fee_rate: float,
    ambiguity: float,
    max_legs: int = 12,
    min_leg_contracts: float = 1.0,
    max_leg_contracts: float = 400.0,
    payout_points: float = 100.0,
    min_commission_points: float = 1.0,
    holdings: Mapping[int, float] | None = None,
    holdings_scale: float = 1.0,
    leg_cap_points: Mapping[int, float] | None = None,
) -> BasketSolution | None:
    """Maximise worst-case log growth of a multi-leg buy on one LS-LMSR topic.

    ``max_cost_points`` bounds the true all-in ``K`` (cost plus commission) and
    ``leg_cap_points`` bounds each leg's all-in share (the bucket cap net of what
    is already held there); both are hard constraints of the solve. ``holdings``
    are contracts already held per option id; their payoff ``pi *
    holdings_scale * h_j`` enters every outcome's wealth, and the no-trade
    baseline includes them. ``sub_bankroll_points`` must therefore exclude the
    holdings' own (scaled) marked value, or it is counted twice: it is the
    sub-account's wealth in an outcome where they all lose. Support: buckets
    whose nominal marginal edge ``pi p_i - (1 + fee) price_i`` is positive and
    whose cap is open, preselected by
    the vectorised single-bucket screen when there are more than ``max_legs``.
    Returns ``None`` when no basket improves on holding cash; one-leg optima are
    returned like any other.
    """
    pi = payout_points * (1.0 - fee_rate)
    w0 = sub_bankroll_points
    m = max(min_commission_points, 0.0)
    if w0 <= 0.0 or max_cost_points <= 0.0:
        return None
    prices = book.prices()
    ids = list(book.option_ids)
    n_all = len(ids)
    p_all = np.array([probabilities.get(option_id, 0.0) for option_id in ids])
    caps_all = np.full(n_all, math.inf)
    for option_id, cap in (leg_cap_points or {}).items():
        if option_id in book:
            caps_all[book.index_of(option_id)] = float(cap)
    edge = pi * p_all - (1.0 + fee_rate) * prices
    candidates = np.flatnonzero((edge > 0.0) & (caps_all > m + CAP_MARGIN_POINTS))
    if candidates.size == 0:
        return None
    support = np.sort(
        _preselect(
            book,
            candidates,
            p_all,
            pi,
            fee_rate,
            m,
            max_legs,
            min_leg_contracts,
            max_leg_contracts,
        )
    )
    upper = _standalone_bounds(book, support, caps_all[support], max_leg_contracts, fee_rate, m)
    open_legs = upper >= min_leg_contracts
    if not bool(np.any(open_legs)):
        return None
    support, upper = support[open_legs], upper[open_legs]

    held_all = np.zeros(n_all)
    for option_id, contracts in (holdings or {}).items():
        if option_id in book and contracts > 0.0:
            held_all[book.index_of(option_id)] += float(contracts)
    in_support = np.zeros(n_all, dtype=bool)
    in_support[support] = True
    outcomes = np.concatenate([support, np.flatnonzero((held_all > 0.0) & ~in_support)])
    p_out = p_all[outcomes]
    problem = _BasketProblem(
        book=book,
        support=support,
        probs=np.append(p_out, max(0.0, 1.0 - float(p_out.sum()))),
        held=np.append(holdings_scale * pi * held_all[outcomes], 0.0),
        w0=w0,
        pi=pi,
        eps=max(ambiguity, 0.0),
        fee_rate=fee_rate,
        min_commission=m,
        base_cost=cost(book.shares, book.alpha),
        caps=caps_all[support],
        max_leg=max_leg_contracts,
    )
    n = support.size
    x0 = np.append(np.minimum(np.full(n, min_leg_contracts * 0.5), upper), 0.0)

    found: list[FloatArray] = []
    proportional: FloatArray | None = None
    if fee_rate > 0.0 or m <= 0.0:
        proportional = problem.finalise(
            1.0 + fee_rate, 0.0, max_cost_points, upper, x0, min_leg_contracts
        )
        if proportional is not None:
            found.append(proportional)
    kink = m / fee_rate if fee_rate > 0.0 else math.inf
    floor_budget = min(max_cost_points, kink + m)
    # Doc 3.3.2: if c* < m / f, compare against the c + m branch. A proportional
    # optimum that rounds away (None) certainly has c* < m / f, and the floor
    # branch's lower marginal cost c' (vs (1 + f) c') can still clear one contract.
    needs_floor = fee_rate <= 0.0 or proportional is None or problem.raw_cost(proportional) < kink
    if m > 0.0 and needs_floor and floor_budget > m:
        floored = problem.finalise(1.0, m, floor_budget, upper, x0, min_leg_contracts)
        if floored is not None:
            found.append(floored)

    base_log = problem.log_wealth(np.zeros(n), 0.0)
    if base_log is None:
        return None
    base_robust, base_nominal, _ = problem.growth(base_log)
    best: tuple[float, FloatArray, float, float, float] | None = None
    for delta in found:
        raw = problem.raw_cost(delta)
        spend = all_in_points(raw, fee_rate, m)
        if spend > max_cost_points * (1.0 + 1.0e-12):
            continue
        log_w = problem.log_wealth(delta, spend)
        if log_w is None:
            continue
        robust, nominal, lam = problem.growth(log_w)
        gain = robust - base_robust
        if best is None or gain > best[0]:
            best = (gain, delta, nominal - base_nominal, lam, raw)
    if best is None or not math.isfinite(best[0]) or best[0] <= 0.0:
        return None
    gain, delta, nominal_gain, lam, raw_cost = best
    branch: FeeBranch = "floor" if fee_rate * raw_cost < m else "proportional"

    live = delta > 0.0
    legs = [(ids[int(i)], float(d)) for i, d in zip(support[live], delta[live], strict=True)]
    commission = max(m, fee_rate * raw_cost)
    shares = aumann_shapley_costs(book, legs)
    leg_objects = tuple(
        BasketLeg(
            option_id=option_id,
            contracts=contracts,
            model_probability=float(p_all[book.index_of(option_id)]),
            market_price=float(prices[book.index_of(option_id)]),
            cost_points=float(share),
        )
        for (option_id, contracts), share in zip(legs, shares, strict=True)
    )
    expected = float(pi * (p_all[support] * delta).sum()) - raw_cost - commission
    return BasketSolution(
        topic_id=book.topic_id,
        legs=leg_objects,
        cost_points=raw_cost,
        commission_points=commission,
        expected_profit_points=expected,
        robust_growth=gain,
        nominal_growth=nominal_gain,
        worst_case_lambda=lam,
        sub_bankroll_points=w0,
        fee_branch=branch,
    )
