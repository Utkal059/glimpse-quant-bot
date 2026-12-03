"""Aggressive-flow cascades: exponential-kernel (Hawkes-type) intensities of
taker-sell and taker-buy volume, and their bounded effect on the forecast.

Exponential Hawkes intensity (Bacry, Mastromatteo and Muzy 2015, eq. 8 with the
baseline ``mu`` restored; recursion of Ozaki 1979)
----------------------------------------------------------------------------------
With branching ratio ``n`` in ``[0, 1)``, decay ``beta`` and event marks ``m_i``::

    lambda(t) = mu + sum_{t_i <= t} n beta m_i exp(-beta (t - t_i))
    d lambda  = beta (mu - lambda) dt + n beta m dN

The excess ``x = lambda - mu`` is updated in O(1) per event (Ozaki 1979)::

    x <- x exp(-beta dt)          (decay over dt >= 0)
    x <- x + n beta m             (event with mark m)

Taking conditional expectations of the SDE (unit marks)::

    E[lambda_{t+s} | F_t] = Lambda + (lambda_t - Lambda) e^{-kappa s}
    E[N(t, t+H) | F_t]    = Lambda H [1 + (lambda_t / Lambda - 1) g(kappa H)]
    Lambda = mu / (1 - n),   kappa = beta (1 - n),   g(x) = (1 - e^{-x}) / x

``g`` is evaluated as ``-expm1(-x) / x`` and by its series ``1 - x/2 + x^2/6``
below ``x = 1e-6`` (truncation error ``x^3/24 < 1e-19``), so it is exact to
rounding at every scale and continuous across the cut-over.

Cascade state from Binance 1-minute bars
----------------------------------------
Binance klines carry the exact taker-buy volume, so aggressive buying and
selling in bar ``j`` are ``B_j = taker_buy_volume`` and
``S_j = max(volume - taker_buy_volume, 0)``. Each side's intensity is the
Hawkes excitation above, run by :class:`HawkesIntensity` with one event per bar
(time in bars, mark ``a_j`` = that side's taker volume, ``mu = 0``,
``beta = ln 2 / hl``, ``n = (1 - d) / beta``) and read at the last bar close::

    e_J = d e_{J-1} + (1 - d) a_J = (1 - d) sum_{j <= J} d^{J-j} a_j,   d = 2^(-1/hl)

normalised by the kernel mass ``1 - d^{J+1}`` actually covered by the window (a
no-op at the defaults: ``d^120 = 6e-8``). Activity is traded volume (the brief's
measure; the research note also allows ``r^2`` or trade counts). Then::

    R_x   = clip(e_x / abar_x, 0.4, R_cap)                        x in {sell, buy, all}
    A     = (R_s - R_b) / (R_s + R_b)                             in [-1, 1], > 0 = sell-led
    s_x   = clip((R_x - R_thr) / (R_cap - R_thr), 0, 1)           cascade excess per side

For the activity ratio ``R_all``, ``abar`` is the mean over the last COMPLETED
slow-model candle (the bar HAR last saw, section 3.2.4), so ``R_all`` measures
activity in excess of what HAR already knows and a regime that has been busy
for hours is not counted twice. The one-sided ratios ``R_s`` and ``R_b`` use the
window means (about 16 h), so a cascade that started in the previous hour is
still recognised as one-sided pressure.

Effect on the forecast (QUANT_RESEARCH_UPGRADES section 3.2.4)
--------------------------------------------------------------
Variance at scale ``T`` is proportional to ``N_T`` (BMM footnote 6), and the
excess activity relaxes with the Hawkes conditional expectation above, using an
empirical relaxation time ``tau`` (the fitted value is 18-240 min, not a
trade-level kernel)::

    g(h)     = (1 - e^{-h/tau}) / (h/tau)                    relaxation, x = h/tau
    m(h)     = clip(1 + (R_all - 1) g(h), m_floor, m_cap)    variance multiplier
    gamma   *= exp(c_skew (s_b - s_s) g(h))                   Fernandez-Steel skew
    mu_h    += c_drift (s_b - s_s) g(h) sigma_h               drift (log units)
    s_tail   = max(s_s, s_b) g(h)                             into toxic_tail_index

``gamma < 1`` skews the skewed Student-t left, so a sell cascade fattens the
far-left tail and a buy burst the far-right one. The standardised skewed-t has
zero mean, so a bare change of ``gamma`` would move the median *against* the
tail; the forecaster re-centres the location by the change in the standardised
median (``forecaster.microstructure_cdf``), so the skew is median preserving
and only reshapes the tails. Moving the median itself below spot during a
sell-off is the job of the drift term (``c_drift``, zero by default).

The forecaster combines ``m(h)`` with the VPIN bump ``m_v = 1 + kappa_var s_vpin``
without stacking them::

    m = max(m(h), m_v)         if m(h) >= 1     (both measure the same excess)
    m = m(h) + (m_v - 1)       if m(h) <  1     (calm tape lowers variance; VPIN bump on top)

which is continuous in both arguments and lets ``m_floor`` take effect.

The research note measured these effects as small at 1-30 h horizons; every
consumer is behind ``enable_cascade_signals`` (off) and the state is reported
as diagnostics whenever the data exist.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from glimpse_quant_bot.external_feeds import Candle

FloatArray = npt.NDArray[np.float64]

RATIO_FLOOR = 0.4
"""Lower clip of every intensity ratio (keeps the asymmetry denominator positive)."""
SERIES_CUTOVER = 1.0e-6
"""Below this ``x``, ``(1 - e^{-x}) / x`` is evaluated by its series ``1 - x/2 + x^2/6``."""
MAX_EXPONENT = 745.0
"""``exp(-745)`` is the smallest positive double; larger decays are exactly zero."""


def _relax(x: float) -> float:
    """``(1 - e^{-x}) / x`` for ``x >= 0``, with the series below the cut-over."""
    if x < SERIES_CUTOVER:
        return 1.0 - x * (0.5 - x / 6.0)
    return -math.expm1(-x) / x


def relaxation(horizon: float, tau: float) -> float:
    """Horizon-averaged relaxation ``g(h) = (1 - e^{-h/tau}) / (h/tau)`` in ``[0, 1]``.

    ``g -> 1`` as ``h -> 0`` (the current state persists over a short horizon)
    and ``g -> tau / h`` as ``h -> infinity`` (it is averaged away).
    """
    horizon = max(horizon, 0.0)
    if tau <= 0.0:
        return 1.0 if horizon == 0.0 else 0.0
    return _relax(horizon / tau)


class HawkesIntensity:
    """Exponential-kernel Hawkes intensity with an O(1) update per event.

    ``lambda(t) = mu + sum_i n beta m_i exp(-beta (t - t_i))`` (BMM 2015 eq. 8;
    Ozaki 1979 recursion). Time only moves forward: querying or adding at a
    time before the last event raises ``ValueError``.
    """

    __slots__ = ("_excess", "_t", "beta", "branching", "mu")

    def __init__(
        self, mu: float, branching: float, beta: float, *, t: float = 0.0, excess: float = 0.0
    ) -> None:
        if mu < 0.0:
            raise ValueError("baseline intensity mu must be non-negative")
        if not 0.0 <= branching < 1.0:
            raise ValueError("branching ratio n must satisfy 0 <= n < 1 (stationarity)")
        if beta <= 0.0:
            raise ValueError("kernel decay beta must be positive")
        if excess < 0.0:
            raise ValueError("initial excess intensity must be non-negative")
        self.mu = mu
        self.branching = branching
        self.beta = beta
        self._t = t
        self._excess = excess

    @property
    def last_time(self) -> float:
        return self._t

    @property
    def stationary_intensity(self) -> float:
        """``Lambda = mu / (1 - n)``."""
        return self.mu / (1.0 - self.branching)

    @property
    def relaxation_rate(self) -> float:
        """``kappa = beta (1 - n)``: rate at which ``E[lambda]`` returns to ``Lambda``."""
        return self.beta * (1.0 - self.branching)

    def _decayed_excess(self, t: float) -> float:
        dt = t - self._t
        if dt < 0.0:
            raise ValueError(f"time went backwards: {t} < {self._t}")
        return self._excess * math.exp(-min(self.beta * dt, MAX_EXPONENT))

    def intensity(self, t: float) -> float:
        """``lambda(t)`` (right-continuous: includes an event added at ``t``)."""
        return self.mu + self._decayed_excess(t)

    def add(self, t: float, mark: float = 1.0) -> float:
        """Register an event of size ``mark`` at ``t``; returns ``lambda(t)`` after it."""
        if mark < 0.0:
            raise ValueError("event marks must be non-negative")
        self._excess = self._decayed_excess(t) + self.branching * self.beta * mark
        self._t = t
        return self.mu + self._excess

    def expected_count(self, t: float, horizon: float) -> float:
        """``E[N(t, t+H) | F_t] = Lambda H + (lambda_t - Lambda) H g(kappa H)`` (unit marks).

        Written in the additive form so a zero baseline (``Lambda = 0``) is exact;
        it equals ``Lambda H [1 + (lambda_t / Lambda - 1) g(kappa H)]``.
        """
        horizon = max(horizon, 0.0)
        level = self.stationary_intensity
        excess = self.intensity(t) - level
        return level * horizon + excess * horizon * _relax(self.relaxation_rate * horizon)


@dataclass(frozen=True, slots=True)
class CascadeState:
    """Aggressive-flow intensities of the latest closed 1-minute bars."""

    sell_ratio: float
    """Taker-sell intensity over its window mean, clipped to ``[0.4, R_cap]``."""
    buy_ratio: float
    """Taker-buy intensity over its window mean, clipped to ``[0.4, R_cap]``."""
    activity_ratio: float
    """Total taker intensity over its window mean, clipped to ``[0.4, R_cap]``."""
    asymmetry: float
    """``(R_s - R_b) / (R_s + R_b)`` in ``[-1, 1]``; positive means sell-dominant."""
    sell_excess: float
    """Sell-cascade score ``s_s`` in ``[0, 1]``."""
    buy_excess: float
    """Buy-burst score ``s_b`` in ``[0, 1]``."""
    n_bars: int
    last_ts: int
    """Open time of the last bar used, unix seconds."""


def bar_hawkes(half_life: float) -> HawkesIntensity:
    """The zero-baseline Hawkes process whose excitation is the bar EWMA.

    Time is measured in bars. ``beta = ln 2 / hl`` makes ``exp(-beta) = d`` and
    ``n = (1 - d) / beta`` makes the jump ``n beta m = (1 - d) m``; ``n < 1``
    because ``1 - d < -ln d`` for every ``d`` in ``(0, 1)``.
    """
    beta = math.log(2.0) / half_life
    return HawkesIntensity(0.0, -math.expm1(-beta) / beta, beta)


def ew_intensity(activity: FloatArray, half_life: float) -> float:
    """``e_J`` of ``e_j = d e_{j-1} + (1 - d) a_j`` from ``e_{-1} = 0``, ``d = 2^(-1/hl)``.

    Evaluated with the O(1) Hawkes recursion of :func:`bar_hawkes`: bar ``j``
    is an event at time ``j`` (bars) with mark ``a_j``, and ``e_J = lambda(J)``.
    """
    hawkes = bar_hawkes(half_life)
    level = 0.0
    for j, value in enumerate(activity):
        level = hawkes.add(float(j), max(float(value), 0.0))
    return level


def completed_interval_mean(
    activity: FloatArray, ts: npt.NDArray[np.int64], bar_seconds: float, interval_seconds: float
) -> float | None:
    """Mean of ``activity`` over the last completed ``interval_seconds`` block.

    The block ends at the last interval boundary at or before the close of the
    newest bar (``ts`` are bar open times), i.e. it is the candle the slow
    model last saw. ``None`` when fewer than half of its bars are present.
    """
    if interval_seconds <= bar_seconds or bar_seconds <= 0.0:
        return None
    boundary = math.floor((float(ts[-1]) + bar_seconds) / interval_seconds) * interval_seconds
    inside = (ts >= boundary - interval_seconds) & (ts < boundary)
    if int(inside.sum()) < max(1, math.ceil(0.5 * interval_seconds / bar_seconds)):
        return None
    return float(activity[inside].mean())


def _ratio(intensity: float, baseline: float, cap: float) -> float:
    if baseline <= 0.0:
        return 1.0 if intensity <= 0.0 else cap
    return float(np.clip(intensity / baseline, RATIO_FLOOR, cap))


def _excess(ratio: float, threshold: float, cap: float) -> float:
    span = cap - threshold
    if span <= 0.0:
        return 1.0 if ratio >= threshold else 0.0
    return float(np.clip((ratio - threshold) / span, 0.0, 1.0))


def cascade_state_from_candles(
    candles: Sequence[Candle],
    half_life_minutes: float = 5.0,
    threshold: float = 2.0,
    ratio_cap: float = 8.0,
    min_bars: int = 120,
    baseline_interval_seconds: float | None = None,
) -> CascadeState | None:
    """Sell/buy cascade state from closed 1-minute bars with taker-buy volume.

    ``baseline_interval_seconds`` (the slow model's candle interval) makes the
    activity ratio ``R_all`` relative to the last completed candle, which HAR
    has already seen; without it, or when that candle is less than half
    covered, the window mean is used. The one-sided ratios always use the
    window means.

    ``None`` when fewer than ``min_bars`` usable bars exist or the window has no
    volume. Bars without taker-buy volume (non-Binance venues) are skipped.
    """
    rows = sorted(
        (bar for bar in candles if bar.taker_buy_volume is not None and bar.volume >= 0.0),
        key=lambda bar: bar.ts,
    )
    if len(rows) < max(min_bars, 1) or half_life_minutes <= 0.0:
        return None
    volume = np.array([bar.volume for bar in rows], dtype=np.float64)
    buys = np.clip(
        np.array([float(bar.taker_buy_volume or 0.0) for bar in rows], dtype=np.float64),
        0.0,
        None,
    )
    sells = np.maximum(volume - buys, 0.0)
    if float(volume.sum()) <= 0.0:
        return None

    ts = np.array([bar.ts for bar in rows], dtype=np.int64)
    bar_seconds = float(np.median(np.diff(ts))) if len(rows) > 1 else 60.0
    if bar_seconds <= 0.0:
        bar_seconds = 60.0
    half_life_bars = half_life_minutes * 60.0 / bar_seconds
    coverage = -math.expm1(len(rows) * -math.log(2.0) / half_life_bars)
    e_sell = ew_intensity(sells, half_life_bars) / coverage
    e_buy = ew_intensity(buys, half_life_bars) / coverage

    total = sells + buys
    activity_baseline = float(total.mean())
    if baseline_interval_seconds is not None:
        completed = completed_interval_mean(total, ts, bar_seconds, baseline_interval_seconds)
        if completed is not None:
            activity_baseline = completed
    sell_ratio = _ratio(e_sell, float(sells.mean()), ratio_cap)
    buy_ratio = _ratio(e_buy, float(buys.mean()), ratio_cap)
    activity_ratio = _ratio(e_sell + e_buy, activity_baseline, ratio_cap)
    asymmetry = float(np.clip((sell_ratio - buy_ratio) / (sell_ratio + buy_ratio), -1.0, 1.0))
    return CascadeState(
        sell_ratio=sell_ratio,
        buy_ratio=buy_ratio,
        activity_ratio=activity_ratio,
        asymmetry=asymmetry,
        sell_excess=_excess(sell_ratio, threshold, ratio_cap),
        buy_excess=_excess(buy_ratio, threshold, ratio_cap),
        n_bars=len(rows),
        last_ts=int(rows[-1].ts),
    )


def cascade_variance_multiplier(
    state: CascadeState,
    horizon_seconds: float,
    relaxation_seconds: float,
    floor: float = 0.6,
    cap: float = 2.5,
) -> float:
    """``m(h) = clip(1 + (R - 1) g(h), floor, cap)`` with ``R`` the activity ratio."""
    g = relaxation(horizon_seconds, relaxation_seconds)
    return float(np.clip(1.0 + (state.activity_ratio - 1.0) * g, floor, cap))


def combine_variance_multipliers(cascade: float, vpin: float) -> float:
    """Cascade and VPIN variance multipliers without double counting.

    ``max(m_c, m_v)`` when ``m_c >= 1``; ``m_c + (m_v - 1)`` when ``m_c < 1``. Equal
    to ``m_c`` when ``m_v = 1`` (so the cascade floor applies), continuous in both
    arguments, and never a product of the two excesses.
    """
    if cascade >= 1.0:
        return max(cascade, vpin)
    return cascade + (vpin - 1.0)


def cascade_skew_multiplier(
    state: CascadeState, horizon_seconds: float, relaxation_seconds: float, skew: float
) -> float:
    """``exp(c_skew (s_b - s_s) g(h))``: multiplies the Fernandez-Steel ``gamma``.

    Below one during a sell cascade (left skew), above one during a buy burst.
    """
    g = relaxation(horizon_seconds, relaxation_seconds)
    return math.exp(max(skew, 0.0) * (state.buy_excess - state.sell_excess) * g)


def cascade_drift(
    state: CascadeState,
    horizon_seconds: float,
    relaxation_seconds: float,
    sigma: float,
    drift_sigmas: float,
) -> float:
    """``c_drift (s_b - s_s) g(h) sigma_h`` in log units (zero at the default ``c_drift``)."""
    g = relaxation(horizon_seconds, relaxation_seconds)
    return max(drift_sigmas, 0.0) * (state.buy_excess - state.sell_excess) * g * sigma


def cascade_tail_excess(state: CascadeState, horizon_seconds: float, tau_seconds: float) -> float:
    """``max(s_s, s_b) g(h)`` in ``[0, 1]``, for ``flow_toxicity.toxic_tail_index``."""
    return max(state.sell_excess, state.buy_excess) * relaxation(horizon_seconds, tau_seconds)
