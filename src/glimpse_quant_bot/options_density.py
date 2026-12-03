"""Risk-neutral density from an options chain via Breeden-Litzenberger.

Breeden and Litzenberger (1978): the risk-neutral density of the terminal
price is the discounted second strike-derivative of the call price,

    f(K) = e^{rT} * d^2 C / dK^2,

so the risk-neutral CDF is ``F(K) = 1 + e^{rT} * dC/dK`` and the probability
of a Glimpse bucket is ``P(a < S_T <= b) = F(b) - F(a)``.

Differentiating raw quotes twice amplifies noise, so the chain is smoothed
first. For every expiry the out-of-the-money mark volatilities are fitted
with a quadratic in *standardised* log-moneyness

    z = ln(K / F) / (sigma_atm * sqrt(T)),      sigma(z) = a + b z + c z^2.

Wings
-----
Beyond the quoted strikes the smile is *not* clipped. Total variance
``w = sigma^2 T`` is continued linearly in log-moneyness ``k = ln(K / F)`` with
the slope the fit has at the last quoted strike, so ``sigma`` and its first
derivative are continuous there and ``d^2C/dK^2`` has no kink (a hard clip puts
a jump in ``d sigma / dK`` and therefore a negative Dirac spike in the density).
The slope is capped at ``|dw/dk| < 2``, Roger Lee's moment bound (2004): a wing
steeper than that implies option prices that violate static arbitrage.

Between expiries, total variance is interpolated linearly at fixed ``z`` (no
calendar arbitrage when both slices are sane); below the first expiry the first
slice's shape is reused with flat forward volatility.

Density
-------
Call prices are regenerated from the smooth surface with Black-76 on a dense
log-strike grid and differenced twice. Two repairs then make the result a
proper distribution: the density is floored at zero (a quadratic smile can
still breach the butterfly condition near the wings), and it is renormalised
with ``np.trapezoid`` so that it integrates to exactly one. The CDF is the
running trapezoid integral of that density, hence non-decreasing on ``[0, 1]``
by construction; bucket probabilities are differences of it.

SSVI smile (``model="ssvi"``)
-----------------------------
The quadratic's linear-variance wing breaches the butterfly condition at the
junction with the quoted range (``g(k0+) < 0`` once the edge slope exceeds about
``2 sqrt(w0)``), which is what the floor above repairs. On steep, V-shaped put
skews -- a BTC sell-off -- that repair removes real left-tail mass and leaves a
zero-density band with a spurious far-left hump. The alternative slice is the
surface SVI of Gatheral and Jacquier (2014, eq. 4.1), in total implied variance
``w(k) = sigma_BS(k)^2 T`` with ``phi = psi / theta``:

    w(k)   = theta/2 (1 + rho phi k + sqrt((phi k + rho)^2 + 1 - rho^2)),
    x = phi k + rho,  R = sqrt(x^2 + 1 - rho^2),
    w'(k)  = theta phi / 2 (rho + x / R),
    w''(k) = theta phi^2 / 2 (1 - rho^2) / R^3.

Butterfly function and density of ``k`` (GJ eq. 2.1 and proof of Lemma 2.2),
with ``d_- = -k / sqrt(w) - sqrt(w) / 2``:

    g(k) = (1 - k w' / (2 w))^2 - (w'^2 / 4)(1 / w + 1 / 4) + w'' / 2,
    p(k) = g(k) / sqrt(2 pi w) exp(-d_-^2 / 2),      f_K(K) = p(k) / K.

GJ Theorem 4.2 makes the slice butterfly-free when ``psi (1 + |rho|) < 4`` and
``psi^2 (1 + |rho|) <= 4 theta``, i.e. ``psi <= psi_max(theta, rho) = (1 - 1e-9)
min(4 / (1 + |rho|), 2 sqrt(theta / (1 + |rho|)))``. The first condition also
puts the asymptotic wing slopes ``psi (1 -/+ rho) / 2`` strictly inside Roger
Lee's moment bound of 2, so the fat put wing of a crash skew stays admissible.

Differentiating ``C / F = N(d_+) - e^k N(d_-)`` with ``F n(d_+) = K n(d_-)`` gives
``dC/dK = -N(d_-) + n(d_-) w' / (2 sqrt(w))`` (discounting cancels), hence the
closed-form risk-neutral CDF

    F(k) = 1 + dC/dK = N(-d_-) + n(d_-) w'(k) / (2 sqrt(w(k))),

which is exactly monotone wherever ``g >= 0``: no second difference, no floor,
no renormalisation.

The fit is ATM-anchored (Corbetta, Cohort, Laachir and Martini 2019, §3):
``theta = theta* - rho psi k*`` with ``(k*, theta*)`` the market ATM interpolated
from the two strikes nearest the forward, leaving ``(rho, u)`` with
``psi = u psi_max`` to a bounded ``least_squares`` on the same OTM marks and the
same ``exp(-z^2 / 8)`` weights as the quadratic. A slice is used only if the
fit converges with an IV RMSE of at most 5 vol points and ``min g >= 0`` on
``+/- 30 sqrt(theta)``; otherwise (or with fewer than five strikes) the
quadratic slice above is kept, so its Lee-capped wings remain the fallback.

Term structure of SSVI slices: outside the quoted expiries the nearest slice is
rescaled with ``theta_t = (t / T) theta`` and ``psi_t = min(psi (t / T)^(1 -
gamma), psi_max)``, ``gamma = 1/2``, which is the repo's fixed-``z`` rule
(``w_t(k) = (t / T) w_T(k sqrt(T / t))``). Between two SSVI slices ``theta``,
``psi`` and ``rho psi`` are interpolated linearly in ``t`` (Corbetta §5.1) only if
``|rho2 psi2 - rho1 psi1| <= psi2 - psi1`` and ``psi2 <= psi1 theta2 / theta1``.
A calendar-incompatible pair -- typically a sell-off, when the front expiry's
vol and skew spike so that ``psi2 < psi1`` -- is not interpolated in SSVI
parameters at all (switching ``rho`` and ``eta`` part-way would make ``w(k)``
jump down in ``t``, a calendar arbitrage). Such horizons, and any horizon
bracketed by a quadratic slice, take the fixed-``z`` total-variance
interpolation above, which is continuous in ``t``; each SSVI slice enters it
through its own ``w(k)``.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal, TypeAlias

import numpy as np
import numpy.typing as npt
from scipy.optimize import least_squares
from scipy.special import ndtr

from glimpse_quant_bot.external_feeds import OptionQuote

FloatArray = npt.NDArray[np.float64]

YEAR_SECONDS = 365.0 * 86400.0
VOL_FLOOR = 0.03
VOL_CAP = 5.0
MAX_ABS_Z = 4.0
LEE_SLOPE_LIMIT = 1.9
"""Cap on the wing slope ``|dw/dk|``, strictly inside Roger Lee's bound of 2."""
DEEP_ITM_FRACTION = 1.0e-3
"""The strike grid never extends below this fraction of the forward (or above
its reciprocal): no probability mass lives there."""
GRID_POINTS = 8001
GRID_START_SIGMAS = 12.0
GRID_MAX_SIGMAS = 96.0
TAIL_TOLERANCE = 1.0e-10
"""The grid is widened until less than this much mass is left beyond each end."""

SmileModel: TypeAlias = Literal["quadratic", "ssvi"]
SSVI_RHO_BOUND = 0.95
SSVI_U_BOUNDS = (1.0e-4, 1.0 - 1.0e-6)
"""Box for ``u = psi / psi_max``: every iterate of the fit is butterfly-free."""
SSVI_PSI_MARGIN = 1.0 - 1.0e-9
SSVI_GAMMA = 0.5
"""Power-law exponent of ``psi`` in ``theta`` used to rescale a slice in time."""
SSVI_MIN_QUOTES = 5
SSVI_MAX_RMSE_VOL = 0.05
"""A fit worse than 5 vol points RMSE is rejected in favour of the quadratic."""
SSVI_CHECK_SDS = 30.0
SSVI_CHECK_POINTS = 2001
SSVI_G_TOLERANCE = 1.0e-12
D_MINUS_CLIP = 38.0
K_CLIP = 50.0
"""Log-moneyness clip for closed-form CDF evaluation (the CDF is 0 or 1 there)."""
LEE_MOMENT_BOUND = 2.0


def black76_call(
    forward: float, strikes: FloatArray, vol: FloatArray, t_years: float, rate: float = 0.0
) -> FloatArray:
    """Black-76 call price on a forward, vectorised over strikes."""
    if t_years <= 0.0:
        intrinsic: FloatArray = np.maximum(forward - strikes, 0.0)
        return intrinsic
    sigma_root_t = np.maximum(vol, 1e-9) * math.sqrt(t_years)
    d1 = (np.log(forward / strikes) + 0.5 * sigma_root_t**2) / sigma_root_t
    d2 = d1 - sigma_root_t
    price: FloatArray = math.exp(-rate * t_years) * (forward * ndtr(d1) - strikes * ndtr(d2))
    return price


@dataclass(frozen=True, slots=True)
class SmileSlice:
    """Fitted implied-volatility smile for one expiry."""

    expiry_ts: int
    t_years: float
    forward: float
    scale_vol: float
    """ATM volatility used to standardise moneyness for this slice."""
    coeffs: tuple[float, float, float]
    """``(a, b, c)`` of ``sigma(z) = a + b z + c z^2``."""
    z_lo: float
    z_hi: float
    n_quotes: int

    def _fitted(self, z: float) -> tuple[float, float]:
        """Fitted volatility and its ``z``-derivative at one point of the quoted range."""
        a, b, c = self.coeffs
        sigma = a + b * z + c * z * z
        if sigma <= VOL_FLOOR:
            return VOL_FLOOR, 0.0
        return sigma, b + 2.0 * c * z

    def variance_at_z(self, z: FloatArray, max_slope: float = math.inf) -> FloatArray:
        """Annualised variance ``sigma(z)^2``.

        Inside ``[z_lo, z_hi]`` this is the fitted quadratic. Outside, variance
        continues *linearly* in ``z`` (equivalently in log-moneyness) with the
        value and slope it has at the boundary, the slope being limited to
        ``max_slope`` -- Lee's bound expressed in ``z`` units by the caller.
        """
        a, b, c = self.coeffs
        inner = np.clip(z, self.z_lo, self.z_hi)
        variance = np.maximum(a + b * inner + c * inner**2, VOL_FLOOR) ** 2
        for edge, outside in ((self.z_lo, z < self.z_lo), (self.z_hi, z > self.z_hi)):
            if not bool(np.any(outside)):
                continue
            sigma, dsigma = self._fitted(edge)
            slope = float(np.clip(2.0 * sigma * dsigma, -max_slope, max_slope))
            variance = np.where(outside, sigma**2 + slope * (z - edge), variance)
        clipped: FloatArray = np.clip(variance, VOL_FLOOR**2, VOL_CAP**2)
        return clipped

    def vol_at_z(self, z: FloatArray, max_slope: float = math.inf) -> FloatArray:
        vol: FloatArray = np.sqrt(self.variance_at_z(z, max_slope))
        return vol

    @property
    def atm_vol(self) -> float:
        return float(self.vol_at_z(np.zeros(1))[0])


def _otm_quotes(
    quotes: Sequence[OptionQuote], now: float
) -> tuple[int, float, float, list[OptionQuote]] | None:
    """Expiry, time to it, median forward and the out-of-the-money marks of one expiry."""
    if not quotes:
        return None
    expiry_ts = quotes[0].expiry_ts
    t_years = (expiry_ts - now) / YEAR_SECONDS
    if t_years <= 0.0:
        return None
    forward = float(np.median([quote.forward for quote in quotes]))
    otm = [
        quote
        for quote in quotes
        if quote.mark_iv > 0.0
        and (
            (quote.is_call and quote.strike >= forward)
            or (not quote.is_call and quote.strike <= forward)
        )
    ]
    if not otm:
        return None
    return expiry_ts, t_years, forward, otm


def fit_smile_slice(quotes: Sequence[OptionQuote], now: float) -> SmileSlice | None:
    """Fit one expiry's smile from its out-of-the-money mark volatilities."""
    prepared = _otm_quotes(quotes, now)
    if prepared is None:
        return None
    expiry_ts, t_years, forward, otm = prepared
    nearest = sorted(otm, key=lambda quote: abs(math.log(quote.strike / forward)))[:2]
    scale_vol = float(np.mean([quote.mark_iv for quote in nearest]))
    scale = max(scale_vol, VOL_FLOOR) * math.sqrt(t_years)
    z = np.array([math.log(quote.strike / forward) / scale for quote in otm])
    iv = np.array([quote.mark_iv for quote in otm])
    keep = np.abs(z) <= MAX_ABS_Z
    z, iv = z[keep], iv[keep]
    if z.size == 0:
        return None
    if z.size < 5 or float(np.ptp(z)) < 0.5:
        level = float(np.mean(iv))
        return SmileSlice(
            expiry_ts, t_years, forward, scale_vol, (level, 0.0, 0.0), 0.0, 0.0, int(z.size)
        )

    root_w = np.sqrt(np.exp(-0.5 * (z / 2.0) ** 2))
    design = np.column_stack([np.ones_like(z), z, z**2])
    solution = np.linalg.lstsq(design * root_w[:, None], iv * root_w, rcond=None)[0]
    a, b, c = (float(value) for value in solution)
    if c < 0.0:
        linear = np.linalg.lstsq(design[:, :2] * root_w[:, None], iv * root_w, rcond=None)[0]
        a, b, c = float(linear[0]), float(linear[1]), 0.0
    return SmileSlice(
        expiry_ts=expiry_ts,
        t_years=t_years,
        forward=forward,
        scale_vol=scale_vol,
        coeffs=(a, b, c),
        z_lo=float(np.min(z)),
        z_hi=float(np.max(z)),
        n_quotes=int(z.size),
    )


def ssvi_psi_max(theta: float, rho: float) -> float:
    """Largest butterfly-free ``psi`` for an SSVI slice (GJ 2014 Theorem 4.2).

    ``(1 - 1e-9) min(4 / (1 + |rho|), 2 sqrt(theta / (1 + |rho|)))``: condition 1
    (``theta phi (1 + |rho|) < 4``) and condition 2 (``theta phi^2 (1 + |rho|) <= 4``)
    written in ``psi = theta phi``.
    """
    spread = 1.0 + abs(rho)
    return SSVI_PSI_MARGIN * min(4.0 / spread, 2.0 * math.sqrt(max(theta, 0.0) / spread))


def _anchored_psi_max(theta_star: float, k_star: float, rho: float) -> float:
    """``psi_max`` when ``theta = theta* - rho psi k*`` itself depends on ``psi``.

    Condition 2 becomes ``(1 + |rho|) psi^2 + 4 rho k* psi - 4 theta* <= 0``; its
    positive root, ``2 (sqrt(a^2 + theta* (1 + |rho|)) - a) / (1 + |rho|)`` with
    ``a = rho k*``, replaces ``2 sqrt(theta / (1 + |rho|))`` (they agree at ``k* = 0``).
    Any ``psi`` strictly below it also gives ``theta > (1 + |rho|) psi^2 / 4 > 0``.
    """
    spread = 1.0 + abs(rho)
    shift = rho * k_star
    scaled = theta_star * spread
    root_term = math.sqrt(shift * shift + scaled)
    # Two algebraically equal forms; pick the one without cancellation.
    root = (
        2.0 * scaled / (spread * (root_term + shift))
        if shift >= 0.0
        else 2.0 * (root_term - shift) / spread
    )
    return SSVI_PSI_MARGIN * min(4.0 / spread, root)


@dataclass(frozen=True, slots=True)
class SsviParams:
    """One SSVI total-variance slice ``w(k; theta, rho, psi)`` (GJ 2014 eq. 4.1).

    ``theta`` is the ATM total variance ``w(0)``, ``rho`` the skew (negative for a
    put skew) and ``psi = theta phi`` the ATM curvature scale; ``w'(0) = rho psi``.
    """

    theta: float
    rho: float
    psi: float

    def __post_init__(self) -> None:
        if not (self.theta > 0.0 and self.psi > 0.0 and abs(self.rho) < 1.0):
            raise ValueError(f"invalid SSVI parameters {self}")

    @property
    def phi(self) -> float:
        return self.psi / self.theta

    def satisfies_butterfly_conditions(self) -> bool:
        """GJ Theorem 4.2: ``psi (1 + |rho|) < 4`` and ``psi^2 (1 + |rho|) <= 4 theta``."""
        spread = 1.0 + abs(self.rho)
        return self.psi * spread < 4.0 and self.psi * self.psi * spread <= 4.0 * self.theta

    def wing_slopes(self) -> tuple[float, float]:
        """Asymptotic ``|dw/dk|`` as ``k -> -inf`` and ``k -> +inf``: ``psi (1 -/+ rho) / 2``.

        Both are below Lee's moment bound of 2 whenever GJ condition 1 holds.
        """
        return 0.5 * self.psi * (1.0 - self.rho), 0.5 * self.psi * (1.0 + self.rho)

    def derivatives(self, k: FloatArray) -> tuple[FloatArray, FloatArray, FloatArray]:
        """``w``, ``w'`` and ``w''`` in log-moneyness (analytic, see module docstring)."""
        phi, rho = self.phi, self.rho
        x = phi * k + rho
        root = np.hypot(x, math.sqrt(1.0 - rho * rho))
        w: FloatArray = 0.5 * self.theta * (1.0 + rho * phi * k + root)
        w1: FloatArray = 0.5 * self.theta * phi * (rho + x / root)
        w2: FloatArray = 0.5 * self.theta * phi * phi * (1.0 - rho * rho) / root**3
        return w, w1, w2

    def total_variance(self, k: FloatArray) -> FloatArray:
        return self.derivatives(k)[0]

    def butterfly_g(self, k: FloatArray) -> FloatArray:
        """Gatheral's ``g(k)`` (GJ eq. 2.1); the slice is butterfly-free iff ``g >= 0``."""
        w, w1, w2 = self.derivatives(k)
        g: FloatArray = (
            (1.0 - k * w1 / (2.0 * w)) ** 2 - 0.25 * w1 * w1 * (1.0 / w + 0.25) + 0.5 * w2
        )
        return g

    @staticmethod
    def _d_minus(k: FloatArray, w: FloatArray) -> FloatArray:
        root_w = np.sqrt(w)
        d: FloatArray = np.clip(-k / root_w - 0.5 * root_w, -D_MINUS_CLIP, D_MINUS_CLIP)
        return d

    def cdf(self, k: FloatArray) -> FloatArray:
        """``P(ln(S_T / F) <= k) = N(-d_-) + n(d_-) w' / (2 sqrt(w))``."""
        w, w1, _ = self.derivatives(k)
        d = self._d_minus(k, w)
        normal_pdf = np.exp(-0.5 * d * d) / math.sqrt(2.0 * math.pi)
        values: FloatArray = np.clip(ndtr(-d) + normal_pdf * w1 / (2.0 * np.sqrt(w)), 0.0, 1.0)
        return values

    def density_k(self, k: FloatArray) -> FloatArray:
        """Density of log-moneyness ``p(k) = g(k) / sqrt(2 pi w) exp(-d_-^2 / 2)``."""
        w = self.total_variance(k)
        d = self._d_minus(k, w)
        density: FloatArray = (
            self.butterfly_g(k) / np.sqrt(2.0 * math.pi * w) * np.exp(-0.5 * d * d)
        )
        return density

    def min_g(self, half_width_sds: float = SSVI_CHECK_SDS) -> float:
        """Minimum of ``g`` over ``+/- half_width_sds * sqrt(theta)`` in log-moneyness."""
        reach = half_width_sds * math.sqrt(self.theta)
        return float(np.min(self.butterfly_g(np.linspace(-reach, reach, SSVI_CHECK_POINTS))))

    def rescaled(self, ratio: float) -> SsviParams:
        """The slice carried to ``ratio`` times its maturity at fixed ``z``.

        ``theta -> ratio theta`` and ``psi -> min(psi ratio^(1 - gamma), psi_max)`` with
        ``gamma = 1/2``: ``w_t(k) = ratio w(k / sqrt(ratio))`` unless the cap binds.
        """
        theta = ratio * self.theta
        psi = min(self.psi * ratio ** (1.0 - SSVI_GAMMA), ssvi_psi_max(theta, self.rho))
        return SsviParams(theta, self.rho, psi)


def ssvi_calendar_compatible(early: SsviParams, late: SsviParams) -> bool:
    """Both conditions under which linear interpolation of two slices is trusted.

    ``|rho2 psi2 - rho1 psi1| <= psi2 - psi1`` (Corbetta et al. 2019 §2.2) and
    ``psi2 <= psi1 theta2 / theta1`` (numerical evidence, see the research notes);
    together they imply ``theta2 >= theta1``.
    """
    return (
        abs(late.rho * late.psi - early.rho * early.psi) <= late.psi - early.psi
        and late.psi * early.theta <= early.psi * late.theta
    )


def interpolate_ssvi(early: SsviParams, late: SsviParams, weight: float) -> SsviParams:
    """SSVI parameters a fraction ``weight`` of the way from ``early`` to ``late`` in time.

    Interpolates ``theta``, ``psi`` and ``rho psi`` linearly (Corbetta et al. 2019
    §5.1), with ``psi`` capped at ``psi_max``. Defined only for calendar-compatible
    pairs (:func:`ssvi_calendar_compatible`); any other pair raises ``ValueError``
    because no SSVI parameter path between them is known to be free of calendar
    arbitrage -- :meth:`VolSurface.ssvi_at` sends such horizons to the fixed-``z``
    total-variance interpolation instead.
    """
    if not ssvi_calendar_compatible(early, late):
        raise ValueError("SSVI slices are not calendar-compatible; interpolate at fixed z")
    theta = (1.0 - weight) * early.theta + weight * late.theta
    psi = (1.0 - weight) * early.psi + weight * late.psi
    rho = ((1.0 - weight) * early.rho * early.psi + weight * late.rho * late.psi) / psi
    return SsviParams(theta, rho, min(psi, ssvi_psi_max(theta, rho)))


@dataclass(frozen=True, slots=True)
class SsviSlice:
    """An accepted ATM-anchored SSVI fit for one expiry."""

    expiry_ts: int
    t_years: float
    forward: float
    theta: float
    rho: float
    psi: float
    n_quotes: int
    rmse_vol: float
    """Unweighted RMSE of fitted against market implied volatility (decimal)."""
    k_star: float
    theta_star: float
    """Market ATM anchor ``(k*, theta*)``; ``theta = theta* - rho psi k*``."""

    def __post_init__(self) -> None:
        if max(self.params.wing_slopes()) >= LEE_MOMENT_BOUND:
            raise ValueError("SSVI wing slope breaches Lee's moment bound")

    @property
    def params(self) -> SsviParams:
        return SsviParams(self.theta, self.rho, self.psi)

    @property
    def scale_vol(self) -> float:
        """Model ATM volatility ``sqrt(theta / T)``."""
        return math.sqrt(self.theta / self.t_years)

    @property
    def atm_vol(self) -> float:
        return self.scale_vol

    def variance_at_z(self, z: FloatArray, max_slope: float = math.inf) -> FloatArray:
        """Annualised variance at this slice's own standardised moneyness ``z``.

        Lets a quadratic neighbour interpolate total variance at fixed ``z``;
        ``max_slope`` is unused because SSVI wings already respect Lee's bound.
        """
        k = z * (self.scale_vol * math.sqrt(self.t_years))
        variance = self.params.total_variance(k) / self.t_years
        clipped: FloatArray = np.clip(variance, VOL_FLOOR**2, VOL_CAP**2)
        return clipped

    def vol_at_z(self, z: FloatArray, max_slope: float = math.inf) -> FloatArray:
        vol: FloatArray = np.sqrt(self.variance_at_z(z, max_slope))
        return vol


def _atm_anchor(
    nearest: Sequence[OptionQuote], forward: float, t_years: float
) -> tuple[float, float]:
    """``(k*, theta*)`` from the two quotes nearest the forward.

    Linear in total variance to ``k = 0`` when they straddle (or sit at) the
    forward; otherwise the nearer quote itself.
    """
    points = [(math.log(quote.strike / forward), quote.mark_iv**2 * t_years) for quote in nearest]
    if len(points) == 1:
        return points[0]
    (k1, w1), (k2, w2) = points[0], points[1]
    if k1 == k2:
        return k1, 0.5 * (w1 + w2)
    if k1 * k2 <= 0.0:
        return 0.0, w1 + (w2 - w1) * (-k1) / (k2 - k1)
    return k1, w1


def fit_ssvi_slice(quotes: Sequence[OptionQuote], now: float) -> SsviSlice | None:
    """ATM-anchored SSVI fit of one expiry; ``None`` if too thin or not accepted.

    Same OTM marks and ``|z| <= 4`` filter as :func:`fit_smile_slice`. Solves
    ``min_{rho, u} sum_i exp(-z_i^2 / 8) (sqrt(w(k_i) / T) - iv_i)^2`` by bounded
    trust-region reflective least squares with ``psi = u psi_max``. Accepted only
    if the solver converged, the IV RMSE is at most ``SSVI_MAX_RMSE_VOL`` and
    ``min g >= 0`` on ``+/- 30 sqrt(theta)``.
    """
    prepared = _otm_quotes(quotes, now)
    if prepared is None:
        return None
    expiry_ts, t_years, forward, otm = prepared
    nearest = sorted(otm, key=lambda quote: abs(math.log(quote.strike / forward)))[:2]
    scale_vol = float(np.mean([quote.mark_iv for quote in nearest]))
    scale = max(scale_vol, VOL_FLOOR) * math.sqrt(t_years)
    k_all = np.array([math.log(quote.strike / forward) for quote in otm])
    iv_all = np.array([quote.mark_iv for quote in otm])
    keep = np.abs(k_all / scale) <= MAX_ABS_Z
    k, iv = k_all[keep], iv_all[keep]
    z = k / scale
    if k.size < SSVI_MIN_QUOTES or float(np.ptp(z)) < 0.5:
        return None
    k_star, theta_star = _atm_anchor(nearest, forward, t_years)
    if theta_star <= 0.0:
        return None
    root_w = np.sqrt(np.exp(-0.5 * (z / 2.0) ** 2))

    def params_of(x: FloatArray) -> SsviParams:
        rho, u = float(x[0]), float(x[1])
        psi = u * _anchored_psi_max(theta_star, k_star, rho)
        return SsviParams(theta_star - rho * psi * k_star, rho, psi)

    def residuals(x: FloatArray) -> FloatArray:
        model_iv = np.sqrt(params_of(x).total_variance(k) / t_years)
        weighted: FloatArray = root_w * (model_iv - iv)
        return weighted

    # Start the skew on the side the marks lean: put skew -> negative rho.
    lean = float(np.polyfit(k, iv, 1, w=root_w)[0])
    x0 = np.array([-0.4 if lean < 0.0 else 0.4, 0.5])
    lower, upper = SSVI_U_BOUNDS
    result = least_squares(
        residuals,
        x0,
        bounds=([-SSVI_RHO_BOUND, lower], [SSVI_RHO_BOUND, upper]),
        method="trf",
    )
    if not result.success:
        return None
    params = params_of(np.asarray(result.x, dtype=np.float64))
    rmse = float(np.sqrt(np.mean((np.sqrt(params.total_variance(k) / t_years) - iv) ** 2)))
    if (
        rmse > SSVI_MAX_RMSE_VOL
        or not params.satisfies_butterfly_conditions()
        or params.min_g() < 0.0
    ):
        return None
    return SsviSlice(
        expiry_ts=expiry_ts,
        t_years=t_years,
        forward=forward,
        theta=params.theta,
        rho=params.rho,
        psi=params.psi,
        n_quotes=int(k.size),
        rmse_vol=rmse,
        k_star=k_star,
        theta_star=theta_star,
    )


AnySlice: TypeAlias = SmileSlice | SsviSlice


@dataclass(frozen=True, slots=True)
class VolSurface:
    """Smile slices ordered by time to expiry."""

    slices: tuple[AnySlice, ...]

    @classmethod
    def from_chain(
        cls,
        chain: Sequence[OptionQuote],
        now: float,
        min_seconds_to_expiry: float = 1800.0,
        model: SmileModel = "quadratic",
    ) -> VolSurface | None:
        """Fit every expiry at least ``min_seconds_to_expiry`` away.

        ``model="ssvi"`` uses :func:`fit_ssvi_slice` where it is accepted and the
        quadratic :func:`fit_smile_slice` elsewhere; the default is the quadratic.
        """
        by_expiry: dict[int, list[OptionQuote]] = defaultdict(list)
        for quote in chain:
            if quote.expiry_ts - now >= min_seconds_to_expiry:
                by_expiry[quote.expiry_ts].append(quote)
        fitted: list[AnySlice | None] = []
        for group in by_expiry.values():
            ssvi = fit_ssvi_slice(group, now) if model == "ssvi" else None
            fitted.append(ssvi if ssvi is not None else fit_smile_slice(group, now))
        slices = sorted((s for s in fitted if s is not None), key=lambda s: s.t_years)
        return cls(tuple(slices)) if slices else None

    def ssvi_at(self, t_years: float) -> SsviParams | None:
        """SSVI parameters at ``t_years``, or ``None`` for the fixed-``z`` path.

        ``None`` unless every slice bracketing ``t_years`` is SSVI and, between two
        slices, the pair is calendar-compatible.
        """
        near, far, weight = self._bracket(t_years)
        if near is far:
            if not isinstance(near, SsviSlice):
                return None
            return near.params.rescaled(t_years / near.t_years)
        if not (isinstance(near, SsviSlice) and isinstance(far, SsviSlice)):
            return None
        if not ssvi_calendar_compatible(near.params, far.params):
            return None
        return interpolate_ssvi(near.params, far.params, weight)

    def model_at(self, t_years: float) -> SmileModel:
        """Which smile model prices horizon ``t_years``.

        ``"quadratic"`` means the numeric Breeden-Litzenberger path on the fixed-``z``
        surface, which also serves SSVI slices bracketing a calendar-incompatible pair.
        """
        return "ssvi" if self.ssvi_at(t_years) is not None else "quadratic"

    def _bracket(self, t_years: float) -> tuple[AnySlice, AnySlice, float]:
        """Neighbouring slices and the interpolation weight of the later one."""
        first, last = self.slices[0], self.slices[-1]
        if t_years <= first.t_years:
            return first, first, 0.0
        if t_years >= last.t_years:
            return last, last, 0.0
        for near, far in zip(self.slices, self.slices[1:], strict=False):
            if near.t_years <= t_years <= far.t_years:
                return near, far, (t_years - near.t_years) / (far.t_years - near.t_years)
        return last, last, 0.0

    def scale_vol(self, t_years: float) -> float:
        """ATM volatility at ``t_years`` by total-variance interpolation."""
        near, far, weight = self._bracket(t_years)
        if near is far:
            return near.scale_vol
        total_variance = (1.0 - weight) * near.scale_vol**2 * near.t_years + (
            weight * far.scale_vol**2 * far.t_years
        )
        return math.sqrt(total_variance / t_years)

    def forward(self, spot: float, t_years: float, usd_to_quote: float = 1.0) -> float:
        """Forward at ``t_years`` implied by the nearest slice's basis to spot.

        Deribit forwards are in USD; ``usd_to_quote`` re-expresses them in the
        currency ``spot`` is quoted in (``1 / usdt_usd`` for USDT), so the carry
        is not contaminated by the USDT/USD basis.
        """
        near, _, _ = self._bracket(t_years)
        if near.t_years <= 0.0 or spot <= 0.0 or usd_to_quote <= 0.0:
            return spot
        annual_basis = math.log(near.forward * usd_to_quote / spot) / near.t_years
        return spot * math.exp(float(np.clip(annual_basis, -1.0, 1.0)) * t_years)

    def vol(self, strikes: FloatArray, forward: float, t_years: float) -> FloatArray:
        """Implied volatility for arbitrary strikes at horizon ``t_years``."""
        params = self.ssvi_at(t_years)
        if params is not None:
            ssvi_vol: FloatArray = np.sqrt(
                params.total_variance(np.log(strikes / forward)) / t_years
            )
            return ssvi_vol
        near, far, weight = self._bracket(t_years)
        scale_vol = max(self.scale_vol(t_years), VOL_FLOOR)
        root_t = math.sqrt(t_years)
        z = np.log(strikes / forward) / (scale_vol * root_t)
        # dw/dk = (d sigma^2 / dz) * sqrt(T) / sigma_atm, so Lee's bound on dw/dk
        # becomes this bound on the slope of annualised variance in z.
        max_slope = LEE_SLOPE_LIMIT * scale_vol / root_t
        if near is far:
            return near.vol_at_z(z, max_slope)
        total_variance = (1.0 - weight) * near.variance_at_z(z, max_slope) * near.t_years + (
            weight * far.variance_at_z(z, max_slope) * far.t_years
        )
        vol: FloatArray = np.clip(np.sqrt(total_variance / t_years), VOL_FLOOR, VOL_CAP)
        return vol


def _call_prices(
    strikes: FloatArray, forward: float, t_years: float, surface: VolSurface, rate: float
) -> FloatArray:
    return black76_call(forward, strikes, surface.vol(strikes, forward, t_years), t_years, rate)


@dataclass(frozen=True, slots=True)
class RiskNeutralDistribution:
    """A proper probability distribution of the terminal price on a strike grid."""

    strikes: FloatArray
    density: FloatArray
    """Non-negative; integrates to one over ``strikes`` (trapezoid rule)."""
    cdf: FloatArray
    """Running integral of ``density``: non-decreasing from 0 to 1."""

    def cdf_at(self, strikes: FloatArray) -> FloatArray:
        values: FloatArray = np.interp(strikes, self.strikes, self.cdf, left=0.0, right=1.0)
        return values

    def density_at(self, strikes: FloatArray) -> FloatArray:
        values: FloatArray = np.interp(strikes, self.strikes, self.density, left=0.0, right=0.0)
        return values


def _second_derivative(values: FloatArray, points: FloatArray) -> FloatArray:
    """Three-point second derivative on a non-uniform grid; zero at both ends."""
    left = np.diff(points)[:-1]
    right = np.diff(points)[1:]
    result = np.zeros_like(values)
    result[1:-1] = 2.0 * (
        values[2:] / (right * (left + right))
        - values[1:-1] / (left * right)
        + values[:-2] / (left * (left + right))
    )
    return result


def _quadratic_raw_density(
    forward: float, t_years: float, surface: VolSurface, rate: float
) -> tuple[FloatArray, FloatArray]:
    """Strike grid and the unfloored ``e^{rT} d^2C/dK^2`` of the quadratic path."""
    discount = math.exp(rate * t_years)
    sigma_root_t = max(surface.scale_vol(t_years), VOL_FLOOR) * math.sqrt(t_years)
    limit = -math.log(DEEP_ITM_FRACTION)
    half_width = GRID_START_SIGMAS
    while True:
        reach = min(half_width * sigma_root_t, limit)
        strikes = forward * np.exp(np.linspace(-reach, reach, GRID_POINTS))
        calls = _call_prices(strikes, forward, t_years, surface, rate)
        slope = np.gradient(calls, strikes)
        tail = max(1.0 + discount * float(slope[1]), -discount * float(slope[-2]))
        if tail <= TAIL_TOLERANCE or half_width >= GRID_MAX_SIGMAS or reach >= limit:
            break
        half_width *= 2.0
    raw: FloatArray = discount * _second_derivative(calls, strikes)
    return strikes, raw


def _ssvi_log_strike_grid(params: SsviParams) -> FloatArray:
    """Symmetric log-moneyness grid widened until both closed-form tails are negligible."""
    limit = -math.log(DEEP_ITM_FRACTION)
    root_theta = math.sqrt(params.theta)
    half_width = GRID_START_SIGMAS
    while True:
        reach = min(half_width * root_theta, limit)
        ends = params.cdf(np.array([-reach, reach]))
        tail = max(float(ends[0]), 1.0 - float(ends[1]))
        if tail <= TAIL_TOLERANCE or half_width >= GRID_MAX_SIGMAS or reach >= limit:
            break
        half_width *= 2.0
    grid: FloatArray = np.linspace(-reach, reach, GRID_POINTS)
    return grid


def _ssvi_distribution(forward: float, params: SsviParams) -> RiskNeutralDistribution:
    """Analytic density ``p(k) / K`` and closed-form CDF on the log-strike grid.

    Nothing is floored or renormalised: ``g >= 0`` makes ``p`` non-negative and
    the CDF monotone. A ``g`` below ``-SSVI_G_TOLERANCE`` means the parameters
    left the butterfly-free set, which is a bug, so it raises.
    """
    k = _ssvi_log_strike_grid(params)
    g = params.butterfly_g(k)
    if float(np.min(g)) < -SSVI_G_TOLERANCE:
        raise ValueError("SSVI slice violates the butterfly condition")
    strikes: FloatArray = forward * np.exp(k)
    # Rounding-level negatives only (|g| <= 1e-12); there is no arbitrage to repair.
    density: FloatArray = np.maximum(params.density_k(k), 0.0) / strikes
    cdf: FloatArray = np.maximum.accumulate(params.cdf(k))
    return RiskNeutralDistribution(strikes=strikes, density=density, cdf=cdf)


def _ssvi_cdf_at_strikes(params: SsviParams, forward: float, strikes: FloatArray) -> FloatArray:
    """Closed-form ``P(S_T <= K)`` at arbitrary strikes (0 for ``K <= 0``)."""
    positive = strikes > 0.0
    safe = np.where(positive, strikes, forward)
    k = np.clip(np.log(safe / forward), -K_CLIP, K_CLIP)
    values: FloatArray = np.where(positive, params.cdf(k), 0.0)
    return values


def floored_mass(forward: float, t_years: float, surface: VolSurface, rate: float = 0.0) -> float:
    """Negative probability mass the density repair discards, relative to the kept mass.

    For the quadratic path this is the butterfly arbitrage the ``max(., 0)`` floor
    removes before renormalising; for an SSVI horizon it is the (zero) negative
    part of the analytic density.
    """
    if t_years <= 0.0 or forward <= 0.0:
        raise ValueError("forward and time to expiry must be positive")
    params = surface.ssvi_at(t_years)
    if params is not None:
        k = _ssvi_log_strike_grid(params)
        strikes: FloatArray = forward * np.exp(k)
        raw: FloatArray = params.density_k(k) / strikes
    else:
        strikes, raw = _quadratic_raw_density(forward, t_years, surface, rate)
    negative = float(np.trapezoid(np.maximum(-raw, 0.0), strikes))
    positive = float(np.trapezoid(np.maximum(raw, 0.0), strikes))
    return negative / positive if positive > 0.0 else math.inf


def smile_diagnostics(
    forward: float, t_years: float, surface: VolSurface, rate: float = 0.0
) -> dict[str, float]:
    """Forecast telemetry for the smile that prices ``t_years``.

    ``options_ssvi`` is 1 when the closed-form SSVI path is used and 0 for the
    fixed-``z`` quadratic path; ``options_floored_mass`` is :func:`floored_mass`;
    ``options_min_g`` (SSVI only) is the minimum of the GJ butterfly function on
    ``+/- 30 sqrt(theta)``. Together they show how often a run falls back to the
    quadratic and how much butterfly arbitrage the quadratic floor removes.
    """
    params = surface.ssvi_at(t_years) if t_years > 0.0 and forward > 0.0 else None
    diagnostics = {
        "options_ssvi": 1.0 if params is not None else 0.0,
        "options_floored_mass": floored_mass(forward, t_years, surface, rate),
    }
    if params is not None:
        diagnostics["options_min_g"] = params.min_g()
    return diagnostics


def risk_neutral_distribution(
    forward: float, t_years: float, surface: VolSurface, rate: float = 0.0
) -> RiskNeutralDistribution:
    """Breeden-Litzenberger density and CDF on a dense log-strike grid.

    ``f(K) = e^{rT} d^2C/dK^2`` is evaluated from Black-76 prices on the smooth
    surface (the smile is re-evaluated at every grid strike, so the derivative
    carries the ``vega * d sigma / dK`` terms a flat-volatility formula misses),
    floored at zero and renormalised to integrate to one. The grid starts at
    +/- ``GRID_START_SIGMAS`` at-the-money standard deviations and is doubled
    while the fat wings still hold more than ``TAIL_TOLERANCE`` of the mass.

    When the surface prices ``t_years`` with SSVI the density and CDF come from
    the closed forms instead (see the module docstring); the return type and the
    grid construction are the same.
    """
    if t_years <= 0.0 or forward <= 0.0:
        raise ValueError("forward and time to expiry must be positive")
    params = surface.ssvi_at(t_years)
    if params is not None:
        return _ssvi_distribution(forward, params)
    strikes, raw = _quadratic_raw_density(forward, t_years, surface, rate)
    density = np.maximum(raw, 0.0)
    mass = float(np.trapezoid(density, strikes))
    if mass <= 0.0:
        raise ValueError("risk-neutral density has no mass on the strike grid")
    density = density / mass
    steps = 0.5 * (density[1:] + density[:-1]) * np.diff(strikes)
    cdf = np.clip(np.concatenate([[0.0], np.cumsum(steps)]), 0.0, 1.0)
    cdf[-1] = 1.0
    return RiskNeutralDistribution(strikes=strikes, density=density, cdf=cdf)


def risk_neutral_cdf(
    strikes: FloatArray, forward: float, t_years: float, surface: VolSurface, rate: float = 0.0
) -> FloatArray:
    """Risk-neutral ``P(S_T <= K)``; non-decreasing in ``K`` and within ``[0, 1]``."""
    params = surface.ssvi_at(t_years) if t_years > 0.0 and forward > 0.0 else None
    if params is not None:
        return _ssvi_cdf_at_strikes(params, forward, np.asarray(strikes, dtype=np.float64))
    return risk_neutral_distribution(forward, t_years, surface, rate).cdf_at(strikes)


def risk_neutral_density(
    strikes: FloatArray, forward: float, t_years: float, surface: VolSurface, rate: float = 0.0
) -> FloatArray:
    """Risk-neutral density ``f(K) = max(e^{rT} d^2C/dK^2, 0)``, normalised to unit mass."""
    return risk_neutral_distribution(forward, t_years, surface, rate).density_at(strikes)


def rectify_cdf(cdf: FloatArray) -> FloatArray:
    """Force a CDF sampled on increasing strikes to be monotone within ``[0, 1]``."""
    rectified: FloatArray = np.clip(np.maximum.accumulate(cdf), 0.0, 1.0)
    return rectified


def bucket_probabilities_rnd(
    lows: FloatArray,
    highs: FloatArray,
    forward: float,
    t_years: float,
    surface: VolSurface,
    rate: float = 0.0,
) -> FloatArray:
    """Risk-neutral ``P(lo < S_T <= hi)`` for every bucket, normalised to sum to one.

    Buckets may be given in any order. The distribution is built once and its
    CDF differenced at the bucket edges; at an SSVI horizon the closed-form CDF
    is evaluated at the edges directly.
    """
    params = surface.ssvi_at(t_years) if t_years > 0.0 and forward > 0.0 else None
    if params is not None:
        lows_arr = np.asarray(lows, dtype=np.float64)
        highs_arr = np.asarray(highs, dtype=np.float64)
        mass = np.maximum(
            _ssvi_cdf_at_strikes(params, forward, highs_arr)
            - _ssvi_cdf_at_strikes(params, forward, lows_arr),
            0.0,
        )
    else:
        distribution = risk_neutral_distribution(forward, t_years, surface, rate)
        mass = np.maximum(distribution.cdf_at(highs) - distribution.cdf_at(lows), 0.0)
    total = float(mass.sum())
    if total <= 0.0:
        raise ValueError("risk-neutral density has no mass inside the bucket range")
    normalised: FloatArray = mass / total
    return normalised
