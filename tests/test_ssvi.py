"""ATM-anchored SSVI smile: butterfly freedom, closed-form CDF, fit, term structure, defaults."""

from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.special import ndtr

from glimpse_quant_bot.external_feeds import OptionQuote
from glimpse_quant_bot.options_density import (
    YEAR_SECONDS,
    SmileSlice,
    SsviParams,
    SsviSlice,
    VolSurface,
    black76_call,
    bucket_probabilities_rnd,
    fit_ssvi_slice,
    floored_mass,
    interpolate_ssvi,
    risk_neutral_cdf,
    risk_neutral_distribution,
    smile_diagnostics,
    ssvi_calendar_compatible,
    ssvi_psi_max,
)
from glimpse_quant_bot.pricing_kernel import log_moneyness_variance, physical_distribution

from .test_options_density import FORWARD, NOW, ONE_DAY, buckets, flat, make_chain

HOUR = 3600
SELL_OFF_HOURS = 4
SELL_OFF_ATM = 0.35
SELL_OFF_LEFT_Z = -3.0


def chain_from_iv(
    iv_of_strike: Callable[[float], float],
    expiry_seconds: int,
    strikes: np.ndarray,
    forward: float = FORWARD,
) -> list[OptionQuote]:
    """Calls and puts at every strike, with the implied volatility of ``iv_of_strike``."""
    return [
        OptionQuote(
            instrument=f"BTC-X-{int(strike)}-{'C' if is_call else 'P'}",
            expiry_ts=int(NOW) + expiry_seconds,
            strike=float(strike),
            is_call=is_call,
            mark_iv=iv_of_strike(float(strike)),
            forward=forward,
            open_interest=10.0,
        )
        for strike in strikes
        for is_call in (True, False)
    ]


def ssvi_chain(params: SsviParams, expiry_seconds: int) -> list[OptionQuote]:
    """A Deribit-like $500-strike chain whose marks lie exactly on an SSVI slice."""
    t_years = expiry_seconds / YEAR_SECONDS

    def iv(strike: float) -> float:
        w = params.total_variance(np.array([math.log(strike / FORWARD)]))
        return float(np.sqrt(w[0] / t_years))

    return chain_from_iv(iv, expiry_seconds, np.arange(FORWARD * 0.80, FORWARD * 1.20 + 1.0, 500.0))


def sell_off_smile(z: float) -> float:
    """Steep V-shaped put skew (+25 vol points at z = -3) on a 35% ATM, gentle call wing.

    Linear-plus-quadratic in z on the left, a different polynomial on the right: not
    a member of the SSVI family.
    """
    wing, left = 0.25, -SELL_OFF_LEFT_Z
    if z < 0.0:
        return SELL_OFF_ATM - 0.4 * wing / left * z + 0.6 * wing / left**2 * z * z
    return SELL_OFF_ATM + 0.012 * z + 0.003 * z * z


def sell_off_chain() -> tuple[list[OptionQuote], float]:
    """A 4-hour BTC chain during a sell-off, $250 strikes from z = -3 to z = +2.5."""
    seconds = SELL_OFF_HOURS * HOUR
    t_years = seconds / YEAR_SECONDS
    sd = SELL_OFF_ATM * math.sqrt(t_years)
    raw = np.arange(
        FORWARD * math.exp(SELL_OFF_LEFT_Z * sd), FORWARD * math.exp(2.5 * sd) + 1.0, 250
    )
    strikes = np.round(raw / 250.0) * 250.0

    def iv(strike: float) -> float:
        return sell_off_smile(math.log(strike / FORWARD) / sd)

    return chain_from_iv(iv, seconds, strikes), t_years


def known_params(
    t_years: float, vol: float = 0.50, rho: float = -0.30, u: float = 0.6
) -> SsviParams:
    theta = vol * vol * t_years
    return SsviParams(theta, rho, u * ssvi_psi_max(theta, rho))


def only_ssvi(surface: VolSurface | None) -> SsviSlice:
    assert surface is not None
    assert len(surface.slices) == 1
    fitted = surface.slices[0]
    assert isinstance(fitted, SsviSlice)
    return fitted


# --- (1) butterfly freedom -----------------------------------------------------


def test_fitted_slices_have_non_negative_g_on_a_dense_grid() -> None:
    chain, _ = sell_off_chain()
    synthetic = ssvi_chain(known_params(ONE_DAY / YEAR_SECONDS), ONE_DAY)
    skewed = make_chain(lambda z: 0.55 - 0.06 * z + 0.02 * z * z, ONE_DAY)
    for quotes in (chain, synthetic, skewed):
        fitted = fit_ssvi_slice(quotes, NOW)
        assert fitted is not None
        params = fitted.params
        assert params.satisfies_butterfly_conditions()
        reach = 30.0 * math.sqrt(params.theta)
        assert float(np.min(params.butterfly_g(np.linspace(-reach, reach, 20_001)))) >= 0.0
        assert params.min_g() >= 0.0


def test_sell_off_chain_quadratic_floors_mass_and_ssvi_floors_none() -> None:
    chain, t_years = sell_off_chain()
    quadratic = VolSurface.from_chain(chain, NOW)
    ssvi = VolSurface.from_chain(chain, NOW, model="ssvi")
    assert quadratic is not None
    assert ssvi is not None
    assert isinstance(quadratic.slices[0], SmileSlice)
    fitted = only_ssvi(ssvi)
    assert fitted.rho < 0.0  # put skew
    assert fitted.rmse_vol < 0.03
    # The quadratic's linear wing breaches g >= 0 at the junction; the repair throws mass away.
    assert floored_mass(FORWARD, t_years, quadratic) > 1.0e-4
    assert floored_mass(FORWARD, t_years, ssvi) == 0.0
    distribution = risk_neutral_distribution(FORWARD, t_years, ssvi)
    assert float(np.min(distribution.density)) >= 0.0


# --- (2) closed-form CDF -------------------------------------------------------


def test_closed_form_cdf_matches_breeden_litzenberger_on_black76_prices() -> None:
    t_years = ONE_DAY / YEAR_SECONDS
    params = known_params(t_years, rho=-0.5, u=0.9)
    sd = math.sqrt(params.theta)
    strikes = FORWARD * np.exp(np.linspace(-6.0 * sd, 6.0 * sd, 241))
    h = 1.0

    def calls(at: np.ndarray) -> np.ndarray:
        vol = np.sqrt(params.total_variance(np.log(at / FORWARD)) / t_years)
        return black76_call(FORWARD, at, vol, t_years)

    numeric = 1.0 + (calls(strikes + h) - calls(strikes - h)) / (2.0 * h)
    closed = params.cdf(np.log(strikes / FORWARD))
    assert float(np.max(np.abs(closed - numeric))) < 1.0e-6

    wide = np.linspace(-40.0 * sd, 40.0 * sd, 40_001)
    cdf = params.cdf(wide)
    assert float(np.min(cdf)) >= 0.0
    assert float(np.max(cdf)) <= 1.0
    assert float(np.min(np.diff(cdf))) >= -1e-15  # exactly monotone up to rounding near 1


def test_closed_form_cdf_is_the_integral_of_the_density() -> None:
    params = known_params(ONE_DAY / YEAR_SECONDS, rho=-0.7, u=0.95)
    sd = math.sqrt(params.theta)

    def density(k: float) -> float:
        return float(params.density_k(np.array([k]))[0])

    for lo, hi in ((-30.0, -5.0), (-5.0, 0.0), (0.0, 5.0), (5.0, 30.0)):
        integral, _ = quad(density, lo * sd, hi * sd, epsabs=1e-14, epsrel=1e-12, limit=200)
        ends = params.cdf(np.array([lo * sd, hi * sd]))
        assert integral == pytest.approx(float(ends[1] - ends[0]), abs=1e-12)


# --- (3) normalisation and the martingale ---------------------------------------


@pytest.mark.parametrize("rho", [-0.3, -0.2, 0.0])
def test_density_integrates_to_one_within_thirty_standard_deviations(rho: float) -> None:
    params = known_params(ONE_DAY / YEAR_SECONDS, rho=rho, u=0.8)
    assert params.theta < 0.005  # CDF(-30 sd) < 1e-8 needs a short expiry
    sd = math.sqrt(params.theta)
    ends = params.cdf(np.array([-30.0 * sd, 30.0 * sd]))
    assert float(ends[0]) < 1.0e-8
    assert float(ends[1]) == pytest.approx(1.0, abs=1.0e-9)
    integral, _ = quad(
        lambda k: float(params.density_k(np.array([k]))[0]),
        -30.0 * sd,
        30.0 * sd,
        points=[0.0],
        epsabs=1e-13,
        limit=400,
    )
    assert integral == pytest.approx(1.0, abs=1.0e-8)


@pytest.mark.parametrize("rho", [-0.9, -0.3, 0.0, 0.4])
def test_density_has_unit_mass_and_the_forward_as_its_mean(rho: float) -> None:
    params = known_params(ONE_DAY / YEAR_SECONDS, rho=rho, u=0.95)

    def moment(power: float) -> float:
        value, _ = quad(
            lambda k: math.exp(power * k) * float(params.density_k(np.array([k]))[0]),
            -2.0,
            2.0,
            points=[0.0],
            epsabs=1e-13,
            limit=400,
        )
        return float(value)

    assert moment(0.0) == pytest.approx(1.0, abs=1.0e-8)
    assert moment(1.0) == pytest.approx(1.0, abs=1.0e-7)  # E[S_T / F] = 1


def test_ssvi_distribution_on_the_strike_grid_is_proper() -> None:
    chain, t_years = sell_off_chain()
    surface = VolSurface.from_chain(chain, NOW, model="ssvi")
    assert surface is not None
    distribution = risk_neutral_distribution(FORWARD, t_years, surface)
    assert float(np.trapezoid(distribution.density, distribution.strikes)) == pytest.approx(
        1.0, abs=1.0e-6
    )
    assert float(np.min(np.diff(distribution.cdf))) >= 0.0
    assert float(distribution.cdf[0]) < 1.0e-10
    assert float(distribution.cdf[-1]) == pytest.approx(1.0, abs=1.0e-10)
    lows, highs = buckets()
    probabilities = bucket_probabilities_rnd(lows, highs, FORWARD, t_years, surface)
    assert float(np.min(probabilities)) >= 0.0
    assert float(probabilities.sum()) == pytest.approx(1.0, abs=1e-12)
    # The pricing kernel consumes the analytic Q unchanged.
    q_var = log_moneyness_variance(distribution, FORWARD)
    physical, fit = physical_distribution(distribution, FORWARD, q_var / 1.5, blend=1.0)
    assert fit.active
    assert float(np.min(np.diff(physical.cdf))) >= -1e-15


def test_flat_market_reproduces_lognormal_buckets() -> None:
    vol, t_years = 0.50, 0.5 / 365.0
    surface = VolSurface.from_chain(make_chain(flat(vol), ONE_DAY), NOW, model="ssvi")
    assert surface is not None
    assert surface.model_at(t_years) == "ssvi"
    lows, highs = buckets()
    probabilities = bucket_probabilities_rnd(lows, highs, FORWARD, t_years, surface)
    sigma = vol * math.sqrt(t_years)

    def cdf(strikes: np.ndarray) -> np.ndarray:
        return np.asarray(ndtr((np.log(strikes / FORWARD) + 0.5 * sigma**2) / sigma))

    exact = cdf(highs) - cdf(lows)
    exact = exact / exact.sum()
    assert float(np.abs(probabilities - exact).max()) < 2e-5


# --- (4) parameter recovery ------------------------------------------------------


def test_known_ssvi_is_recovered_from_a_synthetic_chain() -> None:
    t_years = ONE_DAY / YEAR_SECONDS
    truth = known_params(t_years, vol=0.55, rho=-0.35, u=0.7)
    fitted = fit_ssvi_slice(ssvi_chain(truth, ONE_DAY), NOW)
    assert fitted is not None
    assert fitted.theta == pytest.approx(truth.theta, rel=1e-4)
    assert fitted.rho == pytest.approx(truth.rho, abs=1e-4)
    assert fitted.psi == pytest.approx(truth.psi, rel=1e-4)
    assert fitted.rmse_vol < 1e-4
    # The ATM anchor reproduces the market ATM implied volatility.
    assert abs(fitted.atm_vol - 0.55) < 0.002


def test_atm_anchor_interpolates_when_no_strike_sits_at_the_forward() -> None:
    t_years = ONE_DAY / YEAR_SECONDS
    truth = known_params(t_years, vol=0.45, rho=-0.25, u=0.5)
    forward = FORWARD + 180.0

    def iv(strike: float) -> float:
        w = truth.total_variance(np.array([math.log(strike / forward)]))
        return float(np.sqrt(w[0] / t_years))

    strikes = np.arange(FORWARD * 0.80, FORWARD * 1.20 + 1.0, 500.0)
    fitted = fit_ssvi_slice(chain_from_iv(iv, ONE_DAY, strikes, forward), NOW)
    assert fitted is not None
    assert fitted.k_star == 0.0
    assert abs(fitted.atm_vol - 0.45) < 0.002
    assert fitted.rho == pytest.approx(truth.rho, abs=0.02)


# --- (5) Lee's moment bound --------------------------------------------------------


def test_wing_slopes_respect_lee_bound() -> None:
    chain, _ = sell_off_chain()
    fitted = fit_ssvi_slice(chain, NOW)
    assert fitted is not None
    assert max(fitted.params.wing_slopes()) < 2.0
    # Even at the largest admissible psi on a huge theta, condition 1 keeps slopes below 2.
    for rho in (-0.95, -0.5, 0.0, 0.7):
        extreme = SsviParams(10.0, rho, ssvi_psi_max(10.0, rho))
        assert extreme.satisfies_butterfly_conditions()
        assert max(extreme.wing_slopes()) < 2.0
        k = np.array([-1.0e6, 1.0e6])
        _, slope, _ = extreme.derivatives(k)
        assert float(-slope[0]) == pytest.approx(extreme.wing_slopes()[0], rel=1e-5)
        assert float(slope[1]) == pytest.approx(extreme.wing_slopes()[1], rel=1e-5)
    with pytest.raises(ValueError, match="Lee"):
        SsviSlice(ONE_DAY, 1.0, FORWARD, 10.0, -0.5, 3.0, 9, 0.0, 0.0, 10.0)


# --- (6) calendar consistency -------------------------------------------------------


def test_interpolated_theta_and_total_variance_are_non_decreasing_in_time() -> None:
    early = known_params(ONE_DAY / YEAR_SECONDS, vol=0.60, rho=-0.30, u=0.6)
    late = known_params(3 * ONE_DAY / YEAR_SECONDS, vol=0.55, rho=-0.25, u=0.6)
    chain = ssvi_chain(early, ONE_DAY) + ssvi_chain(late, 3 * ONE_DAY)
    surface = VolSurface.from_chain(chain, NOW, model="ssvi")
    assert surface is not None
    assert all(isinstance(s, SsviSlice) for s in surface.slices)
    times = np.linspace(0.05, 5.0, 300) * ONE_DAY / YEAR_SECONDS
    resolved = [surface.ssvi_at(float(t)) for t in times]
    assert all(params is not None for params in resolved)
    thetas = np.array([params.theta for params in resolved if params is not None])
    assert float(np.min(np.diff(thetas))) >= 0.0
    k = np.linspace(-0.3, 0.3, 121)
    variances = np.array([params.total_variance(k) for params in resolved if params is not None])
    assert float(np.min(np.diff(variances, axis=0))) >= -1e-15
    for params in resolved:
        assert params is not None
        assert params.satisfies_butterfly_conditions()


def slice_of(params: SsviParams, days: float) -> SsviSlice:
    """An accepted SSVI slice with the given parameters, expiring in ``days``."""
    return SsviSlice(
        expiry_ts=int(NOW + days * ONE_DAY),
        t_years=days * ONE_DAY / YEAR_SECONDS,
        forward=FORWARD,
        theta=params.theta,
        rho=params.rho,
        psi=params.psi,
        n_quotes=20,
        rmse_vol=0.0,
        k_star=0.0,
        theta_star=params.theta,
    )


def sell_off_pair() -> tuple[SsviParams, SsviParams]:
    """Front expiry spiking in a sell-off: 1 d at 80% ATM, steep skew; 3 d at 55%, flatter."""
    t1, t2 = ONE_DAY / YEAR_SECONDS, 3 * ONE_DAY / YEAR_SECONDS
    theta1, theta2 = 0.80**2 * t1, 0.55**2 * t2
    return (
        SsviParams(theta1, -0.45, 1.3 * math.sqrt(theta1)),
        SsviParams(theta2, -0.25, 0.9 * math.sqrt(theta2)),
    )


def test_calendar_compatible_pair_interpolates_ssvi_parameters() -> None:
    early = SsviParams(0.001, -0.2, 0.03)
    compatible_late = SsviParams(0.003, -0.2, 0.03 * math.sqrt(3.0))
    assert ssvi_calendar_compatible(early, compatible_late)
    middle = interpolate_ssvi(early, compatible_late, 0.5)
    assert middle.theta == pytest.approx(0.002)
    assert middle.rho == pytest.approx(-0.2)


@pytest.mark.parametrize(
    "pair",
    [
        (SsviParams(0.001, -0.2, 0.03), SsviParams(0.003, -0.8, 0.031)),
        sell_off_pair(),
    ],
)
def test_calendar_incompatible_pair_is_continuous_in_time(
    pair: tuple[SsviParams, SsviParams],
) -> None:
    early, late = pair
    assert not ssvi_calendar_compatible(early, late)
    with pytest.raises(ValueError, match="calendar-compatible"):
        interpolate_ssvi(early, late, 0.5)
    first, second = slice_of(early, 1.0), slice_of(late, 3.0)
    surface = VolSurface((first, second))
    t1, t2 = first.t_years, second.t_years
    times = np.linspace(t1, t2, 2001)  # includes the weight-0.5 point exactly
    interior = times[1:-1]
    assert all(surface.ssvi_at(float(t)) is None for t in interior)
    assert all(surface.model_at(float(t)) == "quadratic" for t in interior)

    # The endpoints reproduce each slice's own SSVI total variance.
    k = np.linspace(-4.0, 4.0, 161) * math.sqrt(early.theta)
    strikes = FORWARD * np.exp(k)
    for fitted in (first, second):
        w_end = surface.vol(strikes, FORWARD, fitted.t_years) ** 2 * fitted.t_years
        assert np.allclose(w_end, fitted.params.total_variance(k), rtol=1e-12, atol=0.0)

    # No jump anywhere, in particular across weight 0.5.
    w = np.array([surface.vol(strikes, FORWARD, float(t)) ** 2 * t for t in times])
    span = float(np.max(np.abs(w[-1] - w[0])))
    assert float(np.max(np.abs(np.diff(w, axis=0)))) < 1e-3 * span
    middle = 0.5 * (t1 + t2)
    after = middle + 1e-9 * (t2 - t1)
    w_mid = surface.vol(strikes, FORWARD, middle) ** 2 * middle
    w_after = surface.vol(strikes, FORWARD, after) ** 2 * after
    assert float(np.max(np.abs(w_after - w_mid))) < 1e-10
    lows = np.arange(FORWARD - 5_000.0, FORWARD + 5_000.0, 500.0)
    highs = lows + 500.0
    p_mid = bucket_probabilities_rnd(lows, highs, FORWARD, middle, surface)
    p_after = bucket_probabilities_rnd(lows, highs, FORWARD, after, surface)
    assert float(np.max(np.abs(p_after - p_mid))) < 1e-6
    cdf = risk_neutral_cdf(np.linspace(40_000.0, 90_000.0, 501), FORWARD, middle, surface)
    assert float(np.min(np.diff(cdf))) >= -1e-6

    # At fixed standardised moneyness z, total variance is linear in the weight, so it
    # is non-decreasing in t wherever the two quoted slices are ordered at that z
    # (where they are crossed, the quotes themselves carry the calendar arbitrage).
    z = np.linspace(-4.0, 4.0, 161)

    def w_at_z(t: float) -> np.ndarray:
        at_z = FORWARD * np.exp(z * surface.scale_vol(t) * math.sqrt(t))
        return surface.vol(at_z, FORWARD, t) ** 2 * t

    w_z = np.array([w_at_z(float(t)) for t in times])
    ordered = second.variance_at_z(z) * t2 >= first.variance_at_z(z) * t1
    assert bool(np.any(ordered))
    assert float(np.min(np.diff(w_z[:, ordered], axis=0))) >= -1e-15


def test_short_end_is_the_fixed_z_rescaling_of_the_first_slice() -> None:
    t1 = ONE_DAY / YEAR_SECONDS
    first = known_params(t1, rho=-0.3, u=0.6)
    surface = VolSurface.from_chain(ssvi_chain(first, ONE_DAY), NOW, model="ssvi")
    fitted = only_ssvi(surface)
    assert surface is not None
    ratio = 0.25
    short = surface.ssvi_at(ratio * t1)
    assert short is not None
    k = np.linspace(-0.05, 0.05, 11)
    expected = ratio * fitted.params.total_variance(k / math.sqrt(ratio))
    assert np.allclose(short.total_variance(k), expected, rtol=1e-12, atol=0.0)


# --- (7) fallbacks -----------------------------------------------------------------


def test_thin_chain_falls_back_to_the_quadratic() -> None:
    strikes = np.array([63_500.0, 64_500.0, 65_500.0, 66_500.0])  # four OTM marks
    chain = chain_from_iv(
        lambda strike: 0.5 + 0.1 * abs(math.log(strike / FORWARD)), ONE_DAY, strikes
    )
    surface = VolSurface.from_chain(chain, NOW, model="ssvi")
    assert surface is not None
    assert isinstance(surface.slices[0], SmileSlice)
    assert surface.model_at(0.5 / 365.0) == "quadratic"
    assert fit_ssvi_slice(chain, NOW) is None


def test_mixed_surface_uses_the_quadratic_path_where_a_neighbour_is_quadratic() -> None:
    strikes = np.array([63_500.0, 64_500.0, 65_500.0, 66_500.0])
    thin = chain_from_iv(lambda _strike: 0.6, 3 * ONE_DAY, strikes)
    full = ssvi_chain(known_params(ONE_DAY / YEAR_SECONDS), ONE_DAY)
    surface = VolSurface.from_chain(full + thin, NOW, model="ssvi")
    assert surface is not None
    assert [type(s) for s in surface.slices] == [SsviSlice, SmileSlice]
    assert surface.model_at(0.5 / 365.0) == "ssvi"
    assert surface.model_at(2.0 / 365.0) == "quadratic"
    assert surface.model_at(4.0 / 365.0) == "quadratic"
    lows, highs = buckets()
    for t_years in (0.5 / 365.0, 2.0 / 365.0, 4.0 / 365.0):
        probabilities = bucket_probabilities_rnd(lows, highs, FORWARD, t_years, surface)
        assert float(probabilities.sum()) == pytest.approx(1.0, abs=1e-12)
        cdf = risk_neutral_cdf(np.linspace(40_000.0, 90_000.0, 501), FORWARD, t_years, surface)
        assert float(np.min(np.diff(cdf))) >= -1e-6


# --- (8) defaults are unchanged -------------------------------------------------------


def test_default_model_is_the_unchanged_quadratic() -> None:
    chain = make_chain(lambda z: 0.55 - 0.04 * z + 0.015 * z * z, ONE_DAY) + make_chain(
        lambda z: 0.50 - 0.03 * z + 0.01 * z * z, 3 * ONE_DAY
    )
    default = VolSurface.from_chain(chain, NOW)
    explicit = VolSurface.from_chain(chain, NOW, model="quadratic")
    assert default is not None
    assert explicit is not None
    assert all(isinstance(s, SmileSlice) for s in default.slices)
    assert default == explicit
    lows, highs = buckets()
    golden = {
        0.5 / 365.0: (
            200,
            0.06413030181153219,
            180,
            0.001811436511452801,
            100,
            3.5863049951124033e-07,
        ),
        2.0 / 365.0: (
            201,
            0.03395226227873131,
            181,
            0.009089777840851953,
            100,
            4.866616276663047e-06,
        ),
    }
    for t_years, (i, p_i, j, p_j, m, p_m) in golden.items():
        before = bucket_probabilities_rnd(lows, highs, FORWARD, t_years, default)
        again = bucket_probabilities_rnd(lows, highs, FORWARD, t_years, explicit)
        assert np.array_equal(before, again)
        # Values recorded from the quadratic path before the SSVI option existed.
        assert float(before[i]) == pytest.approx(p_i, rel=1e-12)
        assert float(before[j]) == pytest.approx(p_j, rel=1e-12)
        assert float(before[m]) == pytest.approx(p_m, rel=1e-9)
        assert default.model_at(t_years) == "quadratic"


# --- (9) the sell-off left wing -----------------------------------------------------------


def test_sell_off_left_tail_has_no_zero_band_and_no_hump() -> None:
    chain, t_years = sell_off_chain()
    quadratic = VolSurface.from_chain(chain, NOW)
    ssvi = VolSurface.from_chain(chain, NOW, model="ssvi")
    assert quadratic is not None
    assert ssvi is not None
    left_quote = min(quote.strike for quote in chain)
    sd = SELL_OFF_ATM * math.sqrt(t_years)
    q_dist = risk_neutral_distribution(FORWARD, t_years, quadratic)
    s_dist = risk_neutral_distribution(FORWARD, t_years, ssvi)

    def band(strikes: np.ndarray) -> np.ndarray:
        z = np.log(strikes / FORWARD) / sd
        return np.asarray((z >= -12.0) & (strikes < left_quote))

    # The floored quadratic has an exact-zero band beyond the last put and a hump further out.
    q_left = q_dist.density[band(q_dist.strikes)]
    assert bool(np.any(q_left == 0.0))
    assert float(np.min(np.diff(q_left))) < 0.0
    # SSVI: strictly positive and increasing in K all the way up to the left-most quote.
    s_left = s_dist.density[band(s_dist.strikes)]
    assert float(np.min(s_left)) > 0.0
    assert float(np.min(np.diff(s_left))) > 0.0
    # $200 crash buckets below the last put: every one has mass, decaying away from spot.
    edges = np.arange(FORWARD * math.exp(-12.0 * sd), left_quote, 200.0)
    tail = np.diff(risk_neutral_cdf(edges, FORWARD, t_years, ssvi))
    assert float(np.min(tail)) > 0.0
    assert float(np.min(np.diff(tail))) > 0.0


def test_smile_diagnostics_report_the_model_floored_mass_and_min_g() -> None:
    chain, t_years = sell_off_chain()
    ssvi_surface = VolSurface.from_chain(chain, NOW, model="ssvi")
    quadratic_surface = VolSurface.from_chain(chain, NOW)
    assert ssvi_surface is not None
    assert quadratic_surface is not None
    ssvi = smile_diagnostics(FORWARD, t_years, ssvi_surface)
    assert ssvi["options_ssvi"] == 1.0
    assert ssvi["options_floored_mass"] == floored_mass(FORWARD, t_years, ssvi_surface)
    assert ssvi["options_min_g"] >= 0.0
    quadratic = smile_diagnostics(FORWARD, t_years, quadratic_surface)
    assert quadratic["options_ssvi"] == 0.0
    assert quadratic["options_floored_mass"] > 0.0
    assert "options_min_g" not in quadratic
