"""Hawkes intensity, aggressive-flow cascades, sell-off tail asymmetry and the micro-price."""

from __future__ import annotations

import itertools
import math
from collections.abc import Callable
from dataclasses import replace

import numpy as np
import pytest

from glimpse_quant_bot.cascade import (
    SERIES_CUTOVER,
    CascadeState,
    HawkesIntensity,
    bar_hawkes,
    cascade_drift,
    cascade_skew_multiplier,
    cascade_state_from_candles,
    cascade_tail_excess,
    cascade_variance_multiplier,
    combine_variance_multipliers,
    ew_intensity,
    relaxation,
)
from glimpse_quant_bot.config import Settings
from glimpse_quant_bot.external_feeds import Candle, OrderBook
from glimpse_quant_bot.flow_toxicity import FlowSignal, ToxicityState
from glimpse_quant_bot.forecaster import (
    EnsembleForecast,
    FastInputs,
    GjrGarchFit,
    SkewStudentT,
    SlowFit,
    build_forecast,
    microstructure_cdf,
    simulate_gjr_paths,
)
from glimpse_quant_bot.types import AssetType, TopicMeta

from .conftest import NOW

SPOT = 60_000.0
HOURLY_VOL = 0.005

# ---------------------------------------------------------------------------
# Hawkes intensity
# ---------------------------------------------------------------------------


def brute_force_intensity(
    mu: float, n: float, beta: float, times: list[float], marks: list[float], t: float
) -> float:
    return mu + sum(
        n * beta * m * math.exp(-beta * (t - ti)) for ti, m in zip(times, marks, strict=True)
    )


def test_recursion_matches_brute_force_sum() -> None:
    rng = np.random.default_rng(7)
    mu, n, beta = 0.8, 0.7, 3.0
    times = np.sort(rng.uniform(0.0, 50.0, 300)).tolist()
    marks = rng.uniform(0.5, 2.0, 300).tolist()
    hawkes = HawkesIntensity(mu, n, beta)
    for i, (ti, mark) in enumerate(zip(times, marks, strict=True)):
        after = hawkes.add(ti, mark)
        expected = brute_force_intensity(mu, n, beta, times[: i + 1], marks[: i + 1], ti)
        assert after == pytest.approx(expected, rel=1e-10, abs=1e-12)
        nxt = times[i + 1] if i + 1 < len(times) else ti + 5.0
        probe = ti + float(rng.uniform(0.0, 1.0)) * (nxt - ti)
        expected = brute_force_intensity(mu, n, beta, times[: i + 1], marks[: i + 1], probe)
        assert hawkes.intensity(probe) == pytest.approx(expected, rel=1e-10, abs=1e-12)
    # A decay long enough to underflow is exactly the baseline, not NaN.
    assert hawkes.intensity(1.0e9) == mu


def test_hawkes_rejects_invalid_inputs() -> None:
    with pytest.raises(ValueError, match="branching"):
        HawkesIntensity(1.0, 1.0, 1.0)
    with pytest.raises(ValueError, match="branching"):
        HawkesIntensity(1.0, -0.1, 1.0)
    with pytest.raises(ValueError, match="beta"):
        HawkesIntensity(1.0, 0.5, 0.0)
    hawkes = HawkesIntensity(1.0, 0.5, 1.0, t=10.0)
    with pytest.raises(ValueError, match="backwards"):
        hawkes.intensity(9.0)
    with pytest.raises(ValueError, match="backwards"):
        hawkes.add(9.0)


def ogata_counts(
    mu: float, n: float, beta: float, excess0: float, horizon: float, paths: int, seed: int
) -> np.ndarray:
    """Ogata (1981) thinning from a given excess intensity at time 0."""
    rng = np.random.default_rng(seed)
    counts = np.zeros(paths)
    for p in range(paths):
        t, excess, count = 0.0, excess0, 0
        while True:
            bound = mu + excess  # intensity only decays between events
            wait = float(rng.exponential(1.0 / bound))
            t += wait
            if t > horizon:
                break
            excess *= math.exp(-beta * wait)
            if float(rng.uniform()) * bound <= mu + excess:
                count += 1
                excess += n * beta
        counts[p] = count
    return counts


def test_expected_count_matches_ogata_monte_carlo() -> None:
    mu, n, beta, horizon = 1.0, 0.5, 1.5, 2.0
    hawkes = HawkesIntensity(mu, n, beta, excess=6.0)  # an excited state: lambda_0 = 7
    counts = ogata_counts(mu, n, beta, 6.0, horizon, paths=4000, seed=11)
    standard_error = float(counts.std()) / math.sqrt(counts.size)
    expected = hawkes.expected_count(0.0, horizon)
    assert abs(float(counts.mean()) - expected) < 4.0 * standard_error
    # The excited state expects more events than the stationary rate Lambda H.
    assert expected > hawkes.stationary_intensity * horizon


def test_expected_count_is_stationary_rate_in_steady_state() -> None:
    mu, n, beta = 2.0, 0.6, 4.0
    level = mu / (1.0 - n)
    hawkes = HawkesIntensity(mu, n, beta, excess=level - mu)
    for horizon in (1.0e-9, 0.1, 1.0, 30.0):
        assert hawkes.expected_count(0.0, horizon) == pytest.approx(level * horizon, rel=1e-12)
    # A zero baseline is exact in the additive form.
    quiet = HawkesIntensity(0.0, 0.5, 2.0, excess=1.0)
    assert quiet.expected_count(0.0, 1.0e6) == pytest.approx(1.0 / (2.0 * 0.5), rel=1e-9)


def test_relaxation_limits_and_series_cutover() -> None:
    assert relaxation(0.0, 60.0) == 1.0
    assert relaxation(1.0e9, 60.0) == pytest.approx(60.0 / 1.0e9)
    assert relaxation(60.0, 60.0) == pytest.approx(1.0 - math.exp(-1.0))
    assert relaxation(5.0, 0.0) == 0.0
    assert relaxation(-5.0, 60.0) == 1.0
    below = relaxation(SERIES_CUTOVER * (1.0 - 1e-9), 1.0)
    above = relaxation(SERIES_CUTOVER * (1.0 + 1e-9), 1.0)
    assert abs(below - above) < 1e-14
    values = [relaxation(h, 60.0) for h in np.linspace(0.0, 600.0, 200)]
    assert all(0.0 < v <= 1.0 for v in values)
    assert all(b <= a for a, b in itertools.pairwise(values))


def test_ew_recursion_equals_direct_sum() -> None:
    rng = np.random.default_rng(3)
    activity = rng.exponential(10.0, 400)
    half_life = 5.0
    d = 2.0 ** (-1.0 / half_life)
    direct = (1.0 - d) * float(np.sum(d ** np.arange(activity.size - 1, -1, -1) * activity))
    assert ew_intensity(activity, half_life) == pytest.approx(direct, rel=1e-12)


def test_bar_intensity_is_a_stationary_zero_baseline_hawkes() -> None:
    for half_life in (0.2, 1.0, 5.0, 300.0):
        hawkes = bar_hawkes(half_life)
        d = 2.0 ** (-1.0 / half_life)
        assert hawkes.mu == 0.0
        assert 0.0 < hawkes.branching < 1.0
        assert math.exp(-hawkes.beta) == pytest.approx(d, rel=1e-14)
        assert hawkes.branching * hawkes.beta == pytest.approx(1.0 - d, rel=1e-14)
    # One unit event decays by d per bar.
    hawkes = bar_hawkes(5.0)
    jump = hawkes.add(0.0, 1.0)
    assert hawkes.intensity(3.0) == pytest.approx(jump * 2.0 ** (-3.0 / 5.0), rel=1e-14)


# ---------------------------------------------------------------------------
# Cascade state from 1-minute bars
# ---------------------------------------------------------------------------


def minute_bars(
    seed: int = 5, n_calm: int = 600, burst: int = 15, side: str = "sell", drop: float = 0.03
) -> list[Candle]:
    """Calm two-sided flow, then a burst of one-sided taker volume 8-15x baseline."""
    rng = np.random.default_rng(seed)
    bars: list[Candle] = []
    price = SPOT
    for i in range(n_calm + burst):
        if i < n_calm:
            volume = 10.0 * float(rng.uniform(0.8, 1.2))
            buy_share = 0.5 + float(rng.normal(0.0, 0.03))
            move = float(rng.normal(0.0, 3e-4))
        else:
            volume = 10.0 * float(rng.uniform(8.0, 15.0))
            buy_share = 0.08 if side == "sell" else 0.92
            move = (-1.0 if side == "sell" else 1.0) * drop / burst
        close = price * math.exp(move)
        bars.append(
            Candle(
                ts=int(NOW) - 60 * (n_calm + burst - i),
                open=price,
                high=max(price, close),
                low=min(price, close),
                close=close,
                volume=volume,
                taker_buy_volume=volume * buy_share,
            )
        )
        price = close
    return bars


def test_sell_cascade_is_detected() -> None:
    bars = minute_bars(side="sell")
    assert bars[-1].close == pytest.approx(SPOT * math.exp(-0.03), rel=0.01)
    state = cascade_state_from_candles(bars)
    assert state is not None
    assert state.sell_excess > 0.5
    assert state.buy_excess == 0.0
    assert state.asymmetry > 0.5
    assert state.n_bars == len(bars)
    assert cascade_variance_multiplier(state, 3600.0, 3600.0) > 1.0
    assert cascade_skew_multiplier(state, 3600.0, 3600.0, 0.10) < 1.0
    assert cascade_drift(state, 3600.0, 3600.0, 0.01, 0.1) < 0.0
    assert 0.0 < cascade_tail_excess(state, 3600.0, 3600.0) <= 1.0


def test_buy_burst_skews_right() -> None:
    state = cascade_state_from_candles(minute_bars(side="buy"))
    assert state is not None
    assert state.buy_excess > 0.5
    assert state.sell_excess == 0.0
    assert state.asymmetry < -0.5
    assert cascade_skew_multiplier(state, 3600.0, 3600.0, 0.10) > 1.0
    assert cascade_drift(state, 3600.0, 3600.0, 0.01, 0.1) > 0.0


def test_calm_market_is_neutral() -> None:
    state = cascade_state_from_candles(minute_bars(burst=0))
    assert state is not None
    assert state.sell_excess == 0.0
    assert state.buy_excess == 0.0
    assert abs(state.asymmetry) < 0.1
    assert cascade_variance_multiplier(state, 3600.0, 3600.0) == pytest.approx(1.0, abs=0.15)
    assert cascade_skew_multiplier(state, 3600.0, 3600.0, 0.10) == 1.0
    assert cascade_drift(state, 3600.0, 3600.0, 0.01, 0.25) == 0.0
    assert cascade_tail_excess(state, 3600.0, 3600.0) == 0.0


def test_cascade_state_needs_taker_data() -> None:
    assert cascade_state_from_candles(minute_bars()[:100]) is None
    no_taker = [replace(bar, taker_buy_volume=None) for bar in minute_bars()]
    assert cascade_state_from_candles(no_taker) is None
    empty = [replace(bar, volume=0.0, taker_buy_volume=0.0) for bar in minute_bars()]
    assert cascade_state_from_candles(empty) is None


def test_variance_multiplier_is_bounded_and_relaxes_with_horizon() -> None:
    hot = CascadeState(8.0, 1.0, 8.0, 0.78, 1.0, 0.0, 600, 0)
    cold = CascadeState(0.4, 0.4, 0.4, 0.0, 0.0, 0.0, 600, 0)
    neutral = CascadeState(1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 600, 0)
    tau = 3600.0
    assert cascade_variance_multiplier(hot, 0.0, tau) == 2.5
    assert cascade_variance_multiplier(cold, 0.0, tau) == 0.6
    horizons = [60.0, 3600.0, 4 * 3600.0, 30 * 3600.0, 1.0e8]
    for state in (hot, cold, neutral):
        gaps = [abs(cascade_variance_multiplier(state, h, tau) - 1.0) for h in horizons]
        assert all(b <= a + 1e-15 for a, b in itertools.pairwise(gaps))
        assert gaps[-1] < 1e-3
    assert all(cascade_variance_multiplier(neutral, h, tau) == 1.0 for h in horizons)


def regime_bars(calm_hours: int = 10, busy_hours: int = 6) -> list[Candle]:
    """Two-sided flow that steps from 10 to 30 per bar and stays there for hours."""
    total = 60 * (calm_hours + busy_hours)
    return [
        Candle(
            ts=int(NOW) - 60 * (total - i),
            open=SPOT,
            high=SPOT,
            low=SPOT,
            close=SPOT,
            volume=(10.0 if i < 60 * calm_hours else 30.0),
            taker_buy_volume=0.5 * (10.0 if i < 60 * calm_hours else 30.0),
        )
        for i in range(total)
    ]


def test_activity_baseline_is_the_last_completed_candle() -> None:
    bars = regime_bars()
    window = cascade_state_from_candles(bars)
    hourly = cascade_state_from_candles(bars, baseline_interval_seconds=3600.0)
    assert window is not None
    assert hourly is not None
    # Against the 16 h window mean (17.5) the busy regime looks 1.7x hot ...
    assert window.activity_ratio == pytest.approx(30.0 / 17.5, rel=1e-6)
    # ... but HAR's last hourly bar already saw 30 per bar: no excess left.
    assert hourly.activity_ratio == pytest.approx(1.0, rel=1e-6)
    # The one-sided ratios keep the window baseline.
    assert hourly.sell_ratio == window.sell_ratio
    assert hourly.buy_ratio == window.buy_ratio
    # A sparse last candle (under half its bars) falls back to the window mean.
    sparse = [bar for bar in bars if not int(NOW) - 3600 <= bar.ts < int(NOW) - 1700]
    sparse_state = cascade_state_from_candles(sparse, baseline_interval_seconds=3600.0)
    assert sparse_state is not None
    sparse_window = cascade_state_from_candles(sparse)
    assert sparse_window is not None
    assert sparse_state.activity_ratio == sparse_window.activity_ratio


def test_variance_multipliers_combine_continuously_and_the_floor_is_live() -> None:
    # No VPIN bump: the cascade multiplier applies as is, floor included.
    for m_cascade in (0.6, 0.8, 1.0, 1.7, 2.5):
        assert combine_variance_multipliers(m_cascade, 1.0) == m_cascade
    # Both above one: max, never a product.
    assert combine_variance_multipliers(1.7, 1.15) == 1.7
    assert combine_variance_multipliers(1.1, 1.15) == 1.15
    # Calm cascade with a VPIN bump: the bump is added to the calm level.
    assert combine_variance_multipliers(0.6, 1.15) == pytest.approx(0.75)
    # Continuous across m_cascade = 1 for any VPIN bump.
    for m_vpin in (1.0, 1.1, 1.5):
        below = combine_variance_multipliers(1.0 - 1e-12, m_vpin)
        above = combine_variance_multipliers(1.0, m_vpin)
        assert abs(below - above) < 1e-11


# ---------------------------------------------------------------------------
# Forecast integration
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def slow() -> SlowFit:
    rng = np.random.default_rng(17)
    z = rng.standard_normal(600)
    residuals = (z - z.mean()) / z.std()
    variance_pct = (100.0 * HOURLY_VOL) ** 2
    garch = GjrGarchFit(variance_pct, 0.0, 0.0, 0.0, variance_pct, residuals, 100.0)
    steps = 40
    return SlowFit(
        asset=AssetType.BTC,
        interval_seconds=3600,
        fitted_at=NOW,
        n_candles=600,
        variance_path=np.full(steps, HOURLY_VOL**2),
        bar_excess_kurtosis=3.0,
        garch=garch,
        garch_paths=simulate_gjr_paths(garch, steps, 400, 7),
        har_fallback=False,
    )


def forecast(
    topic: TopicMeta, slow: SlowFit, fast: FastInputs, settings: Settings
) -> EnsembleForecast:
    return build_forecast(topic, slow, fast, NOW, settings)


def probabilities(result: EnsembleForecast, topic: TopicMeta) -> np.ndarray:
    return np.array([result.probability(b.option_id) for b in topic.buckets])


def plain_fast(**extra: object) -> FastInputs:
    return FastInputs(SPOT, None, None, None, ("test",), NOW, **extra)  # type: ignore[arg-type]


def test_defaults_reproduce_the_forecast_without_new_inputs(
    topic: TopicMeta, slow: SlowFit, settings: Settings
) -> None:
    state = cascade_state_from_candles(minute_bars(side="sell"))
    assert state is not None
    base = forecast(topic, slow, plain_fast(), settings)
    shadow = forecast(topic, slow, plain_fast(cascade=state, micro_offset=2.0e-4), settings)
    assert np.array_equal(probabilities(base, topic), probabilities(shadow, topic))
    assert shadow.sigma == base.sigma
    assert shadow.spot == base.spot
    # Shadow mode: the state is reported but not applied.
    assert shadow.diagnostics["cascade_asymmetry"] > 0.5
    assert shadow.diagnostics["cascade_variance_multiplier"] > 1.0
    assert shadow.diagnostics["microprice_offset_bp"] == pytest.approx(2.0)
    assert "cascade_applied" not in shadow.diagnostics
    assert "microprice_applied" not in shadow.diagnostics


def test_microstructure_cdf_defaults_are_bit_identical() -> None:
    prices = SPOT * np.exp(np.linspace(-0.05, 0.05, 101))
    args = (prices, SPOT, 2e-5, 7200.0, 2.0, 3.0, 0.3, 2e-4)
    base = microstructure_cdf(*args, flow_drift=1e-4, toxicity_excess=0.4, tail_kappa=1.0)
    same = microstructure_cdf(
        *args,
        flow_drift=1e-4,
        toxicity_excess=0.4,
        tail_kappa=1.0,
        skew_multiplier=1.0,
        extra_drift=0.0,
        cascade_tail_excess=0.0,
        cascade_tail_kappa=0.0,
    )
    assert np.array_equal(base, same)
    fatter = microstructure_cdf(*args, cascade_tail_excess=1.0, cascade_tail_kappa=5.0)
    plain = microstructure_cdf(*args)
    assert fatter[0] > plain[0]


def test_skew_student_t_median_is_exact() -> None:
    for nu in (4.2, 5.0, 30.0):
        for gamma in (0.6, 0.9, 0.95, 1.0, 1.05, 1.5):
            dist = SkewStudentT(nu=nu, gamma=gamma)
            median = dist.median()
            assert float(dist.cdf(np.array([median]))[0]) == pytest.approx(0.5, abs=1e-12)
            assert math.copysign(1.0, 1.0 - gamma) * median >= 0.0
    assert SkewStudentT(nu=5.0, gamma=1.0).median() == 0.0


@pytest.mark.parametrize("funding", [None, 2.0e-4, -2.0e-4])
def test_cascade_skew_preserves_the_median_and_fattens_the_left_tail(
    funding: float | None,
) -> None:
    variance, horizon = 2.0 * HOURLY_VOL**2, 7200.0
    args = (SPOT, variance, horizon, 2.0, 3.0, None, funding)

    def cdf(prices: np.ndarray, skew: float) -> np.ndarray:
        return microstructure_cdf(prices, *args, skew_multiplier=skew)

    # Median of the unskewed density by bisection in log price.
    lo, hi = -0.05, 0.05
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if float(cdf(np.array([SPOT * math.exp(mid)]), 1.0)[0]) < 0.5:
            lo = mid
        else:
            hi = mid
    median = np.array([SPOT * math.exp(0.5 * (lo + hi))])
    sigma = math.sqrt(variance)
    far_left = np.array([SPOT * math.exp(-5.0 * sigma)])
    far_right = np.array([SPOT * math.exp(5.0 * sigma)])
    for skew in (0.85, 0.9577, 1.05):
        assert float(cdf(median, skew)[0]) == pytest.approx(0.5, abs=1e-10)
        if skew < 1.0:
            assert float(cdf(far_left, skew)[0]) > float(cdf(far_left, 1.0)[0])
            assert 1.0 - float(cdf(far_right, skew)[0]) < 1.0 - float(cdf(far_right, 1.0)[0])
        else:
            assert 1.0 - float(cdf(far_right, skew)[0]) > 1.0 - float(cdf(far_right, 1.0)[0])


def test_calm_tape_lowers_variance_when_cascades_are_on(
    topic: TopicMeta, slow: SlowFit, make_settings: Callable[..., Settings]
) -> None:
    cold = CascadeState(0.4, 0.4, 0.4, 0.0, 0.0, 0.0, 600, 0)
    fast = plain_fast(cascade=cold)
    off = forecast(topic, slow, fast, make_settings())
    on = forecast(topic, slow, fast, make_settings(enable_cascade_signals=True))
    applied = on.diagnostics["variance_multiplier"]
    assert applied == on.diagnostics["cascade_variance_multiplier"]
    assert 0.6 <= applied < 1.0
    assert on.sigma**2 == pytest.approx(off.sigma**2 * applied, rel=1e-12)


def test_sharp_btc_selloff_shifts_mass_below_spot(
    topic: TopicMeta, slow: SlowFit, make_settings: Callable[..., Settings]
) -> None:
    state = cascade_state_from_candles(minute_bars(side="sell"))
    assert state is not None
    fast = plain_fast(cascade=state)
    off = forecast(topic, slow, fast, make_settings())
    on = forecast(topic, slow, fast, make_settings(enable_cascade_signals=True))
    drift_on = forecast(
        topic,
        slow,
        fast,
        make_settings(enable_cascade_signals=True, cascade_drift_sigmas=0.1),
    )
    p_off, p_on, p_drift = (probabilities(r, topic) for r in (off, on, drift_on))
    assert on.diagnostics["cascade_applied"] == 1.0
    assert on.sigma > off.sigma
    assert drift_on.diagnostics["cascade_drift_sigmas"] < 0.0

    # Default cascade settings: variance and left skew fatten the far-left tail,
    # and it gains more than the far-right tail.
    sigma0 = off.sigma
    far_left = np.array([b.hi <= SPOT * math.exp(-3.0 * sigma0) for b in topic.buckets])
    far_right = np.array([b.lo >= SPOT * math.exp(3.0 * sigma0) for b in topic.buckets])
    assert far_left.any()
    for p in (p_on, p_drift):
        assert float(p[far_left].sum()) > float(p_off[far_left].sum())
        gain_left = float(p[far_left].sum() - p_off[far_left].sum())
        gain_right = float(p[far_right].sum() - p_off[far_right].sum())
        assert gain_left > gain_right
        assert float(p.sum()) == pytest.approx(1.0)

    # The median-preserving skew never lifts the median, so even at the default
    # (zero) drift the forecast puts strictly more mass below spot; the drift
    # channel moves more of it there.
    below = np.array([b.hi <= SPOT for b in topic.buckets])
    assert float(p_on[below].sum()) > float(p_off[below].sum())
    assert float(p_drift[below].sum()) > float(p_on[below].sum())


def test_buy_burst_shifts_mass_above_spot(
    topic: TopicMeta, slow: SlowFit, make_settings: Callable[..., Settings]
) -> None:
    state = cascade_state_from_candles(minute_bars(side="buy"))
    assert state is not None
    fast = plain_fast(cascade=state)
    settings_on = make_settings(enable_cascade_signals=True, cascade_drift_sigmas=0.1)
    off = forecast(topic, slow, fast, make_settings())
    on = forecast(topic, slow, fast, settings_on)
    p_off, p_on = probabilities(off, topic), probabilities(on, topic)
    sigma0 = off.sigma
    above = np.array([b.lo >= SPOT for b in topic.buckets])
    far_left = np.array([b.hi <= SPOT * math.exp(-3.0 * sigma0) for b in topic.buckets])
    far_right = np.array([b.lo >= SPOT * math.exp(3.0 * sigma0) for b in topic.buckets])
    assert float(p_on[above].sum()) > float(p_off[above].sum())
    gain_left = float(p_on[far_left].sum() - p_off[far_left].sum())
    gain_right = float(p_on[far_right].sum() - p_off[far_right].sum())
    assert gain_right > gain_left


def test_cascade_and_vpin_combine_by_max_not_product(
    topic: TopicMeta, slow: SlowFit, make_settings: Callable[..., Settings]
) -> None:
    state = CascadeState(3.0, 1.0, 3.0, 0.5, 0.2, 0.0, 600, 0)
    toxic = FlowSignal(ofi=None, toxicity=ToxicityState(vpin=0.9, percentile=1.0, excess=1.0))
    fast = plain_fast(flow=toxic, cascade=state)
    settings = make_settings(
        enable_cascade_signals=True, toxicity_variance_kappa=0.15, cascade_skew=0.0
    )
    result = forecast(topic, slow, fast, settings)
    horizon = topic.seconds_to_expiry(NOW)
    m_cascade = result.diagnostics["cascade_variance_multiplier"]
    assert m_cascade > 1.15
    expected = slow.variance(horizon / 3600.0) * max(m_cascade, 1.15)
    assert result.sigma**2 == pytest.approx(expected, rel=1e-12)


# ---------------------------------------------------------------------------
# Micro-price
# ---------------------------------------------------------------------------


def test_microprice_lies_inside_the_spread() -> None:
    book = OrderBook(bids=((100.0, 9.0), (99.0, 5.0)), asks=((101.0, 1.0), (102.0, 5.0)))
    assert 100.0 <= book.microprice <= 101.0
    assert book.microprice == pytest.approx((100.0 * 1.0 + 101.0 * 9.0) / 10.0)
    assert book.microprice > book.mid  # heavy bid: the next move is more likely up
    assert book.microprice_log_offset == pytest.approx(math.log(book.microprice / book.mid))
    balanced = OrderBook(bids=((100.0, 4.0),), asks=((101.0, 4.0),))
    assert balanced.microprice == pytest.approx(balanced.mid)
    assert balanced.microprice_log_offset == pytest.approx(0.0, abs=1e-15)
    empty = OrderBook(bids=((100.0, 0.0),), asks=((101.0, 0.0),))
    assert empty.microprice == empty.mid


def test_microprice_anchor_applies_only_up_to_the_horizon_cap(
    topic: TopicMeta, slow: SlowFit, make_settings: Callable[..., Settings]
) -> None:
    offset = 3.0e-4
    fast = plain_fast(micro_offset=offset)
    base = forecast(topic, slow, plain_fast(), make_settings())
    anchored = forecast(topic, slow, fast, make_settings(enable_microprice_anchor=True))
    # The density moves; the reported spot stays the observed one.
    assert anchored.spot == SPOT
    assert anchored.diagnostics["microprice_anchor"] == pytest.approx(
        SPOT * math.exp(offset), rel=1e-15
    )
    assert anchored.diagnostics["microprice_applied"] == 1.0
    assert not np.array_equal(probabilities(anchored, topic), probabilities(base, topic))
    # The topic expires in 2 h: a 1 h cap leaves the anchor unapplied.
    capped = make_settings(enable_microprice_anchor=True, microprice_max_horizon_hours=1.0)
    beyond = forecast(topic, slow, fast, capped)
    assert beyond.spot == SPOT
    assert np.array_equal(probabilities(beyond, topic), probabilities(base, topic))
