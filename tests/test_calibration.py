"""Online Brier weights (fixed share over sleeping experts) and temperature recalibration."""

from __future__ import annotations

import json
import math
from collections.abc import Callable
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
import numpy.typing as npt
import pytest
from scipy.stats import norm

from glimpse_quant_bot.calibration import (
    CalibrationView,
    OnlineCalibrator,
    PendingForecast,
    apply_temperature,
    brier_score,
    fit_temperature,
)
from glimpse_quant_bot.config import Settings

N = 60
EDGES = np.linspace(-6.0, 6.0, N + 1)
IDS = tuple(range(N))


def gaussian(mu: float, sd: float) -> npt.NDArray[np.float64]:
    p: npt.NDArray[np.float64] = np.diff(np.asarray(norm.cdf(EDGES, mu, sd), dtype=np.float64))
    normalised: npt.NDArray[np.float64] = p / float(p.sum())
    return normalised


def sparse(p: np.ndarray) -> dict[int, float]:
    return {i: float(v) for i, v in enumerate(p) if v > 1e-12}


def pending(components: dict[str, np.ndarray], pooled: np.ndarray) -> PendingForecast:
    return PendingForecast(
        key="BTC:hourly",
        components={k: sparse(v) for k, v in components.items()},
        pooled_raw=sparse(pooled),
        option_ids=IDS,
        end_time_utc=0,
        batch_id="hourly",
    )


def bucket_of(x: float) -> int:
    return int(np.clip(np.searchsorted(EDGES, x) - 1, 0, N - 1))


def test_brier_score_matches_the_dense_formula() -> None:
    p = gaussian(0.3, 1.0)
    y = np.zeros(N)
    y[25] = 1.0
    assert brier_score(sparse(p), 25) == pytest.approx(float(((p - y) ** 2).sum()))


def test_weights_move_to_the_better_model_but_keep_a_floor() -> None:
    rng = np.random.default_rng(0)
    # Brier gap ~0.09/round, eta=0.25: fixed share 0.005 settles near 0.87 / 0.13.
    cal = OnlineCalibrator(prior={"good": 0.5, "bad": 0.5}, share=0.005, min_resolved=5)
    for topic_id in range(150):
        good, bad = gaussian(0.0, 1.0), gaussian(2.5, 1.0)
        cal.record(topic_id, pending({"good": good, "bad": bad}, 0.5 * (good + bad)))
        cal.resolve(topic_id, bucket_of(rng.normal(0.0, 1.0)))
    view = cal.view("BTC:hourly")
    assert view.weights is not None
    assert view.weights["good"] > 0.8
    assert view.weights["bad"] >= 0.005 * 0.5 - 1e-12  # fixed share floor
    assert sum(view.weights.values()) == pytest.approx(1.0)


def test_sleeping_component_keeps_its_mass() -> None:
    cal = OnlineCalibrator(prior={"a": 1 / 3, "b": 1 / 3, "c": 1 / 3}, share=0.0, min_resolved=1)
    p = gaussian(0.0, 1.0)
    cal.record(1, pending({"a": p, "b": p, "c": p}, p))
    cal.resolve(1, 30)
    cal.record(2, pending({"a": p, "b": gaussian(3.0, 1.0)}, p))  # c is asleep
    cal.resolve(2, 30)
    view = cal.view("BTC:hourly")
    assert view.weights is not None
    assert view.weights["c"] == pytest.approx(1 / 3)
    assert view.weights["a"] > view.weights["b"]


@pytest.mark.parametrize(("forecast_sd", "direction"), [(1.5, 1), (0.7, -1)])
def test_temperature_corrects_over_and_under_dispersion(forecast_sd: float, direction: int) -> None:
    rng = np.random.default_rng(2)
    p = gaussian(0.0, forecast_sd)
    records = [(p, bucket_of(rng.normal(0.0, 1.0))) for _ in range(400)]
    tau = fit_temperature(records, discount=1.0, ridge=0.0)
    # Gaussian: p^tau rescales the sd by 1/sqrt(tau), so tau* ~ forecast_sd^2.
    assert (tau - 1.0) * direction > 0.0
    assert tau == pytest.approx(forecast_sd**2, rel=0.15)
    sharpened = apply_temperature(p, tau)
    assert sharpened.sum() == pytest.approx(1.0)
    assert apply_temperature(p, 1.0) is p


def test_view_waits_for_evidence_and_shrinks_tau() -> None:
    cal = OnlineCalibrator(prior={"m": 1.0}, min_resolved=3, shrink_n0=30.0)
    assert cal.view("BTC:hourly").weights is None
    p = gaussian(0.0, 2.0)
    for topic_id in range(3):
        cal.record(topic_id, pending({"m": p}, p))
        cal.resolve(topic_id, 30)
    view = cal.view("BTC:hourly")
    assert view.weights is not None
    assert 1.0 < view.temperature < 2.0  # 3 / 33 of the way to the fitted value


def test_unknown_winner_and_expiry_are_ignored() -> None:
    cal = OnlineCalibrator(prior={"m": 1.0})
    p = gaussian(0.0, 1.0)
    cal.record(1, pending({"m": p}, p))
    assert cal.resolve(1, 10_000) is None
    cal.record(2, pending({"m": p}, p))
    cal.expire(now=10.0**9)
    assert cal.pending == {}


def test_state_round_trips_through_json(tmp_path: Path) -> None:
    path = tmp_path / "calibration.json"
    cal = OnlineCalibrator(prior={"a": 0.5, "b": 0.5}, min_resolved=1, path=path)
    for topic_id in range(5):
        cal.record(topic_id, pending({"a": gaussian(0, 1), "b": gaussian(1, 1)}, gaussian(0, 1.5)))
        cal.resolve(topic_id, 30)
    cal.save()
    again = OnlineCalibrator(prior={"a": 0.5, "b": 0.5}, min_resolved=1, path=path)
    assert again.view("BTC:hourly") == cal.view("BTC:hourly")


def test_build_forecast_uses_learned_weights_and_temperature(
    make_settings: Callable[..., Settings],
) -> None:
    from glimpse_quant_bot.backtester import synthetic_dataset
    from glimpse_quant_bot.calibration import CalibrationView
    from glimpse_quant_bot.forecaster import FastInputs, build_forecast, fit_slow

    settings = make_settings(garch_paths=400)
    data = synthetic_dataset(seed=5, n_topics=1)
    topic = next(iter(data.topics.values())).meta
    now = float(topic.end_time_utc - 2 * 3600)
    closed = [bar for bar in data.candles[topic.asset] if bar.ts + 3600 <= now]
    slow = fit_slow(topic.asset, closed, settings, now)
    fast = FastInputs(closed[-1].close, None, None, None, ("test",), now)
    view = CalibrationView({"har_microstructure": 0.9, "gjr_garch": 0.1}, 1.3, 50)
    forecast = build_forecast(topic, slow, fast, now, settings, view)
    assert forecast.weights == pytest.approx({"har_microstructure": 0.9, "gjr_garch": 0.1})
    assert forecast.diagnostics["temperature"] == pytest.approx(1.3)
    assert sum(forecast.probabilities.values()) == pytest.approx(1.0)
    assert forecast.ambiguity == pytest.approx(settings.ambiguity_floor)


# --- the temperature is fitted on the raw pool (research doc, bug #1) ----------

KEY = "BTC:hourly"


def test_tempering_composes_multiplicatively() -> None:
    p = gaussian(0.4, 1.3)
    np.testing.assert_allclose(
        apply_temperature(apply_temperature(p, 1.4), 1.2), apply_temperature(p, 1.4 * 1.2)
    )


def reference_fit(records: list[tuple[np.ndarray, int]], discount: float, ridge: float) -> float:
    """The original per-record Newton loop, kept as an oracle for the vectorised fit."""
    n = len(records)
    decay = discount ** np.arange(n - 1, -1, -1, dtype=np.float64)
    logs = [np.log(np.maximum(p, 1.0e-6)) for p, _ in records]
    tau = 1.0
    for _ in range(30):
        grad, hess = 2.0 * ridge * (tau - 1.0), 2.0 * ridge
        for weight, log_p, (_, y) in zip(decay, logs, records, strict=True):
            q = np.exp(tau * log_p - float(np.max(tau * log_p)))
            q = q / float(q.sum())
            mean = float(q @ log_p)
            grad += weight * (-float(log_p[y]) + mean)
            hess += weight * max(float(q @ (log_p * log_p)) - mean * mean, 0.0)
        step = grad / hess
        tau = float(np.clip(tau - step, 0.5, 2.0))
        if abs(step) < 1.0e-8:
            break
    return tau


def test_vectorised_fit_matches_the_per_record_loop_with_mixed_bucket_counts() -> None:
    rng = np.random.default_rng(11)
    records: list[tuple[np.ndarray, int]] = []
    for i in range(90):
        size = (40, 60, 75)[i % 3]
        edges = np.linspace(-6.0, 6.0, size + 1)
        p = np.diff(norm.cdf(edges, 0.0, 1.4))
        p = p / p.sum()
        y = int(np.clip(np.searchsorted(edges, rng.normal()) - 1, 0, size - 1))
        records.append((p, y))
    assert fit_temperature(records, 0.98, 1.0) == pytest.approx(
        reference_fit(records, 0.98, 1.0), abs=1e-9
    )


def run_calibration_loop(seed: int, *, store_tempered: bool, n_topics: int = 400) -> float:
    """Live loop: forecast = raw^tau(view); store raw (fix) or the tempered pool (old bug)."""
    rng = np.random.default_rng(seed)
    raw = gaussian(0.0, 1.3)  # over-dispersed pool; the truth is N(0, 1)
    cal = OnlineCalibrator(prior={"m": 1.0})
    for topic_id in range(n_topics):
        applied = apply_temperature(raw, cal.view(KEY).temperature)
        cal.record(topic_id, pending({"m": raw}, applied if store_tempered else raw))
        cal.resolve(topic_id, bucket_of(rng.normal(0.0, 1.0)))
    return cal.view(KEY).temperature


def offline_tau_star() -> float:
    rng = np.random.default_rng(99)
    raw = gaussian(0.0, 1.3)
    records = [(raw, bucket_of(rng.normal(0.0, 1.0))) for _ in range(6000)]
    return fit_temperature(records, discount=1.0, ridge=0.0)


def test_in_loop_temperature_converges_to_tau_star_not_its_square_root() -> None:
    tau_star = offline_tau_star()
    assert tau_star == pytest.approx(1.3**2, abs=0.1)
    seeds = range(8)  # SE(tau) ~0.14 per seed: test the mean, not one seed
    fixed = float(np.mean([run_calibration_loop(s, store_tempered=False) for s in seeds]))
    buggy = float(np.mean([run_calibration_loop(s, store_tempered=True) for s in seeds]))
    assert abs(fixed - tau_star) < 0.15
    # Regression guard: tempered storage settles near sqrt(tau*) (the old bug).
    assert abs(buggy - math.sqrt(tau_star)) < 0.12
    assert fixed - buggy > 0.15


def test_version_1_state_keeps_weights_and_drops_the_tempered_buffer(tmp_path: Path) -> None:
    path = tmp_path / "calibration.json"
    p = gaussian(0.0, 1.0)
    v1 = {
        KEY: {
            "weights": {"a": 0.7, "b": 0.3},
            "n": 250,
            "tau": 1.31,
            "brier": {"a": 0.9},
            "buffer": [{"y": 30, "n": N, "sparse": {str(i): float(v) for i, v in enumerate(p)}}]
            * 5,
        }
    }
    path.write_text(json.dumps(v1), encoding="utf-8")
    cal = OnlineCalibrator(prior={"a": 0.5, "b": 0.5}, min_resolved=20, path=path)
    view = cal.view(KEY)
    assert view.weights == pytest.approx({"a": 0.7, "b": 0.3})
    assert view.n_resolved == 250
    assert view.temperature == 1.0, "the v1 tau was fitted on tempered pools"
    assert cal.snapshot()["states"][KEY]["buffer"] == []

    # The temperature waits for min_resolved raw-pool records before it applies.
    for topic_id in range(19):
        cal.record(topic_id, pending({"a": p, "b": p}, gaussian(0.0, 1.5)))
        cal.resolve(topic_id, 30)
    assert cal.view(KEY).temperature == 1.0
    cal.record(99, pending({"a": p, "b": p}, gaussian(0.0, 1.5)))
    cal.resolve(99, 30)
    assert cal.view(KEY).temperature > 1.0


def test_saved_state_is_version_2(tmp_path: Path) -> None:
    path = tmp_path / "calibration.json"
    cal = OnlineCalibrator(prior={"m": 1.0}, min_resolved=1, path=path)
    cal.record(1, pending({"m": gaussian(0, 1)}, gaussian(0, 1.5)))
    cal.resolve(1, 30)
    cal.save()
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["version"] == 2
    assert data["states"][KEY]["tau_n"] == 1
    again = OnlineCalibrator(prior={"m": 1.0}, min_resolved=1, path=path)
    assert again.snapshot() == cal.snapshot()


def test_forecast_exposes_the_untempered_pool_for_calibration(
    make_settings: Callable[..., Settings],
) -> None:
    from glimpse_quant_bot.backtester import synthetic_dataset
    from glimpse_quant_bot.calibration import CalibrationView
    from glimpse_quant_bot.forecaster import FastInputs, build_forecast, fit_slow

    settings = make_settings(garch_paths=400)
    data = synthetic_dataset(seed=5, n_topics=1)
    topic = next(iter(data.topics.values())).meta
    now = float(topic.end_time_utc - 2 * 3600)
    closed = [bar for bar in data.candles[topic.asset] if bar.ts + 3600 <= now]
    slow = fit_slow(topic.asset, closed, settings, now)
    fast = FastInputs(closed[-1].close, None, None, None, ("test",), now)

    plain = build_forecast(topic, slow, fast, now, settings, CalibrationView(None, 1.0, 50))
    tempered = build_forecast(topic, slow, fast, now, settings, CalibrationView(None, 1.4, 50))

    ids = [bucket.option_id for bucket in topic.buckets]
    raw = np.array([tempered.untempered[i] for i in ids])
    np.testing.assert_allclose(raw, [plain.probabilities[i] for i in ids], atol=1e-12)
    np.testing.assert_allclose(
        apply_temperature(raw, 1.4), [tempered.probabilities[i] for i in ids], atol=1e-12
    )
    assert not np.allclose(raw, [tempered.probabilities[i] for i in ids])


class _RecordingCalibrator(OnlineCalibrator):
    """Applies tau = 1.4 everywhere and keeps every recorded forecast."""

    instances: ClassVar[list[_RecordingCalibrator]] = []

    def __init__(self, *args: object, **kwargs: object) -> None:
        super().__init__()
        self.recorded: list[PendingForecast] = []
        _RecordingCalibrator.instances.append(self)

    def view(self, key: str) -> CalibrationView:
        return CalibrationView(None, 1.4, 99)

    def record(self, topic_id: int, pending: PendingForecast) -> None:
        self.recorded.append(pending)
        super().record(topic_id, pending)


async def test_backtester_feeds_the_calibrator_the_untempered_pool(
    make_settings: Callable[..., Settings], monkeypatch: pytest.MonkeyPatch
) -> None:
    from glimpse_quant_bot import backtester, forecaster
    from glimpse_quant_bot.forecaster import EnsembleForecast

    _RecordingCalibrator.instances.clear()
    built: list[EnsembleForecast] = []
    real_build = forecaster.build_forecast

    def build(*args: Any, **kwargs: Any) -> EnsembleForecast:
        forecast = real_build(*args, **kwargs)
        built.append(forecast)
        return forecast

    monkeypatch.setattr(backtester, "OnlineCalibrator", _RecordingCalibrator)
    monkeypatch.setattr(backtester, "build_forecast", build)
    data = backtester.synthetic_dataset(seed=3, n_topics=2)
    await backtester.Backtester(make_settings(garch_paths=400), data).run()

    recorded = _RecordingCalibrator.instances[0].recorded
    assert recorded
    by_pool = {id(f.untempered): f for f in built}
    for pending_forecast in recorded:
        forecast = by_pool[id(pending_forecast.pooled_raw)]
        assert pending_forecast.pooled_raw is not forecast.probabilities
        assert forecast.diagnostics["temperature"] == pytest.approx(1.4)


async def test_strategy_remembers_the_untempered_pool(
    make_settings: Callable[..., Settings], ledger: Any, topic: Any
) -> None:
    from glimpse_quant_bot.external_feeds import MarketDataHub
    from glimpse_quant_bot.forecaster import EnsembleForecast
    from glimpse_quant_bot.strategy import GlimpseQuantStrategy

    from .conftest import NOW

    settings = make_settings()
    hub = MarketDataHub(settings.assets, enable_websocket=False)
    try:
        strategy = GlimpseQuantStrategy(
            settings, "dry_run", ledger=ledger, hub=hub, clock=lambda: NOW
        )
        assert strategy._calibrator is not None
        ids = [bucket.option_id for bucket in topic.buckets]
        raw = {i: 1.0 / len(ids) for i in ids}
        tempered = {i: (0.5 if i == ids[0] else 0.5 / (len(ids) - 1)) for i in ids}
        forecast = EnsembleForecast(
            topic_id=topic.topic_id,
            asset=topic.asset,
            ts=NOW,
            spot=65_000.0,
            horizon_seconds=7200.0,
            sigma=0.01,
            probabilities=tempered,
            components={},
            weights={},
            disagreement=0.0,
            kelly_multiplier=1.0,
            pooled_raw=raw,
        )
        strategy._remember(topic, forecast, NOW)
        assert strategy._calibrator.pending[topic.topic_id].pooled_raw is raw
    finally:
        await hub.close()
