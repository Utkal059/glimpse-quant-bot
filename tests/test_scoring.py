"""Proper scoring rules: hand-computed values, propriety, PIT uniformity, skill."""

from __future__ import annotations

import math

import numpy as np
import pytest

from glimpse_quant_bot.scoring import (
    LOG_SCORE_FLOOR,
    MARKET,
    ScoreBook,
    brier_score,
    ks_distance_from_uniform,
    log_score,
    randomised_pit,
    ranked_probability_score,
    reliability_table,
)

P = [0.1, 0.2, 0.3, 0.4]


def test_hand_computed_scores() -> None:
    assert log_score(P, 2) == pytest.approx(-math.log(0.3))
    # (0.1)^2 + (0.2)^2 + (0.3 - 1)^2 + (0.4)^2
    assert brier_score(P, 2) == pytest.approx(0.70)
    # F = (0.1, 0.3, 0.6), O = (0, 0, 1): 0.01 + 0.09 + 0.16
    assert ranked_probability_score(P, 2) == pytest.approx(0.26)
    assert ranked_probability_score(P, 2, normalise=True) == pytest.approx(0.26 / 3)
    # F_{y-1} + V p_y = 0.3 + 0.5 * 0.3
    assert randomised_pit(P, 2, 0.5) == pytest.approx(0.45)
    assert randomised_pit(P, 0, 0.0) == 0.0
    assert randomised_pit(P, 3, 1.0) == pytest.approx(1.0)


def test_perfect_and_uniform_forecasts() -> None:
    perfect = [0.0, 0.0, 1.0, 0.0]
    assert ranked_probability_score(perfect, 2) == 0.0
    assert brier_score(perfect, 2) == 0.0
    assert log_score(perfect, 2) == 0.0
    uniform = [0.25] * 4
    # Brier: 0.75^2 + 3 * 0.25^2.
    assert brier_score(uniform, 0) == pytest.approx(0.75)
    # RPS at either end: 0.75^2 + 0.5^2 + 0.25^2, symmetric.
    assert ranked_probability_score(uniform, 0) == pytest.approx(0.875)
    assert ranked_probability_score(uniform, 3) == pytest.approx(0.875)
    assert log_score(uniform, 1) == pytest.approx(math.log(4.0))


def test_rps_rewards_near_misses_and_brier_does_not() -> None:
    near = [0.0, 1.0, 0.0, 0.0]
    far = [0.0, 0.0, 0.0, 1.0]
    assert ranked_probability_score(near, 0) < ranked_probability_score(far, 0)
    assert brier_score(near, 0) == brier_score(far, 0) == 2.0


def test_log_score_floor_caps_a_zero_probability() -> None:
    assert log_score([0.0, 1.0], 0) == pytest.approx(-math.log(LOG_SCORE_FLOOR))
    assert log_score([0.0, 1.0], 0, floor=1e-3) == pytest.approx(-math.log(1e-3))


def test_inputs_are_validated_and_renormalised() -> None:
    assert log_score([1.0, 3.0], 1) == pytest.approx(-math.log(0.75))
    with pytest.raises(ValueError, match="outcome index"):
        log_score([0.5, 0.5], 2)
    with pytest.raises(ValueError, match="non-negative"):
        brier_score([-0.1, 1.1], 0)
    with pytest.raises(ValueError, match="positive mass"):
        ranked_probability_score([0.0, 0.0], 0)
    with pytest.raises(ValueError, match="uniform draw"):
        randomised_pit(P, 0, 1.5)


def test_scores_are_proper_under_seeded_monte_carlo() -> None:
    """The truth's mean score beats sharper, flatter, shifted and uniform rivals."""
    rng = np.random.default_rng(7)
    truth = rng.dirichlet(np.full(8, 2.0))
    outcomes = rng.choice(8, size=15_000, p=truth)
    rivals = {
        "sharper": truth**2 / float((truth**2).sum()),
        "flatter": np.sqrt(truth) / float(np.sqrt(truth).sum()),
        "shifted": np.roll(truth, 1),
        "uniform": np.full(8, 1.0 / 8),
    }
    for score in (log_score, brier_score, ranked_probability_score):
        honest = float(np.mean([score(truth, int(y)) for y in outcomes]))
        for name, rival in rivals.items():
            other = float(np.mean([score(rival, int(y)) for y in outcomes]))
            assert honest < other, (score.__name__, name)
        # The exact expectation agrees: E_q S(q) <= E_q S(p) for every rival p.
        exact = sum(truth[y] * score(truth, y) for y in range(8))
        for rival in rivals.values():
            assert exact <= sum(truth[y] * score(rival, y) for y in range(8)) + 1e-12


def test_pit_is_uniform_for_a_calibrated_forecaster() -> None:
    rng = np.random.default_rng(3)
    book = ScoreBook(seed=5)
    n = 2_000
    for event in range(n):
        truth = rng.dirichlet(np.ones(20))
        outcome = int(rng.choice(20, p=truth))
        overconfident = truth**4 / float((truth**4).sum())
        book.add(
            event,
            {"calibrated": truth, "overconfident": overconfident, MARKET: np.full(20, 0.05)},
            outcome,
        )
    summary = book.summary()
    # 1% Kolmogorov-Smirnov critical value is 1.63 / sqrt(n) = 0.036; loose bound.
    assert summary["calibrated"].pit_ks < 0.05
    assert summary["overconfident"].pit_ks > summary["calibrated"].pit_ks
    assert len(summary["calibrated"].pit) == n
    assert all(0.0 <= u <= 1.0 for u in summary["calibrated"].pit)
    # The calibrated model is far more skilful than the uniform reference, measurably so.
    calibrated = summary["calibrated"]
    assert calibrated.skill is not None
    assert calibrated.skill_se is not None
    assert calibrated.paired == n
    assert calibrated.skill > 5.0 * calibrated.skill_se > 0.0
    assert summary[MARKET].skill is None
    assert summary[MARKET].log_score == pytest.approx(math.log(20.0))


def test_skill_is_the_paired_log_score_difference() -> None:
    book = ScoreBook()
    book.add("a", {"model": [0.5, 0.5], MARKET: [0.25, 0.75]}, 0)
    book.add("b", {"model": [0.8, 0.2], MARKET: [0.5, 0.5]}, 0)
    book.add("c", {"model": [0.9, 0.1]}, 1)  # no market forecast: not paired
    model = book.summary()["model"]
    differences = [math.log(0.5) - math.log(0.25), math.log(0.8) - math.log(0.5)]
    assert model.paired == 2
    assert model.n == 3
    assert model.skill == pytest.approx(float(np.mean(differences)))
    assert model.skill_se == pytest.approx(float(np.std(differences, ddof=1)) / math.sqrt(2))
    assert book.n_events == 3
    with pytest.raises(ValueError, match="already scored"):
        book.add("a", {"model": [0.5, 0.5]}, 0)


def test_reliability_table_bins_bucket_probabilities() -> None:
    table = reliability_table([[0.5, 0.5], [0.2, 0.8]], [0, 1], edges=(0.0, 0.6, 1.0))
    low, high = table
    # Low bin: 0.5, 0.5, 0.2 with one hit (bucket 0 of the first forecast).
    assert low.count == 3
    assert low.mean_forecast == pytest.approx(0.4)
    assert low.observed_frequency == pytest.approx(1.0 / 3.0)
    assert high.count == 1
    assert high.mean_forecast == pytest.approx(0.8)
    assert high.observed_frequency == pytest.approx(1.0)


def test_ks_distance() -> None:
    assert ks_distance_from_uniform([0.5]) == pytest.approx(0.5)
    grid = [(i + 0.5) / 100 for i in range(100)]
    assert ks_distance_from_uniform(grid) == pytest.approx(0.005)
    assert math.isnan(ks_distance_from_uniform([]))
