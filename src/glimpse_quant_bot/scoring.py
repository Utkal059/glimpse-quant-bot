"""Proper scoring rules for multi-bucket ordinal forecasts.

A forecast is a probability vector ``p`` over ``K`` buckets in *ascending*
strike order and the outcome is the index ``y`` of the bucket that resolved.
Every score here is a loss (lower is better) and, apart from the documented
floor on the log score, strictly proper: its expectation under the true
distribution ``q`` is uniquely minimised by reporting ``p = q`` (Gneiting and
Raftery 2007, "Strictly proper scoring rules, prediction, and estimation",
JASA 102, section 3).

Log score (Good 1952; Gneiting and Raftery 2007, section 3)::

    LS(p, y) = -ln max(p_y, eps),            eps = LOG_SCORE_FLOOR = 1e-6

The floor caps the loss of one numerically-zero bucket at ``-ln eps = 13.8``
nats so a single far-tail resolution cannot swamp a sample mean. It leaves the
rule strictly proper over forecasts whose bucket probabilities are all at
least ``eps``; on a 500-bucket market ``eps`` is 2,000 times smaller than the
uniform forecast, so the floor binds only on forecasts that are already wrong.
Log-score differences against the market are what LS-LMSR pays for: moving the
book from ``m`` to ``q`` under truth ``p`` earns ``b [KL(p||m) - KL(p||q)]``
contracts in expectation (docs/QUANT_RESEARCH_UPGRADES.md section 3.3.1).

Multi-class Brier score (Brier 1950)::

    BS(p, y) = sum_k (p_k - 1{k = y})^2      in [0, 2]

Ranked probability score (Epstein 1969; Murphy 1971; Gneiting and Raftery 2007,
section 3)::

    RPS(p, y) = sum_{k=1}^{K-1} (F_k - O_k)^2,   F_k = sum_{j<=k} p_j,   O_k = 1{y <= k}

reported *unnormalised*. Epstein's original divides by ``K - 1``; we do not,
because the unnormalised sum is the discrete CRPS in units of one bucket width
(multiply by the width to get price units) and so does not shrink as the grid
is refined. ``ranked_probability_score(..., normalise=True)`` gives the
Epstein form.

Randomised probability integral transform (Czado, Gneiting and Held 2009,
Biometrics 65, eq. 1 with the uniform draw; Diebold, Gunther and Tay 1998)::

    u = F_{y-1} + V p_y,     V ~ U(0, 1) independent,   F_0 = 0

``u`` is exactly U(0, 1) when the forecast is calibrated, even for a discrete
outcome. The draw ``V`` comes from a seeded generator, one per event, shared by
every model scored on that event (common random numbers).

Reliability table: every bucket probability of every forecast is a pair
``(p_k, 1{k = y})``; pairs are binned by ``p_k`` and each bin reports its mean
forecast against its observed frequency (a calibrated forecaster lies on the
diagonal).

Skill against a reference (the market's own ``LmsrBook.probabilities()``)::

    d_t = LS(ref_t, y_t) - LS(model_t, y_t),    skill = mean(d),   se = sd(d) / sqrt(n)

on the events both were scored on (a paired comparison: the per-event
difficulty cancels, so the standard error is far smaller than that of either
mean). Positive skill means the model beats the market in nats per topic.
"""

from __future__ import annotations

import math
from collections.abc import Hashable, Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np
import numpy.typing as npt

FloatArray = npt.NDArray[np.float64]

LOG_SCORE_FLOOR = 1.0e-6
MARKET = "market"
"""Conventional name of the reference model: the venue's book probabilities."""
POOL = "pool"
"""Conventional name of the pooled (ensemble) forecast."""
DEFAULT_RELIABILITY_EDGES: tuple[float, ...] = (
    0.0,
    1.0e-4,
    1.0e-3,
    3.0e-3,
    1.0e-2,
    3.0e-2,
    0.1,
    0.3,
    1.0,
)
"""Bin edges for the reliability table. Roughly geometric, because on a 500-bucket
grid almost every bucket probability is far below 1%."""


def as_forecast(probabilities: npt.ArrayLike) -> FloatArray:
    """A validated forecast vector: finite, non-negative, renormalised to sum to one."""
    vector = np.asarray(probabilities, dtype=np.float64).ravel()
    if vector.size < 2:
        raise ValueError("a bucket forecast needs at least two buckets")
    if not bool(np.all(np.isfinite(vector))) or float(np.min(vector)) < 0.0:
        raise ValueError("forecast probabilities must be finite and non-negative")
    total = float(vector.sum())
    if total <= 0.0:
        raise ValueError("forecast probabilities must have positive mass")
    result: FloatArray = vector / total
    return result


def _check_outcome(forecast: FloatArray, outcome: int) -> None:
    if not 0 <= outcome < forecast.size:
        raise ValueError(f"outcome index {outcome} outside 0..{forecast.size - 1}")


def log_score(probabilities: npt.ArrayLike, outcome: int, floor: float = LOG_SCORE_FLOOR) -> float:
    """``-ln max(p_y, floor)`` in nats (lower is better)."""
    forecast = as_forecast(probabilities)
    _check_outcome(forecast, outcome)
    return -math.log(max(float(forecast[outcome]), floor))


def brier_score(probabilities: npt.ArrayLike, outcome: int) -> float:
    """Multi-class Brier score ``sum_k (p_k - 1{k=y})^2`` (lower is better)."""
    forecast = as_forecast(probabilities)
    _check_outcome(forecast, outcome)
    indicator = np.zeros_like(forecast)
    indicator[outcome] = 1.0
    return float(np.sum((forecast - indicator) ** 2))


def ranked_probability_score(
    probabilities: npt.ArrayLike, outcome: int, normalise: bool = False
) -> float:
    """``sum_{k=1}^{K-1} (F_k - O_k)^2``; divided by ``K - 1`` when ``normalise``."""
    forecast = as_forecast(probabilities)
    _check_outcome(forecast, outcome)
    cdf = np.cumsum(forecast)[:-1]
    observed = (np.arange(forecast.size - 1) >= outcome).astype(np.float64)
    total = float(np.sum((cdf - observed) ** 2))
    return total / (forecast.size - 1) if normalise else total


def randomised_pit(probabilities: npt.ArrayLike, outcome: int, uniform: float) -> float:
    """``F_{y-1} + V p_y`` for a uniform draw ``V`` in ``[0, 1]``."""
    if not 0.0 <= uniform <= 1.0:
        raise ValueError("the uniform draw must lie in [0, 1]")
    forecast = as_forecast(probabilities)
    _check_outcome(forecast, outcome)
    below = float(forecast[:outcome].sum())
    return min(1.0, below + uniform * float(forecast[outcome]))


def ks_distance_from_uniform(samples: Sequence[float]) -> float:
    """Kolmogorov-Smirnov distance ``sup_u |ECDF(u) - u|`` of a sample on [0, 1]."""
    if not samples:
        return math.nan
    ordered = np.sort(np.asarray(samples, dtype=np.float64))
    n = ordered.size
    ranks = np.arange(1, n + 1, dtype=np.float64)
    return float(max(np.max(ranks / n - ordered), np.max(ordered - (ranks - 1.0) / n)))


@dataclass(frozen=True, slots=True)
class ReliabilityBin:
    lo: float
    hi: float
    count: int
    mean_forecast: float
    observed_frequency: float


def _bin_indices(probabilities: FloatArray, edges: FloatArray) -> npt.NDArray[np.intp]:
    # Bin i holds edges[i] <= p < edges[i + 1]; the last bin also holds p == edges[-1].
    index = np.searchsorted(edges, probabilities, side="right") - 1
    return np.clip(index, 0, edges.size - 2)


def reliability_table(
    forecasts: Sequence[npt.ArrayLike],
    outcomes: Sequence[int],
    edges: Sequence[float] = DEFAULT_RELIABILITY_EDGES,
) -> tuple[ReliabilityBin, ...]:
    """Bucket probabilities binned by forecast value against observed frequency."""
    if len(forecasts) != len(outcomes):
        raise ValueError("one outcome per forecast is required")
    accumulator = _Reliability(np.asarray(edges, dtype=np.float64))
    for probabilities, outcome in zip(forecasts, outcomes, strict=True):
        forecast = as_forecast(probabilities)
        _check_outcome(forecast, outcome)
        accumulator.add(forecast, outcome)
    return accumulator.table()


@dataclass(slots=True)
class _Reliability:
    edges: FloatArray
    counts: FloatArray = field(init=False)
    forecast_sum: FloatArray = field(init=False)
    hits: FloatArray = field(init=False)

    def __post_init__(self) -> None:
        if self.edges.size < 2 or bool(np.any(np.diff(self.edges) <= 0.0)):
            raise ValueError("reliability edges must be strictly increasing")
        bins = self.edges.size - 1
        self.counts = np.zeros(bins)
        self.forecast_sum = np.zeros(bins)
        self.hits = np.zeros(bins)

    def add(self, forecast: FloatArray, outcome: int) -> None:
        index = _bin_indices(forecast, self.edges)
        bins = self.counts.size
        self.counts += np.bincount(index, minlength=bins)
        self.forecast_sum += np.bincount(index, weights=forecast, minlength=bins)
        self.hits[int(index[outcome])] += 1.0

    def table(self) -> tuple[ReliabilityBin, ...]:
        rows: list[ReliabilityBin] = []
        for i in range(self.counts.size):
            count = int(self.counts[i])
            rows.append(
                ReliabilityBin(
                    lo=float(self.edges[i]),
                    hi=float(self.edges[i + 1]),
                    count=count,
                    mean_forecast=float(self.forecast_sum[i] / count) if count else math.nan,
                    observed_frequency=float(self.hits[i] / count) if count else math.nan,
                )
            )
        return tuple(rows)


@dataclass(frozen=True, slots=True)
class ModelScore:
    """Out-of-sample summary of one model. Scores are means over events (lower is better)."""

    model: str
    n: int
    log_score: float
    log_score_se: float
    brier: float
    brier_se: float
    rps: float
    rps_se: float
    pit_ks: float
    """Kolmogorov-Smirnov distance of the randomised PIT sample from U(0, 1)."""
    skill: float | None
    """Mean ``LS(reference) - LS(model)`` in nats per event; positive beats the reference."""
    skill_se: float | None
    paired: int
    """Events scored for both this model and the reference."""
    pit: tuple[float, ...] = ()
    reliability: tuple[ReliabilityBin, ...] = ()


def _mean_and_se(values: Sequence[float]) -> tuple[float, float]:
    if not values:
        return math.nan, math.nan
    array = np.asarray(values, dtype=np.float64)
    mean = float(array.mean())
    if array.size < 2:
        return mean, math.nan
    return mean, float(array.std(ddof=1) / math.sqrt(array.size))


@dataclass(slots=True)
class _ModelTrack:
    log_scores: dict[Hashable, float] = field(default_factory=dict)
    brier: list[float] = field(default_factory=list)
    rps: list[float] = field(default_factory=list)
    pit: list[float] = field(default_factory=list)


class ScoreBook:
    """Accumulates proper scores per model over resolved events.

    Each event (one topic's resolution) is added once with every model's
    forecast for it. ``reference`` names the model that skill is measured
    against, by convention ``"market"``.
    """

    def __init__(
        self,
        reference: str = MARKET,
        floor: float = LOG_SCORE_FLOOR,
        seed: int = 0,
        edges: Sequence[float] = DEFAULT_RELIABILITY_EDGES,
    ) -> None:
        if not 0.0 < floor < 1.0:
            raise ValueError("the log-score floor must lie in (0, 1)")
        self.reference = reference
        self._floor = floor
        self._rng = np.random.default_rng(seed)
        self._edges = np.asarray(edges, dtype=np.float64)
        self._tracks: dict[str, _ModelTrack] = {}
        self._reliability: dict[str, _Reliability] = {}
        self._events: set[Hashable] = set()

    @property
    def n_events(self) -> int:
        return len(self._events)

    @property
    def models(self) -> tuple[str, ...]:
        return tuple(self._tracks)

    def add(self, event: Hashable, forecasts: Mapping[str, npt.ArrayLike], outcome: int) -> None:
        """Score every model's forecast of one resolved event (``outcome`` = bucket index)."""
        if event in self._events:
            raise ValueError(f"event {event!r} was already scored")
        validated = {name: as_forecast(values) for name, values in forecasts.items()}
        for forecast in validated.values():
            _check_outcome(forecast, outcome)
        self._events.add(event)
        uniform = float(self._rng.random())
        for name, forecast in validated.items():
            track = self._tracks.setdefault(name, _ModelTrack())
            track.log_scores[event] = -math.log(max(float(forecast[outcome]), self._floor))
            track.brier.append(brier_score(forecast, outcome))
            track.rps.append(ranked_probability_score(forecast, outcome))
            track.pit.append(randomised_pit(forecast, outcome, uniform))
            reliability = self._reliability.get(name)
            if reliability is None:
                reliability = self._reliability[name] = _Reliability(self._edges)
            reliability.add(forecast, outcome)

    def summary(self) -> dict[str, ModelScore]:
        reference = self._tracks.get(self.reference)
        result: dict[str, ModelScore] = {}
        for name, track in self._tracks.items():
            log_mean, log_se = _mean_and_se(list(track.log_scores.values()))
            brier_mean, brier_se = _mean_and_se(track.brier)
            rps_mean, rps_se = _mean_and_se(track.rps)
            skill: float | None = None
            skill_se: float | None = None
            paired = 0
            if reference is not None and name != self.reference:
                differences = [
                    reference.log_scores[event] - score
                    for event, score in track.log_scores.items()
                    if event in reference.log_scores
                ]
                paired = len(differences)
                if differences:
                    skill, skill_se = _mean_and_se(differences)
            result[name] = ModelScore(
                model=name,
                n=len(track.log_scores),
                log_score=log_mean,
                log_score_se=log_se,
                brier=brier_mean,
                brier_se=brier_se,
                rps=rps_mean,
                rps_se=rps_se,
                pit_ks=ks_distance_from_uniform(track.pit),
                skill=skill,
                skill_se=skill_se,
                paired=paired,
                pit=tuple(track.pit),
                reliability=self._reliability[name].table(),
            )
        return result
