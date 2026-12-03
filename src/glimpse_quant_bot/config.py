"""Validated runtime configuration with safe dry-run defaults.

Glimpse has no sandbox environment, so the configuration is built around one
rule: real orders require two independent, explicit opt-ins -- the
``GLIMPSE_LIVE_TRADING=true`` environment flag *and* the ``--live`` CLI flag.
Either one alone leaves the bot paper-trading through ``/trades/estimate``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Any, Literal

from glimpse_markets.money import Millisats, sats_to_millisats
from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

from glimpse_quant_bot.types import AssetType, Mode


class LiveTradingNotArmedError(RuntimeError):
    """``--live`` was requested without the matching environment opt-in."""


class Settings(BaseSettings):
    """All tunables. Glimpse credentials use the SDK's own ``GLIMPSE_*`` names;
    everything else is read from ``GQB_*`` variables or a ``.env`` file."""

    model_config = SettingsConfigDict(
        env_prefix="GQB_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        populate_by_name=True,
    )

    # --- Glimpse connection -------------------------------------------------
    glimpse_api_key: SecretStr | None = Field(default=None, validation_alias="GLIMPSE_API_KEY")
    glimpse_base_url: str = Field(
        default="https://main.bpmapi.io", validation_alias="GLIMPSE_BASE_URL"
    )
    glimpse_live_trading: bool = Field(default=False, validation_alias="GLIMPSE_LIVE_TRADING")
    glimpse_requests_per_minute: int = Field(default=50, ge=1, le=60)

    # --- Bankroll -----------------------------------------------------------
    bankroll_sats: int = Field(default=100_000, gt=0)

    # --- Universe -----------------------------------------------------------
    # USD asset-unit guard. Every model in the ensemble forecasts a *USD* price:
    # the Deribit density is in USD per coin, and the HAR / GARCH fits run on
    # USD(T) candles. A batch is tradable only if its buckets are USD prices of
    # one of these assets. Ratio-denominated batches -- "Tether Gold in sats per
    # troy ounce" (XAUT/BTC) and "WTI/BTC" -- settle on the quotient of two
    # prices. Their bucket edges are in satoshis, so mapping a USD density onto
    # them would be a unit error, and pricing them properly needs the joint
    # distribution of both legs (a gold/BTC or oil/BTC correlation model), which
    # the engine does not have; WTI also has no free, commercially usable feed.
    # `types.classify_asset` therefore returns None for any title, description
    # or category mentioning sats, a "/BTC" quote or crude oil, and such
    # batches never enter the universe, whatever `assets` contains.
    assets: Annotated[tuple[AssetType, ...], NoDecode] = (
        AssetType.BTC,
        AssetType.ETH,
        AssetType.SOL,
        AssetType.GOLD,
    )
    max_horizon_hours: float = Field(default=30.0, gt=0)
    min_seconds_to_expiry: float = Field(default=240.0, ge=0)

    # --- Ensemble weights ---------------------------------------------------
    weight_options: float = Field(default=0.50, ge=0)
    weight_microstructure: float = Field(default=0.30, ge=0)
    weight_timeseries: float = Field(default=0.20, ge=0)
    fallback_weight_microstructure: float = Field(default=0.60, ge=0)
    fallback_weight_timeseries: float = Field(default=0.40, ge=0)
    candle_interval_seconds: int = Field(default=3600, gt=0)
    candle_history: int = Field(default=1000, ge=120, le=1000)
    garch_paths: int = Field(default=3000, ge=200, le=20_000)
    random_seed: int = 7
    model_refit_seconds: float = Field(default=300.0, gt=0)
    fast_input_ttl_seconds: float = Field(default=15.0, gt=0)
    enable_timesfm: bool = True
    enable_spot_websocket: bool = True

    # --- Spot quote currency (external_feeds.py) -----------------------------
    # Binance quotes in USDT, Coinbase and Kraken in USD; the two differ by a
    # basis (8.5-17.4 bp measured). Every quote is converted into
    # `settlement_quote` with the USDT/USD rate before the median. If the rate
    # is unavailable or outside `usdt_rate_bounds`, only venues already quoting
    # the settlement currency are used; with none, the unconverted median is
    # used and `basis_ambiguity_nats` is added to the forecast's KL radius.
    settlement_quote: Literal["USD", "USDT"] = "USD"
    usdt_rate_ttl_seconds: float = Field(default=60.0, gt=0, le=3600)
    usdt_rate_bounds: tuple[float, float] = (0.95, 1.05)
    basis_ambiguity_nats: float = Field(default=0.01, ge=0, le=0.5)

    # --- P vs Q pricing kernel (pricing_kernel.py) --------------------------
    # f_P(k) = f_Q(k) exp(gamma k - xi_a(k) k^2) / Z, xi fitted so that
    # Var_P = Var_HAR^blend * (Var_Q / prior_ratio)^(1 - blend), clipped to
    # Var_Q / Var_P in [1, kernel_max_ratio].
    enable_pricing_kernel: bool = True
    kernel_blend: float = Field(default=0.5, ge=0, le=1)
    kernel_prior_ratio: float = Field(default=1.25, ge=1, le=3)
    kernel_asymmetry: float = Field(default=0.3, ge=0, le=0.9)
    kernel_max_ratio: float = Field(default=3.0, ge=1, le=10)
    physical_drift_annual: float = Field(default=0.0, ge=-2, le=2)

    # --- Order flow and toxicity (flow_toxicity.py) -------------------------
    enable_flow_signals: bool = True
    ofi_levels: int = Field(default=5, ge=1, le=20)
    ofi_min_obs: int = Field(default=20, ge=5)
    ofi_drift_cap_sigmas: float = Field(default=0.25, ge=0, le=1)
    vpin_bucket_minutes: float = Field(default=10.0, gt=0)
    vpin_window: int = Field(default=20, ge=5)
    toxicity_threshold: float = Field(default=0.8, ge=0.5, lt=1)
    toxicity_tail_kappa: float = Field(default=1.0, ge=0, le=5)
    toxicity_variance_kappa: float = Field(default=0.15, ge=0, le=0.5)

    # --- Options smile model (options_density.py) ---------------------------
    # "quadratic" is the original weighted quadratic in z with Lee-capped
    # linear-variance wings; "ssvi" is the ATM-anchored, butterfly-free SSVI
    # slice (Gatheral-Jacquier 2014) with a closed-form CDF, falling back to the
    # quadratic slice when a chain is too thin. Off until A/B-tested in replay.
    options_smile_model: Literal["quadratic", "ssvi"] = "quadratic"

    # --- Aggressive-flow cascades (cascade.py) ------------------------------
    # Exponential-kernel (Hawkes-type) intensities of taker-sell and taker-buy
    # volume from Binance 1-minute bars. When enabled they scale the HAR
    # variance by the Hawkes conditional-expectation multiplier and, during a
    # sell-side cascade, skew the skewed-t left. Off by default: shadow first.
    enable_cascade_signals: bool = False
    cascade_half_life_minutes: float = Field(default=5.0, gt=0, le=120)
    cascade_relaxation_minutes: float = Field(default=60.0, gt=0, le=1440)
    cascade_threshold: float = Field(default=2.0, ge=1, le=20)
    cascade_ratio_cap: float = Field(default=8.0, gt=1, le=50)
    cascade_variance_floor: float = Field(default=0.6, gt=0, le=1)
    cascade_variance_cap: float = Field(default=2.5, ge=1, le=10)
    cascade_skew: float = Field(default=0.10, ge=0, le=0.5)
    cascade_tail_kappa: float = Field(default=0.0, ge=0, le=5)
    cascade_drift_sigmas: float = Field(default=0.0, ge=0, le=0.25)

    # --- Micro-price spot anchor --------------------------------------------
    # Level-1 imbalance-weighted micro-price offset applied to the spot anchor
    # for horizons up to `microprice_max_horizon_hours`. Bounded by half the
    # anchor book's spread, so its effect is small by construction.
    enable_microprice_anchor: bool = False
    microprice_max_horizon_hours: float = Field(default=4.0, gt=0, le=30)

    # --- Online calibration (calibration.py) --------------------------------
    enable_calibration: bool = True
    calibration_eta: float = Field(default=0.25, gt=0, le=0.25)
    calibration_share: float = Field(default=0.02, ge=0, le=0.5)
    calibration_min_resolved: int = Field(default=20, ge=1)
    calibration_min_lead_seconds: float = Field(default=600.0, ge=0)
    calibration_poll_seconds: float = Field(default=300.0, ge=30)

    # --- Signal & execution thresholds (0-100 price points) -----------------
    min_raw_edge_points: float = Field(default=3.0, ge=0)
    min_net_edge_points: float = Field(default=2.5, ge=0)
    # Calibrated to live depth. Glimpse topics carry b = alpha * sum(q) of only
    # 13-40 contracts, and the most a trade can extract from one bucket is about
    # 100 * b * KL(p_model || p_market) sats -- typically 10-150 sats. A 250-sat
    # floor is therefore unreachable in practice (zero fills in replay), while
    # 25 sats is still 25x the 1-sat minimum commission, so fees cannot erode
    # the trade. The per-contract guard `min_net_edge_points` stays at 2.5.
    min_expected_gain_sats: float = Field(default=25.0, ge=0)
    ladder: Annotated[tuple[float, ...], NoDecode] = (1.0, 2.0, 5.0, 10.0, 20.0)
    ladder_max_contracts: float = Field(default=400.0, gt=0)
    server_confirm_points: int = Field(default=3, ge=1, le=8)
    max_candidates_per_topic: int = Field(default=2, ge=1)
    fee_rate: float = Field(default=0.02, ge=0, lt=0.5)
    min_buy_commission_millisats: int = Field(default=1000, ge=0)

    # --- Sizing & portfolio guardrails --------------------------------------
    kelly_fraction: float = Field(default=0.35, gt=0, le=1)
    kelly_disagreement_floor: float = Field(default=0.25, gt=0, le=1)
    # KL-robust Kelly: the stake is Kelly at the KL lower bound p_lo(eps),
    # eps = ambiguity_floor + ambiguity_per_jsd * JSD(components) in nats.
    ambiguity_floor: float = Field(default=2.0e-4, ge=0, le=0.05)
    ambiguity_per_jsd: float = Field(default=0.0, ge=0, le=1)
    # Multi-leg corridor baskets and cross-topic cover arbitrage. Off by
    # default: both send multi-leg orders and should be paper-traded first.
    enable_basket_entries: bool = False
    basket_max_legs: int = Field(default=12, ge=2, le=40)
    basket_min_leg_contracts: float = Field(default=1.0, gt=0)
    enable_cross_topic_arbitrage: bool = False
    # Belief shrinkage toward the market (Beygelzimer, Langford and Pennock
    # 2012, eq. 3: lambda-fractional Kelly == full Kelly at the belief
    # lambda p + (1 - lambda) w). When on, sizing uses the shrunk belief and
    # the KL radius is set to zero so uncertainty is not counted twice.
    enable_belief_shrinkage: bool = False
    belief_shrinkage_lambda: float = Field(default=0.6, ge=0, le=1)
    max_bucket_fraction: float = Field(default=0.15, gt=0, le=1)
    max_topic_fraction: float = Field(default=0.35, gt=0, le=1)
    daily_drawdown_limit: float = Field(default=0.06, gt=0, lt=1)
    max_open_positions: int = Field(default=12, ge=1)
    max_orders_per_minute: int = Field(default=6, ge=1)
    reentry_cooldown_seconds: float = Field(default=120.0, ge=0)

    # --- Live wallet and exit parsing --------------------------------------
    # The wallet and exit endpoints have no published schema. The wallet is
    # read only from keys ending in "_millisats" unless `wallet_key` (searched
    # depth-first) and its `wallet_unit` are configured; an unreadable wallet
    # blocks live entries. `exit_proceeds_are_net` says whether the exit
    # response's proceeds already have the commission taken off; when unset it
    # is inferred per fill from the pre-trade estimate.
    wallet_key: str | None = None
    wallet_unit: Literal["msat", "sat"] | None = None
    exit_proceeds_are_net: bool | None = None

    # --- Exit rules ---------------------------------------------------------
    take_profit_gap_points: float = Field(default=1.0, ge=0)
    invalidation_drop_points: float = Field(default=4.0, ge=0)

    # --- Timers -------------------------------------------------------------
    tick_interval_seconds: float = Field(default=5.0, gt=0)
    resolution_poll_seconds: float = Field(default=45.0, ge=10)
    eval_interval_seconds: float = Field(default=10.0, ge=1)
    topics_per_tick: int = Field(default=4, ge=1)

    # --- Backtest -----------------------------------------------------------
    backtest_liquidity_b: float = Field(default=35.0, gt=0)

    # --- Storage & logging --------------------------------------------------
    data_dir: Path = Path("data")
    log_level: str = "INFO"
    log_json: bool = False

    @field_validator("assets", mode="before")
    @classmethod
    def _split_assets(cls, value: Any) -> Any:
        if isinstance(value, str):
            return tuple(
                AssetType(part.strip().upper()) for part in value.split(",") if part.strip()
            )
        return value

    @field_validator("ladder", mode="before")
    @classmethod
    def _split_ladder(cls, value: Any) -> Any:
        if isinstance(value, str):
            return tuple(float(part) for part in value.split(",") if part.strip())
        return value

    @field_validator("ladder")
    @classmethod
    def _check_ladder(cls, value: tuple[float, ...]) -> tuple[float, ...]:
        if not value or any(size <= 0 for size in value):
            raise ValueError("ladder must contain positive contract sizes")
        return tuple(sorted(set(value)))

    @model_validator(mode="after")
    def _check_consistency(self) -> Settings:
        if not self.assets:
            raise ValueError("at least one asset must be enabled")
        if self.max_bucket_fraction > self.max_topic_fraction:
            raise ValueError("max_bucket_fraction cannot exceed max_topic_fraction")
        if self.weight_options + self.weight_microstructure + self.weight_timeseries <= 0:
            raise ValueError("ensemble weights must not all be zero")
        if self.fallback_weight_microstructure + self.fallback_weight_timeseries <= 0:
            raise ValueError("fallback ensemble weights must not all be zero")
        if self.min_seconds_to_expiry >= self.max_horizon_hours * 3600:
            raise ValueError("min_seconds_to_expiry must be below max_horizon_hours")
        low, high = self.usdt_rate_bounds
        if not 0.0 < low < 1.0 < high:
            raise ValueError("usdt_rate_bounds must satisfy 0 < low < 1 < high")
        if self.wallet_unit is not None and not self.wallet_key:
            raise ValueError("wallet_unit needs wallet_key")
        if (
            self.wallet_key
            and self.wallet_unit is None
            and not self.wallet_key.endswith("_millisats")
        ):
            raise ValueError("wallet_key without a _millisats suffix needs wallet_unit (msat|sat)")
        return self

    # --- Derived values -----------------------------------------------------
    @property
    def bankroll_millisats(self) -> Millisats:
        return Millisats(sats_to_millisats(self.bankroll_sats))

    @property
    def min_expected_gain_millisats(self) -> Millisats:
        return Millisats(sats_to_millisats(self.min_expected_gain_sats))

    @property
    def ledger_path(self) -> Path:
        return self.data_dir / "ledger.sqlite"

    @property
    def audit_path(self) -> Path:
        return self.data_dir / "audit.ndjson"

    @property
    def calibration_path(self) -> Path:
        return self.data_dir / "calibration.json"

    @property
    def recordings_dir(self) -> Path:
        return self.data_dir / "recordings"

    def resolve_mode(self, cli_live_flag: bool) -> Mode:
        """Decide between paper and real trading.

        Real orders need the CLI flag, the environment flag and an API key.
        Asking for ``--live`` without the other two is treated as an operator
        error and raises rather than silently paper-trading or, worse,
        silently trading.
        """
        if not cli_live_flag:
            return "dry_run"
        if not self.glimpse_live_trading:
            raise LiveTradingNotArmedError(
                "--live was passed but GLIMPSE_LIVE_TRADING is not 'true'. "
                "Refusing to place real orders."
            )
        if self.glimpse_api_key is None or not self.glimpse_api_key.get_secret_value():
            raise LiveTradingNotArmedError(
                "--live was passed but GLIMPSE_API_KEY is empty. Refusing to place real orders."
            )
        return "live"


def load_settings(**overrides: Any) -> Settings:
    """Build settings from the environment / ``.env`` with optional overrides."""
    return Settings(**overrides)
