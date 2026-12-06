"""Stochastic multi-asset market simulator with regime switching, jumps, and liquidity microstructure."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
from decimal import ROUND_DOWN, Decimal

import numpy as np

from src.domain.models import (
    Asset,
    AssetClass,
    MarketQuote,
    MarketRegime,
    MarketSnapshot,
    quantize_price,
    quantize_share,
)


@dataclass(frozen=True)
class RegimeParameters:
    """Regime-conditional drift, volatility, spread, liquidity, and correlation multipliers."""

    drift_multiplier: float
    vol_multiplier: float
    spread_multiplier: float
    adv_multiplier: float
    equity_corr_level: float
    jump_prob_daily: float
    jump_mean: float
    jump_std: float


@dataclass(frozen=True)
class ShockOverride:
    """Adversarial market override applied to a single simulation step."""

    forced_regime: MarketRegime | None = None
    return_shocks: dict[str, float] | None = None
    adv_multiplier_override: float | None = None
    spread_multiplier_override: float | None = None


DEFAULT_REGIME_PARAMS: dict[MarketRegime, RegimeParameters] = {
    MarketRegime.BULL_LOW_VOL: RegimeParameters(
        drift_multiplier=1.25,
        vol_multiplier=0.78,
        spread_multiplier=0.85,
        adv_multiplier=1.15,
        equity_corr_level=0.42,
        jump_prob_daily=0.002,
        jump_mean=-0.015,
        jump_std=0.01,
    ),
    MarketRegime.SIDEWAYS_NORMAL: RegimeParameters(
        drift_multiplier=0.95,
        vol_multiplier=1.00,
        spread_multiplier=1.00,
        adv_multiplier=1.00,
        equity_corr_level=0.55,
        jump_prob_daily=0.004,
        jump_mean=-0.02,
        jump_std=0.015,
    ),
    MarketRegime.BEAR_HIGH_VOL: RegimeParameters(
        drift_multiplier=-0.65,
        vol_multiplier=1.65,
        spread_multiplier=2.20,
        adv_multiplier=0.65,
        equity_corr_level=0.72,
        jump_prob_daily=0.020,
        jump_mean=-0.035,
        jump_std=0.025,
    ),
    MarketRegime.CRISIS_LIQUIDITY_CRUNCH: RegimeParameters(
        drift_multiplier=-1.50,
        vol_multiplier=2.45,
        spread_multiplier=5.50,
        adv_multiplier=0.22,
        equity_corr_level=0.88,
        jump_prob_daily=0.055,
        jump_mean=-0.06,
        jump_std=0.035,
    ),
}

# Persistent daily Markov transition matrix across the 4 regimes
REGIME_ORDER: tuple[MarketRegime, ...] = (
    MarketRegime.BULL_LOW_VOL,
    MarketRegime.SIDEWAYS_NORMAL,
    MarketRegime.BEAR_HIGH_VOL,
    MarketRegime.CRISIS_LIQUIDITY_CRUNCH,
)

TRANSITION_MATRIX: np.ndarray = np.array(
    [
        [0.988, 0.010, 0.002, 0.000],  # BULL_LOW_VOL
        [0.018, 0.970, 0.011, 0.001],  # SIDEWAYS_NORMAL
        [0.004, 0.036, 0.952, 0.008],  # BEAR_HIGH_VOL
        [0.000, 0.025, 0.075, 0.900],  # CRISIS_LIQUIDITY_CRUNCH
    ],
    dtype=np.float64,
)


class StochasticMarketSimulator:
    """Deterministic multi-asset GBM + Markov Regime-Switching + Jump-Diffusion simulator."""

    TRADING_DAYS_PER_YEAR = 252.0

    def __init__(
        self,
        assets: tuple[Asset, ...],
        seed: int = 2026,
        start_date: date = date(2025, 1, 2),
        initial_regime: MarketRegime = MarketRegime.SIDEWAYS_NORMAL,
        regime_params: dict[MarketRegime, RegimeParameters] | None = None,
    ) -> None:
        self.assets = assets
        self.tickers: tuple[str, ...] = tuple(a.ticker for a in assets)
        self._ticker_to_idx: dict[str, int] = {a.ticker: i for i, a in enumerate(assets)}
        self._rng = np.random.Generator(np.random.PCG64(seed))
        self._start_date = start_date
        self._current_date = start_date
        self._day_index = 0
        self._regime = initial_regime
        self._regime_params = regime_params or DEFAULT_REGIME_PARAMS

        self._prices = np.array([float(a.initial_price) for a in assets], dtype=np.float64)
        self._base_drifts = np.array([a.annual_drift for a in assets], dtype=np.float64)
        self._base_vols = np.array([a.annual_vol for a in assets], dtype=np.float64)
        self._base_advs = np.array([float(a.base_adv_shares) for a in assets], dtype=np.float64)
        self._base_spreads = np.array([a.base_spread_bps for a in assets], dtype=np.float64)

        self._cholesky_cache: dict[MarketRegime, np.ndarray] = {
            reg: self._build_regime_cholesky(reg) for reg in REGIME_ORDER
        }

    def _build_regime_cholesky(self, regime: MarketRegime) -> np.ndarray:
        """Construct regime-specific positive-definite correlation matrix and its Cholesky factor."""
        n = len(self.assets)
        corr = np.eye(n, dtype=np.float64)
        eq_corr = self._regime_params[regime].equity_corr_level

        for i in range(n):
            for j in range(i + 1, n):
                ai, aj = self.assets[i], self.assets[j]
                c = self._pair_correlation(ai, aj, eq_corr, regime)
                corr[i, j] = c
                corr[j, i] = c

        # Ensure strict positive definiteness via eigenvalue floor
        eigvals, eigvecs = np.linalg.eigh(corr)
        eigvals = np.maximum(eigvals, 1e-4)
        psd = eigvecs @ np.diag(eigvals) @ eigvecs.T
        d = np.sqrt(np.diag(psd))
        psd = psd / np.outer(d, d)
        np.fill_diagonal(psd, 1.0)
        return np.linalg.cholesky(psd)

    @staticmethod
    def _pair_correlation(
        a: Asset,
        b: Asset,
        eq_corr: float,
        regime: MarketRegime,
    ) -> float:
        risky = {AssetClass.EQUITY, AssetClass.LEVERAGED, AssetClass.ALTERNATIVE}
        safe = {AssetClass.CASH_EQUIVALENT, AssetClass.FIXED_INCOME}
        if a.asset_class == AssetClass.CASH_EQUIVALENT or b.asset_class == AssetClass.CASH_EQUIVALENT:
            return 0.05
        if a.asset_class in risky and b.asset_class in risky:
            if a.asset_class == AssetClass.LEVERAGED or b.asset_class == AssetClass.LEVERAGED:
                return min(0.93, eq_corr + 0.12)
            return eq_corr
        if a.asset_class == AssetClass.FIXED_INCOME and b.asset_class == AssetClass.FIXED_INCOME:
            if a.sector == "HighYield" or b.sector == "HighYield":
                return 0.45 if regime != MarketRegime.CRISIS_LIQUIDITY_CRUNCH else 0.70
            return 0.75
        if (a.asset_class in risky and b.asset_class in safe) or (
            b.asset_class in risky and a.asset_class in safe
        ):
            # High yield correlates positively with equity in stress; sovereign bonds hedge
            if a.sector == "HighYield" or b.sector == "HighYield":
                return 0.50 if regime in (MarketRegime.BEAR_HIGH_VOL, MarketRegime.CRISIS_LIQUIDITY_CRUNCH) else 0.30
            return -0.35 if regime in (MarketRegime.BEAR_HIGH_VOL, MarketRegime.CRISIS_LIQUIDITY_CRUNCH) else -0.10
        if a.asset_class == AssetClass.COMMODITY or b.asset_class == AssetClass.COMMODITY:
            return 0.18
        return 0.25

    def initial_snapshot(self) -> MarketSnapshot:
        """Emit day-0 initial market snapshot before stochastic steps begin."""
        quotes = self._build_quotes(
            daily_returns=np.zeros(len(self.assets), dtype=np.float64),
            regime=self._regime,
            adv_mult_override=None,
            spread_mult_override=None,
        )
        return MarketSnapshot(
            day_index=0,
            trade_date=self._current_date,
            regime=self._regime,
            quotes=quotes,
            risk_free_rate_annual=0.042,
        )

    def step(self, shock_override: ShockOverride | None = None) -> MarketSnapshot:
        """Advance market by 1 trading day (dt = 1/252) with regime transitions and microstructure."""
        self._day_index += 1
        self._current_date = self._next_business_day(self._current_date)

        # 1. Markov regime transition (or adversarial override)
        if shock_override and shock_override.forced_regime is not None:
            self._regime = shock_override.forced_regime
        else:
            reg_idx = REGIME_ORDER.index(self._regime)
            probs = TRANSITION_MATRIX[reg_idx]
            next_idx = int(self._rng.choice(len(REGIME_ORDER), p=probs))
            self._regime = REGIME_ORDER[next_idx]

        params = self._regime_params[self._regime]
        dt = 1.0 / self.TRADING_DAYS_PER_YEAR
        sqrt_dt = np.sqrt(dt)

        # 2. Correlated Gaussian innovations
        z = self._rng.standard_normal(len(self.assets))
        correlated_z = self._cholesky_cache[self._regime] @ z

        # 3. Regime-conditioned drift & volatility (safe cash-equivalent stays stable)
        drifts = np.where(
            np.array([a.asset_class == AssetClass.CASH_EQUIVALENT for a in self.assets]),
            self._base_drifts,
            self._base_drifts * params.drift_multiplier,
        )
        vols = np.where(
            np.array([a.asset_class == AssetClass.CASH_EQUIVALENT for a in self.assets]),
            self._base_vols,
            self._base_vols * params.vol_multiplier,
        )

        # 4. Systemic jump-diffusion tail shock on non-cash assets
        jumps = np.zeros(len(self.assets), dtype=np.float64)
        if float(self._rng.random()) < params.jump_prob_daily:
            common_jump = float(self._rng.normal(params.jump_mean, params.jump_std))
            for i, asset in enumerate(self.assets):
                if asset.asset_class == AssetClass.CASH_EQUIVALENT:
                    jumps[i] = 0.0
                elif asset.asset_class == AssetClass.FIXED_INCOME and asset.sector != "HighYield":
                    jumps[i] = -0.15 * common_jump  # flight-to-safety rally
                elif asset.asset_class == AssetClass.LEVERAGED:
                    jumps[i] = max(-0.45, 2.5 * common_jump)
                else:
                    jumps[i] = common_jump * (0.7 + 0.6 * float(self._rng.random()))

        log_returns = (drifts - 0.5 * vols**2) * dt + vols * sqrt_dt * correlated_z + jumps
        simple_returns = np.expm1(log_returns)

        # Apply explicit adversarial return overrides if provided
        if shock_override and shock_override.return_shocks:
            for ticker, ret_override in shock_override.return_shocks.items():
                idx = self._ticker_to_idx.get(ticker)
                if idx is not None:
                    simple_returns[idx] = max(-0.95, float(ret_override))

        # Floor prices at $0.50 to preserve positive price invariant
        self._prices = np.maximum(0.50, self._prices * (1.0 + simple_returns))

        quotes = self._build_quotes(
            daily_returns=simple_returns,
            regime=self._regime,
            adv_mult_override=shock_override.adv_multiplier_override if shock_override else None,
            spread_mult_override=shock_override.spread_multiplier_override if shock_override else None,
        )
        return MarketSnapshot(
            day_index=self._day_index,
            trade_date=self._current_date,
            regime=self._regime,
            quotes=quotes,
            risk_free_rate_annual=0.042,
        )

    def _build_quotes(
        self,
        daily_returns: np.ndarray,
        regime: MarketRegime,
        adv_mult_override: float | None,
        spread_mult_override: float | None,
    ) -> dict[str, MarketQuote]:
        params = self._regime_params[regime]
        spread_mult = spread_mult_override if spread_mult_override is not None else params.spread_multiplier
        adv_mult = adv_mult_override if adv_mult_override is not None else params.adv_multiplier

        quotes: dict[str, MarketQuote] = {}
        for i, asset in enumerate(self.assets):
            mid = quantize_price(max(0.50, float(self._prices[i])))
            # Daily stochastic volume noise around regime-adjusted ADV
            vol_noise = float(self._rng.uniform(0.80, 1.20)) if self._day_index > 0 else 1.0
            eff_adv_mult = adv_mult if asset.asset_class != AssetClass.CASH_EQUIVALENT else max(0.5, adv_mult)
            adv_raw = max(0.0, float(self._base_advs[i]) * eff_adv_mult * vol_noise)
            adv_shares = quantize_share(Decimal(str(adv_raw)), round_down=True)

            eff_spread_bps = float(self._base_spreads[i]) * spread_mult
            half_spread_ratio = Decimal(str(eff_spread_bps / 20000.0))
            half_spread = (mid * half_spread_ratio).quantize(Decimal("0.0001"), rounding=ROUND_DOWN)
            bid = max(Decimal("0.0100"), mid - half_spread)
            ask = mid + half_spread
            if bid > mid:
                bid = mid
            if ask < mid:
                ask = mid

            quotes[asset.ticker] = MarketQuote(
                ticker=asset.ticker,
                mid_price=mid,
                bid_price=bid,
                ask_price=ask,
                spread_bps=round(eff_spread_bps, 2),
                daily_volume_shares=adv_shares,
                daily_return=float(daily_returns[i]),
            )
        return quotes

    @staticmethod
    def _next_business_day(d: date) -> date:
        nxt = d + timedelta(days=1)
        while nxt.weekday() >= 5:
            nxt += timedelta(days=1)
        return nxt
