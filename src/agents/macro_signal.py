"""Macro & Quantitative Signal Agent: Bayesian regime inference and shrinkage covariance."""

from __future__ import annotations

from collections import deque

import numpy as np

from src.domain.models import Asset, AssetClass, MarketSnapshot, SignalSnapshot
from src.market.simulator import REGIME_ORDER, TRANSITION_MATRIX


class MacroSignalAgent:
    """Computes regime posteriors, EWMA shrinkage covariance, and Black-Litterman-style expected returns."""

    TRADING_DAYS_PER_YEAR = 252.0

    def __init__(
        self,
        assets: tuple[Asset, ...],
        lookback_days: int = 60,
        ewma_decay: float = 0.94,
        shrinkage_alpha: float = 0.22,
    ) -> None:
        self.assets = assets
        self.tickers: tuple[str, ...] = tuple(a.ticker for a in assets)
        self.n_assets = len(assets)
        self.lookback_days = lookback_days
        self.ewma_decay = ewma_decay
        self.shrinkage_alpha = shrinkage_alpha

        self._base_drifts = np.array([a.annual_drift for a in assets], dtype=np.float64)
        self._base_vols = np.array([a.annual_vol for a in assets], dtype=np.float64)
        self._is_cash_eq = np.array(
            [a.asset_class == AssetClass.CASH_EQUIVALENT for a in assets], dtype=bool
        )
        self._is_equity = np.array(
            [a.asset_class in (AssetClass.EQUITY, AssetClass.LEVERAGED) for a in assets],
            dtype=bool,
        )

        self._return_history: deque[np.ndarray] = deque(maxlen=lookback_days)
        self._regime_posterior = np.array([0.20, 0.55, 0.20, 0.05], dtype=np.float64)
        self._prior_cov = np.diag(self._base_vols**2)

    def observe_and_infer(self, snapshot: MarketSnapshot) -> SignalSnapshot:
        """Ingest daily market snapshot and emit updated macro regime and return/risk estimates."""
        daily_rets = np.array(
            [snapshot.quotes[t].daily_return for t in self.tickers], dtype=np.float64
        )
        if snapshot.day_index > 0:
            self._return_history.append(daily_rets)
            self._update_regime_posterior(daily_rets)

        cov_annual = self._estimate_shrinkage_covariance()
        mu_annual = self._estimate_expected_returns(snapshot.risk_free_rate_annual)
        realized_mkt_vol = self._estimate_market_vol()

        probs = {
            reg: float(self._regime_posterior[idx]) for idx, reg in enumerate(REGIME_ORDER)
        }
        inferred_regime = REGIME_ORDER[int(np.argmax(self._regime_posterior))]

        return SignalSnapshot(
            day_index=snapshot.day_index,
            inferred_regime=inferred_regime,
            regime_probabilities=probs,
            tickers=self.tickers,
            expected_returns_annual=tuple(float(x) for x in mu_annual),
            covariance_matrix_annual=tuple(tuple(float(v) for v in row) for row in cov_annual),
            realized_market_vol_annual=realized_mkt_vol,
        )

    def _update_regime_posterior(self, daily_rets: np.ndarray) -> None:
        """Bayesian HMM filter step using observed equity cross-sectional return and realized vol."""
        prior = TRANSITION_MATRIX.T @ self._regime_posterior
        eq_ret = float(np.mean(daily_rets[self._is_equity])) if np.any(self._is_equity) else 0.0

        # Use short-window realized equity vol if available, else instantaneous proxy
        if len(self._return_history) >= 5:
            recent = np.array(list(self._return_history)[-10:], dtype=np.float64)
            eq_series = np.mean(recent[:, self._is_equity], axis=1)
            obs_vol_ann = float(np.std(eq_series, ddof=1) * np.sqrt(self.TRADING_DAYS_PER_YEAR))
        else:
            obs_vol_ann = abs(eq_ret) * np.sqrt(self.TRADING_DAYS_PER_YEAR)

        # Regime Gaussian signatures (mean daily equity ret, expected annualized vol)
        signatures = (
            (0.00045, 0.12),  # BULL_LOW_VOL
            (0.00020, 0.16),  # SIDEWAYS_NORMAL
            (-0.00060, 0.27),  # BEAR_HIGH_VOL
            (-0.00180, 0.44),  # CRISIS_LIQUIDITY_CRUNCH
        )
        log_likes = np.zeros(len(REGIME_ORDER), dtype=np.float64)
        for idx, (mu_d, vol_ann) in enumerate(signatures):
            sig_d = vol_ann / np.sqrt(self.TRADING_DAYS_PER_YEAR)
            ll_ret = -0.5 * ((eq_ret - mu_d) / max(sig_d, 1e-4)) ** 2 - np.log(sig_d)
            ll_vol = -0.5 * ((obs_vol_ann - vol_ann) / 0.06) ** 2
            log_likes[idx] = ll_ret + 0.65 * ll_vol

        log_post = np.log(np.maximum(prior, 1e-12)) + log_likes
        log_post -= np.max(log_post)
        post = np.exp(log_post)
        self._regime_posterior = post / np.sum(post)

    def _estimate_shrinkage_covariance(self) -> np.ndarray:
        """Compute annualized EWMA covariance shrunk toward structural prior and PSD-floored."""
        if len(self._return_history) < 10:
            vol_scale = (
                0.85 * self._regime_posterior[0]
                + 1.00 * self._regime_posterior[1]
                + 1.45 * self._regime_posterior[2]
                + 2.00 * self._regime_posterior[3]
            )
            cov = self._prior_cov * (vol_scale**2)
            return cov

        rets = np.array(self._return_history, dtype=np.float64)
        t_len = rets.shape[0]
        weights = np.array(
            [self.ewma_decay ** (t_len - 1 - k) for k in range(t_len)], dtype=np.float64
        )
        weights /= np.sum(weights)
        mean_r = weights @ rets
        centered = rets - mean_r
        sample_cov_ann = ((centered * weights[:, None]).T @ centered) * self.TRADING_DAYS_PER_YEAR

        # Shrink toward diagonal + prior blend for numerical stability
        diag_target = np.diag(np.maximum(np.diag(sample_cov_ann), 1e-5))
        prior_target = 0.5 * diag_target + 0.5 * self._prior_cov
        cov = (1.0 - self.shrinkage_alpha) * sample_cov_ann + self.shrinkage_alpha * prior_target

        # Guarantee symmetry & strict positive definiteness
        cov = 0.5 * (cov + cov.T)
        eigvals, eigvecs = np.linalg.eigh(cov)
        eigvals = np.maximum(eigvals, 1e-5)
        return eigvecs @ np.diag(eigvals) @ eigvecs.T

    def _estimate_expected_returns(self, risk_free_rate: float) -> np.ndarray:
        """Combine regime-conditioned equilibrium drifts with shrunk cross-sectional momentum."""
        regime_mult = (
            1.15 * self._regime_posterior[0]
            + 0.90 * self._regime_posterior[1]
            - 0.30 * self._regime_posterior[2]
            - 0.85 * self._regime_posterior[3]
        )
        regime_mu = np.where(
            self._is_cash_eq,
            np.maximum(risk_free_rate, self._base_drifts),
            self._base_drifts * regime_mult,
        )

        if len(self._return_history) < 20:
            return regime_mu

        rets = np.array(self._return_history, dtype=np.float64)
        mom_20 = np.mean(rets[-20:], axis=0) * self.TRADING_DAYS_PER_YEAR
        # Gently clip momentum alpha so optimizer never chases transient noise
        mom_alpha = np.clip(mom_20 - regime_mu, -0.05, 0.05)
        mom_alpha = np.where(self._is_cash_eq, 0.0, mom_alpha)
        return 0.82 * regime_mu + 0.18 * (regime_mu + mom_alpha)

    def _estimate_market_vol(self) -> float:
        if len(self._return_history) < 5:
            return 0.15
        rets = np.array(list(self._return_history)[-20:], dtype=np.float64)
        eq_series = np.mean(rets[:, self._is_equity], axis=1)
        return float(np.std(eq_series, ddof=1) * np.sqrt(self.TRADING_DAYS_PER_YEAR))
