"""Portfolio Optimization Agent: mandate-constrained convex Mean-Variance with turnover penalty."""

from __future__ import annotations

from collections import defaultdict

import numpy as np
from scipy.optimize import minimize

from src.agents.base import RebalanceProposal
from src.domain.models import (
    Asset,
    AssetClass,
    ClientProfile,
    MarketSnapshot,
    PortfolioState,
    SignalSnapshot,
)


class PortfolioOptimizationAgent:
    """Solves per-account convex QP with analytical gradients, drawdown de-risking, and safe fallback."""

    def __init__(
        self,
        assets: tuple[Asset, ...],
        turnover_penalty_bps: float = 18.0,
    ) -> None:
        self.assets = assets
        self.assets_by_ticker: dict[str, Asset] = {a.ticker: a for a in assets}
        self.tickers: tuple[str, ...] = tuple(a.ticker for a in assets)
        self.ticker_to_idx: dict[str, int] = {a.ticker: i for i, a in enumerate(assets)}
        self.turnover_penalty = turnover_penalty_bps / 10000.0
        self._last_targets: dict[str, dict[str, float]] = {}
        self._last_target_cash: dict[str, float] = {}

    def propose(
        self,
        client: ClientProfile,
        client_slot: int,
        portfolio: PortfolioState,
        snapshot: MarketSnapshot,
        signal: SignalSnapshot,
    ) -> RebalanceProposal:
        """Evaluate drift/risk triggers and compute optimal mandate-compliant target weights."""
        prices = snapshot.mid_prices()
        mandate = client.mandate
        curr_weights = portfolio.weights(prices)
        nav = portfolio.nav(prices)
        cash_ratio = float(portfolio.cash / nav) if float(nav) > 0 else 1.0
        dd = portfolio.drawdown(prices)

        cov_full = np.array(signal.covariance_matrix_annual, dtype=np.float64)
        mu_full = np.array(signal.expected_returns_annual, dtype=np.float64)
        w_vec_curr = np.array([curr_weights.get(t, 0.0) for t in self.tickers], dtype=np.float64)
        curr_vol = float(np.sqrt(max(0.0, float(w_vec_curr @ cov_full @ w_vec_curr))))

        trigger_reason = self._check_trigger(
            client=client,
            client_slot=client_slot,
            day_index=snapshot.day_index,
            curr_weights=curr_weights,
            cash_ratio=cash_ratio,
            curr_vol=curr_vol,
            drawdown=dd,
            signal=signal,
        )
        if trigger_reason is None:
            return RebalanceProposal(
                client_id=client.client_id,
                day_index=snapshot.day_index,
                target_weights=curr_weights,
                target_cash_weight=cash_ratio,
                rebalance_triggered=False,
                trigger_reason="within_no_trade_band",
                solver_status="skipped",
            )

        # Subset to mandate-eligible universe
        elig_indices = [
            i for i, asset in enumerate(self.assets) if mandate.is_asset_eligible(asset)[0]
        ]
        if not elig_indices:
            return RebalanceProposal(
                client_id=client.client_id,
                day_index=snapshot.day_index,
                target_weights={},
                target_cash_weight=1.0,
                rebalance_triggered=True,
                trigger_reason=trigger_reason,
                solver_status="no_eligible_assets",
            )

        elig_assets = [self.assets[i] for i in elig_indices]
        elig_tickers = [a.ticker for a in elig_assets]
        mu_sub = mu_full[elig_indices]
        cov_sub = cov_full[np.ix_(elig_indices, elig_indices)]
        w_curr_sub = np.array([curr_weights.get(t, 0.0) for t in elig_tickers], dtype=np.float64)

        # Compute feasible target invested sum = 1 - target_cash_weight
        sum_lo = sum(float(lo) for lo, _ in mandate.asset_class_bounds.values())
        max_investable_cap = max(0.0, 1.0 - float(mandate.min_cash_reserve_pct) - 0.012)
        base_cash_target = float(mandate.min_cash_reserve_pct) + 0.015

        stress_prob = signal.regime_probabilities.get(
            next(iter(signal.regime_probabilities)), 0.0
        )
        dd_ratio = dd / max(mandate.max_drawdown_limit, 1e-4)
        extra_cash = 0.0
        if dd_ratio >= 0.60:
            extra_cash += min(0.18, 0.25 * (dd_ratio - 0.50))
        if signal.inferred_regime.value in ("BEAR_HIGH_VOL", "CRISIS_LIQUIDITY_CRUNCH"):
            extra_cash += 0.04
        _ = stress_prob  # kept explicit for readability

        target_cash = min(
            max(base_cash_target + extra_cash, float(mandate.min_cash_reserve_pct) + 0.012),
            max(float(mandate.min_cash_reserve_pct) + 0.012, 1.0 - sum_lo - 0.015),
        )
        invest_sum = max(sum_lo + 0.005, min(max_investable_cap, 1.0 - target_cash))
        target_cash = 1.0 - invest_sum

        # Effective risk aversion scales with target_vol, macro stress, and drawdown proximity
        base_gamma = 0.06 / max(mandate.target_vol_annual**2, 1e-4)
        bear_p = signal.regime_probabilities.get(
            # Safe lookup by enum value
            next(k for k in signal.regime_probabilities if k.value == "BEAR_HIGH_VOL"),
            0.0,
        )
        crisis_p = signal.regime_probabilities.get(
            next(k for k in signal.regime_probabilities if k.value == "CRISIS_LIQUIDITY_CRUNCH"),
            0.0,
        )
        stress_mult = 1.0 + 1.2 * bear_p + 2.8 * crisis_p + (2.5 * max(0.0, dd_ratio - 0.5))
        gamma_eff = base_gamma * stress_mult

        # Solve SLSQP convex QP with analytical gradients
        w_opt, status = self._solve_qp(
            client=client,
            elig_assets=elig_assets,
            mu=mu_sub,
            cov=cov_sub,
            w_curr=w_curr_sub,
            invest_sum=invest_sum,
            gamma=gamma_eff,
        )

        target_weights = {
            t: float(round(w_opt[idx], 6))
            for idx, t in enumerate(elig_tickers)
            if w_opt[idx] > 1e-5
        }
        actual_target_cash = float(round(1.0 - sum(target_weights.values()), 6))
        self._last_targets[client.client_id] = target_weights
        self._last_target_cash[client.client_id] = actual_target_cash

        return RebalanceProposal(
            client_id=client.client_id,
            day_index=snapshot.day_index,
            target_weights=target_weights,
            target_cash_weight=actual_target_cash,
            rebalance_triggered=True,
            trigger_reason=trigger_reason,
            solver_status=status,
        )

    def _check_trigger(
        self,
        client: ClientProfile,
        client_slot: int,
        day_index: int,
        curr_weights: dict[str, float],
        cash_ratio: float,
        curr_vol: float,
        drawdown: float,
        signal: SignalSnapshot,
    ) -> str | None:
        mandate = client.mandate
        # 1. Initial capital deployment or unexpected excess cash relative to last target
        expected_cash = self._last_target_cash.get(
            client.client_id, float(mandate.min_cash_reserve_pct)
        )
        if client.client_id not in self._last_targets or cash_ratio > expected_cash + 0.045:
            return "initial_or_excess_cash_deployment"
        if cash_ratio < float(mandate.min_cash_reserve_pct) + 0.004:
            return "cash_reserve_cushion_repair"

        # 2. Passive single-asset concentration or ineligible holding check (80 bps hysteresis vs target)
        for t, w in curr_weights.items():
            if w > float(mandate.max_single_asset_weight) - 0.001:
                return f"concentration_trim_{t}"
            asset = self.assets_by_ticker.get(t)
            if asset is not None and not mandate.is_asset_eligible(asset)[0]:
                return f"ineligible_holding_exit_{t}"

        # 3. Asset class bound drift (only check lower bound when lo > 0; optimizer targets +0.006 inside)
        ac_weights: dict[AssetClass, float] = defaultdict(float)
        for t, w in curr_weights.items():
            ac_weights[self.assets_by_ticker[t].asset_class] += w
        for ac, (lo_d, hi_d) in mandate.asset_class_bounds.items():
            w_ac = ac_weights.get(ac, 0.0)
            lo_f, hi_f = float(lo_d), float(hi_d)
            if (lo_f > 0.0 and w_ac < lo_f + 0.0005) or (hi_f < 1.0 and w_ac > hi_f - 0.0005):
                return f"asset_class_drift_{ac.value}"

        # 4. Volatility or drawdown alert
        if curr_vol > 0.94 * mandate.max_vol_annual:
            return "volatility_ceiling_derisk"
        if drawdown >= 0.70 * mandate.max_drawdown_limit:
            return "drawdown_circuit_breaker"

        # 5. Drift vs previous optimal target
        last = self._last_targets.get(client.client_id)
        if last is not None:
            all_t = set(last.keys()) | set(curr_weights.keys())
            max_drift = max(abs(curr_weights.get(t, 0.0) - last.get(t, 0.0)) for t in all_t)
            if max_drift >= mandate.rebalance_drift_threshold:
                return "weight_drift_threshold"

        # 6. Staggered weekly tactical refresh or crisis transition
        if day_index % 5 == client_slot % 5:
            return "scheduled_weekly_rebalance"
        if signal.inferred_regime.value == "CRISIS_LIQUIDITY_CRUNCH":
            return "crisis_regime_defense"
        return None

    def _solve_qp(
        self,
        client: ClientProfile,
        elig_assets: list[Asset],
        mu: np.ndarray,
        cov: np.ndarray,
        w_curr: np.ndarray,
        invest_sum: float,
        gamma: float,
    ) -> tuple[np.ndarray, str]:
        mandate = client.mandate
        m = len(elig_assets)
        max_single = float(mandate.max_single_asset_weight)

        # Box bounds per eligible asset (keep 0.008 safety cushion below hard single-asset cap)
        ub = np.zeros(m, dtype=np.float64)
        for i, a in enumerate(elig_assets):
            _, ac_hi = mandate.asset_class_bounds.get(a.asset_class, (0, 1))
            ub[i] = max(0.0, min(max_single - 0.008, float(ac_hi)))
        bounds = [(0.0, float(ub[i])) for i in range(m)]

        # Construct guaranteed-feasible defensive baseline x0
        x_base = self._build_feasible_baseline(elig_assets, ub, mandate.asset_class_bounds, invest_sum)

        # Warm-start from w_curr if close to sum, else from x_base
        if np.sum(w_curr) > 0.2:
            x0 = np.clip(w_curr, 0.0, ub)
            s = float(np.sum(x0))
            x0 = x0 * (invest_sum / s) if s > 1e-6 else x_base
            x0 = np.clip(x0, 0.0, ub)
            if abs(float(np.sum(x0)) - invest_sum) > 1e-3:
                x0 = x_base
        else:
            x0 = x_base

        # Linear & quadratic constraints for SLSQP
        constraints: list[dict] = [
            {
                "type": "eq",
                "fun": lambda w: float(np.sum(w) - invest_sum),
                "jac": lambda w: np.ones(m, dtype=np.float64),
            }
        ]

        ac_groups: dict[AssetClass, list[int]] = defaultdict(list)
        for i, a in enumerate(elig_assets):
            ac_groups[a.asset_class].append(i)

        for ac, (lo_d, hi_d) in mandate.asset_class_bounds.items():
            idxs = ac_groups.get(ac, [])
            lo, hi = float(lo_d), float(hi_d)
            if not idxs:
                continue
            row = np.zeros(m, dtype=np.float64)
            row[idxs] = 1.0
            margin = 0.006 if (hi - lo) > 0.025 else 0.0
            if lo > 0.0:
                lo_eff = lo + margin
                constraints.append(
                    {
                        "type": "ineq",
                        "fun": lambda w, r=row, b=lo_eff: float(r @ w - b),
                        "jac": lambda w, r=row: r,
                    }
                )
            if hi < 1.0:
                hi_eff = hi - margin
                constraints.append(
                    {
                        "type": "ineq",
                        "fun": lambda w, r=row, b=hi_eff: float(b - r @ w),
                        "jac": lambda w, r=row: -r,
                    }
                )

        vol_cap_sq = (0.90 * mandate.max_vol_annual) ** 2
        constraints.append(
            {
                "type": "ineq",
                "fun": lambda w: float(vol_cap_sq - (w @ cov @ w)),
                "jac": lambda w: -2.0 * (cov @ w),
            }
        )

        eps_smooth = 1e-6
        kappa = self.turnover_penalty

        def objective(w: np.ndarray) -> float:
            diff = w - w_curr
            l1_smooth = float(np.sum(np.sqrt(diff * diff + eps_smooth)))
            return float(-mu @ w + 0.5 * gamma * (w @ cov @ w) + kappa * l1_smooth)

        def objective_jac(w: np.ndarray) -> np.ndarray:
            diff = w - w_curr
            grad_l1 = diff / np.sqrt(diff * diff + eps_smooth)
            return -mu + gamma * (cov @ w) + kappa * grad_l1

        res = minimize(
            objective,
            x0,
            method="SLSQP",
            jac=objective_jac,
            bounds=bounds,
            constraints=constraints,
            options={"maxiter": 60, "ftol": 1e-7, "disp": False},
        )

        w_sol = np.clip(res.x, 0.0, ub)
        if res.success and self._is_feasible(w_sol, elig_assets, cov, mandate.asset_class_bounds, vol_cap_sq, invest_sum):
            return w_sol, "optimal"

        # Retry from guaranteed-feasible baseline if warm start failed
        res2 = minimize(
            objective,
            x_base,
            method="SLSQP",
            jac=objective_jac,
            bounds=bounds,
            constraints=constraints,
            options={"maxiter": 80, "ftol": 1e-7, "disp": False},
        )
        w_sol2 = np.clip(res2.x, 0.0, ub)
        if res2.success and self._is_feasible(w_sol2, elig_assets, cov, mandate.asset_class_bounds, vol_cap_sq, invest_sum):
            return w_sol2, "optimal_cold_start"

        return x_base, "fallback_feasible_baseline"

    @staticmethod
    def _build_feasible_baseline(
        elig_assets: list[Asset],
        ub: np.ndarray,
        ac_bounds: dict[AssetClass, tuple],
        invest_sum: float,
    ) -> np.ndarray:
        """Construct an analytical defensive allocation guaranteed to satisfy box and class bounds."""
        m = len(elig_assets)
        w = np.zeros(m, dtype=np.float64)
        ac_groups: dict[AssetClass, list[int]] = defaultdict(list)
        for i, a in enumerate(elig_assets):
            ac_groups[a.asset_class].append(i)

        # 1. Satisfy lower bounds using lowest-risk assets in each class
        for ac, (lo_d, _) in ac_bounds.items():
            lo = float(lo_d)
            if lo <= 0:
                continue
            idxs = sorted(ac_groups.get(ac, []), key=lambda k: elig_assets[k].annual_vol)
            rem = lo + 0.003
            for i in idxs:
                if rem <= 0:
                    break
                add = min(ub[i] - w[i], rem)
                w[i] += add
                rem -= add

        # 2. Fill remaining investable budget into lowest-volatility eligible assets respecting class hi
        rem_total = invest_sum - float(np.sum(w))
        if rem_total > 1e-6:
            order_safe = sorted(range(m), key=lambda k: elig_assets[k].annual_vol)
            for i in order_safe:
                if rem_total <= 1e-8:
                    break
                ac = elig_assets[i].asset_class
                _, hi_d = ac_bounds.get(ac, (0, 1))
                ac_curr = sum(w[j] for j in ac_groups[ac])
                room_ac = max(0.0, float(hi_d) - 0.003 - ac_curr)
                room_box = max(0.0, ub[i] - w[i])
                add = min(rem_total, room_ac, room_box)
                w[i] += add
                rem_total -= add
        return w

    @staticmethod
    def _is_feasible(
        w: np.ndarray,
        elig_assets: list[Asset],
        cov: np.ndarray,
        ac_bounds: dict[AssetClass, tuple],
        vol_cap_sq: float,
        invest_sum: float,
    ) -> bool:
        if abs(float(np.sum(w)) - invest_sum) > 2e-3:
            return False
        if float(w @ cov @ w) > vol_cap_sq * 1.05:
            return False
        ac_sums: dict[AssetClass, float] = defaultdict(float)
        for i, a in enumerate(elig_assets):
            ac_sums[a.asset_class] += float(w[i])
        for ac, (lo_d, hi_d) in ac_bounds.items():
            s = ac_sums.get(ac, 0.0)
            if s < float(lo_d) - 1e-3 or s > float(hi_d) + 1e-3:
                return False
        return True
