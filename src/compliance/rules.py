"""Stateless, zero-trust deterministic compliance verifier over immutable domain objects."""

from __future__ import annotations

from collections import defaultdict
from decimal import ROUND_HALF_EVEN, Decimal
from enum import Enum

import numpy as np
from pydantic import BaseModel, ConfigDict

from src.domain.ledger import Ledger
from src.domain.models import (
    CENT,
    ZERO_CENT,
    ZERO_SHARE,
    Asset,
    AssetClass,
    ClientProfile,
    ComplianceViolation,
    Fill,
    MarketSnapshot,
    Order,
    OrderSide,
    PortfolioState,
    PreTradeCheckResult,
)


class ComplianceRuleCode(str, Enum):
    """Canonical compliance rule identifiers."""

    INVALID_ORDER = "INVALID_ORDER"
    SUITABILITY_VIOLATION = "SUITABILITY_VIOLATION"
    NEGATIVE_POSITION = "NEGATIVE_POSITION"
    NEGATIVE_CASH = "NEGATIVE_CASH"
    CASH_RESERVE_BREACH = "CASH_RESERVE_BREACH"
    LIQUIDITY_ADV_CAP = "LIQUIDITY_ADV_CAP"
    TURNOVER_LIMIT = "TURNOVER_LIMIT"
    CONCENTRATION_CAP = "CONCENTRATION_CAP"
    ASSET_CLASS_BOUNDS = "ASSET_CLASS_BOUNDS"
    EX_ANTE_VOLATILITY_CAP = "EX_ANTE_VOLATILITY_CAP"
    DRAWDOWN_RISK_INCREASE = "DRAWDOWN_RISK_INCREASE"
    LEDGER_PARITY_BREACH = "LEDGER_PARITY_BREACH"


class PostTradeAuditResult(BaseModel):
    """Post-trade invariant verification result for a single account/day."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    passed: bool
    violations: tuple[ComplianceViolation, ...] = ()
    nav: Decimal
    cash_ratio: float
    realized_ex_ante_vol: float
    drawdown: float
    ledger_balanced: bool


class ComplianceEngine:
    """Zero-trust deterministic compliance engine independent of portfolio agents."""

    def __init__(
        self,
        assets: tuple[Asset, ...],
        impact_coeff_bps: float = 12.0,
    ) -> None:
        self.assets_by_ticker: dict[str, Asset] = {a.ticker: a for a in assets}
        self.impact_coeff_bps = impact_coeff_bps

    @staticmethod
    def estimate_execution_cost_rate(
        order_qty: Decimal,
        adv_shares: Decimal,
        fee_bps: Decimal,
        impact_coeff_bps: float,
    ) -> Decimal:
        """Conservative fee + market impact rate for pre-trade cash reservation."""
        if adv_shares <= ZERO_SHARE:
            return Decimal("1.0")
        participation = float(order_qty / adv_shares)
        impact_bps = impact_coeff_bps * float(np.sqrt(max(0.0, participation)))
        total_bps = float(fee_bps) + impact_bps + 2.0  # +2 bps safety cushion
        return Decimal(str(round(total_bps / 10000.0, 6)))

    @staticmethod
    def compute_portfolio_vol(
        weights: dict[str, float],
        tickers: tuple[str, ...],
        cov_matrix: tuple[tuple[float, ...], ...],
    ) -> float:
        """Compute annualized ex-ante portfolio volatility sqrt(w^T Sigma w)."""
        w = np.array([weights.get(t, 0.0) for t in tickers], dtype=np.float64)
        cov = np.array(cov_matrix, dtype=np.float64)
        var = float(w @ cov @ w)
        return float(np.sqrt(max(0.0, var)))

    def verify_pre_trade(
        self,
        client: ClientProfile,
        portfolio: PortfolioState,
        orders: tuple[Order, ...] | list[Order],
        snapshot: MarketSnapshot,
        tickers: tuple[str, ...],
        cov_matrix: tuple[tuple[float, ...], ...],
    ) -> PreTradeCheckResult:
        """Strictly validate proposed orders against all hard mandate and accounting invariants."""
        mandate = client.mandate
        prices = snapshot.mid_prices()
        pre_nav = portfolio.nav(prices)
        violations: list[ComplianceViolation] = []

        if pre_nav <= ZERO_CENT:
            violations.append(
                ComplianceViolation(
                    rule_code=ComplianceRuleCode.NEGATIVE_CASH.value,
                    client_id=client.client_id,
                    day_index=snapshot.day_index,
                    message="Account NAV is non-positive",
                    observed_value=str(pre_nav),
                    limit_value="> 0.00",
                )
            )
            return PreTradeCheckResult(
                approved=False,
                violations=tuple(violations),
                projected_nav=pre_nav,
                projected_cash=portfolio.cash,
                projected_vol_annual=0.0,
                projected_turnover=ZERO_CENT,
            )

        # Aggregate order deltas and check per-order suitability + ADV liquidity
        net_qty_delta: dict[str, Decimal] = defaultdict(lambda: ZERO_SHARE)
        sell_qty_total: dict[str, Decimal] = defaultdict(lambda: ZERO_SHARE)
        buy_qty_total: dict[str, Decimal] = defaultdict(lambda: ZERO_SHARE)
        abs_qty_total: dict[str, Decimal] = defaultdict(lambda: ZERO_SHARE)

        projected_cash = portfolio.cash
        total_buy_notional = ZERO_CENT
        total_sell_notional = ZERO_CENT
        buy_tickers: set[str] = set()
        sell_tickers: set[str] = set()

        for order in orders:
            if order.client_id != client.client_id or order.day_index != snapshot.day_index:
                violations.append(
                    ComplianceViolation(
                        rule_code=ComplianceRuleCode.INVALID_ORDER.value,
                        client_id=client.client_id,
                        day_index=snapshot.day_index,
                        ticker=order.ticker,
                        message="Order client_id or day_index mismatch",
                        observed_value=f"{order.client_id}:{order.day_index}",
                        limit_value=f"{client.client_id}:{snapshot.day_index}",
                    )
                )
                continue

            asset = self.assets_by_ticker.get(order.ticker)
            quote = snapshot.quotes.get(order.ticker)
            if asset is None or quote is None:
                violations.append(
                    ComplianceViolation(
                        rule_code=ComplianceRuleCode.INVALID_ORDER.value,
                        client_id=client.client_id,
                        day_index=snapshot.day_index,
                        ticker=order.ticker,
                        message="Unknown ticker or missing market quote",
                        observed_value=order.ticker,
                        limit_value="Valid universe ticker",
                    )
                )
                continue

            # Rule 1: Suitability for BUY orders (and disallow buying ineligible instruments)
            if order.side == OrderSide.BUY:
                eligible, reason = mandate.is_asset_eligible(asset)
                if not eligible:
                    violations.append(
                        ComplianceViolation(
                            rule_code=ComplianceRuleCode.SUITABILITY_VIOLATION.value,
                            client_id=client.client_id,
                            day_index=snapshot.day_index,
                            ticker=order.ticker,
                            message=f"Unsuitable BUY order: {reason}",
                            observed_value=order.ticker,
                            limit_value=mandate.mandate_id,
                        )
                    )
                buy_qty_total[order.ticker] += order.quantity
                net_qty_delta[order.ticker] += order.quantity
                buy_tickers.add(order.ticker)

                cost_rate = self.estimate_execution_cost_rate(
                    order.quantity,
                    quote.daily_volume_shares,
                    client.fee_bps,
                    self.impact_coeff_bps,
                )
                worst_notional = (order.quantity * quote.ask_price).quantize(
                    CENT, rounding=ROUND_HALF_EVEN
                )
                worst_cost = (worst_notional * cost_rate).quantize(CENT, rounding=ROUND_HALF_EVEN)
                projected_cash -= worst_notional + worst_cost
                total_buy_notional += worst_notional
            else:
                sell_qty_total[order.ticker] += order.quantity
                net_qty_delta[order.ticker] -= order.quantity
                sell_tickers.add(order.ticker)

                cost_rate = self.estimate_execution_cost_rate(
                    order.quantity,
                    quote.daily_volume_shares,
                    client.fee_bps,
                    self.impact_coeff_bps,
                )
                est_notional = (order.quantity * quote.bid_price).quantize(
                    CENT, rounding=ROUND_HALF_EVEN
                )
                est_cost = (est_notional * cost_rate).quantize(CENT, rounding=ROUND_HALF_EVEN)
                projected_cash += max(ZERO_CENT, est_notional - est_cost)
                total_sell_notional += est_notional

            abs_qty_total[order.ticker] += order.quantity

        # Rule 2: No shorting / no negative positions
        for ticker, s_qty in sell_qty_total.items():
            held = portfolio.positions.get(ticker, ZERO_SHARE)
            if s_qty > held:
                violations.append(
                    ComplianceViolation(
                        rule_code=ComplianceRuleCode.NEGATIVE_POSITION.value,
                        client_id=client.client_id,
                        day_index=snapshot.day_index,
                        ticker=ticker,
                        message="Sell quantity exceeds held position (shorting forbidden)",
                        observed_value=str(s_qty),
                        limit_value=str(held),
                    )
                )

        # Rule 3: ADV Liquidity Participation Cap (aggregate per ticker)
        for ticker, agg_qty in abs_qty_total.items():
            quote = snapshot.quotes.get(ticker)
            if quote is None:
                continue
            max_qty = quote.daily_volume_shares * mandate.adv_participation_cap
            if agg_qty > max_qty:
                violations.append(
                    ComplianceViolation(
                        rule_code=ComplianceRuleCode.LIQUIDITY_ADV_CAP.value,
                        client_id=client.client_id,
                        day_index=snapshot.day_index,
                        ticker=ticker,
                        message="Order quantity exceeds ADV participation cap",
                        observed_value=str(agg_qty),
                        limit_value=str(max_qty),
                    )
                )

        # Rule 4: Daily Turnover Limit (two-way turnover = (buys + sells) / (2 * NAV))
        two_way_turnover = (total_buy_notional + total_sell_notional) / (Decimal("2") * pre_nav)
        if two_way_turnover > mandate.max_daily_turnover + Decimal("0.0005"):
            violations.append(
                ComplianceViolation(
                    rule_code=ComplianceRuleCode.TURNOVER_LIMIT.value,
                    client_id=client.client_id,
                    day_index=snapshot.day_index,
                    message="Projected daily turnover exceeds mandate ceiling",
                    observed_value=f"{float(two_way_turnover):.4f}",
                    limit_value=f"{float(mandate.max_daily_turnover):.4f}",
                )
            )

        # Compute projected post-trade portfolio & NAV
        projected_positions: dict[str, Decimal] = dict(portfolio.positions)
        for ticker, delta in net_qty_delta.items():
            new_q = projected_positions.get(ticker, ZERO_SHARE) + delta
            if new_q > ZERO_SHARE:
                projected_positions[ticker] = new_q
            else:
                projected_positions.pop(ticker, None)

        projected_holdings_mv = ZERO_CENT
        for ticker, qty in projected_positions.items():
            if ticker in prices:
                projected_holdings_mv += (qty * prices[ticker]).quantize(
                    CENT, rounding=ROUND_HALF_EVEN
                )
        projected_nav = projected_cash + projected_holdings_mv

        # Rule 5: Negative cash & cash reserve floor
        if projected_cash < ZERO_CENT:
            violations.append(
                ComplianceViolation(
                    rule_code=ComplianceRuleCode.NEGATIVE_CASH.value,
                    client_id=client.client_id,
                    day_index=snapshot.day_index,
                    message="Projected post-trade cash is negative",
                    observed_value=str(projected_cash),
                    limit_value=">= 0.00",
                )
            )
        elif projected_nav > ZERO_CENT:
            pre_cash_ratio = portfolio.cash / pre_nav
            post_cash_ratio = projected_cash / projected_nav
            if post_cash_ratio < mandate.min_cash_reserve_pct:
                # Permit passive cash-drift repair ONLY if there are zero buys and cash ratio increases
                improving_repair = (
                    len(buy_tickers) == 0
                    and post_cash_ratio > pre_cash_ratio
                    and len(orders) > 0
                )
                if not improving_repair:
                    violations.append(
                        ComplianceViolation(
                            rule_code=ComplianceRuleCode.CASH_RESERVE_BREACH.value,
                            client_id=client.client_id,
                            day_index=snapshot.day_index,
                            message="Projected cash ratio violates minimum reserve requirement",
                            observed_value=f"{float(post_cash_ratio):.4f}",
                            limit_value=f">= {float(mandate.min_cash_reserve_pct):.4f}",
                        )
                    )

        # Compute pre-trade and post-trade weights
        pre_weights = portfolio.weights(prices)
        post_weights: dict[str, float] = {}
        if projected_nav > ZERO_CENT:
            pnav_f = float(projected_nav)
            for ticker, qty in projected_positions.items():
                if ticker in prices and qty > ZERO_SHARE:
                    mv = (qty * prices[ticker]).quantize(CENT, rounding=ROUND_HALF_EVEN)
                    post_weights[ticker] = float(mv) / pnav_f

        # Rule 6: Single-asset concentration cap (allow passive-drift reduction)
        max_w = float(mandate.max_single_asset_weight)
        for ticker, w_post in post_weights.items():
            w_pre = pre_weights.get(ticker, 0.0)
            if w_post > max_w + 1e-4:
                is_trimming = (ticker not in buy_tickers) and (w_post <= w_pre + 1e-6)
                if not is_trimming:
                    violations.append(
                        ComplianceViolation(
                            rule_code=ComplianceRuleCode.CONCENTRATION_CAP.value,
                            client_id=client.client_id,
                            day_index=snapshot.day_index,
                            ticker=ticker,
                            message="Single-asset weight exceeds concentration limit",
                            observed_value=f"{w_post:.4f}",
                            limit_value=f"<= {max_w:.4f}",
                        )
                    )

        # Rule 7: Asset-class bounds (allow monotonic progression toward bounds during ramp/drift repair)
        pre_ac_weights: dict[AssetClass, float] = defaultdict(float)
        post_ac_weights: dict[AssetClass, float] = defaultdict(float)
        ac_bought: set[AssetClass] = set()
        ac_sold: set[AssetClass] = set()
        for t, w in pre_weights.items():
            if t in self.assets_by_ticker:
                pre_ac_weights[self.assets_by_ticker[t].asset_class] += w
        for t, w in post_weights.items():
            if t in self.assets_by_ticker:
                post_ac_weights[self.assets_by_ticker[t].asset_class] += w
        for t in buy_tickers:
            if t in self.assets_by_ticker:
                ac_bought.add(self.assets_by_ticker[t].asset_class)
        for t in sell_tickers:
            if t in self.assets_by_ticker:
                ac_sold.add(self.assets_by_ticker[t].asset_class)

        for ac, (lo_d, hi_d) in mandate.asset_class_bounds.items():
            lo, hi = float(lo_d), float(hi_d)
            w_pre_ac = pre_ac_weights.get(ac, 0.0)
            w_post_ac = post_ac_weights.get(ac, 0.0)
            if w_post_ac > hi + 5e-4 and ((ac in ac_bought) or not (w_post_ac < w_pre_ac - 1e-6)):
                violations.append(
                    ComplianceViolation(
                        rule_code=ComplianceRuleCode.ASSET_CLASS_BOUNDS.value,
                        client_id=client.client_id,
                        day_index=snapshot.day_index,
                        message=f"Asset class {ac.value} exceeds upper bound",
                        observed_value=f"{w_post_ac:.4f}",
                        limit_value=f"<= {hi:.4f}",
                    )
                )
            if w_post_ac < lo - 5e-4 and len(orders) > 0:
                # If already >= lo pre-trade, dropping below lo is forbidden.
                # If already < lo pre-trade (e.g., initial ramp-up or crash drift),
                # disallow selling that class or materially decreasing its weight.
                if w_pre_ac >= lo - 5e-4:
                    violations.append(
                        ComplianceViolation(
                            rule_code=ComplianceRuleCode.ASSET_CLASS_BOUNDS.value,
                            client_id=client.client_id,
                            day_index=snapshot.day_index,
                            message=f"Asset class {ac.value} violates lower bound",
                            observed_value=f"{w_post_ac:.4f}",
                            limit_value=f">= {lo:.4f}",
                        )
                    )
                elif (ac in ac_sold) or (w_post_ac < w_pre_ac - 1e-3):
                    violations.append(
                        ComplianceViolation(
                            rule_code=ComplianceRuleCode.ASSET_CLASS_BOUNDS.value,
                            client_id=client.client_id,
                            day_index=snapshot.day_index,
                            message=f"Asset class {ac.value} worsens existing lower bound deficit",
                            observed_value=f"{w_post_ac:.4f}",
                            limit_value=f">= {lo:.4f}",
                        )
                    )

        # Rule 8: Ex-ante annualized volatility ceiling
        pre_vol = self.compute_portfolio_vol(pre_weights, tickers, cov_matrix)
        post_vol = self.compute_portfolio_vol(post_weights, tickers, cov_matrix)
        if (
            post_vol > mandate.max_vol_annual + 5e-4
            and len(orders) > 0
            and post_vol > pre_vol - 1e-6
        ):
            violations.append(
                ComplianceViolation(
                    rule_code=ComplianceRuleCode.EX_ANTE_VOLATILITY_CAP.value,
                    client_id=client.client_id,
                    day_index=snapshot.day_index,
                    message="Projected ex-ante volatility exceeds mandate maximum",
                    observed_value=f"{post_vol:.4f}",
                    limit_value=f"<= {mandate.max_vol_annual:.4f}",
                )
            )

        # Rule 9: Drawdown circuit breaker (forbid risk-increasing trades near drawdown limit)
        dd = portfolio.drawdown(prices)
        if dd >= 0.80 * mandate.max_drawdown_limit and len(orders) > 0 and post_vol > pre_vol + 1e-5:
            violations.append(
                ComplianceViolation(
                    rule_code=ComplianceRuleCode.DRAWDOWN_RISK_INCREASE.value,
                    client_id=client.client_id,
                    day_index=snapshot.day_index,
                    message="Drawdown circuit breaker forbids risk-increasing rebalance",
                    observed_value=f"dd={dd:.4f}, post_vol={post_vol:.4f}",
                    limit_value=f"pre_vol={pre_vol:.4f}",
                )
            )

        return PreTradeCheckResult(
            approved=len(violations) == 0,
            violations=tuple(violations),
            projected_nav=projected_nav,
            projected_cash=projected_cash,
            projected_vol_annual=post_vol,
            projected_turnover=two_way_turnover,
        )

    def verify_post_trade(
        self,
        client: ClientProfile,
        portfolio: PortfolioState,
        fills: tuple[Fill, ...] | list[Fill],
        snapshot: MarketSnapshot,
        ledger: Ledger,
        tickers: tuple[str, ...],
        cov_matrix: tuple[tuple[float, ...], ...],
    ) -> PostTradeAuditResult:
        """Verify hard post-trade invariants: zero negative cash/positions, suitability of fills, ledger parity."""
        prices = snapshot.mid_prices()
        violations: list[ComplianceViolation] = []
        mandate = client.mandate

        # 1. Zero negative cash
        if portfolio.cash < ZERO_CENT:
            violations.append(
                ComplianceViolation(
                    rule_code=ComplianceRuleCode.NEGATIVE_CASH.value,
                    client_id=client.client_id,
                    day_index=snapshot.day_index,
                    message="Post-trade cash balance is negative",
                    observed_value=str(portfolio.cash),
                    limit_value=">= 0.00",
                )
            )

        # 2. Zero negative positions & zero unsuitable holdings acquired
        for ticker, qty in portfolio.positions.items():
            if qty < ZERO_SHARE:
                violations.append(
                    ComplianceViolation(
                        rule_code=ComplianceRuleCode.NEGATIVE_POSITION.value,
                        client_id=client.client_id,
                        day_index=snapshot.day_index,
                        ticker=ticker,
                        message="Negative security position detected",
                        observed_value=str(qty),
                        limit_value=">= 0.0000",
                    )
                )
            asset = self.assets_by_ticker.get(ticker)
            if asset is not None:
                eligible, reason = mandate.is_asset_eligible(asset)
                if not eligible:
                    violations.append(
                        ComplianceViolation(
                            rule_code=ComplianceRuleCode.SUITABILITY_VIOLATION.value,
                            client_id=client.client_id,
                            day_index=snapshot.day_index,
                            ticker=ticker,
                            message=f"Ineligible security held post-trade: {reason}",
                            observed_value=ticker,
                            limit_value=mandate.mandate_id,
                        )
                    )

        # 3. Verify every fill was suitable & positive
        for fill in fills:
            if fill.side == OrderSide.BUY:
                asset = self.assets_by_ticker.get(fill.ticker)
                if asset is None or not mandate.is_asset_eligible(asset)[0]:
                    violations.append(
                        ComplianceViolation(
                            rule_code=ComplianceRuleCode.SUITABILITY_VIOLATION.value,
                            client_id=client.client_id,
                            day_index=snapshot.day_index,
                            ticker=fill.ticker,
                            message="Unsuitable BUY fill executed",
                            observed_value=fill.fill_id,
                            limit_value=mandate.mandate_id,
                        )
                    )

        # 4. Exact double-entry ledger parity
        parity = ledger.verify_parity(client.client_id, portfolio, prices)
        if not parity.is_balanced:
            violations.append(
                ComplianceViolation(
                    rule_code=ComplianceRuleCode.LEDGER_PARITY_BREACH.value,
                    client_id=client.client_id,
                    day_index=snapshot.day_index,
                    message=(
                        f"Ledger parity discrepancy: trial={parity.trial_balance_diff}, "
                        f"cash={parity.cash_diff}, shares={parity.max_share_diff}, "
                        f"identity={parity.accounting_identity_diff}, nav={parity.nav_parity_diff}"
                    ),
                    observed_value="unbalanced",
                    limit_value="0.00",
                )
            )

        nav = portfolio.nav(prices)
        cash_ratio = float(portfolio.cash / nav) if nav > ZERO_CENT else 0.0
        weights = portfolio.weights(prices)
        vol = self.compute_portfolio_vol(weights, tickers, cov_matrix)
        dd = portfolio.drawdown(prices)

        return PostTradeAuditResult(
            passed=len(violations) == 0,
            violations=tuple(violations),
            nav=nav,
            cash_ratio=cash_ratio,
            realized_ex_ante_vol=vol,
            drawdown=dd,
            ledger_balanced=parity.is_balanced,
        )
