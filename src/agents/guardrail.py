"""Risk & Compliance Guardrail Agent: zero-trust pre-trade filter, repair loop, and circuit breaker."""

from __future__ import annotations

from collections import defaultdict
from decimal import ROUND_DOWN, ROUND_HALF_EVEN, ROUND_UP, Decimal

from src.agents.base import GuardrailDecision, RebalanceProposal
from src.compliance.rules import ComplianceEngine
from src.domain.models import (
    CENT,
    ZERO_CENT,
    ZERO_SHARE,
    Asset,
    AssetClass,
    ClientProfile,
    ComplianceViolation,
    MarketSnapshot,
    Order,
    OrderSide,
    PortfolioState,
    RiskTier,
    SignalSnapshot,
    quantize_share,
)


class RiskComplianceGuardrailAgent:
    """Independently sanitizes, repairs, and verifies every trade batch via ComplianceEngine."""

    def __init__(
        self,
        assets: tuple[Asset, ...],
        compliance_engine: ComplianceEngine,
    ) -> None:
        self.assets = assets
        self.assets_by_ticker: dict[str, Asset] = {a.ticker: a for a in assets}
        self.compliance_engine = compliance_engine

    def filter_and_verify(
        self,
        client: ClientProfile,
        portfolio: PortfolioState,
        proposal: RebalanceProposal,
        snapshot: MarketSnapshot,
        signal: SignalSnapshot,
    ) -> GuardrailDecision:
        """Transform a proposal into compliance-verified orders (or safely block/repair)."""
        mandate = client.mandate
        prices = snapshot.mid_prices()
        nav = portfolio.nav(prices)
        nav_f = float(nav)
        if nav <= ZERO_CENT:
            return GuardrailDecision(
                client_id=client.client_id,
                day_index=snapshot.day_index,
                approved_orders=(),
                was_repaired=True,
                repair_notes=("Non-positive NAV: trading halted",),
            )

        curr_weights = portfolio.weights(prices)
        cash_ratio = float(portfolio.cash / nav)
        dd = portfolio.drawdown(prices)
        in_dd_breaker = dd >= 0.80 * mandate.max_drawdown_limit

        repair_notes: list[str] = []
        was_repaired = False

        # Step 1: Detect passive breaches even when optimizer did not trigger
        passive_breach = self._has_passive_breach(client, portfolio, curr_weights, cash_ratio)
        if not proposal.rebalance_triggered and not passive_breach:
            return GuardrailDecision(
                client_id=client.client_id,
                day_index=snapshot.day_index,
                approved_orders=(),
            )

        # Step 2: Sanitize target weights (eligibility, single-asset cap, cash buffer, drawdown defense)
        sanitized_weights: dict[str, float] = {}
        for ticker, w in proposal.target_weights.items():
            asset = self.assets_by_ticker.get(ticker)
            if asset is None or ticker not in snapshot.quotes:
                was_repaired = True
                repair_notes.append(f"Removed unknown ticker {ticker}")
                continue
            eligible, reason = mandate.is_asset_eligible(asset)
            if not eligible:
                was_repaired = True
                repair_notes.append(f"Blocked ineligible {ticker}: {reason}")
                continue
            if w <= 0.0:
                continue
            # Under drawdown circuit breaker, forbid increasing weights on RiskTier >= BALANCED
            curr_w = curr_weights.get(ticker, 0.0)
            if in_dd_breaker and asset.risk_tier >= RiskTier.BALANCED and w > curr_w:
                sanitized_weights[ticker] = curr_w
                was_repaired = True
                repair_notes.append(f"Drawdown breaker capped {ticker} increase")
                continue
            capped_w = min(float(w), float(mandate.max_single_asset_weight))
            if capped_w < w - 1e-6:
                was_repaired = True
                repair_notes.append(f"Capped {ticker} concentration to {capped_w:.4f}")
            sanitized_weights[ticker] = capped_w

        # Ensure passive cash reserve repair if cash dropped below floor
        if cash_ratio < float(mandate.min_cash_reserve_pct):
            was_repaired = True
            repair_notes.append("Enforced cash reserve restoration (zero buys)")
            target_invest = max(0.0, 1.0 - float(mandate.min_cash_reserve_pct) - 0.008)
            curr_sum = sum(sanitized_weights.values())
            if curr_sum > target_invest and curr_sum > 0:
                scale = target_invest / curr_sum
                sanitized_weights = {t: w * scale for t, w in sanitized_weights.items()}
            # Disallow increasing any position when repairing cash reserve
            for t in list(sanitized_weights.keys()):
                sanitized_weights[t] = min(sanitized_weights[t], curr_weights.get(t, 0.0))

        # Ensure total invested weight respects cash reserve
        max_invest = max(0.0, 1.0 - float(mandate.min_cash_reserve_pct) - 0.005)
        w_sum = sum(sanitized_weights.values())
        if w_sum > max_invest and w_sum > 0:
            scale = max_invest / w_sum
            sanitized_weights = {t: w * scale for t, w in sanitized_weights.items()}
            was_repaired = True
            repair_notes.append("Scaled weights to preserve cash reserve")

        # Step 3: Build raw SELL and BUY orders
        sells, buys = self._build_orders(
            client=client,
            portfolio=portfolio,
            sanitized_weights=sanitized_weights,
            curr_weights=curr_weights,
            snapshot=snapshot,
            nav_f=nav_f,
            in_dd_breaker=in_dd_breaker,
        )

        # Step 4: Enforce turnover cap and cash funding constraint before verification
        sells, buys, scaled_flag = self._apply_turnover_and_cash_caps(
            client=client,
            portfolio=portfolio,
            sells=sells,
            buys=buys,
            snapshot=snapshot,
            nav=nav,
        )
        if scaled_flag:
            was_repaired = True
            repair_notes.append("Applied turnover/ADV/cash funding cap")

        candidate_orders: list[Order] = sells + buys
        if not candidate_orders:
            return GuardrailDecision(
                client_id=client.client_id,
                day_index=snapshot.day_index,
                approved_orders=(),
                was_repaired=was_repaired,
                repair_notes=tuple(repair_notes),
            )

        # Step 5: Independent zero-trust verification & deterministic repair loop
        last_violations: tuple[ComplianceViolation, ...] = ()
        for attempt in range(4):
            check = self.compliance_engine.verify_pre_trade(
                client=client,
                portfolio=portfolio,
                orders=candidate_orders,
                snapshot=snapshot,
                tickers=signal.tickers,
                cov_matrix=signal.covariance_matrix_annual,
            )
            if check.approved:
                return GuardrailDecision(
                    client_id=client.client_id,
                    day_index=snapshot.day_index,
                    approved_orders=tuple(candidate_orders),
                    was_repaired=was_repaired or (attempt > 0),
                    repair_notes=tuple(repair_notes),
                )

            last_violations = check.violations
            was_repaired = True
            repair_notes.append(
                f"Attempt {attempt + 1} rejected ({len(check.violations)} violations); repairing"
            )
            sells, buys = self._repair_orders(
                client=client,
                portfolio=portfolio,
                sells=sells,
                buys=buys,
                violations=check.violations,
                snapshot=snapshot,
                nav=nav,
                attempt=attempt,
            )
            candidate_orders = sells + buys
            if not candidate_orders:
                break

        # Final fallback check if empty or last candidate failed
        if candidate_orders:
            final_check = self.compliance_engine.verify_pre_trade(
                client=client,
                portfolio=portfolio,
                orders=candidate_orders,
                snapshot=snapshot,
                tickers=signal.tickers,
                cov_matrix=signal.covariance_matrix_annual,
            )
            if final_check.approved:
                return GuardrailDecision(
                    client_id=client.client_id,
                    day_index=snapshot.day_index,
                    approved_orders=tuple(candidate_orders),
                    was_repaired=True,
                    repair_notes=tuple(repair_notes),
                )
            last_violations = final_check.violations

        return GuardrailDecision(
            client_id=client.client_id,
            day_index=snapshot.day_index,
            approved_orders=(),
            was_repaired=True,
            repair_notes=tuple(repair_notes) + ("All candidate orders blocked by zero-trust verifier",),
            blocked_violations=last_violations,
        )

    def _has_passive_breach(
        self,
        client: ClientProfile,
        portfolio: PortfolioState,
        curr_weights: dict[str, float],
        cash_ratio: float,
    ) -> bool:
        mandate = client.mandate
        if cash_ratio < float(mandate.min_cash_reserve_pct):
            return True
        for t, w in curr_weights.items():
            if w > float(mandate.max_single_asset_weight):
                return True
            asset = self.assets_by_ticker.get(t)
            if asset is not None and not mandate.is_asset_eligible(asset)[0]:
                return True
        return False

    def _build_orders(
        self,
        client: ClientProfile,
        portfolio: PortfolioState,
        sanitized_weights: dict[str, float],
        curr_weights: dict[str, float],
        snapshot: MarketSnapshot,
        nav_f: float,
        in_dd_breaker: bool,
    ) -> tuple[list[Order], list[Order]]:
        mandate = client.mandate
        sells: list[Order] = []
        buys: list[Order] = []
        all_tickers = sorted(set(sanitized_weights.keys()) | set(portfolio.positions.keys()))
        dust_threshold = max(75.0, 0.0015 * nav_f)
        seq = 1

        curr_ac_weights: dict[AssetClass, float] = defaultdict(float)
        for t, w in curr_weights.items():
            if t in self.assets_by_ticker:
                curr_ac_weights[self.assets_by_ticker[t].asset_class] += w

        for ticker in all_tickers:
            quote = snapshot.quotes.get(ticker)
            asset = self.assets_by_ticker.get(ticker)
            if quote is None or asset is None or quote.daily_volume_shares <= ZERO_SHARE:
                continue

            held_qty = portfolio.positions.get(ticker, ZERO_SHARE)
            curr_mv = float(portfolio.position_value(ticker, {ticker: quote.mid_price}))
            tgt_w = sanitized_weights.get(ticker, 0.0)
            tgt_mv = tgt_w * nav_f
            diff_mv = tgt_mv - curr_mv

            eligible, _ = mandate.is_asset_eligible(asset)
            adv_cap_qty = quantize_share(
                quote.daily_volume_shares * mandate.adv_participation_cap, round_down=True
            )
            if adv_cap_qty <= ZERO_SHARE:
                continue

            is_remediation = (
                not eligible
                or curr_weights.get(ticker, 0.0) > float(mandate.max_single_asset_weight)
                or in_dd_breaker
            )
            ac_lo = float(mandate.asset_class_bounds.get(asset.asset_class, (0, 1))[0])
            ac_underweight = curr_ac_weights.get(asset.asset_class, 0.0) < ac_lo - 1e-4

            if (diff_mv < -dust_threshold and (not ac_underweight or is_remediation)) or (
                not eligible and held_qty > ZERO_SHARE
            ):
                raw_qty = Decimal(str(abs(diff_mv) / float(quote.mid_price))) if eligible else held_qty
                sell_qty = min(held_qty, adv_cap_qty, quantize_share(raw_qty, round_down=True))
                if sell_qty > ZERO_SHARE:
                    exp_notional = (sell_qty * quote.bid_price).quantize(
                        CENT, rounding=ROUND_HALF_EVEN
                    )
                    if exp_notional > ZERO_CENT:
                        sells.append(
                            Order(
                                order_id=f"ORD-{snapshot.day_index:03d}-{client.client_id}-{seq:03d}",
                                day_index=snapshot.day_index,
                                client_id=client.client_id,
                                ticker=ticker,
                                side=OrderSide.SELL,
                                quantity=sell_qty,
                                limit_price=quote.bid_price,
                                expected_notional=exp_notional,
                                is_remediation=is_remediation,
                                reason="remediation_sell" if is_remediation else "rebalance_sell",
                            )
                        )
                        seq += 1
            elif diff_mv > dust_threshold and eligible:
                if in_dd_breaker and asset.risk_tier >= RiskTier.BALANCED:
                    continue
                raw_qty = Decimal(str(diff_mv / float(quote.ask_price)))
                buy_qty = min(adv_cap_qty, quantize_share(raw_qty, round_down=True))
                if buy_qty > ZERO_SHARE:
                    exp_notional = (buy_qty * quote.ask_price).quantize(
                        CENT, rounding=ROUND_HALF_EVEN
                    )
                    if exp_notional > ZERO_CENT:
                        buys.append(
                            Order(
                                order_id=f"ORD-{snapshot.day_index:03d}-{client.client_id}-{seq:03d}",
                                day_index=snapshot.day_index,
                                client_id=client.client_id,
                                ticker=ticker,
                                side=OrderSide.BUY,
                                quantity=buy_qty,
                                limit_price=quote.ask_price,
                                expected_notional=exp_notional,
                                is_remediation=False,
                                reason="rebalance_buy",
                            )
                        )
                        seq += 1

        return sells, buys

    def _apply_turnover_and_cash_caps(
        self,
        client: ClientProfile,
        portfolio: PortfolioState,
        sells: list[Order],
        buys: list[Order],
        snapshot: MarketSnapshot,
        nav: Decimal,
    ) -> tuple[list[Order], list[Order], bool]:
        mandate = client.mandate
        scaled = False

        # 1. Two-way turnover ceiling: scale sells and buys symmetrically to preserve class balances
        max_two_way_notional = (
            Decimal("0.96") * Decimal("2") * nav * mandate.max_daily_turnover
        ).quantize(CENT, rounding=ROUND_DOWN)
        sell_total = sum((o.expected_notional for o in sells), ZERO_CENT)
        buy_total = sum((o.expected_notional for o in buys), ZERO_CENT)

        if sell_total + buy_total > max_two_way_notional and (sell_total + buy_total) > ZERO_CENT:
            scaled = True
            ratio = float(max_two_way_notional / (sell_total + buy_total)) * 0.98
            sells = self._scale_orders(sells, ratio, snapshot)
            buys = self._scale_orders(buys, ratio, snapshot)

        # 2. Cash reserve funding constraint
        min_cash_req = (nav * mandate.min_cash_reserve_pct).quantize(CENT, rounding=ROUND_UP) + Decimal("2.00")
        est_sell_proceeds = ZERO_CENT
        for s in sells:
            q = snapshot.quotes[s.ticker]
            rate = self.compliance_engine.estimate_execution_cost_rate(
                s.quantity, q.daily_volume_shares, client.fee_bps, self.compliance_engine.impact_coeff_bps
            )
            net_s = (s.expected_notional * (Decimal("1") - rate)).quantize(CENT, rounding=ROUND_DOWN)
            est_sell_proceeds += net_s

        available_for_buys = max(ZERO_CENT, portfolio.cash + est_sell_proceeds - min_cash_req)
        worst_buy_outflow = ZERO_CENT
        for b in buys:
            q = snapshot.quotes[b.ticker]
            rate = self.compliance_engine.estimate_execution_cost_rate(
                b.quantity, q.daily_volume_shares, client.fee_bps, self.compliance_engine.impact_coeff_bps
            )
            gross_b = (b.expected_notional * (Decimal("1") + rate)).quantize(CENT, rounding=ROUND_UP)
            worst_buy_outflow += gross_b

        if worst_buy_outflow > available_for_buys:
            scaled = True
            if available_for_buys <= ZERO_CENT or worst_buy_outflow <= ZERO_CENT:
                buys = []
            else:
                ratio = float(available_for_buys / worst_buy_outflow) * 0.97
                buys = self._scale_orders(buys, ratio, snapshot)

        return sells, buys, scaled

    @staticmethod
    def _scale_orders(
        orders: list[Order],
        ratio: float,
        snapshot: MarketSnapshot,
    ) -> list[Order]:
        if ratio <= 0.0:
            return []
        ratio_d = Decimal(str(min(1.0, max(0.0, ratio))))
        result: list[Order] = []
        for o in orders:
            new_qty = quantize_share(o.quantity * ratio_d, round_down=True)
            if new_qty <= ZERO_SHARE:
                continue
            q = snapshot.quotes[o.ticker]
            px = q.bid_price if o.side == OrderSide.SELL else q.ask_price
            new_notional = (new_qty * px).quantize(CENT, rounding=ROUND_HALF_EVEN)
            if new_notional <= ZERO_CENT:
                continue
            result.append(
                Order(
                    order_id=o.order_id,
                    day_index=o.day_index,
                    client_id=o.client_id,
                    ticker=o.ticker,
                    side=o.side,
                    quantity=new_qty,
                    limit_price=px,
                    expected_notional=new_notional,
                    is_remediation=o.is_remediation,
                    reason=o.reason,
                )
            )
        return result

    def _repair_orders(
        self,
        client: ClientProfile,
        portfolio: PortfolioState,
        sells: list[Order],
        buys: list[Order],
        violations: tuple[ComplianceViolation, ...],
        snapshot: MarketSnapshot,
        nav: Decimal,
        attempt: int,
    ) -> tuple[list[Order], list[Order]]:
        """Deterministically repair rejected batches by stripping offending tickers or scaling buys."""
        codes = {v.rule_code for v in violations}
        bad_buy_tickers = {
            v.ticker for v in violations if v.ticker is not None and v.rule_code in (
                "SUITABILITY_VIOLATION",
                "CONCENTRATION_CAP",
                "LIQUIDITY_ADV_CAP",
            )
        }
        if bad_buy_tickers:
            buys = [b for b in buys if b.ticker not in bad_buy_tickers]

        if "ASSET_CLASS_BOUNDS" in codes:
            for v in violations:
                if v.rule_code != "ASSET_CLASS_BOUNDS":
                    continue
                if "lower bound" in v.message:
                    # Selling pushed an asset class below its lower bound; scale/drop sells of eligible assets in it
                    for ac_name in [ac.value for ac in AssetClass]:
                        if ac_name in v.message:
                            kept: list[Order] = []
                            for s in sells:
                                asset_s = self.assets_by_ticker[s.ticker]
                                if asset_s.asset_class.value != ac_name or not client.mandate.is_asset_eligible(asset_s)[0]:
                                    kept.append(s)
                                elif attempt == 0:
                                    kept.extend(self._scale_orders([s], 0.5, snapshot))
                            sells = kept
                elif "upper bound" in v.message:
                    for ac_name in [ac.value for ac in AssetClass]:
                        if ac_name in v.message:
                            buys = [
                                b for b in buys
                                if self.assets_by_ticker[b.ticker].asset_class.value != ac_name
                            ]

        if "EX_ANTE_VOLATILITY_CAP" in codes or "DRAWDOWN_RISK_INCREASE" in codes:
            if attempt >= 1:
                buys = [
                    b for b in buys
                    if self.assets_by_ticker[b.ticker].risk_tier <= RiskTier.MODERATE
                ]
            else:
                buys = self._scale_orders(buys, 0.5, snapshot)

        if "CASH_RESERVE_BREACH" in codes or "NEGATIVE_CASH" in codes:
            buys = self._scale_orders(buys, 0.4, snapshot) if attempt == 0 else []

        if "TURNOVER_LIMIT" in codes:
            sells = self._scale_orders(sells, 0.75, snapshot)
            buys = self._scale_orders(buys, 0.60, snapshot)

        if attempt >= 2:
            # Ultimate safe fallback: keep only remediation sells
            buys = []
            sells = [s for s in sells if s.is_remediation]

        sells, buys, _ = self._apply_turnover_and_cash_caps(
            client=client,
            portfolio=portfolio,
            sells=sells,
            buys=buys,
            snapshot=snapshot,
            nav=nav,
        )
        return sells, buys
