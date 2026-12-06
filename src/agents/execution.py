"""Execution Agent: deterministic order sequencing, market impact, partial fills, and ledger settlement."""

from __future__ import annotations

from decimal import ROUND_HALF_EVEN, ROUND_UP, Decimal

import numpy as np

from src.agents.base import ExecutionBatchResult
from src.domain.ledger import Ledger
from src.domain.models import (
    CENT,
    SHARE_QUANT,
    ZERO_CENT,
    ZERO_SHARE,
    ClientProfile,
    Fill,
    MarketSnapshot,
    Order,
    OrderSide,
    PortfolioState,
    quantize_cent,
    quantize_price,
    quantize_share,
)


class ExecutionAgent:
    """Executes compliance-approved orders with realistic spread, impact, and live cash protection."""

    def __init__(self, impact_coeff_bps: float = 12.0) -> None:
        self.impact_coeff_bps = impact_coeff_bps
        self._fill_seq: int = 0

    def execute_batch(
        self,
        client: ClientProfile,
        portfolio: PortfolioState,
        orders: tuple[Order, ...],
        snapshot: MarketSnapshot,
        ledger: Ledger,
    ) -> ExecutionBatchResult:
        """Execute SELL orders first, then BUY orders, posting balanced double-entry fills."""
        prices = snapshot.mid_prices()
        mandate = client.mandate
        cash = portfolio.cash
        positions = dict(portfolio.positions)
        cost_basis = dict(portfolio.cost_basis)
        realized_pnl = portfolio.realized_pnl
        cum_fees = portfolio.cumulative_fees
        cum_turnover = portfolio.cumulative_turnover_notional
        fills: list[Fill] = []

        # Deterministic sequencing: all SELLs first, then BUYs
        ordered = sorted(orders, key=lambda o: (0 if o.side == OrderSide.SELL else 1, o.ticker))
        fee_rate = client.fee_bps / Decimal("10000")

        # Estimate current NAV to enforce live cash reserve floor during BUYs
        curr_nav = portfolio.nav(prices)
        min_cash_reserve = (curr_nav * mandate.min_cash_reserve_pct).quantize(
            CENT, rounding=ROUND_UP
        )

        for order in ordered:
            quote = snapshot.quotes.get(order.ticker)
            if quote is None or quote.daily_volume_shares <= ZERO_SHARE:
                continue

            adv_cap_qty = quantize_share(
                quote.daily_volume_shares * mandate.adv_participation_cap, round_down=True
            )
            qty = min(order.quantity, adv_cap_qty)

            if order.side == OrderSide.SELL:
                held = positions.get(order.ticker, ZERO_SHARE)
                qty = min(qty, held)
                if qty <= ZERO_SHARE:
                    continue

                impact_rate = self._impact_rate(qty, quote.daily_volume_shares)
                exec_px = max(
                    Decimal("0.0100"),
                    quantize_price(float(quote.bid_price) * (1.0 - impact_rate)),
                )
                gross = (qty * exec_px).quantize(CENT, rounding=ROUND_HALF_EVEN)
                fee = (gross * fee_rate).quantize(CENT, rounding=ROUND_HALF_EVEN)
                net_in = gross - fee
                if net_in <= ZERO_CENT:
                    continue

                slippage = max(
                    ZERO_CENT,
                    ((quote.mid_price - exec_px) * qty).quantize(CENT, rounding=ROUND_HALF_EVEN),
                )
                self._fill_seq += 1
                fill = Fill(
                    fill_id=f"FIL-{snapshot.day_index:03d}-{self._fill_seq:07d}",
                    order_id=order.order_id,
                    day_index=snapshot.day_index,
                    client_id=client.client_id,
                    ticker=order.ticker,
                    side=OrderSide.SELL,
                    filled_qty=qty,
                    exec_price=exec_px,
                    gross_notional=gross,
                    fee_paid=fee,
                    slippage_cost=slippage,
                    net_cash_delta=net_in,
                )
                pnl_delta = ledger.record_fill(fill)
                realized_pnl += pnl_delta
                cash += net_in
                cum_fees += fee
                cum_turnover += gross

                new_qty = held - qty
                if new_qty <= ZERO_SHARE:
                    positions.pop(order.ticker, None)
                    cost_basis.pop(order.ticker, None)
                else:
                    positions[order.ticker] = new_qty
                    cost_basis[order.ticker] = ledger.cost_basis_balance(
                        client.client_id, order.ticker
                    )
                fills.append(fill)
            else:
                # Live settled cash protection before executing BUY
                available_cash = max(ZERO_CENT, cash - min_cash_reserve)
                if available_cash <= ZERO_CENT or qty <= ZERO_SHARE:
                    continue

                impact_rate = self._impact_rate(qty, quote.daily_volume_shares)
                exec_px = quantize_price(float(quote.ask_price) * (1.0 + impact_rate))
                gross = (qty * exec_px).quantize(CENT, rounding=ROUND_HALF_EVEN)
                fee = (gross * fee_rate).quantize(CENT, rounding=ROUND_HALF_EVEN)

                if gross + fee > available_cash:
                    # Scale buy quantity down safely with ROUND_DOWN
                    denom = exec_px * (Decimal("1") + fee_rate)
                    qty = quantize_share(available_cash / denom, round_down=True)
                    while qty > ZERO_SHARE:
                        gross = (qty * exec_px).quantize(CENT, rounding=ROUND_HALF_EVEN)
                        fee = (gross * fee_rate).quantize(CENT, rounding=ROUND_HALF_EVEN)
                        if gross + fee <= available_cash:
                            break
                        qty -= SHARE_QUANT
                    if qty <= ZERO_SHARE:
                        continue

                slippage = max(
                    ZERO_CENT,
                    ((exec_px - quote.mid_price) * qty).quantize(CENT, rounding=ROUND_HALF_EVEN),
                )
                total_out = gross + fee
                self._fill_seq += 1
                fill = Fill(
                    fill_id=f"FIL-{snapshot.day_index:03d}-{self._fill_seq:07d}",
                    order_id=order.order_id,
                    day_index=snapshot.day_index,
                    client_id=client.client_id,
                    ticker=order.ticker,
                    side=OrderSide.BUY,
                    filled_qty=qty,
                    exec_price=exec_px,
                    gross_notional=gross,
                    fee_paid=fee,
                    slippage_cost=slippage,
                    net_cash_delta=-total_out,
                )
                ledger.record_fill(fill)
                cash -= total_out
                cum_fees += fee
                cum_turnover += gross

                prev_qty = positions.get(order.ticker, ZERO_SHARE)
                positions[order.ticker] = prev_qty + qty
                cost_basis[order.ticker] = ledger.cost_basis_balance(
                    client.client_id, order.ticker
                )
                fills.append(fill)

        # Daily risk-free interest accrual on settled cash
        if snapshot.day_index > 0 and cash > ZERO_CENT:
            daily_rate = Decimal(str(snapshot.risk_free_rate_annual / 252.0))
            interest = quantize_cent(cash * daily_rate)
            if interest > ZERO_CENT:
                ledger.record_interest_accrual(client.client_id, interest, snapshot.day_index)
                cash += interest

        # Recompute end-of-day NAV and peak watermark
        temp_state = portfolio.with_updates(
            day_index=snapshot.day_index,
            cash=cash,
            positions=positions,
            cost_basis=cost_basis,
            realized_pnl=realized_pnl,
            cumulative_fees=cum_fees,
            cumulative_turnover_notional=cum_turnover,
        )
        end_nav = temp_state.nav(prices)
        updated = temp_state.with_updates(
            last_nav=end_nav,
            peak_nav=max(portfolio.peak_nav, end_nav),
        )
        return ExecutionBatchResult(
            client_id=client.client_id,
            day_index=snapshot.day_index,
            fills=tuple(fills),
            updated_portfolio=updated,
        )

    def _impact_rate(self, qty: Decimal, adv_shares: Decimal) -> float:
        if adv_shares <= ZERO_SHARE:
            return 0.05
        part = float(qty / adv_shares)
        return (self.impact_coeff_bps / 10000.0) * float(np.sqrt(max(0.0, part)))
