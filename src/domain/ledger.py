"""Double-entry general ledger and share sub-ledger with exact Decimal parity."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping
from decimal import ROUND_HALF_EVEN, Decimal
from enum import Enum

from pydantic import BaseModel, ConfigDict

from src.domain.models import (
    CENT,
    ZERO_CENT,
    ZERO_SHARE,
    Fill,
    OrderSide,
    PortfolioState,
    quantize_cent,
    quantize_share,
)


class AccountType(str, Enum):
    """Double-entry chart of accounts."""

    CASH = "CASH"
    SECURITIES_COST = "SECURITIES_COST"
    FEES_EXPENSE = "FEES_EXPENSE"
    CAPITAL_CONTRIBUTIONS = "CAPITAL_CONTRIBUTIONS"
    INTEREST_INCOME = "INTEREST_INCOME"
    REALIZED_PNL = "REALIZED_PNL"


class LedgerEntry(BaseModel):
    """Single immutable debit or credit line in a balanced journal transaction."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    entry_id: int
    tx_id: str
    day_index: int
    client_id: str
    account: AccountType
    ticker: str | None = None
    debit: Decimal = ZERO_CENT
    credit: Decimal = ZERO_CENT
    share_delta: Decimal = ZERO_SHARE
    memo: str = ""


class LedgerParityReport(BaseModel):
    """Audit report verifying exact mathematical parity across cash, shares, and equity."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    client_id: str
    is_balanced: bool
    total_debits: Decimal
    total_credits: Decimal
    trial_balance_diff: Decimal
    cash_diff: Decimal
    max_share_diff: Decimal
    accounting_identity_diff: Decimal
    nav_parity_diff: Decimal


class Ledger:
    """Append-only double-entry ledger maintaining exact Decimal accounting parity."""

    def __init__(self) -> None:
        self._entries: list[LedgerEntry] = []
        self._next_entry_id: int = 1
        self._cash_by_client: dict[str, Decimal] = defaultdict(lambda: ZERO_CENT)
        self._sec_cost_by_client_ticker: dict[tuple[str, str], Decimal] = defaultdict(
            lambda: ZERO_CENT
        )
        self._shares_by_client_ticker: dict[tuple[str, str], Decimal] = defaultdict(
            lambda: ZERO_SHARE
        )
        self._account_balances: dict[tuple[str, AccountType], Decimal] = defaultdict(
            lambda: ZERO_CENT
        )
        self._total_debits_by_client: dict[str, Decimal] = defaultdict(lambda: ZERO_CENT)
        self._total_credits_by_client: dict[str, Decimal] = defaultdict(lambda: ZERO_CENT)

    @property
    def entries(self) -> tuple[LedgerEntry, ...]:
        """Immutable view of all posted entries."""
        return tuple(self._entries)

    def _post_batch(self, tx_id: str, lines: list[LedgerEntry]) -> None:
        batch_debits = sum((line.debit for line in lines), ZERO_CENT)
        batch_credits = sum((line.credit for line in lines), ZERO_CENT)
        if batch_debits != batch_credits:
            raise AssertionError(
                f"Unbalanced journal batch {tx_id}: debits={batch_debits} != credits={batch_credits}"
            )
        for line in lines:
            if line.debit < ZERO_CENT or line.credit < ZERO_CENT:
                raise ValueError(f"Negative debit/credit forbidden in {tx_id}")
            self._entries.append(line)
            self._total_debits_by_client[line.client_id] += line.debit
            self._total_credits_by_client[line.client_id] += line.credit
            net = line.debit - line.credit
            self._account_balances[(line.client_id, line.account)] += net
            if line.account == AccountType.CASH:
                self._cash_by_client[line.client_id] += net
            elif line.account == AccountType.SECURITIES_COST and line.ticker is not None:
                self._sec_cost_by_client_ticker[(line.client_id, line.ticker)] += net
            if line.share_delta != ZERO_SHARE and line.ticker is not None:
                self._shares_by_client_ticker[(line.client_id, line.ticker)] += line.share_delta

    def _make_entry(
        self,
        tx_id: str,
        day_index: int,
        client_id: str,
        account: AccountType,
        *,
        debit: Decimal = ZERO_CENT,
        credit: Decimal = ZERO_CENT,
        ticker: str | None = None,
        share_delta: Decimal = ZERO_SHARE,
        memo: str = "",
    ) -> LedgerEntry:
        eid = self._next_entry_id
        self._next_entry_id += 1
        return LedgerEntry(
            entry_id=eid,
            tx_id=tx_id,
            day_index=day_index,
            client_id=client_id,
            account=account,
            ticker=ticker,
            debit=quantize_cent(debit),
            credit=quantize_cent(credit),
            share_delta=quantize_share(share_delta, round_down=False),
            memo=memo,
        )

    def record_initial_funding(self, client_id: str, amount: Decimal, day_index: int = 0) -> None:
        """Record initial client capital contribution."""
        amt = quantize_cent(amount)
        if amt <= ZERO_CENT:
            raise ValueError("Initial funding must be positive")
        tx_id = f"INIT-{client_id}-{day_index}"
        lines = [
            self._make_entry(
                tx_id, day_index, client_id, AccountType.CASH, debit=amt, memo="Initial funding"
            ),
            self._make_entry(
                tx_id,
                day_index,
                client_id,
                AccountType.CAPITAL_CONTRIBUTIONS,
                credit=amt,
                memo="Initial capital",
            ),
        ]
        self._post_batch(tx_id, lines)

    def record_interest_accrual(self, client_id: str, amount: Decimal, day_index: int) -> None:
        """Record daily risk-free interest earned on settled cash balance."""
        amt = quantize_cent(amount)
        if amt <= ZERO_CENT:
            return
        tx_id = f"INT-{client_id}-{day_index}"
        lines = [
            self._make_entry(
                tx_id,
                day_index,
                client_id,
                AccountType.CASH,
                debit=amt,
                memo="Daily cash interest",
            ),
            self._make_entry(
                tx_id,
                day_index,
                client_id,
                AccountType.INTEREST_INCOME,
                credit=amt,
                memo="Cash interest income",
            ),
        ]
        self._post_batch(tx_id, lines)

    def record_fill(self, fill: Fill) -> Decimal:
        """Post a balanced double-entry journal batch for a trade Fill.

        Returns the realized PnL (Decimal) for SELL fills, or Decimal('0.00') for BUY fills.
        """
        tx_id = f"FILL-{fill.fill_id}"
        key = (fill.client_id, fill.ticker)
        if fill.side == OrderSide.BUY:
            total_out = fill.gross_notional + fill.fee_paid
            lines = [
                self._make_entry(
                    tx_id,
                    fill.day_index,
                    fill.client_id,
                    AccountType.SECURITIES_COST,
                    debit=fill.gross_notional,
                    ticker=fill.ticker,
                    share_delta=fill.filled_qty,
                    memo=f"Buy {fill.filled_qty} {fill.ticker} @ {fill.exec_price}",
                ),
                self._make_entry(
                    tx_id,
                    fill.day_index,
                    fill.client_id,
                    AccountType.CASH,
                    credit=total_out,
                    memo="Cash settlement for buy",
                ),
            ]
            if fill.fee_paid > ZERO_CENT:
                lines.append(
                    self._make_entry(
                        tx_id,
                        fill.day_index,
                        fill.client_id,
                        AccountType.FEES_EXPENSE,
                        debit=fill.fee_paid,
                        memo="Execution commission",
                    )
                )
            self._post_batch(tx_id, lines)
            return ZERO_CENT

        # SELL fill: relieve average cost basis exactly
        prev_shares = self._shares_by_client_ticker[key]
        prev_cost = self._sec_cost_by_client_ticker[key]
        if fill.filled_qty > prev_shares:
            raise AssertionError(
                f"Cannot sell {fill.filled_qty} {fill.ticker} when ledger holds {prev_shares}"
            )
        if fill.filled_qty == prev_shares:
            cost_relieved = prev_cost
        else:
            avg_cost_per_share = prev_cost / prev_shares
            cost_relieved = (avg_cost_per_share * fill.filled_qty).quantize(
                CENT, rounding=ROUND_HALF_EVEN
            )
            cost_relieved = min(cost_relieved, prev_cost)

        realized_pnl = fill.gross_notional - cost_relieved
        net_cash_in = fill.gross_notional - fill.fee_paid
        lines = [
            self._make_entry(
                tx_id,
                fill.day_index,
                fill.client_id,
                AccountType.CASH,
                debit=net_cash_in,
                memo="Cash settlement for sell",
            ),
            self._make_entry(
                tx_id,
                fill.day_index,
                fill.client_id,
                AccountType.SECURITIES_COST,
                credit=cost_relieved,
                ticker=fill.ticker,
                share_delta=-fill.filled_qty,
                memo=f"Sell {fill.filled_qty} {fill.ticker} @ {fill.exec_price}",
            ),
        ]
        if fill.fee_paid > ZERO_CENT:
            lines.append(
                self._make_entry(
                    tx_id,
                    fill.day_index,
                    fill.client_id,
                    AccountType.FEES_EXPENSE,
                    debit=fill.fee_paid,
                    memo="Execution commission",
                )
            )
        if realized_pnl > ZERO_CENT:
            lines.append(
                self._make_entry(
                    tx_id,
                    fill.day_index,
                    fill.client_id,
                    AccountType.REALIZED_PNL,
                    credit=realized_pnl,
                    ticker=fill.ticker,
                    memo="Realized gain",
                )
            )
        elif realized_pnl < ZERO_CENT:
            lines.append(
                self._make_entry(
                    tx_id,
                    fill.day_index,
                    fill.client_id,
                    AccountType.REALIZED_PNL,
                    debit=-realized_pnl,
                    ticker=fill.ticker,
                    memo="Realized loss",
                )
            )
        self._post_batch(tx_id, lines)
        return realized_pnl

    def cash_balance(self, client_id: str) -> Decimal:
        """Exact ledger-derived settled cash for client."""
        return self._cash_by_client[client_id]

    def share_balance(self, client_id: str, ticker: str) -> Decimal:
        """Exact ledger-derived share quantity for client/ticker."""
        return self._shares_by_client_ticker[(client_id, ticker)]

    def cost_basis_balance(self, client_id: str, ticker: str) -> Decimal:
        """Exact ledger-derived remaining cost basis for client/ticker."""
        return self._sec_cost_by_client_ticker[(client_id, ticker)]

    def verify_parity(
        self,
        client_id: str,
        portfolio: PortfolioState,
        prices: Mapping[str, Decimal],
    ) -> LedgerParityReport:
        """Verify zero-discrepancy parity between Ledger and PortfolioState."""
        total_debits = self._total_debits_by_client[client_id]
        total_credits = self._total_credits_by_client[client_id]
        trial_diff = abs(total_debits - total_credits)

        ledger_cash = self.cash_balance(client_id)
        cash_diff = abs(ledger_cash - portfolio.cash)

        all_tickers = set(portfolio.positions.keys()) | {
            t for (cid, t), q in self._shares_by_client_ticker.items() if cid == client_id and q != ZERO_SHARE
        }
        max_share_diff = ZERO_SHARE
        ledger_holdings_mv = ZERO_CENT
        for ticker in all_tickers:
            l_qty = self.share_balance(client_id, ticker)
            p_qty = portfolio.positions.get(ticker, ZERO_SHARE)
            diff = abs(l_qty - p_qty)
            if diff > max_share_diff:
                max_share_diff = diff
            if l_qty > ZERO_SHARE:
                ledger_holdings_mv += (l_qty * prices[ticker]).quantize(
                    CENT, rounding=ROUND_HALF_EVEN
                )

        # Assets - Liabilities/Equity + Expenses - Income == 0 => sum of all debit-minus-credit == 0
        net_all_accounts = sum(
            bal for (cid, _), bal in self._account_balances.items() if cid == client_id
        )
        identity_diff = abs(net_all_accounts)

        ledger_nav = ledger_cash + ledger_holdings_mv
        nav_diff = abs(ledger_nav - portfolio.nav(prices))

        is_balanced = (
            trial_diff == ZERO_CENT
            and cash_diff == ZERO_CENT
            and max_share_diff == ZERO_SHARE
            and identity_diff == ZERO_CENT
            and nav_diff == ZERO_CENT
        )
        return LedgerParityReport(
            client_id=client_id,
            is_balanced=is_balanced,
            total_debits=total_debits,
            total_credits=total_credits,
            trial_balance_diff=trial_diff,
            cash_diff=cash_diff,
            max_share_diff=max_share_diff,
            accounting_identity_diff=identity_diff,
            nav_parity_diff=nav_diff,
        )
