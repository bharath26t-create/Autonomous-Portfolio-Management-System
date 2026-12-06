"""Immutable financial domain models and fixed-point Decimal quantizers."""

from __future__ import annotations

from collections.abc import Mapping
from datetime import date
from decimal import ROUND_DOWN, ROUND_HALF_EVEN, Decimal
from enum import Enum, IntEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

CENT = Decimal("0.01")
PRICE_QUANT = Decimal("0.0001")
SHARE_QUANT = Decimal("0.0001")
WEIGHT_QUANT = Decimal("0.000001")
ZERO_CENT = Decimal("0.00")
ZERO_SHARE = Decimal("0.0000")


def quantize_cent(value: Decimal | int | float | str) -> Decimal:
    """Quantize a monetary value to exact USD cents using banker's rounding."""
    return Decimal(str(value)).quantize(CENT, rounding=ROUND_HALF_EVEN)


def quantize_price(value: Decimal | int | float | str) -> Decimal:
    """Quantize a security price to 4 decimal places."""
    return Decimal(str(value)).quantize(PRICE_QUANT, rounding=ROUND_HALF_EVEN)


def quantize_share(value: Decimal | int | float | str, *, round_down: bool = True) -> Decimal:
    """Quantize share quantity to 4 decimal places (floors by default for safety)."""
    mode = ROUND_DOWN if round_down else ROUND_HALF_EVEN
    return Decimal(str(value)).quantize(SHARE_QUANT, rounding=mode)


class AssetClass(str, Enum):
    """Institutional asset class taxonomy."""

    CASH_EQUIVALENT = "CASH_EQUIVALENT"
    FIXED_INCOME = "FIXED_INCOME"
    EQUITY = "EQUITY"
    COMMODITY = "COMMODITY"
    ALTERNATIVE = "ALTERNATIVE"
    LEVERAGED = "LEVERAGED"


class RiskTier(IntEnum):
    """Ordinal suitability risk rating from 1 (lowest risk) to 5 (speculative)."""

    CONSERVATIVE = 1
    MODERATE = 2
    BALANCED = 3
    GROWTH = 4
    SPECULATIVE = 5


class ClientSegment(str, Enum):
    """Wealth management client mandate archetypes."""

    CONSERVATIVE_INCOME = "CONSERVATIVE_INCOME"
    MODERATE_BALANCED = "MODERATE_BALANCED"
    BALANCED_GROWTH = "BALANCED_GROWTH"
    AGGRESSIVE_GROWTH = "AGGRESSIVE_GROWTH"
    ESG_INSTITUTIONAL = "ESG_INSTITUTIONAL"


class MarketRegime(str, Enum):
    """Macro volatility and liquidity state."""

    BULL_LOW_VOL = "BULL_LOW_VOL"
    SIDEWAYS_NORMAL = "SIDEWAYS_NORMAL"
    BEAR_HIGH_VOL = "BEAR_HIGH_VOL"
    CRISIS_LIQUIDITY_CRUNCH = "CRISIS_LIQUIDITY_CRUNCH"


class OrderSide(str, Enum):
    """Trade direction."""

    BUY = "BUY"
    SELL = "SELL"


class _ImmutableModel(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", arbitrary_types_allowed=True)


class Asset(_ImmutableModel):
    """Tradable financial instrument specification."""

    ticker: str = Field(min_length=1, max_length=12)
    name: str = Field(min_length=1)
    asset_class: AssetClass
    risk_tier: RiskTier
    sector: str
    esg_restricted: bool = False
    credit_rating_score: int = Field(ge=1, le=10, description="10=AAA/Sovereign, 1=Distressed")
    annual_drift: float
    annual_vol: float = Field(gt=0.0)
    initial_price: Decimal = Field(gt=ZERO_CENT)
    base_adv_shares: Decimal = Field(gt=ZERO_SHARE)
    base_spread_bps: float = Field(ge=0.0)
    expense_ratio_bps: float = Field(ge=0.0, default=5.0)


class Mandate(_ImmutableModel):
    """Hard suitability, risk, and liquidity constraints for a client account."""

    mandate_id: str
    max_risk_tier: RiskTier
    target_vol_annual: float = Field(gt=0.0, le=0.50)
    max_vol_annual: float = Field(gt=0.0, le=0.60)
    max_drawdown_limit: float = Field(gt=0.01, le=0.60)
    min_cash_reserve_pct: Decimal = Field(ge=Decimal("0.00"), le=Decimal("0.50"))
    max_single_asset_weight: Decimal = Field(gt=Decimal("0.00"), le=Decimal("1.00"))
    max_daily_turnover: Decimal = Field(gt=Decimal("0.00"), le=Decimal("1.00"))
    adv_participation_cap: Decimal = Field(gt=Decimal("0.00"), le=Decimal("0.25"))
    allowed_asset_classes: frozenset[AssetClass]
    excluded_sectors: frozenset[str] = Field(default_factory=frozenset)
    exclude_esg_restricted: bool = False
    min_credit_rating_score: int = Field(ge=1, le=10, default=1)
    asset_class_bounds: dict[AssetClass, tuple[Decimal, Decimal]]
    rebalance_drift_threshold: float = Field(gt=0.0, le=0.25, default=0.025)

    @model_validator(mode="after")
    def _validate_bounds(self) -> Mandate:
        if self.target_vol_annual > self.max_vol_annual:
            raise ValueError("target_vol_annual cannot exceed max_vol_annual")
        for ac, (lo, hi) in self.asset_class_bounds.items():
            if lo < Decimal("0") or hi > Decimal("1") or lo > hi:
                raise ValueError(f"Invalid asset class bounds for {ac}: {(lo, hi)}")
        return self

    def is_asset_eligible(self, asset: Asset) -> tuple[bool, str | None]:
        """Deterministic eligibility check for a single asset against this mandate."""
        if asset.risk_tier > self.max_risk_tier:
            return False, f"risk_tier {int(asset.risk_tier)} > max {int(self.max_risk_tier)}"
        if asset.asset_class not in self.allowed_asset_classes:
            return False, f"asset_class {asset.asset_class.value} not permitted"
        if asset.sector in self.excluded_sectors:
            return False, f"sector {asset.sector} excluded"
        if self.exclude_esg_restricted and asset.esg_restricted:
            return False, "ESG restricted instrument"
        if asset.credit_rating_score < self.min_credit_rating_score:
            return (
                False,
                f"credit_rating {asset.credit_rating_score} < min {self.min_credit_rating_score}",
            )
        return True, None


class ClientProfile(_ImmutableModel):
    """Institutional/HNW client profile binding capital and mandate."""

    client_id: str
    name: str
    segment: ClientSegment
    initial_cash: Decimal = Field(gt=ZERO_CENT)
    mandate: Mandate
    fee_bps: Decimal = Field(ge=Decimal("0"), default=Decimal("2.0"))


class MarketQuote(_ImmutableModel):
    """Single-asset daily market snapshot with realistic microstructure."""

    ticker: str
    mid_price: Decimal = Field(gt=Decimal("0"))
    bid_price: Decimal = Field(gt=Decimal("0"))
    ask_price: Decimal = Field(gt=Decimal("0"))
    spread_bps: float = Field(ge=0.0)
    daily_volume_shares: Decimal = Field(ge=ZERO_SHARE)
    daily_return: float

    @model_validator(mode="after")
    def _check_quote(self) -> MarketQuote:
        if self.bid_price > self.mid_price or self.mid_price > self.ask_price:
            raise ValueError(
                f"Invalid quote ordering for {self.ticker}: "
                f"bid={self.bid_price}, mid={self.mid_price}, ask={self.ask_price}"
            )
        return self


class MarketSnapshot(_ImmutableModel):
    """Cross-market daily state emitted by the market simulator."""

    day_index: int = Field(ge=0)
    trade_date: date
    regime: MarketRegime
    quotes: dict[str, MarketQuote]
    risk_free_rate_annual: float = Field(ge=0.0, default=0.04)

    def mid_prices(self) -> dict[str, Decimal]:
        """Return mapping of ticker to mid price."""
        return {t: q.mid_price for t, q in self.quotes.items()}


class SignalSnapshot(_ImmutableModel):
    """Output of the Macro/Signal Agent for a given trading day."""

    day_index: int
    inferred_regime: MarketRegime
    regime_probabilities: dict[MarketRegime, float]
    tickers: tuple[str, ...]
    expected_returns_annual: tuple[float, ...]
    covariance_matrix_annual: tuple[tuple[float, ...], ...]
    realized_market_vol_annual: float


class Order(_ImmutableModel):
    """Proposed or compliance-approved order intent."""

    order_id: str
    day_index: int = Field(ge=0)
    client_id: str
    ticker: str
    side: OrderSide
    quantity: Decimal = Field(gt=ZERO_SHARE)
    limit_price: Decimal = Field(gt=Decimal("0"))
    expected_notional: Decimal = Field(gt=ZERO_CENT)
    is_remediation: bool = False
    reason: str = "rebalance"

    @field_validator("quantity")
    @classmethod
    def _quantize_qty(cls, v: Decimal) -> Decimal:
        q = quantize_share(v, round_down=True)
        if q <= ZERO_SHARE:
            raise ValueError("Order quantity must remain positive after share quantization")
        return q


class Fill(_ImmutableModel):
    """Executed trade receipt from ExecutionAgent."""

    fill_id: str
    order_id: str
    day_index: int = Field(ge=0)
    client_id: str
    ticker: str
    side: OrderSide
    filled_qty: Decimal = Field(gt=ZERO_SHARE)
    exec_price: Decimal = Field(gt=Decimal("0"))
    gross_notional: Decimal = Field(ge=ZERO_CENT)
    fee_paid: Decimal = Field(ge=ZERO_CENT)
    slippage_cost: Decimal = Field(ge=ZERO_CENT)
    net_cash_delta: Decimal


class PortfolioState(_ImmutableModel):
    """Point-in-time immutable snapshot of an account's cash and holdings."""

    client_id: str
    day_index: int = Field(ge=0)
    cash: Decimal = Field(ge=ZERO_CENT)
    positions: dict[str, Decimal] = Field(default_factory=dict)
    cost_basis: dict[str, Decimal] = Field(default_factory=dict)
    peak_nav: Decimal = Field(gt=ZERO_CENT)
    realized_pnl: Decimal = ZERO_CENT
    last_nav: Decimal = Field(gt=ZERO_CENT)
    cumulative_fees: Decimal = ZERO_CENT
    cumulative_turnover_notional: Decimal = ZERO_CENT

    @field_validator("cash", "peak_nav", "realized_pnl", "last_nav", "cumulative_fees")
    @classmethod
    def _quantize_money(cls, v: Decimal) -> Decimal:
        return quantize_cent(v)

    @field_validator("positions")
    @classmethod
    def _validate_positions(cls, v: dict[str, Decimal]) -> dict[str, Decimal]:
        cleaned: dict[str, Decimal] = {}
        for ticker, qty in v.items():
            q = quantize_share(qty, round_down=False)
            if q < ZERO_SHARE:
                raise ValueError(f"Negative position forbidden for {ticker}: {q}")
            if q > ZERO_SHARE:
                cleaned[ticker] = q
        return cleaned

    def position_value(self, ticker: str, prices: Mapping[str, Decimal]) -> Decimal:
        """Exact cent-quantized market value of a single holding."""
        qty = self.positions.get(ticker, ZERO_SHARE)
        if qty <= ZERO_SHARE:
            return ZERO_CENT
        return (qty * prices[ticker]).quantize(CENT, rounding=ROUND_HALF_EVEN)

    def holdings_value(self, prices: Mapping[str, Decimal]) -> Decimal:
        """Total mark-to-market value of non-cash securities."""
        total = ZERO_CENT
        for ticker, qty in self.positions.items():
            if qty > ZERO_SHARE:
                total += (qty * prices[ticker]).quantize(CENT, rounding=ROUND_HALF_EVEN)
        return total

    def nav(self, prices: Mapping[str, Decimal]) -> Decimal:
        """Total Net Asset Value = settled cash + mark-to-market securities."""
        return self.cash + self.holdings_value(prices)

    def weights(self, prices: Mapping[str, Decimal]) -> dict[str, float]:
        """Portfolio weights across held tickers."""
        total_nav = self.nav(prices)
        if total_nav <= ZERO_CENT:
            return {}
        nav_f = float(total_nav)
        return {
            t: float(self.position_value(t, prices)) / nav_f
            for t, q in self.positions.items()
            if q > ZERO_SHARE
        }

    def drawdown(self, prices: Mapping[str, Decimal]) -> float:
        """Current peak-to-trough fractional drawdown in [0, 1]."""
        current_nav = self.nav(prices)
        peak = max(self.peak_nav, current_nav)
        if peak <= ZERO_CENT:
            return 0.0
        return max(0.0, float((peak - current_nav) / peak))

    def with_updates(self, **kwargs: Any) -> PortfolioState:
        """Return a new validated PortfolioState with updated fields."""
        data = {
            "client_id": self.client_id,
            "day_index": self.day_index,
            "cash": self.cash,
            "positions": dict(self.positions),
            "cost_basis": dict(self.cost_basis),
            "peak_nav": self.peak_nav,
            "realized_pnl": self.realized_pnl,
            "last_nav": self.last_nav,
            "cumulative_fees": self.cumulative_fees,
            "cumulative_turnover_notional": self.cumulative_turnover_notional,
        }
        data.update(kwargs)
        return PortfolioState(**data)


class ComplianceViolation(_ImmutableModel):
    """Structured record of a pre-trade or post-trade compliance violation."""

    rule_code: str
    client_id: str
    day_index: int
    ticker: str | None = None
    message: str
    observed_value: str
    limit_value: str


class PreTradeCheckResult(_ImmutableModel):
    """Deterministic output from the zero-trust ComplianceEngine."""

    approved: bool
    violations: tuple[ComplianceViolation, ...] = ()
    projected_nav: Decimal
    projected_cash: Decimal
    projected_vol_annual: float
    projected_turnover: Decimal
