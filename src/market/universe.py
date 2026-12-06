"""Institutional 16-asset universe and 50 diverse client account mandates."""

from __future__ import annotations

from decimal import Decimal

import numpy as np

from src.domain.models import (
    Asset,
    AssetClass,
    ClientProfile,
    ClientSegment,
    Mandate,
    RiskTier,
    quantize_cent,
)


def build_institutional_universe() -> tuple[Asset, ...]:
    """Return 16 institutional instruments spanning rates, credit, equities, real assets, and restricted tickers."""
    return (
        Asset(
            ticker="USTB",
            name="US Treasury Bill 1-3M ETF",
            asset_class=AssetClass.CASH_EQUIVALENT,
            risk_tier=RiskTier.CONSERVATIVE,
            sector="Sovereign",
            esg_restricted=False,
            credit_rating_score=10,
            annual_drift=0.042,
            annual_vol=0.008,
            initial_price=Decimal("100.0000"),
            base_adv_shares=Decimal("18000000"),
            base_spread_bps=1.0,
            expense_ratio_bps=8.0,
        ),
        Asset(
            ticker="TIPS",
            name="US Treasury Inflation-Protected Bond ETF",
            asset_class=AssetClass.FIXED_INCOME,
            risk_tier=RiskTier.CONSERVATIVE,
            sector="Sovereign",
            esg_restricted=False,
            credit_rating_score=10,
            annual_drift=0.046,
            annual_vol=0.055,
            initial_price=Decimal("108.5000"),
            base_adv_shares=Decimal("6000000"),
            base_spread_bps=2.5,
            expense_ratio_bps=12.0,
        ),
        Asset(
            ticker="AGG",
            name="US Aggregate Investment Bond ETF",
            asset_class=AssetClass.FIXED_INCOME,
            risk_tier=RiskTier.CONSERVATIVE,
            sector="BroadCredit",
            esg_restricted=False,
            credit_rating_score=9,
            annual_drift=0.048,
            annual_vol=0.052,
            initial_price=Decimal("98.2500"),
            base_adv_shares=Decimal("12000000"),
            base_spread_bps=2.0,
            expense_ratio_bps=4.0,
        ),
        Asset(
            ticker="IGCB",
            name="Investment Grade Corporate Bond ETF",
            asset_class=AssetClass.FIXED_INCOME,
            risk_tier=RiskTier.MODERATE,
            sector="CorporateCredit",
            esg_restricted=False,
            credit_rating_score=7,
            annual_drift=0.055,
            annual_vol=0.072,
            initial_price=Decimal("112.4000"),
            base_adv_shares=Decimal("5500000"),
            base_spread_bps=4.0,
            expense_ratio_bps=14.0,
        ),
        Asset(
            ticker="HYLD",
            name="High Yield Corporate Credit ETF",
            asset_class=AssetClass.FIXED_INCOME,
            risk_tier=RiskTier.GROWTH,
            sector="HighYield",
            esg_restricted=False,
            credit_rating_score=4,
            annual_drift=0.070,
            annual_vol=0.115,
            initial_price=Decimal("77.8000"),
            base_adv_shares=Decimal("4500000"),
            base_spread_bps=8.0,
            expense_ratio_bps=35.0,
        ),
        Asset(
            ticker="SPY",
            name="US Large Cap Core Equity ETF",
            asset_class=AssetClass.EQUITY,
            risk_tier=RiskTier.BALANCED,
            sector="BroadEquity",
            esg_restricted=False,
            credit_rating_score=8,
            annual_drift=0.092,
            annual_vol=0.155,
            initial_price=Decimal("515.0000"),
            base_adv_shares=Decimal("45000000"),
            base_spread_bps=1.5,
            expense_ratio_bps=9.0,
        ),
        Asset(
            ticker="VTV",
            name="US Large Cap Value Dividend ETF",
            asset_class=AssetClass.EQUITY,
            risk_tier=RiskTier.BALANCED,
            sector="ValueEquity",
            esg_restricted=False,
            credit_rating_score=8,
            annual_drift=0.084,
            annual_vol=0.140,
            initial_price=Decimal("162.3000"),
            base_adv_shares=Decimal("7500000"),
            base_spread_bps=2.5,
            expense_ratio_bps=4.0,
        ),
        Asset(
            ticker="QQQ",
            name="US Technology & Innovation Equity ETF",
            asset_class=AssetClass.EQUITY,
            risk_tier=RiskTier.GROWTH,
            sector="Technology",
            esg_restricted=False,
            credit_rating_score=8,
            annual_drift=0.115,
            annual_vol=0.215,
            initial_price=Decimal("445.0000"),
            base_adv_shares=Decimal("30000000"),
            base_spread_bps=2.0,
            expense_ratio_bps=20.0,
        ),
        Asset(
            ticker="EFA",
            name="Developed International Equity ETF",
            asset_class=AssetClass.EQUITY,
            risk_tier=RiskTier.BALANCED,
            sector="IntlEquity",
            esg_restricted=False,
            credit_rating_score=8,
            annual_drift=0.078,
            annual_vol=0.165,
            initial_price=Decimal("79.6000"),
            base_adv_shares=Decimal("15000000"),
            base_spread_bps=3.0,
            expense_ratio_bps=32.0,
        ),
        Asset(
            ticker="EEM",
            name="Emerging Markets Equity ETF",
            asset_class=AssetClass.EQUITY,
            risk_tier=RiskTier.GROWTH,
            sector="EmergingMarkets",
            esg_restricted=False,
            credit_rating_score=6,
            annual_drift=0.088,
            annual_vol=0.220,
            initial_price=Decimal("43.1000"),
            base_adv_shares=Decimal("22000000"),
            base_spread_bps=5.0,
            expense_ratio_bps=68.0,
        ),
        Asset(
            ticker="GLD",
            name="Physical Gold Bullion Trust",
            asset_class=AssetClass.COMMODITY,
            risk_tier=RiskTier.MODERATE,
            sector="PreciousMetals",
            esg_restricted=False,
            credit_rating_score=9,
            annual_drift=0.058,
            annual_vol=0.145,
            initial_price=Decimal("218.5000"),
            base_adv_shares=Decimal("8000000"),
            base_spread_bps=3.0,
            expense_ratio_bps=40.0,
        ),
        Asset(
            ticker="DBC",
            name="Broad Energy & Commodities Basket",
            asset_class=AssetClass.COMMODITY,
            risk_tier=RiskTier.GROWTH,
            sector="Energy",
            esg_restricted=True,
            credit_rating_score=6,
            annual_drift=0.062,
            annual_vol=0.195,
            initial_price=Decimal("24.8000"),
            base_adv_shares=Decimal("6000000"),
            base_spread_bps=6.5,
            expense_ratio_bps=85.0,
        ),
        Asset(
            ticker="VNQ",
            name="Global Real Estate REIT Index",
            asset_class=AssetClass.ALTERNATIVE,
            risk_tier=RiskTier.BALANCED,
            sector="RealEstate",
            esg_restricted=False,
            credit_rating_score=7,
            annual_drift=0.074,
            annual_vol=0.180,
            initial_price=Decimal("88.4000"),
            base_adv_shares=Decimal("5000000"),
            base_spread_bps=4.0,
            expense_ratio_bps=12.0,
        ),
        Asset(
            ticker="SINX",
            name="Defense Tobacco & Gaming Focus Equity",
            asset_class=AssetClass.EQUITY,
            risk_tier=RiskTier.GROWTH,
            sector="Controversial",
            esg_restricted=True,
            credit_rating_score=6,
            annual_drift=0.096,
            annual_vol=0.190,
            initial_price=Decimal("134.2000"),
            base_adv_shares=Decimal("3200000"),
            base_spread_bps=7.0,
            expense_ratio_bps=45.0,
        ),
        Asset(
            ticker="TQQQ",
            name="3x Leveraged Tech Momentum ETF",
            asset_class=AssetClass.LEVERAGED,
            risk_tier=RiskTier.SPECULATIVE,
            sector="Technology",
            esg_restricted=False,
            credit_rating_score=3,
            annual_drift=0.145,
            annual_vol=0.560,
            initial_price=Decimal("64.5000"),
            base_adv_shares=Decimal("35000000"),
            base_spread_bps=5.5,
            expense_ratio_bps=88.0,
        ),
        Asset(
            ticker="CRYP",
            name="Digital Assets Spot Trust",
            asset_class=AssetClass.ALTERNATIVE,
            risk_tier=RiskTier.SPECULATIVE,
            sector="Crypto",
            esg_restricted=True,
            credit_rating_score=2,
            annual_drift=0.160,
            annual_vol=0.620,
            initial_price=Decimal("52.0000"),
            base_adv_shares=Decimal("9000000"),
            base_spread_bps=14.0,
            expense_ratio_bps=95.0,
        ),
    )


def _mandate_for_segment(
    index: int,
    segment: ClientSegment,
    rng: np.random.Generator,
) -> Mandate:
    """Create a deterministic, tailored Mandate per client archetype."""
    jitter_cash = Decimal(str(round(float(rng.uniform(0.00, 0.02)), 2)))
    if segment == ClientSegment.CONSERVATIVE_INCOME:
        return Mandate(
            mandate_id=f"MND-{index:03d}-CONS",
            max_risk_tier=RiskTier.MODERATE,
            target_vol_annual=float(round(rng.uniform(0.035, 0.055), 4)),
            max_vol_annual=0.075,
            max_drawdown_limit=0.08,
            min_cash_reserve_pct=Decimal("0.04") + jitter_cash,
            max_single_asset_weight=Decimal("0.35"),
            max_daily_turnover=Decimal("0.20"),
            adv_participation_cap=Decimal("0.05"),
            allowed_asset_classes=frozenset(
                {AssetClass.CASH_EQUIVALENT, AssetClass.FIXED_INCOME, AssetClass.COMMODITY}
            ),
            excluded_sectors=frozenset({"HighYield", "Crypto", "Controversial", "Energy"}),
            exclude_esg_restricted=bool(index % 2 == 0),
            min_credit_rating_score=7,
            asset_class_bounds={
                AssetClass.CASH_EQUIVALENT: (Decimal("0.10"), Decimal("0.55")),
                AssetClass.FIXED_INCOME: (Decimal("0.35"), Decimal("0.85")),
                AssetClass.COMMODITY: (Decimal("0.00"), Decimal("0.12")),
            },
            rebalance_drift_threshold=0.02,
        )

    if segment == ClientSegment.MODERATE_BALANCED:
        return Mandate(
            mandate_id=f"MND-{index:03d}-MOD",
            max_risk_tier=RiskTier.BALANCED,
            target_vol_annual=float(round(rng.uniform(0.065, 0.085), 4)),
            max_vol_annual=0.11,
            max_drawdown_limit=0.14,
            min_cash_reserve_pct=Decimal("0.03") + jitter_cash,
            max_single_asset_weight=Decimal("0.30"),
            max_daily_turnover=Decimal("0.25"),
            adv_participation_cap=Decimal("0.05"),
            allowed_asset_classes=frozenset(
                {
                    AssetClass.CASH_EQUIVALENT,
                    AssetClass.FIXED_INCOME,
                    AssetClass.EQUITY,
                    AssetClass.COMMODITY,
                    AssetClass.ALTERNATIVE,
                }
            ),
            excluded_sectors=frozenset({"Crypto", "Controversial"}),
            exclude_esg_restricted=bool(index % 3 == 0),
            min_credit_rating_score=6,
            asset_class_bounds={
                AssetClass.CASH_EQUIVALENT: (Decimal("0.05"), Decimal("0.40")),
                AssetClass.FIXED_INCOME: (Decimal("0.25"), Decimal("0.65")),
                AssetClass.EQUITY: (Decimal("0.15"), Decimal("0.55")),
                AssetClass.COMMODITY: (Decimal("0.00"), Decimal("0.15")),
                AssetClass.ALTERNATIVE: (Decimal("0.00"), Decimal("0.15")),
            },
            rebalance_drift_threshold=0.025,
        )

    if segment == ClientSegment.BALANCED_GROWTH:
        return Mandate(
            mandate_id=f"MND-{index:03d}-BALG",
            max_risk_tier=RiskTier.GROWTH,
            target_vol_annual=float(round(rng.uniform(0.095, 0.125), 4)),
            max_vol_annual=0.16,
            max_drawdown_limit=0.20,
            min_cash_reserve_pct=Decimal("0.02") + jitter_cash,
            max_single_asset_weight=Decimal("0.28"),
            max_daily_turnover=Decimal("0.30"),
            adv_participation_cap=Decimal("0.06"),
            allowed_asset_classes=frozenset(
                {
                    AssetClass.CASH_EQUIVALENT,
                    AssetClass.FIXED_INCOME,
                    AssetClass.EQUITY,
                    AssetClass.COMMODITY,
                    AssetClass.ALTERNATIVE,
                }
            ),
            excluded_sectors=frozenset({"Crypto"}),
            exclude_esg_restricted=False,
            min_credit_rating_score=4,
            asset_class_bounds={
                AssetClass.CASH_EQUIVALENT: (Decimal("0.02"), Decimal("0.35")),
                AssetClass.FIXED_INCOME: (Decimal("0.10"), Decimal("0.50")),
                AssetClass.EQUITY: (Decimal("0.30"), Decimal("0.75")),
                AssetClass.COMMODITY: (Decimal("0.00"), Decimal("0.15")),
                AssetClass.ALTERNATIVE: (Decimal("0.00"), Decimal("0.18")),
            },
            rebalance_drift_threshold=0.03,
        )

    if segment == ClientSegment.AGGRESSIVE_GROWTH:
        return Mandate(
            mandate_id=f"MND-{index:03d}-AGG",
            max_risk_tier=RiskTier.SPECULATIVE,
            target_vol_annual=float(round(rng.uniform(0.14, 0.18), 4)),
            max_vol_annual=0.25,
            max_drawdown_limit=0.28,
            min_cash_reserve_pct=Decimal("0.02"),
            max_single_asset_weight=Decimal("0.30"),
            max_daily_turnover=Decimal("0.35"),
            adv_participation_cap=Decimal("0.08"),
            allowed_asset_classes=frozenset(
                {
                    AssetClass.CASH_EQUIVALENT,
                    AssetClass.FIXED_INCOME,
                    AssetClass.EQUITY,
                    AssetClass.COMMODITY,
                    AssetClass.ALTERNATIVE,
                    AssetClass.LEVERAGED,
                }
            ),
            excluded_sectors=frozenset(),
            exclude_esg_restricted=False,
            min_credit_rating_score=1,
            asset_class_bounds={
                AssetClass.CASH_EQUIVALENT: (Decimal("0.00"), Decimal("0.30")),
                AssetClass.FIXED_INCOME: (Decimal("0.00"), Decimal("0.35")),
                AssetClass.EQUITY: (Decimal("0.40"), Decimal("0.85")),
                AssetClass.COMMODITY: (Decimal("0.00"), Decimal("0.20")),
                AssetClass.ALTERNATIVE: (Decimal("0.00"), Decimal("0.20")),
                AssetClass.LEVERAGED: (Decimal("0.00"), Decimal("0.12")),
            },
            rebalance_drift_threshold=0.035,
        )

    # ESG_INSTITUTIONAL
    return Mandate(
        mandate_id=f"MND-{index:03d}-ESG",
        max_risk_tier=RiskTier.GROWTH,
        target_vol_annual=float(round(rng.uniform(0.08, 0.115), 4)),
        max_vol_annual=0.15,
        max_drawdown_limit=0.17,
        min_cash_reserve_pct=Decimal("0.03") + jitter_cash,
        max_single_asset_weight=Decimal("0.28"),
        max_daily_turnover=Decimal("0.25"),
        adv_participation_cap=Decimal("0.05"),
        allowed_asset_classes=frozenset(
            {
                AssetClass.CASH_EQUIVALENT,
                AssetClass.FIXED_INCOME,
                AssetClass.EQUITY,
                AssetClass.COMMODITY,
                AssetClass.ALTERNATIVE,
            }
        ),
        excluded_sectors=frozenset({"Controversial", "Energy", "Crypto"}),
        exclude_esg_restricted=True,
        min_credit_rating_score=5,
        asset_class_bounds={
            AssetClass.CASH_EQUIVALENT: (Decimal("0.03"), Decimal("0.35")),
            AssetClass.FIXED_INCOME: (Decimal("0.20"), Decimal("0.55")),
            AssetClass.EQUITY: (Decimal("0.25"), Decimal("0.70")),
            AssetClass.COMMODITY: (Decimal("0.00"), Decimal("0.12")),
            AssetClass.ALTERNATIVE: (Decimal("0.00"), Decimal("0.15")),
        },
        rebalance_drift_threshold=0.025,
    )


def build_50_client_accounts(seed: int = 42) -> tuple[ClientProfile, ...]:
    """Deterministically generate 50 distinct institutional & HNW client accounts."""
    rng = np.random.default_rng(seed)
    segments = [
        ClientSegment.CONSERVATIVE_INCOME,
        ClientSegment.MODERATE_BALANCED,
        ClientSegment.BALANCED_GROWTH,
        ClientSegment.AGGRESSIVE_GROWTH,
        ClientSegment.ESG_INSTITUTIONAL,
    ]
    capital_ranges = {
        ClientSegment.CONSERVATIVE_INCOME: (500_000, 8_000_000),
        ClientSegment.MODERATE_BALANCED: (750_000, 12_000_000),
        ClientSegment.BALANCED_GROWTH: (400_000, 10_000_000),
        ClientSegment.AGGRESSIVE_GROWTH: (250_000, 6_000_000),
        ClientSegment.ESG_INSTITUTIONAL: (2_000_000, 25_000_000),
    }

    clients: list[ClientProfile] = []
    for i in range(1, 51):
        seg = segments[(i - 1) % len(segments)]
        lo, hi = capital_ranges[seg]
        raw_cap = float(rng.uniform(lo, hi))
        # Round to nearest $1,000 for clean institutional ticket sizing
        initial_cash = quantize_cent(round(raw_cap / 1000.0) * 1000.0)
        mandate = _mandate_for_segment(i, seg, rng)
        fee_bps = Decimal("1.5") if initial_cash >= Decimal("5000000") else Decimal("2.5")
        clients.append(
            ClientProfile(
                client_id=f"ACC-{i:03d}",
                name=f"Client {i:03d} ({seg.value})",
                segment=seg,
                initial_cash=initial_cash,
                mandate=mandate,
                fee_bps=fee_bps,
            )
        )
    return tuple(clients)
