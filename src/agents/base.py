"""Shared immutable contracts between autonomous portfolio agents."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

from src.domain.models import ComplianceViolation, Fill, Order, PortfolioState


class RebalanceProposal(BaseModel):
    """Target weights emitted by PortfolioOptimizationAgent prior to guardrail filtering."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    client_id: str
    day_index: int
    target_weights: dict[str, float]
    target_cash_weight: float
    rebalance_triggered: bool
    trigger_reason: str
    solver_status: str = "optimal"


class GuardrailDecision(BaseModel):
    """Pre-trade filtered and compliance-verified order batch from RiskComplianceGuardrailAgent."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    client_id: str
    day_index: int
    approved_orders: tuple[Order, ...]
    was_repaired: bool = False
    repair_notes: tuple[str, ...] = ()
    blocked_violations: tuple[ComplianceViolation, ...] = ()


class ExecutionBatchResult(BaseModel):
    """Execution summary and updated state produced by ExecutionAgent."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    client_id: str
    day_index: int
    fills: tuple[Fill, ...] = Field(default_factory=tuple)
    updated_portfolio: PortfolioState
