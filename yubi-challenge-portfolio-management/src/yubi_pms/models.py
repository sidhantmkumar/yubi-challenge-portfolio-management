"""Core domain models, enums, and immutable contracts for the multi-agent PMS."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from decimal import Decimal, ROUND_DOWN, ROUND_HALF_UP
from enum import Enum, IntEnum
from typing import Dict, FrozenSet, List, Mapping, Optional, Tuple

import numpy as np

CENT = Decimal("0.01")
UNIT_QUANT = Decimal("0.000001")
ZERO = Decimal("0")


def q_money(val: Decimal | float | int) -> Decimal:
    """Quantize currency amount to 2 decimal places (half-up)."""
    d = val if isinstance(val, Decimal) else Decimal(str(val))
    return d.quantize(CENT, rounding=ROUND_HALF_UP)


def q_money_down(val: Decimal | float | int) -> Decimal:
    """Floor currency amount to 2 decimal places (used to avoid cash overdraft)."""
    d = val if isinstance(val, Decimal) else Decimal(str(val))
    return d.quantize(CENT, rounding=ROUND_DOWN)


def q_units_down(val: Decimal | float | int) -> Decimal:
    """Floor asset unit quantity to 6 decimal places."""
    d = val if isinstance(val, Decimal) else Decimal(str(val))
    return d.quantize(UNIT_QUANT, rounding=ROUND_DOWN)


class AssetClass(str, Enum):
    LIQUID_FUND = "LIQUID_FUND"
    SOVEREIGN_BOND = "SOVEREIGN_BOND"
    AAA_CORP_BOND = "AAA_CORP_BOND"
    AA_CORP_BOND = "AA_CORP_BOND"
    HIGH_YIELD_BOND = "HIGH_YIELD_BOND"
    LARGE_CAP_EQUITY = "LARGE_CAP_EQUITY"
    MID_CAP_EQUITY = "MID_CAP_EQUITY"
    INVIT_REIT = "INVIT_REIT"
    GOLD_ETF = "GOLD_ETF"


class CreditRating(IntEnum):
    """Ordinal credit quality ranking (higher = safer)."""

    NR = 1
    BBB = 2
    A = 3
    AA = 4
    AA_PLUS = 5
    AAA = 6
    SOV = 7


class LiquidityTier(IntEnum):
    T1_DAILY = 1
    T2_WEEKLY = 2
    T3_ILLIQUID = 3


class RiskProfile(IntEnum):
    CONSERVATIVE = 1
    MODERATELY_CONSERVATIVE = 2
    BALANCED = 3
    GROWTH = 4
    AGGRESSIVE = 5


class InvestorSegment(str, Enum):
    RETAIL_CONSERVATIVE = "RETAIL_CONSERVATIVE"
    RETAIL_BALANCED = "RETAIL_BALANCED"
    SENIOR_RETIREE = "SENIOR_RETIREE"
    CORPORATE_TREASURY = "CORPORATE_TREASURY"
    HNI_GROWTH = "HNI_GROWTH"
    ENDOWMENT_INCOME = "ENDOWMENT_INCOME"


class MarketRegime(str, Enum):
    NORMAL = "NORMAL"
    BULL_EXPANSION = "BULL_EXPANSION"
    INFLATION_RATE_HIKE = "INFLATION_RATE_HIKE"
    RISK_OFF_CRISIS = "RISK_OFF_CRISIS"
    LIQUIDITY_CRUNCH = "LIQUIDITY_CRUNCH"


class OrderSide(str, Enum):
    BUY = "BUY"
    SELL = "SELL"


@dataclass(frozen=True)
class AssetSpec:
    """Static + dynamically updatable instrument specification."""

    asset_id: str
    name: str
    asset_class: AssetClass
    sector: str
    issuer: str
    credit_rating: CreditRating
    duration_years: float
    convexity: float
    liquidity_tier: LiquidityTier
    bid_ask_bps: float
    adv_notional: float
    min_risk_profile: RiskProfile
    esg_compliant: bool
    accredited_only: bool
    base_yield_annual: float
    base_vol_annual: float
    equity_beta: float
    rate_sensitivity: float
    credit_spread_sensitivity: float


@dataclass
class MandateIPS:
    """Client Investment Policy Statement (IPS) — hard & soft boundaries."""

    risk_profile: RiskProfile
    investor_segment: InvestorSegment
    max_volatility_annual: float
    max_drawdown_limit: float
    min_cash_buffer_pct: float
    max_single_issuer_pct: float
    max_sector_pct: float
    max_illiquid_pct: float
    max_portfolio_duration: float
    min_credit_rating: CreditRating
    allowed_asset_classes: FrozenSet[AssetClass]
    restricted_issuers: FrozenSet[str] = field(default_factory=frozenset)
    esg_only: bool = False
    accredited: bool = False
    drift_tolerance_pct: float = 0.025
    monthly_turnover_cap_pct: float = 0.35


@dataclass
class ClientAccount:
    """Mutable ledger and state for an individual client account."""

    account_id: str
    client_name: str
    initial_aum: Decimal
    cash: Decimal
    holdings: Dict[str, Decimal]
    mandate: MandateIPS
    high_water_mark: Decimal
    realized_pnl: Decimal = ZERO
    cumulative_fees: Decimal = ZERO
    total_contributions: Decimal = ZERO
    total_withdrawals: Decimal = ZERO
    monthly_turnover_notional: Decimal = ZERO
    last_rebalance_day: int = -999
    target_weights: Dict[str, float] = field(default_factory=dict)

    def holdings_value(self, prices: Mapping[str, float]) -> Decimal:
        total = ZERO
        for asset_id, qty in self.holdings.items():
            if qty > ZERO:
                px = Decimal(str(prices[asset_id]))
                total += qty * px
        return q_money(total)

    def nav(self, prices: Mapping[str, float]) -> Decimal:
        return q_money(self.cash + self.holdings_value(prices))

    def weights(self, prices: Mapping[str, float]) -> Dict[str, float]:
        total = float(self.nav(prices))
        if total <= 0.0:
            return {aid: 0.0 for aid in prices}
        return {
            aid: float(self.holdings.get(aid, ZERO)) * prices[aid] / total
            for aid in prices
        }

    def cash_weight(self, prices: Mapping[str, float]) -> float:
        total = float(self.nav(prices))
        if total <= 0.0:
            return 1.0
        return float(self.cash) / total

    def current_drawdown(self, prices: Mapping[str, float]) -> float:
        hwm = float(self.high_water_mark)
        if hwm <= 0.0:
            return 0.0
        cur = float(self.nav(prices))
        return max(0.0, (hwm - cur) / hwm)


@dataclass(frozen=True)
class MarketSnapshot:
    """Single trading-day market observation."""

    day: int
    regime: MarketRegime
    prices: Dict[str, float]
    returns: Dict[str, float]
    policy_rate: float
    credit_spread_bps: float
    liquidity_multiplier: float
    downgraded_assets: Dict[str, CreditRating] = field(default_factory=dict)


@dataclass(frozen=True)
class RegimeEstimate:
    """Output of MarketRegimeAgent consumed by downstream agents."""

    day: int
    detected_regime: MarketRegime
    asset_ids: Tuple[str, ...]
    expected_returns_annual: np.ndarray
    cov_matrix_annual: np.ndarray
    realized_vol_annual: np.ndarray
    stress_score: float


@dataclass(frozen=True)
class SuitabilityEnvelope:
    """Output of SuitabilityAgent defining per-account investable boundaries."""

    day: int
    account_id: str
    eligible_mask: np.ndarray
    upper_bounds: np.ndarray
    effective_vol_budget: float
    effective_cash_floor: float
    drawdown_throttle: float
    forced_liquidation_assets: Tuple[str, ...]
    reasons: Tuple[str, ...] = ()


@dataclass(frozen=True)
class ProposedOrder:
    """Atomic buy/sell trade proposal before compliance verification."""

    order_id: str
    account_id: str
    asset_id: str
    side: OrderSide
    units: Decimal
    limit_price: float
    estimated_notional: Decimal
    reason: str


def compute_orders_digest(account_id: str, day: int, orders: Tuple[ProposedOrder, ...]) -> str:
    """Deterministic SHA-256 digest of an ordered batch of ProposedOrders."""
    payload = {
        "account_id": account_id,
        "day": day,
        "orders": [
            {
                "order_id": o.order_id,
                "asset_id": o.asset_id,
                "side": o.side.value,
                "units": str(o.units),
                "limit_price": round(o.limit_price, 6),
            }
            for o in orders
        ],
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


@dataclass(frozen=True)
class ComplianceCertificate:
    """Non-forgeable token issued exclusively by ComplianceGuardAgent."""

    certificate_id: str
    account_id: str
    day: int
    orders_digest: str
    signature: str
    invariants_checked: Tuple[str, ...]


@dataclass(frozen=True)
class ComplianceDecision:
    """Result of pre-trade ComplianceGuardAgent verification."""

    approved: bool
    account_id: str
    day: int
    approved_orders: Tuple[ProposedOrder, ...]
    rejected_orders: Tuple[ProposedOrder, ...]
    violations_prevented: Tuple[str, ...]
    certificate: Optional[ComplianceCertificate]


@dataclass(frozen=True)
class ExecutionReceipt:
    """Post-settlement execution report from ExecutionAgent."""

    batch_id: str
    account_id: str
    day: int
    executed_orders: Tuple[ProposedOrder, ...]
    total_fees: Decimal
    total_slippage_cost: Decimal
    net_cash_delta: Decimal


@dataclass(frozen=True)
class AuditRecord:
    """Immutable audit log entry for compliance, suitability, and risk tracking."""

    day: int
    account_id: str
    agent: str
    event_type: str
    severity: str
    detail: str
